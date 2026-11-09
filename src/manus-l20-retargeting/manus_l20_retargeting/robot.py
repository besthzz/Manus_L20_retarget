from typing import Dict, List
import time

import numpy as np
import numpy.typing as npt
import pinocchio as pin


class RobotWrapper:
    """Pinocchio robot wrapper for forward kinematics."""

    def __init__(
        self,
        urdf_path: str,
        hand_side: str = None,
        use_mimic_joints: bool = False,
    ):
        """Create a Pinocchio model from ``urdf_path``.

        ``use_mimic_joints`` is deliberately opt-in.  An alternate hand model
        URDFs have independent joints, while hands such as LinkerHand L20
        declare mechanically coupled distal joints with URDF ``<mimic>``
        tags.  Parsing those tags is required so the optimizer and FK operate
        in the same reduced configuration space as the physical hand.
        """
        self.use_mimic_joints = bool(use_mimic_joints)
        try:
            # Pinocchio exposes ``mimic`` as the second argument.  Keeping it
            # positional also works on the ROS Humble bindings where the
            # keyword name is not exported.
            self.model: pin.Model = pin.buildModelFromUrdf(
                urdf_path, self.use_mimic_joints
            )
        except TypeError as exc:
            if self.use_mimic_joints:
                raise RuntimeError(
                    "This Pinocchio Python binding cannot parse URDF mimic "
                    "joints. Install a Pinocchio version that supports "
                    "buildModelFromUrdf(path, mimic=True)."
                ) from exc
            raise
        self.data: pin.Data = self.model.createData()

        if self.model.nv != self.model.nq:
            raise NotImplementedError("Cannot handle robot with special joint.")

        # Store hand side for frame name resolution
        self.hand_side = hand_side.lower() if hand_side else None

        # Timing statistics for FK and Jacobian
        self._timing_enabled = False
        self._fk_time_sum = 0.0
        self._jacobian_time_sum = 0.0
        self._fk_call_count = 0
        self._jacobian_call_count = 0

    def enable_timing(self, enabled: bool = True):
        """Enable or disable timing statistics."""
        self._timing_enabled = enabled
        if enabled:
            self.reset_timing()

    def reset_timing(self):
        """Reset timing statistics."""
        self._fk_time_sum = 0.0
        self._jacobian_time_sum = 0.0
        self._fk_call_count = 0
        self._jacobian_call_count = 0

    def get_timing_stats(self):
        """Get timing statistics.

        Returns:
            dict with keys:
                - fk_avg_us: average FK time in microseconds
                - jacobian_avg_us: average Jacobian time in microseconds
                - fk_call_count: number of FK calls
                - jacobian_call_count: number of Jacobian calls
        """
        fk_avg = (self._fk_time_sum / self._fk_call_count * 1e6) if self._fk_call_count > 0 else 0
        jac_avg = (self._jacobian_time_sum / self._jacobian_call_count * 1e6) if self._jacobian_call_count > 0 else 0
        return {
            'fk_avg_us': fk_avg,
            'jacobian_avg_us': jac_avg,
            'fk_call_count': self._fk_call_count,
            'jacobian_call_count': self._jacobian_call_count,
        }

    @property
    def dof_joint_names(self) -> List[str]:
        """Return one joint name per independent qpos slot.

        A Pinocchio mimic joint refers to the qpos slot of its source joint.
        Reporting both names here would produce more names than entries in a
        qpos vector, so retain the first joint for every qpos index.
        """
        names: List[str] = []
        seen_indices = set()
        for joint_id, name in enumerate(self.model.names):
            if self.model.nqs[joint_id] <= 0:
                continue
            qpos_index = int(self.model.joints[joint_id].idx_q)
            if qpos_index in seen_indices:
                continue
            seen_indices.add(qpos_index)
            names.append(name)
        return names

    @property
    def joint_limits(self):
        """Return joint limits as (lower, upper) pairs."""
        lower = self.model.lowerPositionLimit
        upper = self.model.upperPositionLimit
        return np.stack([lower, upper], axis=1)

    def get_link_index(self, name: str) -> int:
        """Get frame index by name, trying both unprefixed and prefixed variants.

        Args:
            name: Frame name without prefix (e.g., "palm_link", "finger1_tip_link")
        """
        for candidate in [name, f"{self.hand_side}_{name}"]:
            idx = self.model.getFrameId(candidate, pin.BODY)
            if idx < self.model.nframes:
                return idx
        raise RuntimeError(
            f"Frame '{name}' not found. "
            f"Available: {[self.model.frames[i].name for i in range(self.model.nframes)]}"
        )

    def get_actuated_qpos_index(self, link_name: str) -> int:
        """Return the qpos index of the joint that actuates ``link_name``.

        A link's parent joint is the joint directly above it in the kinematic
        chain (the joint whose URDF ``<child>`` is this link). For alternate
        finger chain ``link1->link2->link3->link4``, ``finger{i}_link3``'s parent
        joint is the PIP joint and ``finger{i}_link4``'s is the DIP joint.

        Resolving the qpos slot this way (instead of hardcoding indices) keeps the
        mapping correct when a custom URDF declares joints in a different order or
        with a non-uniform DOF layout. Raises if the link is unknown or its parent
        joint is not a single-DOF joint.
        """
        frame_id = self.get_link_index(link_name)
        joint_id = self.model.frames[frame_id].parentJoint
        return self._joint_qpos_index(joint_id, f"parent joint of '{link_name}'")

    def get_joint_qpos_index(self, joint_name: str) -> int:
        """Return the qpos index for a named single-DOF URDF joint.

        For a mimic joint this intentionally returns the source joint's qpos
        index.  It lets an output adapter address its physical command slots
        by stable URDF names without assuming Pinocchio declaration order.
        """
        joint_id = self.model.getJointId(joint_name)
        if joint_id == 0 or joint_id >= self.model.njoints:
            raise RuntimeError(f"Joint '{joint_name}' not found in the URDF.")
        return self._joint_qpos_index(joint_id, f"joint '{joint_name}'")

    def qpos_indices_by_joint_name(self, joint_names: List[str]) -> Dict[str, int]:
        """Resolve a group of named joints to their qpos indices."""
        return {name: self.get_joint_qpos_index(name) for name in joint_names}

    def _joint_qpos_index(self, joint_id: int, description: str) -> int:
        """Return an independent qpos index for a one-DOF or mimic joint."""
        joint = self.model.joints[joint_id]
        if joint.nq == 1:
            return int(joint.idx_q)

        # Pinocchio 3/4 represents a parsed URDF mimic joint with nq=0. Its
        # idx_q happens to mirror the source today, but resolve the explicit
        # model relation rather than relying on that implementation detail.
        if joint.nq == 0 and self.use_mimic_joints:
            mimicking = list(self.model.mimicking_joints)
            try:
                pair_index = mimicking.index(joint_id)
            except ValueError:
                pair_index = -1
            if pair_index >= 0:
                source_id = int(self.model.mimicked_joints[pair_index])
                source_joint = self.model.joints[source_id]
                if source_joint.nq == 1:
                    return int(source_joint.idx_q)

        raise RuntimeError(
            f"{description} ('{self.model.names[joint_id]}') has nq={joint.nq}, "
            "expected a single-DOF joint or a parsed single-DOF URDF mimic joint."
        )

    def compute_forward_kinematics(self, qpos: npt.NDArray):
        """Compute forward kinematics for all links."""
        pin.forwardKinematics(self.model, self.data, qpos)

    def get_link_pose(self, link_id: int) -> npt.NDArray:
        """Get link pose as 4x4 homogeneous matrix."""
        pose: pin.SE3 = pin.updateFramePlacement(self.model, self.data, link_id)
        return pose.homogeneous

    def compute_single_link_local_jacobian(self, qpos, link_id: int) -> npt.NDArray:
        """Compute Jacobian for a single link."""
        J = pin.computeFrameJacobian(self.model, self.data, qpos, link_id)
        return J

    def compute_all_jacobians_batch(
        self,
        qpos: npt.NDArray,
        link_indices: List[int],
        *,
        include_angular: bool = False,
    ):
        """Batch compute world-frame Jacobians for multiple links.

        This is more efficient than calling compute_single_link_local_jacobian
        multiple times because it uses computeJointJacobians once.

        Args:
            qpos: Joint positions
            link_indices: List of frame indices

        Returns:
            Without ``include_angular``, returns position Jacobians with shape
            ``(num_links, 3, nq)``. With it, returns position Jacobians,
            angular Jacobians, and frame rotation matrices in that order.
        """
        qpos = np.asarray(qpos, dtype=np.float64)

        # Compute all joint Jacobians at once (updates data.J internally)
        pin.computeJointJacobians(self.model, self.data, qpos)
        # Update all frame placements
        pin.updateFramePlacements(self.model, self.data)

        jacobians = []
        angular_jacobians = []
        rotations = []
        for idx in link_indices:
            # getFrameJacobian reuses computed joint Jacobians (faster than computeFrameJacobian)
            J_local = pin.getFrameJacobian(self.model, self.data, idx, pin.LOCAL)
            # Get rotation to transform to world frame
            R = self.data.oMf[idx].rotation
            # Only take position part (3, nq) and transform to world frame
            J_world_pos = R @ J_local[:3, :]
            jacobians.append(J_world_pos)
            if include_angular:
                angular_jacobians.append(R @ J_local[3:6, :])
                rotations.append(R.copy())

        position_result = np.stack(jacobians, axis=0)
        if not include_angular:
            return position_result
        return (
            position_result,
            np.stack(angular_jacobians, axis=0),
            np.stack(rotations, axis=0),
        )

    def compute_fk_batch(self, qpos: npt.NDArray, link_indices: List[int]) -> npt.NDArray:
        """Batch compute FK positions for multiple links.

        Args:
            qpos: Joint positions
            link_indices: List of frame indices

        Returns:
            positions: (num_links * 3,) flattened positions
        """
        qpos = np.asarray(qpos, dtype=np.float64)
        pin.forwardKinematics(self.model, self.data, qpos)
        pin.updateFramePlacements(self.model, self.data)

        positions = []
        for idx in link_indices:
            pos = self.data.oMf[idx].translation
            positions.append(pos)

        return np.concatenate(positions)
