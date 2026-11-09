"""Adaptive optimizer with analytical gradients for hand retargeting."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np

from .base import BaseOptimizer, M_TO_CM, TimingStats, huber_loss_np, huber_loss_grad_np
from .finger_frame import orientation_loss_and_grad
from ..robot import RobotWrapper


class AdaptiveOptimizerAnalytical(BaseOptimizer):
    """Adaptive optimizer with analytical (hand-written) gradients.

    Same loss function as AdaptiveOptimizer but uses hand-written gradients
    instead of autograd for faster performance.
    """

    def __init__(self, config: dict):
        """Initialize AdaptiveOptimizerAnalytical."""
        super().__init__(config)

        # Initialize timing stats
        self._timing = TimingStats()
        self._enable_timing = True

        retarget_config = config.get('retarget', {})

        # Keep one shared FK/Jacobian problem while allowing configurations to
        # limit target losses and soft penalties to selected fingers. Omitting
        # the option preserves the all-five-finger behavior.
        ik_fingers = retarget_config.get('ik_fingers')
        self.optimize_fingers = _parse_optimize_fingers(
            ik_fingers
        )
        self._active_finger_mask = np.asarray(
            [finger in self.optimize_fingers for finger in
             ('thumb', 'index', 'middle', 'ring', 'pinky')],
            dtype=bool,
        )

        # TipDirVec parameters
        self.huber_delta_dir = retarget_config.get('huber_delta_dir', 0.5)
        self.w_pos = retarget_config.get('w_pos', 1.0)
        self.w_dir = retarget_config.get('w_dir', 10.0)
        self.scaling = retarget_config.get('scaling', 1.0)
        self.project_tip_dir = retarget_config.get('project_tip_dir', False)

        # FullHandVec parameters
        self.w_full_hand = retarget_config.get('w_full_hand', 1.0)
        self.full_hand_origin = retarget_config.get('full_hand_origin', 'wrist')
        if self.full_hand_origin not in ('wrist', 'mcp'):
            raise ValueError(
                "retarget.full_hand_origin must be 'wrist' or 'mcp', "
                f"got {self.full_hand_origin!r}"
            )
        per_finger_origin = retarget_config.get('full_hand_origin_per_finger')
        if per_finger_origin is None:
            self.full_hand_origin_per_finger = [self.full_hand_origin] * 5
        else:
            if not isinstance(per_finger_origin, (list, tuple)) or len(per_finger_origin) != 5:
                raise ValueError(
                    "retarget.full_hand_origin_per_finger must contain five "
                    "entries ordered thumb/index/middle/ring/pinky"
                )
            self.full_hand_origin_per_finger = [str(value) for value in per_finger_origin]
            invalid_origins = [
                value for value in self.full_hand_origin_per_finger
                if value not in ('wrist', 'mcp')
            ]
            if invalid_origins:
                raise ValueError(
                    "retarget.full_hand_origin_per_finger entries must be 'wrist' "
                    f"or 'mcp', got {invalid_origins}"
                )
        self._full_hand_mcp_mask = np.asarray(
            [value == 'mcp' for value in self.full_hand_origin_per_finger],
            dtype=bool,
        )
        # ``w_long_finger_root_yaw`` is retained as a legacy alias. The loss
        # now compares the complete MCP->PIP direction, not only palm yaw.
        root_direction_weight = retarget_config.get(
            'w_long_finger_root_direction',
            retarget_config.get('w_long_finger_root_yaw', 0.0),
        )
        self.w_long_finger_root_direction = _positive_finite_config(
            root_direction_weight,
            'retarget.w_long_finger_root_direction',
        )
        long_full_weights = retarget_config.get('long_finger_full_hand_weights', {})
        self.long_finger_full_hand_weights = np.asarray([
            _positive_finite_config(
                long_full_weights.get('pip', 1.0),
                'retarget.long_finger_full_hand_weights.pip',
            ),
            _positive_finite_config(
                long_full_weights.get('dip', 1.0),
                'retarget.long_finger_full_hand_weights.dip',
            ),
            _positive_finite_config(
                long_full_weights.get('tip', 1.0),
                'retarget.long_finger_full_hand_weights.tip',
            ),
        ], dtype=np.float64)
        segment_scaling_config = retarget_config.get('segment_scaling', {})
        finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        # For optimization: (5, 3) - PIP, DIP, TIP only
        self.segment_scaling = np.ones((5, 3), dtype=np.float64)
        # For visualization: (5, 4) - MCP, PIP, DIP, TIP (full version)
        self.segment_scaling_full = np.ones((5, 4), dtype=np.float64)
        for i, finger_name in enumerate(finger_names):
            if finger_name in segment_scaling_config:
                scales = np.array(segment_scaling_config[finger_name])
                if len(scales) == 4:
                    # 4-param format: [MCP, PIP, DIP, TIP]
                    self.segment_scaling_full[i] = scales
                    self.segment_scaling[i] = scales[1:4]  # PIP, DIP, TIP for optimization
                elif len(scales) == 3:
                    # 3-param format: [PIP, DIP, TIP] - assume MCP scale = 1.0
                    self.segment_scaling_full[i] = np.array([1.0, scales[0], scales[1], scales[2]])
                    self.segment_scaling[i] = scales

        # Pinch thresholds
        pinch_config = retarget_config.get('pinch_thresholds', {})
        self.d1 = np.array([
            pinch_config.get('index', {}).get('d1', 2.0),
            pinch_config.get('middle', {}).get('d1', 2.0),
            pinch_config.get('ring', {}).get('d1', 2.0),
            pinch_config.get('pinky', {}).get('d1', 2.0),
        ], dtype=np.float64)
        self.d2 = np.array([
            pinch_config.get('index', {}).get('d2', 4.0),
            pinch_config.get('middle', {}).get('d2', 4.0),
            pinch_config.get('ring', {}).get('d2', 4.0),
            pinch_config.get('pinky', {}).get('d2', 4.0),
        ], dtype=np.float64)
        # L20 uses the existing MCP-relative full-hand objective for the
        # thumb. Keep the adaptive pinch objective available for the
        # four long fingers without allowing it to change thumb IK behavior.
        # Generic configurations retain the original all-finger default.
        self.pinch_thumb_enabled = bool(
            retarget_config.get('pinch_thumb_enabled', True)
        )

        # link1 (finger-plane) names come from BaseOptimizer._resolve_link_names,
        # so a custom optimizer.link_naming applies to them too.
        all_link_names = (
            [self.origin_link_name] +
            self.task_link_names +
            self.link3_names +
            self.link4_names +
            self.link1_names +
            self.flex_link3_names +
            self.flex_link4_names
        )
        self.computed_link_names = list(dict.fromkeys(all_link_names))
        self.computed_link_indices = [
            self.robot.get_link_index(name) for name in self.computed_link_names
        ]
        self.link1_indices = [
            self.computed_link_names.index(name) for name in self.link1_names
        ]
        # Native-25 root orientation uses the longer metacarpals-to-middle
        # vector, not the approximately 2 mm metacarpals-to-proximal offset.
        self.root_anchor_indices = list(self.link1_indices)
        self.root_pip_indices = [
            self.computed_link_names.index(name) for name in self.flex_link3_names
        ]
        # The L20 native-25 objective needs the real mimicked distal link as
        # a Cartesian target. It deliberately remains a link observation, not
        # a new qpos: the URDF still supplies its mechanical PIP coupling.
        self.native_distal_indices = [
            self.computed_link_names.index(name) for name in self.flex_link4_names
        ]
        self.native_25_position_weights = np.asarray(
            retarget_config.get(
                'native_25_position_weights', [0.0, 0.0, 0.0, 0.0, 0.0]
            ),
            dtype=np.float64,
        )
        if (
            self.native_25_position_weights.shape != (5,)
            or not np.isfinite(self.native_25_position_weights).all()
            or np.any(self.native_25_position_weights < 0.0)
        ):
            raise ValueError(
                'retarget.native_25_position_weights must contain five '
                'non-negative finite values for metacarpals/proximal/middle/distal/tip'
            )
        self.w_long_finger_target_offset = _positive_finite_config(
            retarget_config.get('w_long_finger_target_offset', 1.0),
            'retarget.w_long_finger_target_offset',
        )
        self.long_finger_target_offset_m = _parse_long_target_offsets(
            retarget_config.get('long_finger_target_offset_m', {})
        )
        self.native_25_direction_weights = np.asarray(
            retarget_config.get(
                'native_25_direction_weights', [8.0, 4.0, 2.0, 4.0]
            ),
            dtype=np.float64,
        )
        if (
            self.native_25_direction_weights.shape != (4,)
            or not np.isfinite(self.native_25_direction_weights).all()
            or np.any(self.native_25_direction_weights < 0.0)
            or not np.any(self.native_25_direction_weights > 0.0)
        ):
            raise ValueError(
                'retarget.native_25_direction_weights must contain four '
                'non-negative finite values for MCP/PIP/IP/DIP segments, '
                'with at least one positive value'
            )
        self.native_25_finger_frame_orientation_weights = (
            _parse_native25_finger_frame_weights(
                retarget_config.get('native_25_finger_frame_orientation_weights')
            )
        )
        self.native_25_terminal_frame_orientation_tolerance = float(
            retarget_config.get(
                'native_25_terminal_frame_orientation_tolerance_rad', 0.20
            )
        )
        if (
            not np.isfinite(self.native_25_terminal_frame_orientation_tolerance)
            or self.native_25_terminal_frame_orientation_tolerance <= 0.0
        ):
            raise ValueError(
                'retarget.native_25_terminal_frame_orientation_tolerance_rad '
                'must be a positive finite scalar'
            )

        # Optional extensions (default: inactive, equivalent to the base loss).
        # Thumb-specific: drop wrist->PIP loss term from FullHand on thumb (use DIP+TIP only).
        self.thumb_skip_pip = retarget_config.get('thumb_skip_pip', False)
        # Hyperextension soft constraint on PIP/DIP joints.
        self.w_hyper = retarget_config.get('w_hyper', 0.0)
        self.soft_min = retarget_config.get('soft_min', 0.0)
        # DIP<->PIP biomechanical coupling soft constraint.
        self.w_couple = retarget_config.get('w_couple', 0.0)
        self.couple_ratio = retarget_config.get('couple_ratio', 0.7)

        # The optimizer.urdf_path override (e.g. an alternate hand model) is loaded up front
        # by BaseOptimizer, so self.robot is already the final hand here.

        # Resolve PIP/DIP qpos indices from the (possibly overridden) URDF.
        self._resolve_flex_indices()
        self._resolve_active_qpos_indices()

    def _resolve_flex_indices(self):
        """Resolve PIP/DIP qpos indices dynamically from the URDF kinematic chain.

        Each finger's PIP/DIP joint is mapped to its qpos slot via the PIP/DIP
        link's parent joint, so the mapping follows the actual URDF instead of a
        fixed index layout. This keeps the hyperextension (``w_hyper``) and
        DIP<->PIP coupling (``w_couple``) soft constraints on the correct qpos
        dimensions even when a custom URDF (``optimizer.urdf_path``, e.g. an alternate hand)
        declares joints in a different order or with a non-uniform DOF layout. A
        missing finger link or an unexpected duplicate resolved index raises
        immediately at load time instead of corrupting the optimization
        silently.  When ``optimizer.use_mimic_joints`` is enabled, each L20
        DIP is expected to share its same-finger PIP qpos index.
        """
        pip_idx = [self.robot.get_actuated_qpos_index(n) for n in self.flex_link3_names]
        dip_idx = [self.robot.get_actuated_qpos_index(n) for n in self.flex_link4_names]

        combined = pip_idx + dip_idx
        has_duplicates = len(set(combined)) != len(combined)
        if has_duplicates:
            expected_mimic_layout = (
                self.use_mimic_joints
                and len(set(pip_idx)) == len(pip_idx)
                and all(pip == dip for pip, dip in zip(pip_idx, dip_idx))
            )
            if not expected_mimic_layout:
                raise RuntimeError(
                    "Resolved PIP/DIP qpos indices contain unexpected duplicates "
                    f"(pip={pip_idx}, dip={dip_idx}); check optimizer.link_naming "
                    "/ optimizer.flex_link_naming and the URDF finger chain."
                )
            if self.w_couple != 0.0:
                raise ValueError(
                    "retarget.w_couple must be 0 when optimizer.use_mimic_joints "
                    "is enabled: the L20 URDF already enforces mechanical coupling."
                )

        self._pip_idx = np.array(pip_idx, dtype=np.int64)
        self._dip_idx = np.array(dip_idx, dtype=np.int64)
        # flex = PIP ∪ DIP, sorted (order is irrelevant: the penalty is an
        # elementwise sum and its gradient scatters back to the same indices).
        self._flex_idx = np.array(sorted(set(combined)), dtype=np.int64)
        active_fingers = self._active_finger_mask
        active_pip = [pip_idx[i] for i in range(5) if active_fingers[i]]
        active_dip = [dip_idx[i] for i in range(5) if active_fingers[i]]
        self._active_pip_idx = np.array(sorted(set(active_pip)), dtype=np.int64)
        self._active_dip_idx = np.array(sorted(set(active_dip)), dtype=np.int64)
        active_flex = active_pip + active_dip
        self._active_flex_idx = np.array(sorted(set(active_flex)), dtype=np.int64)

    def _resolve_active_qpos_indices(self):
        """Resolve every independent qpos that belongs to active fingers."""
        indices = []
        self._finger_qpos_indices = {}

        def chain_qpos_indices(link_name):
            frame_id = self.robot.get_link_index(link_name)
            joint_id = int(self.robot.model.frames[frame_id].parentJoint)
            result = []
            visited = set()
            while joint_id > 0 and joint_id not in visited:
                visited.add(joint_id)
                joint = self.robot.model.joints[joint_id]
                if joint.nq == 1:
                    result.append(int(joint.idx_q))
                elif self.use_mimic_joints:
                    try:
                        result.append(
                            self.robot._joint_qpos_index(
                                joint_id, f"active-finger ancestor '{link_name}'"
                            )
                        )
                    except RuntimeError:
                        pass
                parent = int(self.robot.model.parents[joint_id])
                if parent == joint_id:
                    break
                joint_id = parent
            return result

        for finger_index, active in enumerate(self._active_finger_mask):
            finger_indices = []
            if not active:
                self._finger_qpos_indices[
                    ('thumb', 'index', 'middle', 'ring', 'pinky')[finger_index]
                ] = np.array([], dtype=np.int64)
                continue
            # Walk from each link to the palm so thumb CMC yaw/pitch and other
            # multi-axis root chains are included, without relying on URDF
            # declaration order.
            for link_name in (
                self.link1_names[finger_index],
                self.link3_names[finger_index],
                self.link4_names[finger_index],
                self.task_link_names[finger_index],
            ):
                finger_indices.extend(chain_qpos_indices(link_name))
            finger_name = ('thumb', 'index', 'middle', 'ring', 'pinky')[finger_index]
            finger_indices = np.array(sorted(set(finger_indices)), dtype=np.int64)
            self._finger_qpos_indices[finger_name] = finger_indices
            indices.extend(finger_indices.tolist())
        self._active_qpos_indices = np.array(sorted(set(indices)), dtype=np.int64)
        self._active_qpos_mask = np.zeros(self.num_joints, dtype=bool)
        self._active_qpos_mask[self._active_qpos_indices] = True

    def _compute_pinch_alpha(self, mediapipe_keypoints: np.ndarray) -> np.ndarray:
        """Compute adaptive pinch weights.

        ``alpha=0`` selects the full-hand PIP/DIP/TIP objective and
        ``alpha>0`` blends in the fingertip position/direction objective used
        during a pinch.  L20 sets ``pinch_thumb_enabled: false`` so the thumb
        remains on its already calibrated full-hand IK path while the four
        long fingers retain the original adaptive behavior.
        """
        keypoints = np.asarray(mediapipe_keypoints, dtype=np.float64)
        thumb_tip = keypoints[self.MP_TIP_INDICES[0]]
        finger_tips = keypoints[self.MP_TIP_INDICES[1:]]
        distances = np.linalg.norm(finger_tips - thumb_tip, axis=1) * M_TO_CM
        alphas_4 = np.clip(
            (self.d2 - distances) / (self.d2 - self.d1 + 1e-8),
            0.0,
            0.7,
        )
        alphas_4[~self._active_finger_mask[1:]] = 0.0
        alpha_thumb = (
            np.max(alphas_4)
            if self.pinch_thumb_enabled and self._active_finger_mask[0]
            else 0.0
        )
        return np.concatenate([[alpha_thumb], alphas_4])

    def solve(
        self,
        mediapipe_keypoints: np.ndarray,
        last_qpos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve for joint angles."""
        if self._enable_timing:
            t_total_start = time.perf_counter()
            t_preprocess_start = time.perf_counter()
            self._timing.start_frame()

        mediapipe_keypoints = np.asarray(mediapipe_keypoints, dtype=np.float64)
        if mediapipe_keypoints.shape != (21, 3):
            raise ValueError(f"Expected shape (21, 3), got {mediapipe_keypoints.shape}")

        reg_qpos = self._get_reg_qpos(last_qpos)
        init_qpos = self._get_init_qpos(last_qpos)

        alphas = self._compute_pinch_alpha(mediapipe_keypoints)
        target_tip_vectors = self._compute_tip_vectors(mediapipe_keypoints, self.scaling)
        target_tip_dirs = self._compute_tip_dirs(mediapipe_keypoints)
        target_full_hand_vectors = self._compute_full_hand_vectors(
            mediapipe_keypoints,
            self.segment_scaling,
            self.full_hand_origin_per_finger,
        )
        target_root_pip_vectors = self._compute_root_pip_vectors(mediapipe_keypoints)

        if self._enable_timing:
            self._timing.preprocess_ms += (time.perf_counter() - t_preprocess_start) * 1000
            t_nlopt_start = time.perf_counter()

        objective_fn = self._get_objective_analytical(
            target_tip_vectors,
            target_tip_dirs,
            target_full_hand_vectors,
            target_root_pip_vectors,
            alphas,
            reg_qpos,
        )
        result = self._run_optimization(objective_fn, init_qpos)

        if self._enable_timing:
            self._timing.nlopt_ms += (time.perf_counter() - t_nlopt_start) * 1000
            self._timing.total_ms += (time.perf_counter() - t_total_start) * 1000
            self._timing.call_count += 1
            self._timing.end_frame(self.opt.get_numevals())

        return result

    def solve_native25(
        self,
        native_keypoints: np.ndarray,
        last_qpos: Optional[np.ndarray] = None,
        dynamic_position_weight: float = 0.0,
        target_frame_rotations: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve the canonical L20 25-point target with one NLopt problem.

        The target layout is wrist, thumb CMC/MCP/IP/TIP, then four complete
        MCP/PIP/IP/DIP/TIP long-finger chains. The thumb keeps its calibrated
        local full-hand loss while the long fingers use the native direction
        objective. All active fingers share one FK/Jacobian evaluation and
        one temporal regularizer.
        """
        values = np.asarray(native_keypoints, dtype=np.float64)
        if values.shape != (25, 3) or not np.isfinite(values).all():
            raise ValueError(f'expected finite native keypoints with shape (25, 3), got {values.shape}')
        frames = _validate_native25_target_frame_rotations(target_frame_rotations)
        if self._enable_timing:
            t_total_start = time.perf_counter()
            self._timing.start_frame()
            t_nlopt_start = time.perf_counter()

        reg_qpos = self._get_reg_qpos(last_qpos)
        init_qpos = self._get_init_qpos(last_qpos)
        objective_fn = self._get_native25_objective(
            values * M_TO_CM,
            reg_qpos,
            dynamic_position_weight,
            frames,
        )
        result = self._run_optimization(objective_fn, init_qpos)

        if self._enable_timing:
            self._timing.nlopt_ms += (time.perf_counter() - t_nlopt_start) * 1000
            self._timing.total_ms += (time.perf_counter() - t_total_start) * 1000
            self._timing.call_count += 1
            self._timing.end_frame(self.opt.get_numevals())
        return result

    def compute_cost(
        self,
        qpos: np.ndarray,
        mediapipe_keypoints: np.ndarray,
    ) -> float:
        """Compute cost for given joint angles."""
        mediapipe_keypoints = np.asarray(mediapipe_keypoints, dtype=np.float64)
        if mediapipe_keypoints.shape != (21, 3):
            raise ValueError(f"Expected shape (21, 3), got {mediapipe_keypoints.shape}")
        alphas = self._compute_pinch_alpha(mediapipe_keypoints)
        target_tip_vectors = self._compute_tip_vectors(mediapipe_keypoints, self.scaling)
        target_tip_dirs = self._compute_tip_dirs(mediapipe_keypoints)
        target_full_hand_vectors = self._compute_full_hand_vectors(
            mediapipe_keypoints,
            self.segment_scaling,
            self.full_hand_origin_per_finger,
        )
        target_root_pip_vectors = self._compute_root_pip_vectors(mediapipe_keypoints)
        loss, _ = self._loss_and_grad_analytical(
            qpos,
            target_tip_vectors,
            target_tip_dirs,
            target_full_hand_vectors,
            target_root_pip_vectors,
            alphas,
            None,
        )
        return float(loss)

    def compute_native25_cost(
        self,
        qpos: np.ndarray,
        native_keypoints: np.ndarray,
        target_frame_rotations: Optional[np.ndarray] = None,
    ) -> float:
        """Return the unified canonical 25-point objective value."""
        values = np.asarray(native_keypoints, dtype=np.float64)
        if values.shape != (25, 3) or not np.isfinite(values).all():
            raise ValueError(f'expected finite native keypoints with shape (25, 3), got {values.shape}')
        frames = _validate_native25_target_frame_rotations(target_frame_rotations)
        loss, _ = self._native25_loss_and_grad(
            np.asarray(qpos, dtype=np.float64), values * M_TO_CM, None,
            target_frame_rotations=frames,
        )
        return float(loss)

    def native25_finger_frame_rotations(self, qpos: np.ndarray) -> np.ndarray:
        """Read the actual thumb and four distal link frames from Pinocchio FK."""
        self.robot.compute_forward_kinematics(np.asarray(qpos, dtype=np.float64))
        return np.stack([
            self.robot.get_link_pose(self.computed_link_indices[index])[:3, :3]
            for index in self.native_distal_indices
        ])

    def _native25_loss_and_grad(
        self,
        qpos: np.ndarray,
        target_keypoints_cm: np.ndarray,
        last_qpos: Optional[np.ndarray],
        dynamic_position_weight: float = 0.0,
        target_frame_rotations: Optional[np.ndarray] = None,
    ) -> tuple[float, np.ndarray]:
        """Evaluate the unified thumb and long-finger 25-point objective."""
        values = np.asarray(qpos, dtype=np.float64)
        self.robot.compute_forward_kinematics(values)
        positions = np.asarray(
            [self.robot.get_link_pose(index)[:3, 3] for index in self.computed_link_indices],
            dtype=np.float64,
        ) * M_TO_CM
        orientation_enabled = (
            target_frame_rotations is not None
            and np.any(
                self._active_finger_mask
                & (self.native_25_finger_frame_orientation_weights > 0.0)
            )
        )
        if orientation_enabled:
            jacobians, angular_jacobians, frame_rotations = (
                self.robot.compute_all_jacobians_batch(
                    values,
                    self.computed_link_indices,
                    include_angular=True,
                )
            )
            jacobians = jacobians * M_TO_CM
        else:
            jacobians = self.robot.compute_all_jacobians_batch(
                values, self.computed_link_indices
            ) * M_TO_CM
            angular_jacobians = None
            frame_rotations = None

        total_loss = 0.0
        total_grad = np.zeros(self.num_joints, dtype=np.float64)
        target = np.asarray(target_keypoints_cm, dtype=np.float64)
        if orientation_enabled:
            for finger_index, active in enumerate(self._active_finger_mask):
                weight = self.native_25_finger_frame_orientation_weights[finger_index]
                if not active or weight <= 0.0:
                    continue
                link_index = self.native_distal_indices[finger_index]
                frame_loss, frame_gradient = orientation_loss_and_grad(
                    target_frame_rotations[finger_index],
                    frame_rotations[link_index],
                    angular_jacobians[link_index],
                    weight,
                    self.native_25_terminal_frame_orientation_tolerance,
                )
                total_loss += frame_loss
                total_grad += frame_gradient
        dynamic_position_weight = max(0.0, float(dynamic_position_weight))
        long_slots = (
            (5, 6, 7, 8, 9),
            (10, 11, 12, 13, 14),
            (15, 16, 17, 18, 19),
            (20, 21, 22, 23, 24),
        )

        # The thumb uses the same local CMC/MCP/IP/TIP vectors as the
        # calibrated 21-point path, but reads them from the unified target.
        if self._active_finger_mask[0]:
            thumb_link_indices = (
                self.link1_indices[0],
                self.link3_indices[0],
                self.link4_indices[0],
                self.task_indices[0],
            )
            thumb_scales = self.segment_scaling[0]
            thumb_origin_position = (
                positions[thumb_link_indices[0]]
                if self._full_hand_mcp_mask[0]
                else positions[self.origin_indices[0]]
            )
            thumb_origin_jacobian = (
                jacobians[thumb_link_indices[0]]
                if self._full_hand_mcp_mask[0]
                else jacobians[self.origin_indices[0]]
            )
            thumb_mask = np.asarray(
                [not self.thumb_skip_pip, True, True], dtype=bool
            )
            thumb_term_count = int(np.count_nonzero(thumb_mask))
            if thumb_term_count:
                thumb_target_origin = (
                    target[1] if self._full_hand_mcp_mask[0] else target[0]
                )
                for term_index, (slot, link_index, enabled) in enumerate(
                    zip((2, 3, 4), thumb_link_indices[1:], thumb_mask)
                ):
                    if not enabled:
                        continue
                    robot_vector = positions[link_index] - thumb_origin_position
                    target_vector = (
                        target[slot] - thumb_target_origin
                    ) * thumb_scales[term_index]
                    difference = robot_vector - target_vector
                    distance = float(np.linalg.norm(difference))
                    total_loss += self.w_full_hand * huber_loss_np(
                        distance, self.huber_delta
                    ) / thumb_term_count
                    if distance > 1e-8:
                        coefficient = (
                            self.w_full_hand
                            * huber_loss_grad_np(distance, self.huber_delta)
                            / thumb_term_count
                        )
                        jacobian = (
                            jacobians[link_index]
                            - thumb_origin_jacobian
                        )
                        total_grad += coefficient * (
                            (difference / distance) @ jacobian
                        )
            if dynamic_position_weight > 0.0:
                for slot, link_index in zip((2, 3, 4), thumb_link_indices[1:]):
                    difference = positions[link_index] - target[slot]
                    distance = float(np.linalg.norm(difference))
                    total_loss += dynamic_position_weight * huber_loss_np(
                        distance, self.huber_delta
                    ) / 3.0
                    if distance > 1e-8:
                        coefficient = dynamic_position_weight * huber_loss_grad_np(
                            distance, self.huber_delta
                        ) / 3.0
                        total_grad += coefficient * (
                            (difference / distance) @ jacobians[link_index]
                        )

        active_long_fingers = int(np.count_nonzero(self._active_finger_mask[1:]))
        active_long_weight = float(
            (
                self.native_25_position_weights.sum()
                + self.native_25_direction_weights.sum()
            )
            * active_long_fingers
        )
        if active_long_fingers and active_long_weight <= 0.0:
            raise ValueError(
                'solve_native25 requires positive long-finger position or direction weights'
            )

        for finger_offset, slots in enumerate(long_slots, start=1):
            if not self._active_finger_mask[finger_offset]:
                continue
            link_indices = (
                self.link1_indices[finger_offset],
                self.link3_indices[finger_offset],
                self.link4_indices[finger_offset],
                self.native_distal_indices[finger_offset],
                self.task_indices[finger_offset],
            )
            if dynamic_position_weight > 0.0:
                for slot, link_index in zip(slots[1:], link_indices[1:]):
                    difference = positions[link_index] - target[slot]
                    distance = float(np.linalg.norm(difference))
                    total_loss += dynamic_position_weight * huber_loss_np(
                        distance, self.huber_delta
                    ) / 4.0
                    if distance > 1e-8:
                        coefficient = dynamic_position_weight * huber_loss_grad_np(
                            distance, self.huber_delta
                        ) / 4.0
                        total_grad += coefficient * (
                            (difference / distance) @ jacobians[link_index]
                        )
            if (
                self.w_long_finger_target_offset > 0.0
                and np.any(np.abs(self.long_finger_target_offset_m[finger_offset - 1]) > 1e-12)
            ):
                # A rigidly translated target chain keeps all segment
                # directions unchanged. Use Cartesian position terms for the
                # configured bias so it changes L20 pose instead of only
                # perturbing the MCP direction/yaw term.
                for slot, link_index in zip(slots[1:], link_indices[1:]):
                    difference = positions[link_index] - target[slot]
                    distance = float(np.linalg.norm(difference))
                    total_loss += (
                        self.w_long_finger_target_offset
                        * huber_loss_np(distance, self.huber_delta)
                        / active_long_weight
                    )
                    if distance > 1e-8:
                        coefficient = (
                            self.w_long_finger_target_offset
                            * huber_loss_grad_np(distance, self.huber_delta)
                            / active_long_weight
                        )
                        total_grad += coefficient * (
                            (difference / distance) @ jacobians[link_index]
                        )
            for slot, link_index, weight in zip(
                slots, link_indices, self.native_25_position_weights):
                if weight == 0.0:
                    continue
                difference = positions[link_index] - target[slot]
                distance = float(np.linalg.norm(difference))
                total_loss += (
                    float(weight)
                    * huber_loss_np(distance, self.huber_delta)
                    / active_long_weight
                )
                if distance > 1e-8:
                    coefficient = (
                        float(weight)
                        * huber_loss_grad_np(distance, self.huber_delta)
                        / active_long_weight
                    )
                    total_grad += coefficient * ((difference / distance) @ jacobians[link_index])

            # Direction targets provide the joint-level contract:
            # MCP->PIP -> mcp_pitch/mcp_roll, PIP->IP -> pip, IP->DIP ->
            # mimicked distal, and DIP->TIP -> terminal direction.
            for from_index, to_index, weight in zip(
                range(4),
                range(1, 5),
                self.native_25_direction_weights,
            ):
                if weight == 0.0:
                    continue
                target_vector = target[slots[to_index]] - target[slots[from_index]]
                target_length = float(np.linalg.norm(target_vector))
                if target_length <= 1e-8:
                    continue
                target_direction = target_vector / target_length
                robot_vector = positions[link_indices[to_index]] - positions[link_indices[from_index]]
                robot_length = float(np.linalg.norm(robot_vector))
                if robot_length <= 1e-8:
                    continue
                robot_direction = robot_vector / robot_length
                difference = robot_direction - target_direction
                distance = float(np.linalg.norm(difference))
                total_loss += (
                    float(weight)
                    * huber_loss_np(distance, self.huber_delta_dir)
                    / active_long_weight
                )
                if distance <= 1e-8:
                    continue
                jacobian = jacobians[link_indices[to_index]] - jacobians[link_indices[from_index]]
                normalization_jacobian = (
                    np.eye(3) - np.outer(robot_direction, robot_direction)
                ) / robot_length
                coefficient = (
                    float(weight)
                    * huber_loss_grad_np(distance, self.huber_delta_dir)
                    / active_long_weight
                )
                total_grad += coefficient * (
                    (difference / distance)
                    @ normalization_jacobian
                    @ jacobian
                )

        if last_qpos is not None and self._active_qpos_indices.size:
            previous = np.asarray(last_qpos, dtype=np.float64)
            delta = values[self._active_qpos_indices] - previous[self._active_qpos_indices]
            total_loss += self.norm_delta * np.sum(delta ** 2)
            total_grad[self._active_qpos_indices] += 2.0 * self.norm_delta * delta

        if self.w_hyper != 0.0:
            flex_qpos = values[self._active_flex_idx]
            penalty = np.maximum(self.soft_min - flex_qpos, 0.0)
            total_loss += self.w_hyper * np.sum(penalty ** 2)
            total_grad[self._active_flex_idx] += self.w_hyper * (-2.0 * penalty)

        if self.w_couple != 0.0:
            pip_q = values[self._active_pip_idx]
            dip_q = values[self._active_dip_idx]
            difference = dip_q - self.couple_ratio * pip_q
            total_loss += self.w_couple * np.sum(difference ** 2)
            total_grad[self._active_dip_idx] += self.w_couple * (2.0 * difference)
            total_grad[self._active_pip_idx] += (
                self.w_couple * (-2.0 * self.couple_ratio * difference)
            )
        return float(total_loss), total_grad

    def _get_native25_objective(
        self,
        target_keypoints_cm: np.ndarray,
        last_qpos: Optional[np.ndarray],
        dynamic_position_weight: float = 0.0,
        target_frame_rotations: Optional[np.ndarray] = None,
    ):
        target = np.asarray(target_keypoints_cm, dtype=np.float64)
        previous = None if last_qpos is None else np.asarray(last_qpos, dtype=np.float64)

        def objective(x, grad_out):
            loss, gradient = self._native25_loss_and_grad(
                x,
                target,
                previous,
                dynamic_position_weight,
                target_frame_rotations,
            )
            if grad_out.size > 0:
                grad_out[:] = gradient
            if self._enable_timing:
                self._timing.record_iter_loss(float(loss))
            return float(loss)

        return objective

    def _loss_and_grad_analytical(
        self,
        qpos: np.ndarray,
        target_tip_vectors: np.ndarray,
        target_tip_dirs: np.ndarray,
        target_full_hand_vectors: np.ndarray,
        target_root_pip_vectors: np.ndarray,
        alphas: np.ndarray,
        last_qpos: Optional[np.ndarray],
    ) -> tuple[float, np.ndarray]:
        """Compute loss and gradient analytically."""
        qpos = np.asarray(qpos, dtype=np.float64)

        # Forward kinematics
        if self._enable_timing:
            t_fk_start = time.perf_counter()

        self.robot.compute_forward_kinematics(qpos)
        positions = np.array([
            self.robot.get_link_pose(idx)[:3, 3] for idx in self.computed_link_indices
        ], dtype=np.float64) * M_TO_CM

        if self._enable_timing:
            self._timing.fk_ms += (time.perf_counter() - t_fk_start) * 1000
            t_jac_start = time.perf_counter()

        # Get Jacobians (num_links, 3, nq) - already in world frame
        Js = self.robot.compute_all_jacobians_batch(qpos, self.computed_link_indices) * M_TO_CM

        if self._enable_timing:
            self._timing.jacobian_ms += (time.perf_counter() - t_jac_start) * 1000
            t_grad_start = time.perf_counter()

        # Extract positions
        origin_pos = positions[self.origin_indices]  # (5, 3)
        task_pos = positions[self.task_indices]  # (5, 3)
        link3_pos = positions[self.link3_indices]  # (5, 3)
        link4_pos = positions[self.link4_indices]  # (5, 3)
        wrist_pos = positions[self.origin_indices[0]]  # (3,)
        full_origin_pos = np.repeat(wrist_pos[None, :], 5, axis=0)
        full_origin_link_indices = list(self.link1_indices)
        full_origin_pos[self._full_hand_mcp_mask] = positions[full_origin_link_indices][
            self._full_hand_mcp_mask
        ]

        # Get Jacobians for each link type
        J_origin = Js[self.origin_indices]  # (5, 3, nq)
        J_task = Js[self.task_indices]  # (5, 3, nq)
        J_link3 = Js[self.link3_indices]  # (5, 3, nq)
        J_link4 = Js[self.link4_indices]  # (5, 3, nq)
        J_wrist = Js[self.origin_indices[0]]  # (3, nq)
        J_full_origin = np.repeat(J_wrist[None, :, :], 5, axis=0)
        J_full_origin[self._full_hand_mcp_mask] = Js[full_origin_link_indices][
            self._full_hand_mcp_mask
        ]

        total_loss = 0.0
        total_grad = np.zeros(self.num_joints, dtype=np.float64)

        # === Tip Position Loss ===
        # robot_tip_vec = task_pos - origin_pos
        # diff = robot_tip_vec - target_tip_vectors
        # dist = ||diff||
        # loss = huber(dist)
        robot_tip_vec = task_pos - origin_pos  # (5, 3)
        diff_pos = robot_tip_vec - target_tip_vectors  # (5, 3)
        dist_pos = np.linalg.norm(diff_pos, axis=1)  # (5,)
        loss_tip_pos = huber_loss_np(dist_pos, self.huber_delta)  # (5,)

        # Gradient: d(huber(dist))/dq = huber'(dist) * d(dist)/dq
        # d(dist)/dq = (diff / dist) @ (J_task - J_origin)
        huber_grad_pos = huber_loss_grad_np(dist_pos, self.huber_delta)  # (5,)
        diff_normed_pos = diff_pos / (dist_pos[:, None] + 1e-8)  # (5, 3)
        for i in range(5):
            if not self._active_finger_mask[i]:
                continue
            grad_coeff = alphas[i] * self.w_pos * huber_grad_pos[i]
            # d(pos)/dq for task - origin
            J_diff = J_task[i] - J_origin[i]  # (3, nq)
            total_grad += grad_coeff * (diff_normed_pos[i] @ J_diff)

        # === Tip Direction Loss ===
        # robot_tip_dir_vec = task_pos - link4_pos
        # robot_tip_dir = normalized(robot_tip_dir_vec)
        # diff = robot_tip_dir - target_tip_dirs
        # dist = ||diff||
        # loss = huber(dist)
        robot_tip_dir_vec = task_pos - link4_pos  # (5, 3)
        robot_tip_dir_norm = np.linalg.norm(robot_tip_dir_vec, axis=1, keepdims=True)  # (5, 1)
        robot_tip_dirs = robot_tip_dir_vec / (robot_tip_dir_norm + 1e-8)  # (5, 3)

        diff_dir = robot_tip_dirs - target_tip_dirs  # (5, 3)
        dist_dir = np.linalg.norm(diff_dir, axis=1)  # (5,)
        loss_tip_dir = huber_loss_np(dist_dir, self.huber_delta_dir)  # (5,)

        # Gradient for normalized direction is more complex
        # Let v = task_pos - link4_pos, n = ||v||, u = v/n
        # du/dq = (I - u*u^T) / n @ (J_task - J_link4)
        huber_grad_dir = huber_loss_grad_np(dist_dir, self.huber_delta_dir)  # (5,)
        diff_normed_dir = diff_dir / (dist_dir[:, None] + 1e-8)  # (5, 3)
        for i in range(5):
            if not self._active_finger_mask[i]:
                continue
            grad_coeff = alphas[i] * self.w_dir * huber_grad_dir[i]
            u = robot_tip_dirs[i]  # (3,)
            n = robot_tip_dir_norm[i, 0]  # scalar
            # Jacobian of normalization: (I - u*u^T) / n
            J_norm = (np.eye(3) - np.outer(u, u)) / (n + 1e-8)  # (3, 3)
            J_diff = J_task[i] - J_link4[i]  # (3, nq)
            # Chain rule: diff_normed_dir @ J_norm @ J_diff
            total_grad += grad_coeff * (diff_normed_dir[i] @ J_norm @ J_diff)

        # === Full Hand Vec Loss ===
        # The default origin is the wrist. Hands with different palm geometry
        # can instead compare local MCP-relative vectors via link1_names.
        robot_pip_vec = link3_pos - full_origin_pos  # (5, 3)
        robot_dip_vec = link4_pos - full_origin_pos  # (5, 3)
        robot_tip_vec_full = task_pos - full_origin_pos  # (5, 3)

        target_pip = target_full_hand_vectors[:5]
        target_dip = target_full_hand_vectors[5:10]
        target_tip = target_full_hand_vectors[10:15]

        diff_pip = robot_pip_vec - target_pip
        diff_dip = robot_dip_vec - target_dip
        diff_tip = robot_tip_vec_full - target_tip

        dist_pip = np.linalg.norm(diff_pip, axis=1)
        dist_dip = np.linalg.norm(diff_dip, axis=1)
        dist_tip = np.linalg.norm(diff_tip, axis=1)

        loss_pip = huber_loss_np(dist_pip, self.huber_delta)
        loss_dip = huber_loss_np(dist_dip, self.huber_delta)
        loss_tip_full = huber_loss_np(dist_tip, self.huber_delta)

        # Per-finger PIP mask + divisor. When thumb_skip_pip=False (default) this
        # is mask=1/n=3 for all fingers => identical to (loss_pip+loss_dip+loss_tip)/3.0.
        pip_mask = np.ones(5, dtype=np.float64)
        full_hand_weights = np.ones((5, 3), dtype=np.float64)
        full_hand_weights[1:] = self.long_finger_full_hand_weights
        if self.thumb_skip_pip:
            pip_mask[0] = 0.0
        n_terms = (
            pip_mask * full_hand_weights[:, 0]
            + full_hand_weights[:, 1]
            + full_hand_weights[:, 2]
        )

        loss_full_hand = (
            pip_mask * full_hand_weights[:, 0] * loss_pip
            + full_hand_weights[:, 1] * loss_dip
            + full_hand_weights[:, 2] * loss_tip_full
        ) / n_terms

        # Gradients for full hand vectors
        huber_grad_pip = huber_loss_grad_np(dist_pip, self.huber_delta)
        huber_grad_dip = huber_loss_grad_np(dist_dip, self.huber_delta)
        huber_grad_tip = huber_loss_grad_np(dist_tip, self.huber_delta)

        diff_normed_pip = diff_pip / (dist_pip[:, None] + 1e-8)
        diff_normed_dip = diff_dip / (dist_dip[:, None] + 1e-8)
        diff_normed_tip = diff_tip / (dist_tip[:, None] + 1e-8)

        for i in range(5):
            if not self._active_finger_mask[i]:
                continue
            grad_coeff = (1.0 - alphas[i]) * self.w_full_hand / n_terms[i]
            # PIP gradient (skipped only when thumb_skip_pip masks finger i)
            if pip_mask[i] != 0.0:
                total_grad += (
                    grad_coeff
                    * full_hand_weights[i, 0]
                    * huber_grad_pip[i]
                    * (diff_normed_pip[i] @ (J_link3[i] - J_full_origin[i]))
                )
            # DIP gradient
            total_grad += (
                grad_coeff
                * full_hand_weights[i, 1]
                * huber_grad_dip[i]
                * (diff_normed_dip[i] @ (J_link4[i] - J_full_origin[i]))
            )
            # TIP gradient
            total_grad += (
                grad_coeff
                * full_hand_weights[i, 2]
                * huber_grad_tip[i]
                * (diff_normed_tip[i] @ (J_task[i] - J_full_origin[i]))
            )

        # Native-25 uses MANUS MCP->PIP as the long-finger root direction.
        root_direction_origins = self.root_anchor_indices
        root_direction_targets = self.root_pip_indices
        root_direction_loss, root_direction_grad = self._long_finger_root_direction_loss_and_grad(
            positions[root_direction_targets] - positions[root_direction_origins],
            target_root_pip_vectors,
            Js[root_direction_targets] - Js[root_direction_origins],
        )
        total_grad += root_direction_grad

        # === Total Loss ===
        loss_tip_dir_vec = self.w_pos * loss_tip_pos + self.w_dir * loss_tip_dir
        loss_full = self.w_full_hand * loss_full_hand
        loss_per_finger = alphas * loss_tip_dir_vec + (1.0 - alphas) * loss_full
        loss_per_finger = np.where(self._active_finger_mask, loss_per_finger, 0.0)
        total_loss = np.sum(loss_per_finger) + root_direction_loss


        # === Regularization ===
        if last_qpos is not None and self._active_qpos_indices.size:
            delta = qpos[self._active_qpos_indices] - last_qpos[self._active_qpos_indices]
            total_loss += self.norm_delta * np.sum(delta ** 2)
            total_grad[self._active_qpos_indices] += 2.0 * self.norm_delta * delta

        # === Hyperextension penalty (PIP/DIP only, gated by w_hyper) ===
        if self.w_hyper != 0.0:
            flex_qpos = qpos[self._active_flex_idx]
            penalty = np.maximum(self.soft_min - flex_qpos, 0.0)
            total_loss += self.w_hyper * np.sum(penalty ** 2)
            total_grad[self._active_flex_idx] += self.w_hyper * (-2.0 * penalty)

        # === Coupling penalty (DIP toward couple_ratio * PIP, gated by w_couple) ===
        if self.w_couple != 0.0:
            pip_q = qpos[self._active_pip_idx]
            dip_q = qpos[self._active_dip_idx]
            diff = dip_q - self.couple_ratio * pip_q
            total_loss += self.w_couple * np.sum(diff ** 2)
            total_grad[self._active_dip_idx] += self.w_couple * (2.0 * diff)
            total_grad[self._active_pip_idx] += self.w_couple * (-2.0 * self.couple_ratio * diff)

        if self._enable_timing:
            self._timing.gradient_ms += (time.perf_counter() - t_grad_start) * 1000

        return total_loss, total_grad

    def _long_finger_root_direction_loss_and_grad(
        self,
        robot_root_pip_vectors: np.ndarray,
        target_root_pip_vectors: np.ndarray,
        root_pip_jacobians: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Penalize full 3D MCP->PIP direction for active long fingers.

        The previous implementation compared only a palm-plane projection.
        Comparing the normalized three-dimensional vectors gives both MCP
        roll (abduction/adduction) and MCP pitch (flexion/extension) a direct
        gradient, while leaving the fixed MCP root position untouched.
        """
        gradient = np.zeros(self.num_joints, dtype=np.float64)
        if self.w_long_finger_root_direction == 0.0:
            return 0.0, gradient

        loss = 0.0
        for finger_index in range(1, 5):
            if not self._active_finger_mask[finger_index]:
                continue
            robot_vector = robot_root_pip_vectors[finger_index]
            target_vector = target_root_pip_vectors[finger_index]
            robot_norm = float(np.linalg.norm(robot_vector))
            target_norm = float(np.linalg.norm(target_vector))
            if robot_norm <= 1e-8 or target_norm <= 1e-8:
                continue

            robot_direction = robot_vector / robot_norm
            target_direction = target_vector / target_norm
            loss += self.w_long_finger_root_direction * (
                1.0 - float(np.dot(robot_direction, target_direction))
            )
            direction_jacobian = (
                (np.eye(3) - np.outer(robot_direction, robot_direction))
                / robot_norm
            ) @ root_pip_jacobians[finger_index]
            gradient -= self.w_long_finger_root_direction * (
                target_direction @ direction_jacobian
            )
        return loss, gradient

    def get_timing_stats(self) -> TimingStats:
        """Get timing statistics."""
        return self._timing

    def reset_timing_stats(self):
        """Reset timing statistics."""
        self._timing.reset()

    def set_timing_enabled(self, enabled: bool):
        """Enable or disable timing instrumentation."""
        self._enable_timing = enabled

    def _get_objective_analytical(
        self,
        target_tip_vectors: np.ndarray,
        target_tip_dirs: np.ndarray,
        target_full_hand_vectors: np.ndarray,
        target_root_pip_vectors: np.ndarray,
        alphas: np.ndarray,
        last_qpos: Optional[np.ndarray],
    ):
        """Create NLopt objective function with analytical gradient."""
        target_tip_vectors = np.asarray(target_tip_vectors, dtype=np.float64)
        target_tip_dirs = np.asarray(target_tip_dirs, dtype=np.float64)
        target_full_hand_vectors = np.asarray(target_full_hand_vectors, dtype=np.float64)
        target_root_pip_vectors = np.asarray(target_root_pip_vectors, dtype=np.float64)
        alphas = np.asarray(alphas, dtype=np.float64)
        if last_qpos is not None:
            last_qpos = np.asarray(last_qpos, dtype=np.float64)

        def objective(x, grad_out):
            qpos = np.asarray(x, dtype=np.float64)
            loss, grad = self._loss_and_grad_analytical(
                qpos,
                target_tip_vectors,
                target_tip_dirs,
                target_full_hand_vectors,
                target_root_pip_vectors,
                alphas,
                last_qpos,
            )
            if grad_out.size > 0:
                grad_out[:] = grad
            # Record iteration loss for plotting
            if self._enable_timing:
                self._timing.record_iter_loss(float(loss))
            return float(loss)

        return objective


def _positive_finite_config(value: object, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite non-negative scalar")
    return result


def _parse_native25_finger_frame_weights(value: object) -> np.ndarray:
    """Parse per-finger terminal-frame weights in thumb-to-pinky order."""
    names = ('thumb', 'index', 'middle', 'ring', 'pinky')
    if value is None:
        return np.zeros(5, dtype=np.float64)
    if isinstance(value, dict):
        weights = np.asarray([value.get(name, 0.0) for name in names], dtype=np.float64)
    else:
        weights = np.asarray(value, dtype=np.float64)
    if (
        weights.shape != (5,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0.0)
    ):
        raise ValueError(
            'retarget.native_25_finger_frame_orientation_weights must contain '
            'five finite non-negative weights for thumb/index/middle/ring/pinky'
        )
    return weights


def _validate_native25_target_frame_rotations(
    value: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    if value is None:
        return None
    rotations = np.asarray(value, dtype=np.float64)
    if rotations.shape != (5, 3, 3) or not np.isfinite(rotations).all():
        raise ValueError("Native-25 target frames must contain five finite 3x3 rotations")
    for index, rotation in enumerate(rotations):
        if (
            not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)
        ):
            raise ValueError(
                f"Native-25 target frame {index} is not a proper rotation matrix"
            )
    return rotations


def _parse_long_target_offsets(value: object) -> np.ndarray:
    """Parse index/middle/ring/pinky target offsets in meters."""
    names = ('index', 'middle', 'ring', 'pinky')
    if value is None or value == {}:
        return np.zeros((4, 3), dtype=np.float64)
    if isinstance(value, dict):
        rows = [value.get(finger, [0.0, 0.0, 0.0]) for finger in names]
    else:
        rows = value
    offsets = np.asarray(rows, dtype=np.float64)
    if offsets.shape == (3,):
        offsets = np.repeat(offsets[None, :], 4, axis=0)
    if offsets.shape != (4, 3) or not np.isfinite(offsets).all():
        raise ValueError(
            'retarget.long_finger_target_offset_m must contain four finite '
            '[x, y, z] values for index, middle, ring, and pinky'
        )
    return offsets

def _parse_optimize_fingers(value: object) -> tuple[str, ...]:
    """Parse the optional hybrid finger selection from retarget YAML."""
    names = ('thumb', 'index', 'middle', 'ring', 'pinky')
    if value is None:
        return names
    if isinstance(value, str):
        entries = value.split(',')
    elif isinstance(value, (list, tuple)):
        entries = value
    else:
        raise ValueError(
            "retarget.ik_fingers must be a comma-separated string or a list"
        )
    result = tuple(str(item).strip().lower() for item in entries if str(item).strip())
    if not result:
        raise ValueError("retarget.ik_fingers must contain at least one finger")
    if len(set(result)) != len(result) or any(item not in names for item in result):
        raise ValueError(
            "retarget.ik_fingers must contain unique entries from "
            f"{names}, got {result!r}"
        )
    return result
