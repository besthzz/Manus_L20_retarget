"""Visualize MANUS-to-L20 retargeting with MuJoCo, without CAN output."""
from __future__ import annotations

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import mujoco
import mujoco.viewer
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray

from .common import get_default_qos, get_package_config_path
from .l20_command_mapper import L20CommandMapper
from .l20_geometry import (
    L20RetargetGeometry,
    native_l20_keypoints_from_fk,
)
from .manus_landmarks import (
    TRANSFORMS,
    manus_raw_nodes_to_l20_25,
    manus_raw_nodes_to_palm_frame_reference,
    manus_raw_nodes_to_l20_tip_rotations,
)


FRAME_TYPES = {
    "none": mujoco.mjtFrame.mjFRAME_NONE,
    "body": mujoco.mjtFrame.mjFRAME_BODY,
    "geom": mujoco.mjtFrame.mjFRAME_GEOM,
    "world": mujoco.mjtFrame.mjFRAME_WORLD,
}
SIMULATION_RATE_HZ = 60.0
LONG_FINGER_COMMAND_SLOTS = (1, 2, 3, 4, 6, 7, 8, 9, 16, 17, 18, 19)


class ManusL20MujocoSim(Node):
    """Visualize the native-25 L20 command path in MuJoCo."""

    def __init__(
        self,
        *,
        side: str,
        retarget_config: str,
        urdf_path: str,
        landmarks_topic: str,
        manus_transform: str,
        manus_layout: str,
        filter_alpha: float,
        command_config: str,
        thumb_sim_mode: str = "angles",
        show_skeleton: bool = True,
    ) -> None:
        super().__init__(f"manus_l20_mujoco_{side}")
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")

        from manus_ros2_msgs.msg import ManusGlove
        from manus_l20_retargeting import Retargeter
        from manus_l20_retargeting.viz.skeleton_drawer import SkeletonDrawer

        self._side = side
        self._manus_transform = manus_transform
        if manus_layout != "l20_native_25":
            raise ValueError("MuJoCo simulation only supports manus_layout=l20_native_25")
        if thumb_sim_mode != "angles":
            raise ValueError("MuJoCo simulation only supports thumb_sim_mode=angles")
        self._thumb_sim_mode = thumb_sim_mode
        self._show_skeleton = show_skeleton
        self._retargeter = Retargeter.from_yaml(
            retarget_config,
            side,
        )
        if not 0.0 < filter_alpha <= 1.0:
            raise ValueError(f"filter_alpha must be in (0, 1], got {filter_alpha}")
        # The viewer compares each MANUS frame with the L20 pose from that same
        # frame. Defaulting this diagnostic path to 1.0 avoids visual phase lag;
        # the physical-hand controller retains its configured smoothing.
        self._retargeter.lp_filter.alpha = filter_alpha
        self._mapper = L20CommandMapper.from_yaml(command_config)
        self._model = mujoco.MjModel.from_xml_path(urdf_path)
        self._data = mujoco.MjData(self._model)
        try:
            self._skeleton_drawer = SkeletonDrawer(
                self._model,
                self._data,
                side,
                viz_config={
                    "native_manus": {
                        # Draw the raw canonical 25-point MANUS/L20 skeleton.
                        # The overlay is display-only and does not enter IK.
                        "enabled": True,
                        "color": [1.0, 0.9, 0.0, 0.90],
                        "line_color": [1.0, 0.9, 0.0, 0.85],
                        "point_size": 0.0045,
                        "line_width": 0.0025,
                        # The 25-point data has already passed through the
                        # configured MANUS basis conversion.
                        "rotation_xyz": [0.0, 0.0, 0.0],
                        "mirror": [1.0, 1.0, 1.0],
                    },
                    "mediapipe_input": {
                        # Retained as an optional generic visualization layer;
                        # the active L20 path uses the canonical 25-point
                        # target layer below.
                        "enabled": True,
                        "color": [1.0, 0.9, 0.0, 0.90],
                        "line_color": [1.0, 0.9, 0.0, 0.85],
                        "point_size": 0.005,
                        "line_width": 0.003,
                    },
                    "scaled_target": {
                        "color": [0.0, 1.0, 1.0, 1.0],
                        "line_color": [0.0, 1.0, 1.0, 0.95],
                        "point_size": 0.0065,
                        "line_width": 0.0035,
                    },
                    "robot_fk": {
                        "color": [1.0, 0.0, 1.0, 1.0],
                        "line_color": [1.0, 0.0, 1.0, 0.95],
                        "point_size": 0.005,
                        "line_width": 0.003,
                    },
                },
                link_naming=self._retargeter.config["optimizer"].get("link_naming"),
            )
        except ValueError as exc:
            self._skeleton_drawer = None
            self.get_logger().warn(f"MANUS/L20 overlay unavailable: {exc}")
        self._joint_names = self._joint_names_in_qpos_order()
        self._pin_qpos_indices = self._retargeter.optimizer.robot.qpos_indices_by_joint_name(
            self._joint_names
        )
        self._command_qpos_indices = self._retargeter.optimizer.robot.qpos_indices_by_joint_name(
            self._mapper.required_joint_names()
        )
        self._mimic = self._read_mimic_joints(urdf_path)
        self._geometry = L20RetargetGeometry.from_retargeter(self._retargeter)
        retarget_config_values = self._retargeter.config.get("retarget", {})
        frame_weights = np.asarray(
            getattr(
                self._retargeter.optimizer,
                "native_25_finger_frame_orientation_weights",
                np.zeros(5),
            ),
            dtype=np.float64,
        )
        self._finger_frames_enabled = bool(np.any(frame_weights > 0.0))
        auto_calibrate = retarget_config_values.get(
            "native_25_finger_frame_auto_calibrate", False
        )
        if not isinstance(auto_calibrate, bool):
            raise ValueError(
                "retarget.native_25_finger_frame_auto_calibrate must be a boolean"
            )
        self._frame_auto_calibrate = auto_calibrate and self._finger_frames_enabled
        self._frame_calibration_samples_required = retarget_config_values.get(
            "native_25_finger_frame_calibration_samples", 10
        )
        if (
            isinstance(self._frame_calibration_samples_required, bool)
            or not isinstance(self._frame_calibration_samples_required, int)
            or self._frame_calibration_samples_required < 1
        ):
            raise ValueError(
                "retarget.native_25_finger_frame_calibration_samples "
                "must be a positive integer"
            )
        self._frame_calibration_samples: list[tuple[np.ndarray, np.ndarray]] = []
        self._frame_rotation_offsets = np.repeat(np.eye(3)[None, :, :], 5, axis=0)
        self._frame_calibration_complete = not self._frame_auto_calibrate
        if self._frame_auto_calibrate:
            self.get_logger().info(
                "MANUS five-finger frame alignment is collecting "
                f"{self._frame_calibration_samples_required} startup frames; "
                "hold the left hand relaxed and still briefly"
            )
        self._thumb_chain_available = False
        try:
            self._l20_thumb_chain_geometry()
            self._thumb_chain_available = True
        except ValueError as exc:
            self.get_logger().warn(f"L20 extended thumb target overlay unavailable: {exc}")
        self._latest_l20_keypoints: Optional[np.ndarray] = None
        self._latest_frame_keypoints: Optional[np.ndarray] = None
        self._latest_frame_rotations: Optional[np.ndarray] = None
        # Keep the optimizer's temporal prior aligned with the final pose
        # that MuJoCo displays after optional L20 byte inversion.
        self._last_fused_qpos: Optional[np.ndarray] = None
        self._overlay_native_manus_keypoints: Optional[np.ndarray] = None
        self._overlay_scaled_keypoints: Optional[np.ndarray] = None
        self._overlay_scaled_thumb_keypoints: Optional[np.ndarray] = None
        self._overlay_robot_keypoints: Optional[np.ndarray] = None
        self._overlay_native_target_keypoints: Optional[np.ndarray] = None
        self._overlay_native_robot_keypoints: Optional[np.ndarray] = None
        self._last_error_log_time = 0.0

        qos = get_default_qos()
        self.create_subscription(ManusGlove, "/manus_glove_0", self._on_manus, qos)
        self.create_subscription(ManusGlove, "/manus_glove_1", self._on_manus, qos)
        self._landmarks_pub = self.create_publisher(Float32MultiArray, landmarks_topic, qos)
        self._joint_state_pub = self.create_publisher(
            JointState, f"/l20/{side}/sim_joint_states", qos
        )
        # A ROS timer keeps headless bag-replay diagnostics on the exact same
        # retargeting path as the interactive viewer.
        self.create_timer(1.0 / SIMULATION_RATE_HZ, self.step)
        self.get_logger().info(
            f"MuJoCo simulation ready: side={side}, nq={self._model.nq}, "
            f"L20 independent_qpos={len(self._retargeter.optimizer.robot.dof_joint_names)}, "
            f"filter_alpha={filter_alpha:.2f}, "
            f"keypoint_layout={self._retargeter.optimizer.keypoint_layout}, "
            f"thumb_sim_mode={self._thumb_sim_mode}"
        )

    def _on_manus(self, msg) -> None:
        if str(msg.side).lower() != self._side:
            return
        try:
            raw_nodes = list(msg.raw_nodes)
            frame_keypoints = manus_raw_nodes_to_palm_frame_reference(
                raw_nodes,
                transform=self._manus_transform,
            )
            l20_keypoints = manus_raw_nodes_to_l20_25(raw_nodes)
            l20_keypoints = l20_keypoints - l20_keypoints[0:1]
            native_transform = TRANSFORMS.get(self._manus_transform)
            if native_transform is None:
                raise ValueError(f"unknown MANUS coordinate transform: {self._manus_transform!r}")
            l20_keypoints = l20_keypoints @ native_transform.T
            frame_rotations = (
                manus_raw_nodes_to_l20_tip_rotations(
                    raw_nodes,
                    transform=self._manus_transform,
                )
                if self._finger_frames_enabled
                else None
            )
        except ValueError as exc:
            self._log_error(f"dropped invalid MANUS skeleton: {exc}")
            return

        landmarks = Float32MultiArray()
        landmarks.data = l20_keypoints.astype(np.float32).reshape(-1).tolist()
        self._landmarks_pub.publish(landmarks)
        self._latest_l20_keypoints = l20_keypoints
        self._latest_frame_keypoints = frame_keypoints
        self._latest_frame_rotations = frame_rotations

    def step(self) -> None:
        """Apply only the newest MANUS frame and keep the viewer responsive."""
        keypoints = self._latest_l20_keypoints
        self._latest_l20_keypoints = None
        frame_keypoints = self._latest_frame_keypoints
        self._latest_frame_keypoints = None
        source_frame_rotations = self._latest_frame_rotations
        self._latest_frame_rotations = None
        if keypoints is None:
            return
        try:
            transformed_native_keypoints = self._retargeter.transform_native_keypoints(
                keypoints,
                frame_keypoints=frame_keypoints,
            )
            native_target_keypoints = self._geometry.native_25_target_keypoints(
                transformed_native_keypoints
            )
            target_frame_rotations = None
            if self._finger_frames_enabled:
                if source_frame_rotations is None:
                    raise ValueError("MANUS fingertip frames are missing from this input frame")
                transformed_frame_rotations = self._retargeter.transform_native_rotations(
                    keypoints,
                    source_frame_rotations,
                    frame_keypoints=frame_keypoints,
                )
                target_frame_rotations = self._geometry.native25_target_frame_rotations(
                    transformed_native_keypoints,
                    transformed_frame_rotations,
                )
                if self._frame_calibration_complete:
                    target_frame_rotations = np.einsum(
                        "fij,fjk->fik",
                        target_frame_rotations,
                        self._frame_rotation_offsets,
                    )
            # Drive MuJoCo with the same fixed-length canonical 25-point target
            # that is shown in the overlay.
            solver_kwargs = {"last_qpos": self._last_fused_qpos}
            if self._frame_calibration_complete and target_frame_rotations is not None:
                solver_kwargs["target_frame_rotations"] = target_frame_rotations
            qpos = self._retargeter.optimizer.solve_native25(
                native_target_keypoints,
                **solver_kwargs,
            )
            qpos = self._retargeter.lp_filter.next(qpos)

            command = self._mapper.command_from_qpos(qpos, self._command_qpos_indices)

            # MuJoCo mode ``angles`` preserves the calibrated continuous thumb
            # while reconstructing the command-mapped long-finger pose.
            angle_qpos = self._qpos_from_l20_command(qpos, command, include_thumb=False)
            byte_qpos = self._qpos_from_l20_command(qpos, command, include_thumb=True)
            self._last_fused_qpos = np.asarray(byte_qpos, dtype=np.float64).copy()
            simulated_qpos = angle_qpos
            comparison_qpos = angle_qpos
            self._write_mujoco_qpos(simulated_qpos)
            mujoco.mj_forward(self._model, self._data)
            # Keep the cyan thumb as the full L20 mechanism chain. The
            # canonical 25-point target has only four thumb landmarks and
            # intentionally does not expose the intermediate base links.
            overlay_scaled_thumb_keypoints = self._l20_thumb_fk_keypoints(simulated_qpos)
            self._overlay_native_manus_keypoints = (
                keypoints - keypoints[0:1]
            )
            self._overlay_native_target_keypoints = native_target_keypoints.copy()
            native_link_naming = dict(self._retargeter.config["optimizer"]["link_naming"])
            native_link_naming["flex_link_naming"] = self._retargeter.config[
                "optimizer"
            ].get("flex_link_naming", {})
            self._overlay_native_robot_keypoints = native_l20_keypoints_from_fk(
                self._retargeter.optimizer.robot,
                native_link_naming,
                comparison_qpos,
            )
            if self._frame_auto_calibrate and not self._frame_calibration_complete:
                robot_frame_rotations = (
                    self._retargeter.optimizer.native25_finger_frame_rotations(
                        comparison_qpos
                    )
                )
                self._record_finger_frame_calibration(
                    target_frame_rotations,
                    robot_frame_rotations,
                )
            self._overlay_scaled_keypoints = None
            self._overlay_scaled_thumb_keypoints = overlay_scaled_thumb_keypoints
            self._overlay_robot_keypoints = None
            self._publish_joint_state()
        except Exception as exc:
            self._log_error(f"retargeting frame dropped: {exc}")

    def _record_finger_frame_calibration(
        self,
        target_rotations: np.ndarray,
        robot_rotations: np.ndarray,
    ) -> None:
        """Estimate one fixed MANUS-to-L20 frame offset for each finger."""
        target = np.asarray(target_rotations, dtype=np.float64)
        robot = np.asarray(robot_rotations, dtype=np.float64)
        if target.shape != (5, 3, 3) or robot.shape != (5, 3, 3):
            raise ValueError("finger frame calibration requires five 3x3 rotations")
        self._frame_calibration_samples.append((target.copy(), robot.copy()))
        if len(self._frame_calibration_samples) < self._frame_calibration_samples_required:
            return

        from scipy.spatial.transform import Rotation

        target_samples = np.stack([sample[0] for sample in self._frame_calibration_samples])
        robot_samples = np.stack([sample[1] for sample in self._frame_calibration_samples])
        offsets = np.empty((5, 3, 3), dtype=np.float64)
        for finger_index in range(5):
            target_mean = Rotation.from_matrix(
                target_samples[:, finger_index]
            ).mean().as_matrix()
            robot_mean = Rotation.from_matrix(
                robot_samples[:, finger_index]
            ).mean().as_matrix()
            offsets[finger_index] = target_mean.T @ robot_mean
        self._frame_rotation_offsets = offsets
        self._frame_calibration_samples.clear()
        self._frame_calibration_complete = True
        self.get_logger().info(
            "MANUS-to-L20 thumb/index/middle/ring/pinky frame alignment complete"
        )

    def _write_mujoco_qpos(self, qpos: np.ndarray) -> None:
        values = np.asarray(qpos, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError(f"L20 qpos must be a finite vector, got {values.shape}")
        for joint_id, joint_name in enumerate(self._joint_names):
            source_name, multiplier, offset = self._mimic.get(
                joint_name, (joint_name, 1.0, 0.0)
            )
            source_index = self._pin_qpos_indices[source_name]
            self._data.qpos[self._model.jnt_qposadr[joint_id]] = (
                values[source_index] * multiplier + offset
            )

    def _qpos_from_l20_command(
        self,
        l20_qpos: np.ndarray,
        command: np.ndarray,
        *,
        include_thumb: bool,
    ) -> np.ndarray:
        """Invert L20 command bytes into the MuJoCo independent qpos vector.

        With ``include_thumb=False``, this preserves the continuous L20 thumb
        behavior and reconstructs the final long-finger command bytes.
        With ``include_thumb=True``, every mapped L20 joint is reconstructed
        from its actual 8-bit command value for a hardware-faithful preview.
        """
        result = np.asarray(l20_qpos, dtype=np.float64).copy()
        targets = self._mapper.qpos_targets_from_command(command)
        slot_indices = (
            range(len(self._mapper.slots))
            if include_thumb
            else LONG_FINGER_COMMAND_SLOTS
        )
        for slot_index in slot_indices:
            joint_name = self._mapper.slots[slot_index].get("joint")
            if joint_name is None:
                continue
            target = targets[joint_name]
            result[self._command_qpos_indices[joint_name]] = target
        return result

    def draw_overlay(self, scene) -> None:
        """Overlay MANUS target landmarks and L20 FK in one wrist frame."""
        if not self._show_skeleton:
            scene.ngeom = 0
            return
        if self._skeleton_drawer is not None:
            self._skeleton_drawer.draw(
                scene,
                native_manus_kp=self._overlay_native_manus_keypoints,
                mediapipe_kp=None,
                scaled_kp=self._overlay_scaled_keypoints,
                scaled_thumb_kp=self._overlay_scaled_thumb_keypoints,
                robot_keypoints=self._overlay_robot_keypoints,
                native_target_kp=self._overlay_native_target_keypoints,
                robot_native_kp=self._overlay_native_robot_keypoints,
            )

    def _l20_thumb_fk_keypoints(self, qpos: np.ndarray) -> Optional[np.ndarray]:
        """Return the current L20 thumb mechanism in the wrist-relative frame."""
        if not self._thumb_chain_available:
            return None

        points, _, _ = self._l20_thumb_chain_geometry(qpos)
        return points - points[0:1]

    def _l20_thumb_chain_geometry(
        self,
        qpos: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return L20 thumb points, segment vectors, and lengths for ``qpos``."""
        robot = self._retargeter.optimizer.robot
        values = (
            np.zeros(robot.model.nq, dtype=np.float64)
            if qpos is None
            else np.asarray(qpos, dtype=np.float64)
        )
        robot.compute_forward_kinematics(values)

        names = self._retargeter.config["optimizer"]["link_naming"]
        prefix = names.get("prefix", "")
        fingers = names["fingers"]
        thumb_name = fingers[0]

        link_chain = [
            prefix + names["palm"],
            self._first_existing_robot_link(
                prefix,
                "thumb_metacarpals_base1",
                self._link_name_for_role(names, "link1", 0, thumb_name),
            ),
            self._first_existing_robot_link(prefix, "thumb_metacarpals_base2"),
            self._first_existing_robot_link(prefix, "thumb_metacarpals"),
            self._first_existing_robot_link(
                prefix,
                self._link_name_for_role(names, "pip", 0, thumb_name),
                "thumb_middle",
                "thumb_proximal",
            ),
            self._first_existing_robot_link(
                prefix,
                self._link_name_for_role(names, "dip", 0, thumb_name),
                "thumb_distal",
            ),
            self._first_existing_robot_link(
                prefix,
                self._link_name_for_role(names, "tip", 0, thumb_name),
                "thumb_tip",
            ),
        ]

        points = np.empty((len(link_chain), 3), dtype=np.float64)
        for index, link_name in enumerate(link_chain):
            points[index] = robot.get_link_pose(robot.get_link_index(link_name))[:3, 3]

        vectors = points[1:] - points[:-1]
        lengths = np.linalg.norm(vectors, axis=1)
        if np.any(lengths <= 1e-8):
            raise ValueError(
                "L20 full thumb chain contains a degenerate segment: "
                f"links={link_chain}, lengths={lengths.tolist()}"
            )
        return points, vectors, lengths

    def _first_existing_robot_link(self, prefix: str, *candidates: str) -> str:
        robot = self._retargeter.optimizer.robot
        seen: set[str] = set()
        for candidate in candidates:
            if not candidate:
                continue
            link_name = candidate if candidate.startswith(prefix) else prefix + candidate
            if link_name in seen:
                continue
            seen.add(link_name)
            try:
                robot.get_link_index(link_name)
            except Exception:
                continue
            return link_name
        raise ValueError(f"none of the candidate L20 thumb links exist: {list(candidates)}")

    @staticmethod
    def _link_name_for_role(
        names: dict,
        role: str,
        finger_index: int,
        finger: str,
    ) -> str:
        value = names[role]
        if isinstance(value, (list, tuple)):
            value = value[finger_index]
        return value.format(finger=finger)

    def _joint_names_in_qpos_order(self) -> list[str]:
        names: list[str] = []
        for joint_id in range(self._model.njnt):
            if self._model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                continue
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if name is None:
                raise ValueError(f"MuJoCo joint {joint_id} has no name")
            names.append(name)
        if len(names) != self._model.nq:
            raise ValueError("L20 simulation expects one qpos per named hinge joint")
        return names

    @staticmethod
    def _read_mimic_joints(urdf_path: str) -> dict[str, tuple[str, float, float]]:
        root = ET.parse(urdf_path).getroot()
        mimic: dict[str, tuple[str, float, float]] = {}
        for joint in root.findall("joint"):
            tag = joint.find("mimic")
            if tag is None:
                continue
            name = joint.get("name")
            source = tag.get("joint")
            if not name or not source:
                raise ValueError("URDF mimic joint is missing a joint name")
            mimic[name] = (
                source,
                float(tag.get("multiplier", "1.0")),
                float(tag.get("offset", "0.0")),
            )
        return mimic

    def _publish_joint_state(self) -> None:
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = self._joint_names
        message.position = [
            float(self._data.qpos[self._model.jnt_qposadr[joint_id]])
            for joint_id in range(self._model.njnt)
            if self._model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        self._joint_state_pub.publish(message)

    def _log_error(self, message: str) -> None:
        now = time.monotonic()
        if now - self._last_error_log_time >= 1.0:
            self._last_error_log_time = now
            self.get_logger().warn(message)


def _default_config(filename: str) -> str:
    path = get_package_config_path("manus_l20_controller", filename)
    if path is None or not path.exists():
        raise RuntimeError(f"Cannot find installed MANUS-L20 controller config {filename!r}")
    return str(path)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MANUS -> L20 MuJoCo simulation")
    parser.add_argument("--side", required=True, choices=("left", "right"))
    parser.add_argument("--retarget-config")
    parser.add_argument("--command-config")
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--landmarks-topic")
    parser.add_argument("--manus-transform", default="manus_to_l20")
    parser.add_argument(
        "--manus-layout",
        default="l20_native_25",
        choices=("l20_native_25",),
    )
    parser.add_argument(
        "--filter-alpha",
        type=float,
        default=1.0,
        help="L20 FK low-pass coefficient for visualization; 1.0 disables filtering.",
    )
    parser.add_argument("--frame", default="body", choices=tuple(FRAME_TYPES))
    parser.add_argument(
        "--show-skeleton",
        choices=("true", "false"),
        default="true",
        help="Show MANUS, target, and robot FK skeleton overlays.",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--thumb-sim-mode",
        choices=("angles",),
        default="angles",
        help="Keep the calibrated continuous thumb qpos while simulating L20 command-mapped long fingers.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    program_name = sys.argv[0] if sys.argv else "manus_l20_mujoco_sim"
    raw_argv = sys.argv if argv is None else [program_name, *argv]
    args = _parse_args(remove_ros_args(raw_argv)[1:])
    retarget_config = args.retarget_config or _default_config(
        f"retarget_manus_l20_{args.side}.yaml"
    )
    command_config = args.command_config or _default_config(f"l20_command_{args.side}.yaml")
    urdf_path = str(Path(args.urdf).expanduser().resolve())
    for path in (
        retarget_config,
        command_config,
    ):
        if path is not None and not Path(path).expanduser().exists():
            raise FileNotFoundError(f"configuration file not found: {path}")
    if not Path(urdf_path).exists():
        raise FileNotFoundError(f"L20 URDF not found: {urdf_path}")

    rclpy.init(args=raw_argv)
    node = ManusL20MujocoSim(
        side=args.side,
        retarget_config=str(Path(retarget_config).expanduser()),
        urdf_path=urdf_path,
        landmarks_topic=args.landmarks_topic or f"/manus/{args.side}/l20_25_landmarks",
        manus_transform=args.manus_transform,
        manus_layout=args.manus_layout,
        filter_alpha=args.filter_alpha,
        command_config=str(Path(command_config).expanduser()),
        thumb_sim_mode=args.thumb_sim_mode,
        show_skeleton=args.show_skeleton == "true",
    )
    try:
        if args.headless:
            rclpy.spin(node)
        else:
            with mujoco.viewer.launch_passive(node._model, node._data) as viewer:
                viewer.cam.azimuth = 180.0
                viewer.cam.elevation = -20.0
                viewer.cam.distance = 0.45
                viewer.cam.lookat[:] = [0.0, 0.0, 0.08]
                viewer.opt.frame = FRAME_TYPES[args.frame]
                while rclpy.ok() and viewer.is_running():
                    rclpy.spin_once(node, timeout_sec=0.0)
                    node.draw_overlay(viewer.user_scn)
                    viewer.sync()
                    time.sleep(1.0 / 60.0)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
