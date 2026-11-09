"""Unified MANUS-to-L20 retargeting interface.

Provides a high-level interface that handles:
- MediaPipe coordinate transformation
- Optional rotation adjustment
- Optimizer selection (TipDirVec/FullHandVec/Adaptive)
- Low-pass filtering

Usage:
    retargeter = Retargeter.from_yaml("config/adaptive_manus.yaml", hand_side="right")
    qpos = retargeter.retarget(raw_keypoints)  # (21, 3) -> L20 independent qpos
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import yaml

from .opt import BaseOptimizer, FingerGroupLPFilter, LPFilter
from .mediapipe import (
    OPERATOR2MANO_LEFT,
    OPERATOR2MANO_RIGHT,
    apply_mediapipe_transformations,
    estimate_frame_from_hand_points,
)


class PartitionedFingerOptimizer:
    """Solve thumb and long fingers in independent NLopt problems.

    The analytical loss is written as a full-hand objective, so a single SLSQP call
    can change the thumb solution when long-finger targets change, even when
    the Cartesian thumb target is unchanged.  This wrapper gives the thumb
    and long fingers separate optimizer state and merges only their disjoint
    qpos indices after solving.
    """

    def __init__(self, config: dict):
        retarget_config = config.setdefault("retarget", {})
        all_fingers = ("thumb", "index", "middle", "ring", "pinky")
        configured = retarget_config.get("ik_fingers")
        if configured is None:
            configured = all_fingers
        configured = tuple(str(value).strip().lower() for value in configured)
        if "thumb" not in configured:
            raise ValueError(
                "retarget.split_thumb_optimizer requires thumb in retarget.ik_fingers"
            )
        long_fingers = tuple(finger for finger in all_fingers[1:] if finger in configured)
        if not long_fingers:
            raise ValueError(
                "retarget.split_thumb_optimizer requires at least one long finger"
            )

        thumb_config = deepcopy(config)
        thumb_config.setdefault("retarget", {})["ik_fingers"] = ["thumb"]
        long_config = deepcopy(config)
        long_config.setdefault("retarget", {})["ik_fingers"] = list(long_fingers)

        self.thumb_optimizer = BaseOptimizer.from_config(thumb_config)
        self.long_optimizer = BaseOptimizer.from_config(long_config)
        self.config = config
        self.robot = self.thumb_optimizer.robot
        self.num_joints = self.thumb_optimizer.num_joints

        thumb_indices = getattr(self.thumb_optimizer, "_active_qpos_indices", None)
        long_indices = getattr(self.long_optimizer, "_active_qpos_indices", None)
        if thumb_indices is None or long_indices is None:
            raise TypeError(
                "retarget.isolate_thumb_ik requires AdaptiveOptimizerAnalytical"
            )
        self.thumb_qpos_indices = np.asarray(thumb_indices, dtype=np.int64)
        self.long_qpos_indices = np.asarray(long_indices, dtype=np.int64)
        overlap = np.intersect1d(self.thumb_qpos_indices, self.long_qpos_indices)
        if overlap.size:
            raise ValueError(
                "thumb and long-finger qpos partitions overlap: "
                f"{overlap.tolist()}"
            )
        self.last_qpos: Optional[np.ndarray] = None

    def solve(
        self,
        mediapipe_keypoints: np.ndarray,
        last_qpos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        previous = self.last_qpos if last_qpos is None else np.asarray(last_qpos)
        thumb_qpos = self.thumb_optimizer.solve(
            mediapipe_keypoints,
            last_qpos=previous,
        )
        # Start the long-finger solve from the thumb result.  Its objective
        # and regularizer only touch long-finger qpos, so the thumb values are
        # retained exactly when the two solutions are merged below.
        long_qpos = self.long_optimizer.solve(
            mediapipe_keypoints,
            last_qpos=thumb_qpos,
        )
        merged = np.asarray(thumb_qpos, dtype=np.float64).copy()
        merged[self.long_qpos_indices] = long_qpos[self.long_qpos_indices]
        self.last_qpos = merged.copy()
        return merged.astype(np.float32)

    def solve_native25(
        self,
        native_keypoints: np.ndarray,
        last_qpos: Optional[np.ndarray] = None,
        dynamic_position_weight: float = 0.0,
        target_frame_rotations: np.ndarray | None = None,
    ) -> np.ndarray:
        """Solve a single canonical 25-point target in partitioned mode.

        This path derives the old 21-point thumb view internally, while the
        long-finger solver consumes the same canonical 25-point target. The
        input contract is therefore still one 25-point skeleton; only the
        optimizer state is partitioned to preserve the calibrated thumb
        branch.
        """
        native_values = np.asarray(native_keypoints, dtype=np.float64)
        if native_values.shape != (25, 3):
            raise ValueError(f"expected native keypoints with shape (25, 3), got {native_values.shape}")
        thumb_values = _native25_to_companion21(native_values)
        previous = self.last_qpos if last_qpos is None else np.asarray(last_qpos)
        if target_frame_rotations is None:
            thumb_qpos = self.thumb_optimizer.solve(
                thumb_values, last_qpos=previous
            )
        else:
            thumb_solver = getattr(self.thumb_optimizer, "solve_native25", None)
            if thumb_solver is None:
                raise TypeError("Native-25 frame constraints require AdaptiveOptimizerAnalytical")
            thumb_qpos = thumb_solver(
                native_values,
                last_qpos=previous,
                target_frame_rotations=target_frame_rotations,
            )
        long_solver = getattr(self.long_optimizer, "solve_native25", None)
        if long_solver is None:
            raise TypeError("native-25 layout requires AdaptiveOptimizerAnalytical")
        long_kwargs = {
            "last_qpos": thumb_qpos,
            "dynamic_position_weight": dynamic_position_weight,
        }
        if target_frame_rotations is not None:
            long_kwargs["target_frame_rotations"] = target_frame_rotations
        long_qpos = long_solver(
            native_values,
            **long_kwargs,
        )
        merged = np.asarray(thumb_qpos, dtype=np.float64).copy()
        merged[self.long_qpos_indices] = long_qpos[self.long_qpos_indices]
        self.last_qpos = merged.copy()
        return merged.astype(np.float32)

    def compute_cost(
        self,
        qpos: np.ndarray,
        mediapipe_keypoints: np.ndarray,
    ) -> float:
        return float(
            self.thumb_optimizer.compute_cost(qpos, mediapipe_keypoints)
            + self.long_optimizer.compute_cost(qpos, mediapipe_keypoints)
        )

    def _compute_pinch_alpha(self, mediapipe_keypoints: np.ndarray) -> np.ndarray:
        thumb_alpha = self.thumb_optimizer._compute_pinch_alpha(mediapipe_keypoints)
        long_alpha = self.long_optimizer._compute_pinch_alpha(mediapipe_keypoints)
        result = np.asarray(long_alpha, dtype=np.float64).copy()
        result[0] = thumb_alpha[0]
        return result

    def reset(self) -> None:
        self.thumb_optimizer.last_qpos = None
        self.long_optimizer.last_qpos = None
        self.last_qpos = None

    def __getattr__(self, name):
        """Expose the regular optimizer attributes to existing callers."""
        return getattr(self.thumb_optimizer, name)


def _native25_to_companion21(native_keypoints: np.ndarray) -> np.ndarray:
    """Build the generic 21-point companion view from a Native-25 target."""
    values = np.asarray(native_keypoints, dtype=np.float64)
    if values.shape != (25, 3):
        raise ValueError(f"expected native keypoints with shape (25, 3), got {values.shape}")

    companion = np.zeros((21, 3), dtype=np.float64)
    companion[0] = values[0]
    companion[1:5] = values[1:5]
    for source_start, target_start in zip((5, 10, 15, 20), (5, 9, 13, 17)):
        companion[target_start:target_start + 4] = values[
            [source_start, source_start + 1, source_start + 3, source_start + 4]
        ]
    return companion


class Retargeter:
    """Unified MANUS-to-L20 retargeting interface.

    Encapsulates the complete retargeting pipeline:
    1. MediaPipe coordinate transformation (raw -> wrist frame)
    2. Optional rotation adjustment (configured via mediapipe_rotation)
    3. IK optimization (TipDirVec/FullHandVec/Adaptive)
    4. Low-pass filtering for smooth output

    Attributes:
        optimizer: The underlying optimizer instance
        lp_filter: Low-pass filter for smoothing
        hand_side: 'left' or 'right'
    """

    def __init__(self, config: dict, hand_side: str = "right"):
        """Initialize retargeter.

        Args:
            config: Configuration dict (from YAML)
            hand_side: 'left' or 'right'
        """
        self.config = config
        self.hand_side = hand_side.lower()

        if self.hand_side not in ['left', 'right']:
            raise ValueError(f"hand_side must be 'left' or 'right', got {hand_side}")

        # Ensure hand_side in config
        if 'optimizer' not in config:
            config['optimizer'] = {}
        config['optimizer']['hand_side'] = self.hand_side

        # Create optimizer. L20 can explicitly isolate the calibrated thumb
        # from the four-finger objective; a single full-hand optimizer remains
        # the default for generic configurations.
        retarget_config = config.get('retarget', {})
        split_thumb = bool(
            retarget_config.get('split_thumb_optimizer', False)
            or retarget_config.get('isolate_thumb_ik', False)
        )
        if split_thumb:
            optimizer_type = config.get('optimizer', {}).get(
                'type', 'AdaptiveOptimizerAnalytical'
            )
            if optimizer_type != 'AdaptiveOptimizerAnalytical':
                raise ValueError(
                    "retarget.split_thumb_optimizer requires "
                    "optimizer.type=AdaptiveOptimizerAnalytical"
                )
            self.optimizer = PartitionedFingerOptimizer(config)
        else:
            self.optimizer = BaseOptimizer.from_config(config)

        # Create low-pass filter.  The legacy single ``lp_alpha`` remains the
        # fallback for old configs and for qpos dimensions outside the two
        # finger groups.
        lp_alpha = retarget_config.get('lp_alpha', 0.2)
        thumb_lp_alpha = retarget_config.get('thumb_lp_alpha', lp_alpha)
        long_finger_lp_alpha = retarget_config.get(
            'long_finger_lp_alpha', lp_alpha
        )
        filter_groups = self._resolve_filter_groups(self.optimizer)
        if filter_groups is None:
            self.lp_filter = LPFilter(lp_alpha)
        else:
            self.lp_filter = FingerGroupLPFilter(
                thumb_alpha=thumb_lp_alpha,
                long_finger_alpha=long_finger_lp_alpha,
                thumb_indices=filter_groups[0],
                long_finger_indices=filter_groups[1],
                fallback_alpha=lp_alpha,
            )

        # Rotation adjustment
        self.rotation_xyz = retarget_config.get('mediapipe_rotation', {})
        # A global similarity scale belongs to coordinate registration, not to
        # any individual finger or joint. Apply it about the wrist after the
        # canonical frame construction, so every position objective sees the
        # same MANUS-to-L20 length scale.
        self.mediapipe_scale = float(retarget_config.get('mediapipe_scale', 1.0))
        if not np.isfinite(self.mediapipe_scale) or self.mediapipe_scale <= 0.0:
            raise ValueError("retarget.mediapipe_scale must be a positive finite scalar")
        # Palm-width registration is independent from finger segment scaling:
        # it only shifts the four long-finger chains along the MCP spread axis.
        self.palm_width_scale = float(retarget_config.get('palm_width_scale', 1.0))
        if not np.isfinite(self.palm_width_scale) or self.palm_width_scale <= 0.0:
            raise ValueError("retarget.palm_width_scale must be a positive finite scalar")
        # Positive values add a counter-clockwise rotation in the current
        # L20 palm view, without changing the stored base calibration.
        self.palm_rotation_ccw_deg = float(
            retarget_config.get('palm_rotation_ccw_deg', 0.0)
        )
        if not np.isfinite(self.palm_rotation_ccw_deg):
            raise ValueError("retarget.palm_rotation_ccw_deg must be finite")
        self.finger_rotation_deg = self._parse_finger_rotation(
            retarget_config.get('finger_rotation_deg', {})
        )
        self.palm_gap_scale = self._parse_palm_gap_scale(
            retarget_config.get('palm_gap_scale', {})
        )
        self.thumb_wrist_cmc_rotation_deg = self._parse_rotation3(
            retarget_config.get('thumb_wrist_cmc_rotation_deg', {}),
            "retarget.thumb_wrist_cmc_rotation_deg",
        )
        self.thumb_cmc_mcp_zero_offset_deg = self._parse_rotation3(
            retarget_config.get('thumb_cmc_mcp_zero_offset_deg', {}),
            "retarget.thumb_cmc_mcp_zero_offset_deg",
        )
        self.thumb_target_offset_m = self._parse_vector3(
            retarget_config.get('thumb_target_offset_m', [0.0, 0.0, 0.0]),
            "retarget.thumb_target_offset_m",
        )
        self.long_finger_target_offset_m = self._parse_long_target_offsets(
            retarget_config.get('long_finger_target_offset_m', {}),
            "retarget.long_finger_target_offset_m",
        )
        self.thumb_wrist_cmc_length_scale = float(
            retarget_config.get('thumb_wrist_cmc_length_scale', 1.0)
        )
        if (
            not np.isfinite(self.thumb_wrist_cmc_length_scale)
            or self.thumb_wrist_cmc_length_scale <= 0.0
        ):
            raise ValueError(
                "retarget.thumb_wrist_cmc_length_scale must be a positive finite scalar"
            )


    @classmethod
    def from_yaml(
        cls,
        yaml_path: str,
        hand_side: str = "right",
    ) -> "Retargeter":
        """Create retargeter from YAML configuration file.

        Records the yaml's parent directory in ``config['__yaml_dir']`` so that
        downstream consumers (e.g. ``optimizer.urdf_path``) can resolve relative
        paths against the yaml file's location.

        Args:
            yaml_path: Path to YAML configuration file
            hand_side: 'left' or 'right'
        Returns:
            Retargeter instance
        """
        yaml_path = Path(yaml_path).resolve()
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        config['__yaml_dir'] = str(yaml_path.parent)
        return cls(config, hand_side)

    @classmethod
    def from_config(cls, config: dict, hand_side: str = "right") -> "Retargeter":
        """Create retargeter from configuration dict.

        Args:
            config: Configuration dict
            hand_side: 'left' or 'right'

        Returns:
            Retargeter instance
        """
        return cls(config, hand_side)

    def retarget(
        self,
        raw_keypoints: np.ndarray,
        apply_filter: bool = True,
        frame_keypoints: np.ndarray | None = None,
    ) -> np.ndarray:
        """Retarget the fixed 21-point companion skeleton to joint angles.

        Args:
            raw_keypoints: (21, 3) companion keypoints
            apply_filter: Whether to apply low-pass filter

        Returns:
            qpos: (20,) joint angles
        """
        mediapipe_kp = self.transform_keypoints(raw_keypoints, frame_keypoints)

        # Solve IK
        qpos = self.optimizer.solve(mediapipe_kp)

        # Apply filter
        if apply_filter:
            qpos = self.lp_filter.next(qpos)

        return qpos

    def retarget_verbose(
        self,
        raw_keypoints: np.ndarray,
        apply_filter: bool = True,
        frame_keypoints: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, dict]:
        """Retarget with verbose output for visualization.

        Args:
            raw_keypoints: (21, 3) raw MediaPipe keypoints
            apply_filter: Whether to apply low-pass filter

        Returns:
            Tuple of (qpos, verbose_dict) where verbose_dict contains:
                - mediapipe_kp: Transformed keypoints
                - qpos_unfiltered: Joint angles before filtering
                - qpos: Final joint angles
                - cost: Optimization cost
                - pinch_alphas: (AdaptiveOptimizer only) alpha values
        """
        mediapipe_kp = self.transform_keypoints(raw_keypoints, frame_keypoints)

        # Solve IK
        qpos = self.optimizer.solve(mediapipe_kp)

        # Apply filter
        if apply_filter:
            filtered_qpos = self.lp_filter.next(qpos)
        else:
            filtered_qpos = qpos

        # Build verbose dict
        verbose_dict = {
            'mediapipe_kp': mediapipe_kp.copy(),
            'qpos_unfiltered': qpos.copy(),
            'qpos': filtered_qpos.copy(),
            'cost': self.optimizer.compute_cost(qpos, mediapipe_kp),
        }

        # Add optimizer-specific data
        if hasattr(self.optimizer, '_compute_pinch_alpha'):
            verbose_dict['pinch_alphas'] = self.optimizer._compute_pinch_alpha(mediapipe_kp)

        return filtered_qpos, verbose_dict

    def transform_keypoints(
        self,
        raw_keypoints: np.ndarray,
        frame_keypoints: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return landmarks in the L20 registration frame.

        ``frame_keypoints`` optionally supplies the raw MANUS wrist, index MCP,
        and middle MCP used to estimate the palm frame.
        """
        mediapipe_kp = apply_mediapipe_transformations(
            raw_keypoints,
            self.hand_side,
            frame_keypoints=frame_keypoints,
        )
        if self.rotation_xyz:
            mediapipe_kp = self._apply_rotation(mediapipe_kp)
        if abs(self.palm_rotation_ccw_deg) > 1e-12:
            mediapipe_kp = self._apply_palm_rotation(mediapipe_kp)
        # Keep the wrist fixed and scale every landmark about it. This is a
        # single similarity transform: every MANUS bone vector is multiplied
        # by the same scalar, so skeleton proportions cannot change.
        wrist = mediapipe_kp[0].copy()
        mediapipe_kp = wrist + (mediapipe_kp - wrist) * self.mediapipe_scale
        if self.palm_width_scale != 1.0:
            mediapipe_kp = self._apply_palm_width_scale(mediapipe_kp)
        if self.palm_gap_scale is not None:
            mediapipe_kp = self._apply_palm_gap_scale(mediapipe_kp)
        if np.any(np.abs(self.thumb_wrist_cmc_rotation_deg) > 1e-12):
            mediapipe_kp = self._apply_thumb_wrist_cmc_rotation(mediapipe_kp)
        if abs(self.thumb_wrist_cmc_length_scale - 1.0) > 1e-12:
            mediapipe_kp = self._apply_thumb_wrist_cmc_length_scale(mediapipe_kp)
        if np.any(np.abs(self.thumb_cmc_mcp_zero_offset_deg) > 1e-12):
            mediapipe_kp = self._apply_thumb_cmc_mcp_zero_offset(mediapipe_kp)
        if np.any(np.abs(self.finger_rotation_deg) > 1e-12):
            mediapipe_kp = self._apply_finger_rotations(mediapipe_kp)
        return mediapipe_kp

    def transform_native_keypoints(
        self,
        raw_keypoints: np.ndarray,
        frame_keypoints: np.ndarray | None = None,
    ) -> np.ndarray:
        """Transform a native MANUS 25-point skeleton into the L20 frame.

        This mirrors ``transform_keypoints`` exactly, including palm-frame
        registration and calibration rotations. The long fingers use their
        native five-point chains at 5/10/15/20.
        """
        values = np.asarray(raw_keypoints, dtype=np.float64)
        if values.shape != (25, 3):
            raise ValueError(f"expected native keypoints with shape (25, 3), got {values.shape}")
        native = apply_mediapipe_transformations(
            values, self.hand_side, frame_keypoints=frame_keypoints
        )
        if self.rotation_xyz:
            native = self._apply_rotation(native)
        if abs(self.palm_rotation_ccw_deg) > 1e-12:
            native = self._apply_palm_rotation(native)
        wrist = native[0].copy()
        native = wrist + (native - wrist) * self.mediapipe_scale
        if self.palm_width_scale != 1.0:
            native = self._apply_native_palm_width_scale(native)
        if self.palm_gap_scale is not None:
            native = self._apply_native_palm_gap_scale(native)
        if np.any(np.abs(self.thumb_wrist_cmc_rotation_deg) > 1e-12):
            native = self._apply_thumb_wrist_cmc_rotation(native)
        if abs(self.thumb_wrist_cmc_length_scale - 1.0) > 1e-12:
            native = self._apply_thumb_wrist_cmc_length_scale(native)
        if np.any(np.abs(self.thumb_cmc_mcp_zero_offset_deg) > 1e-12):
            native = self._apply_thumb_cmc_mcp_zero_offset(native)
        if np.any(np.abs(self.finger_rotation_deg) > 1e-12):
            native = self._apply_native_finger_rotations(native)
        return native

    def transform_native_rotations(
        self,
        raw_keypoints: np.ndarray,
        frame_rotations: np.ndarray,
        frame_keypoints: np.ndarray | None = None,
    ) -> np.ndarray:
        """Map MANUS fingertip frames through the Native-25 position transforms.

        ``raw_keypoints`` and ``frame_rotations`` must already use the same
        MANUS-to-L20 basis. Rotations are world-frame orientations, so each
        proper spatial rotation used by the point pipeline is premultiplied.
        Per-finger rotations and the thumb's CMC zero offsets are then applied
        to their corresponding frames independently.
        """
        from scipy.spatial.transform import Rotation

        points = np.asarray(raw_keypoints, dtype=np.float64)
        rotations = np.asarray(frame_rotations, dtype=np.float64)
        if points.shape != (25, 3) or not np.isfinite(points).all():
            raise ValueError("native rotation transform expects 25 finite keypoints")
        if rotations.shape != (5, 3, 3) or not np.isfinite(rotations).all():
            raise ValueError("native fingertip rotations must have shape (5, 3, 3)")

        hand_points = points if frame_keypoints is None else np.asarray(
            frame_keypoints, dtype=np.float64
        )
        if frame_keypoints is not None and (
            hand_points.shape != (3, 3) or not np.isfinite(hand_points).all()
        ):
            raise ValueError("frame_keypoints must contain three finite palm references")
        hand_frame = estimate_frame_from_hand_points(hand_points)
        operator2mano = (
            OPERATOR2MANO_LEFT
            if self.hand_side == "left"
            else OPERATOR2MANO_RIGHT
        )
        hand_rotation = operator2mano.T @ hand_frame.T
        transformed = np.einsum("ij,njk->nik", hand_rotation, rotations)

        global_angles = [
            self.rotation_xyz.get(axis, 0.0)
            for axis in ("x", "y", "z")
        ] if isinstance(self.rotation_xyz, dict) else self.rotation_xyz
        if np.any(np.abs(np.asarray(global_angles, dtype=np.float64)) > 1e-12):
            global_rotation = Rotation.from_euler(
                "xyz", global_angles, degrees=True
            ).as_matrix()
            transformed = np.einsum("ij,njk->nik", global_rotation, transformed)
        if abs(self.palm_rotation_ccw_deg) > 1e-12:
            palm_rotation = Rotation.from_euler(
                "x", self.palm_rotation_ccw_deg, degrees=True
            ).as_matrix()
            transformed = np.einsum("ij,njk->nik", palm_rotation, transformed)

        thumb_wrist_rotation = Rotation.from_euler(
            "xyz", self.thumb_wrist_cmc_rotation_deg, degrees=True
        ).as_matrix()
        thumb_zero_rotation = Rotation.from_euler(
            "xyz", self.thumb_cmc_mcp_zero_offset_deg, degrees=True
        ).as_matrix()
        output = transformed.copy()
        for finger_index, angle_deg in enumerate(self.finger_rotation_deg):
            finger_rotation = Rotation.from_euler(
                "x", float(angle_deg), degrees=True
            ).as_matrix()
            if finger_index == 0:
                output[finger_index] = (
                    finger_rotation
                    @ thumb_zero_rotation
                    @ thumb_wrist_rotation
                    @ transformed[finger_index]
                )
            else:
                output[finger_index] = finger_rotation @ transformed[finger_index]
        return output

    def _apply_native_palm_width_scale(self, keypoints: np.ndarray) -> np.ndarray:
        starts = (5, 10, 15, 20)
        mcp_points = keypoints[list(starts)]
        palm_center = np.mean(mcp_points, axis=0)
        spread_axis = keypoints[20] - keypoints[5]
        norm = np.linalg.norm(spread_axis)
        if norm <= 1e-8:
            return keypoints
        spread_axis /= norm
        scaled = keypoints.copy()
        for start in starts:
            offset = keypoints[start] - palm_center
            lateral = np.dot(offset, spread_axis) * spread_axis
            scaled_root = palm_center + lateral * self.palm_width_scale + (offset - lateral)
            scaled[start:start + 5] += scaled_root - keypoints[start]
        return scaled

    def _apply_native_palm_gap_scale(self, keypoints: np.ndarray) -> np.ndarray:
        starts = (5, 10, 15, 20)
        mcp_points = keypoints[list(starts)]
        spread_axis = keypoints[20] - keypoints[5]
        norm = np.linalg.norm(spread_axis)
        if norm <= 1e-8:
            return keypoints
        spread_axis /= norm
        center = np.mean(mcp_points, axis=0)
        coords = (mcp_points - center) @ spread_axis
        order = np.argsort(coords)
        sorted_coords = coords[order]
        gaps = np.diff(sorted_coords)
        if np.any(gaps <= 1e-8):
            return keypoints
        scaled_gaps = gaps * self.palm_gap_scale
        new_coords = np.empty_like(sorted_coords)
        new_coords[0] = 0.0
        new_coords[1:] = np.cumsum(scaled_gaps)
        new_coords -= np.mean(new_coords)
        scaled = keypoints.copy()
        for index, old, new in zip(np.asarray(starts)[order], sorted_coords, new_coords):
            scaled[index:index + 5] += (new - old) * spread_axis
        return scaled

    def _apply_native_finger_rotations(self, keypoints: np.ndarray) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        starts = (1, 5, 10, 15, 20)
        ends = (5, 10, 15, 20, 25)
        rotated = keypoints.copy()
        for start, end, angle_deg in zip(starts, ends, self.finger_rotation_deg):
            if abs(angle_deg) <= 1e-12:
                continue
            rot = Rotation.from_euler('x', float(angle_deg), degrees=True).as_matrix()
            root = keypoints[start].copy()
            rotated[start + 1:end] = (keypoints[start + 1:end] - root) @ rot.T + root
        return rotated

    def _apply_palm_rotation(self, keypoints: np.ndarray) -> np.ndarray:
        """Rotate the wrist-centered skeleton in the palm plane around +X."""
        from scipy.spatial.transform import Rotation

        rot = Rotation.from_euler(
            'x', self.palm_rotation_ccw_deg, degrees=True
        ).as_matrix()
        return keypoints @ rot.T

    @staticmethod
    def _parse_finger_rotation(value: object) -> np.ndarray:
        """Parse per-finger in-plane rotations in thumb..pinky order."""
        names = ('thumb', 'index', 'middle', 'ring', 'pinky')
        if value is None or value == {}:
            return np.zeros(5, dtype=np.float64)
        if isinstance(value, dict):
            angles = np.asarray([value.get(name, 0.0) for name in names], dtype=np.float64)
        else:
            angles = np.asarray(value, dtype=np.float64)
        if angles.shape != (5,):
            raise ValueError(
                "retarget.finger_rotation_deg must contain five values: "
                "thumb, index, middle, ring, pinky"
            )
        if not np.isfinite(angles).all():
            raise ValueError("retarget.finger_rotation_deg entries must be finite")
        return angles

    @staticmethod
    def _parse_rotation3(value: object, name: str) -> np.ndarray:
        return Retargeter._parse_vector3(value, name)

    @staticmethod
    def _parse_vector3(value: object, name: str) -> np.ndarray:
        axes = ("x", "y", "z")
        if value is None or value == {}:
            return np.zeros(3, dtype=np.float64)
        if isinstance(value, dict):
            values = np.asarray([value.get(axis, 0.0) for axis in axes], dtype=np.float64)
        else:
            values = np.asarray(value, dtype=np.float64)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError(f"{name} must contain three finite values: x, y, z")
        return values

    @staticmethod
    def _parse_long_target_offsets(value: object, name: str) -> np.ndarray:
        """Parse index/middle/ring/pinky target offsets in meters."""
        names = ("index", "middle", "ring", "pinky")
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
                f"{name} must contain four finite [x, y, z] values "
                "for index, middle, ring, and pinky"
            )
        return offsets

    def _apply_thumb_wrist_cmc_rotation(self, keypoints: np.ndarray) -> np.ndarray:
        """Rotate the whole thumb chain around the wrist, moving wrist->CMC angle."""
        from scipy.spatial.transform import Rotation

        adjusted = keypoints.copy()
        rot = Rotation.from_euler(
            "xyz", self.thumb_wrist_cmc_rotation_deg, degrees=True
        ).as_matrix()
        wrist = keypoints[0].copy()
        adjusted[1:5] = (keypoints[1:5] - wrist) @ rot.T + wrist
        return adjusted

    def _apply_thumb_wrist_cmc_length_scale(self, keypoints: np.ndarray) -> np.ndarray:
        """Move the whole thumb chain along wrist->CMC, preserving thumb shape."""
        adjusted = keypoints.copy()
        wrist = keypoints[0].copy()
        cmc = keypoints[1].copy()
        shift = (cmc - wrist) * (self.thumb_wrist_cmc_length_scale - 1.0)
        adjusted[1:5] = keypoints[1:5] + shift
        return adjusted

    def _apply_thumb_cmc_mcp_zero_offset(self, keypoints: np.ndarray) -> np.ndarray:
        """Apply a fixed zero-offset to the dynamic CMC->MCP thumb vector."""
        from scipy.spatial.transform import Rotation

        adjusted = keypoints.copy()
        cmc = keypoints[1].copy()
        rot = Rotation.from_euler(
            "xyz", self.thumb_cmc_mcp_zero_offset_deg, degrees=True
        ).as_matrix()
        adjusted[2:5] = (keypoints[2:5] - cmc) @ rot.T + cmc
        return adjusted

    def _apply_finger_rotations(self, keypoints: np.ndarray) -> np.ndarray:
        """Rotate each finger chain around its own MCP/CMC root in palm plane."""
        from scipy.spatial.transform import Rotation

        starts = (1, 5, 9, 13, 17)
        rotated = keypoints.copy()
        for start, angle_deg in zip(starts, self.finger_rotation_deg):
            if abs(angle_deg) <= 1e-12:
                continue
            rot = Rotation.from_euler('x', float(angle_deg), degrees=True).as_matrix()
            root = keypoints[start].copy()
            rotated[start + 1:start + 4] = (
                keypoints[start + 1:start + 4] - root
            ) @ rot.T + root
        return rotated

    @staticmethod
    def _parse_palm_gap_scale(value: object) -> Optional[np.ndarray]:
        """Return per-gap scales for index-middle/middle-ring/ring-pinky."""
        if value is None or value == {}:
            return None
        if isinstance(value, dict):
            names = ('index_middle', 'middle_ring', 'ring_pinky')
            scales = np.asarray([value.get(name, 1.0) for name in names], dtype=np.float64)
        else:
            scales = np.asarray(value, dtype=np.float64)
        if scales.shape != (3,):
            raise ValueError(
                "retarget.palm_gap_scale must contain three values: "
                "index_middle, middle_ring, ring_pinky"
            )
        if not np.isfinite(scales).all() or np.any(scales <= 0.0):
            raise ValueError("retarget.palm_gap_scale entries must be positive finite scalars")
        if np.allclose(scales, 1.0):
            return None
        return scales

    def _apply_palm_width_scale(self, keypoints: np.ndarray) -> np.ndarray:
        """Scale long-finger MCP spread while preserving each finger shape."""
        long_finger_starts = (5, 9, 13, 17)
        mcp_indices = np.asarray(long_finger_starts, dtype=np.int64)
        mcp_points = keypoints[mcp_indices]
        palm_center = np.mean(mcp_points, axis=0)
        spread_axis = keypoints[17] - keypoints[5]
        spread_norm = np.linalg.norm(spread_axis)
        if spread_norm <= 1e-8:
            return keypoints
        spread_axis = spread_axis / spread_norm

        scaled = keypoints.copy()
        for start in long_finger_starts:
            mcp_offset = keypoints[start] - palm_center
            lateral_offset = np.dot(mcp_offset, spread_axis) * spread_axis
            non_lateral_offset = mcp_offset - lateral_offset
            scaled_mcp = (
                palm_center
                + lateral_offset * self.palm_width_scale
                + non_lateral_offset
            )
            scaled[start:start + 4] += scaled_mcp - keypoints[start]
        return scaled

    def _apply_palm_gap_scale(self, keypoints: np.ndarray) -> np.ndarray:
        """Scale adjacent long-finger MCP gaps while preserving each finger shape."""
        long_finger_starts = (5, 9, 13, 17)
        mcp_indices = np.asarray(long_finger_starts, dtype=np.int64)
        mcp_points = keypoints[mcp_indices]
        spread_axis = keypoints[17] - keypoints[5]
        spread_norm = np.linalg.norm(spread_axis)
        if spread_norm <= 1e-8:
            return keypoints
        spread_axis = spread_axis / spread_norm

        center = np.mean(mcp_points, axis=0)
        coords = (mcp_points - center) @ spread_axis
        order = np.argsort(coords)
        sorted_coords = coords[order]
        sorted_starts = np.asarray(long_finger_starts, dtype=np.int64)[order]
        gaps = np.diff(sorted_coords)
        if np.any(gaps <= 1e-8):
            return keypoints
        scaled_gaps = gaps * self.palm_gap_scale
        new_sorted_coords = np.empty_like(sorted_coords)
        new_sorted_coords[0] = 0.0
        new_sorted_coords[1:] = np.cumsum(scaled_gaps)
        new_sorted_coords -= np.mean(new_sorted_coords)

        scaled = keypoints.copy()
        for start, old_coord, new_coord in zip(sorted_starts, sorted_coords, new_sorted_coords):
            shift = (new_coord - old_coord) * spread_axis
            scaled[start:start + 4] += shift
        return scaled

    def _apply_rotation(self, keypoints: np.ndarray) -> np.ndarray:
        """Apply rotation adjustment to keypoints.

        Uses extrinsic XYZ Euler angles (rotations around fixed axes).

        Args:
            keypoints: (21, 3) keypoints in wrist frame

        Returns:
            Rotated keypoints
        """
        from scipy.spatial.transform import Rotation

        x_deg = self.rotation_xyz.get('x', 0.0)
        y_deg = self.rotation_xyz.get('y', 0.0)
        z_deg = self.rotation_xyz.get('z', 0.0)

        if x_deg == 0 and y_deg == 0 and z_deg == 0:
            return keypoints

        rot = Rotation.from_euler('xyz', [x_deg, y_deg, z_deg], degrees=True)
        return keypoints @ rot.as_matrix().T

    def reset_filter(self):
        """Reset low-pass filter state."""
        self.lp_filter.reset()

    @staticmethod
    def _resolve_filter_groups(optimizer):
        """Return thumb/long-finger qpos groups when the optimizer exposes them."""
        thumb_indices = getattr(optimizer, "thumb_qpos_indices", None)
        long_indices = getattr(optimizer, "long_qpos_indices", None)
        if thumb_indices is not None and long_indices is not None:
            return np.asarray(thumb_indices, dtype=np.int64), np.asarray(
                long_indices, dtype=np.int64
            )

        finger_indices = getattr(optimizer, "_finger_qpos_indices", None)
        if finger_indices is None:
            return None
        thumb_indices = finger_indices.get("thumb")
        long_parts = [
            finger_indices.get(name)
            for name in ("index", "middle", "ring", "pinky")
            if finger_indices.get(name) is not None
        ]
        if thumb_indices is None or not long_parts:
            return None
        long_indices = np.concatenate(long_parts)
        if np.asarray(thumb_indices).size == 0 or long_indices.size == 0:
            return None
        return np.asarray(thumb_indices, dtype=np.int64), np.asarray(
            sorted(set(long_indices.tolist())), dtype=np.int64
        )

    def reset(self):
        """Reset all state (filter and optimizer)."""
        self.lp_filter.reset()
        if hasattr(self.optimizer, "reset"):
            self.optimizer.reset()
        else:
            self.optimizer.last_qpos = None

    @property
    def num_joints(self) -> int:
        """Number of joint angles."""
        return self.optimizer.num_joints


__all__ = ["Retargeter"]
