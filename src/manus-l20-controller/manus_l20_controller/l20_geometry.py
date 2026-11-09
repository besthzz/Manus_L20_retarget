"""Geometry helpers for MANUS-to-L20 skeleton retargeting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


L20_25_LONG_FINGER_SLOTS = (
    (5, 6, 7, 8, 9),
    (10, 11, 12, 13, 14),
    (15, 16, 17, 18, 19),
    (20, 21, 22, 23, 24),
)

# The canonical L20 25-point contract uses the calibrated four-point thumb
# chain CMC/MCP/IP/TIP, followed by five points for every long finger.
NATIVE_L20_LONG_FINGER_SLOTS = L20_25_LONG_FINGER_SLOTS
NATIVE_PALM_REFERENCE_SLOTS = (0, 5, 10, 15, 20)


def scale_native_manus_long_fingers(
    keypoints: np.ndarray,
    target_chain_lengths: np.ndarray,
) -> np.ndarray:
    """Scale canonical L20 long-finger chains to target arc lengths.

    The input is the wrist-relative canonical L20 skeleton (25 points). Each
    long finger is scaled independently about the wrist using the sum of its
    bone lengths, not its current wrist-to-tip chord. This keeps segment
    lengths constant while the finger bends. The helper is display-only; it
    does not alter the target sent to the unified L20 IK objective.
    """
    values = np.asarray(keypoints, dtype=np.float64)
    targets = np.asarray(target_chain_lengths, dtype=np.float64)
    if values.shape != (25, 3):
        raise ValueError(f"expected canonical L20 keypoints with shape (25, 3), got {values.shape}")
    if targets.shape != (4,) or not np.isfinite(targets).all() or np.any(targets <= 0.0):
        raise ValueError("target chain lengths must contain four positive finite values")
    if not np.isfinite(values).all():
        raise ValueError("canonical L20 keypoints contain non-finite coordinates")

    scaled = values.copy()
    wrist = scaled[0].copy()
    for finger_index, slots in enumerate(L20_25_LONG_FINGER_SLOTS):
        points = np.vstack([wrist, scaled[np.asarray(slots, dtype=np.int64)]])
        current_length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if current_length <= 1e-8:
            continue
        scale = float(targets[finger_index] / current_length)
        indices = np.asarray(slots, dtype=np.int64)
        scaled[indices] = wrist + (scaled[indices] - wrist) * scale
    return scaled


@dataclass(frozen=True, slots=True)
class L20RetargetGeometry:
    """Neutral L20 geometry used to rebuild fixed-length finger chains."""

    neutral_keypoints: np.ndarray
    segment_lengths: np.ndarray
    segment_directions: np.ndarray
    # Native L20 long-finger geometry is optional for backwards compatibility
    # with callers that only use the legacy 21-point target path.
    native_neutral_keypoints: np.ndarray | None = None
    native_long_segment_lengths: np.ndarray | None = None
    native_long_segment_directions: np.ndarray | None = None
    # Cartesian bias applied to the thumb's downstream target points, in the
    # transformed L20 frame and meters. The CMC root remains anchored to L20.
    thumb_target_offset_m: np.ndarray | None = None
    # Per-long-finger Cartesian bias applied to each complete target chain.
    # Translating all five points keeps that target chain's segment lengths.
    long_finger_target_offset_m: np.ndarray | None = None

    @classmethod
    def from_retargeter(cls, retargeter: Any) -> "L20RetargetGeometry":
        """Extract neutral L20 chain geometry from a retargeter instance."""
        robot = retargeter.optimizer.robot
        optimizer_cfg = retargeter.config.get("optimizer", {})
        link_naming = optimizer_cfg.get("link_naming")
        if not isinstance(link_naming, dict):
            raise ValueError("retargeter config is missing optimizer.link_naming")
        neutral_qpos = np.zeros(robot.model.nq, dtype=np.float64)
        neutral_keypoints = _robot_keypoints_from_fk(robot, link_naming, neutral_qpos)
        segment_lengths, segment_directions = _l20_target_segment_geometry(robot, link_naming)
        native_link_naming = dict(link_naming)
        native_link_naming["flex_link_naming"] = optimizer_cfg.get("flex_link_naming", {})
        native_neutral_keypoints = _native_l20_keypoints_from_fk(
            robot, native_link_naming, neutral_qpos
        )
        native_lengths, native_directions = _native_l20_long_segment_geometry(
            native_neutral_keypoints
        )
        return cls(
            neutral_keypoints=neutral_keypoints,
            segment_lengths=segment_lengths,
            segment_directions=segment_directions,
            native_neutral_keypoints=native_neutral_keypoints,
            native_long_segment_lengths=native_lengths,
            native_long_segment_directions=native_directions,
            thumb_target_offset_m=np.asarray(
                getattr(retargeter, "thumb_target_offset_m", np.zeros(3)),
                dtype=np.float64,
            ).copy(),
            long_finger_target_offset_m=np.asarray(
                getattr(retargeter, "long_finger_target_offset_m", np.zeros((4, 3))),
                dtype=np.float64,
            ).copy(),
        )

    def full_hand_target_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Rebuild a standard 21-point hand with L20 segment lengths."""
        source = np.asarray(keypoints, dtype=np.float64)
        if source.shape != (21, 3):
            raise ValueError(f"expected keypoints with shape (21, 3), got {source.shape}")

        target = source.copy()
        for finger_index in range(5):
            start = 1 + 4 * finger_index
            target[start] = self.neutral_keypoints[start]
            target_previous = target[start].copy()
            for segment_index, (from_index, to_index) in enumerate(
                zip(range(start, start + 3), range(start + 1, start + 4)),
                start=1,
            ):
                direction = _direction_or_fallback(
                    source[to_index] - source[from_index],
                    self.segment_directions[finger_index, segment_index],
                )
                target_previous = target_previous + (
                    direction * self.segment_lengths[finger_index, segment_index]
                )
                target[to_index] = target_previous
        return target

    def native_25_target_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Rebuild a fixed-length canonical L20 25-point target.

        ``keypoints`` must use the canonical layout: wrist, thumb
        CMC/MCP/IP/TIP, then five points for each long finger. The long-finger root
        (MANUS MCP -> L20 ``metacarpals``) is anchored at the neutral L20
        position.  The four remaining segment directions come directly from
        MANUS MCP->PIP, PIP->IP, IP->DIP, and DIP->TIP, while every segment
        length comes from the L20 URDF.  This gives a one-to-one point
        topology without allowing MANUS bone lengths to change the L20 model.

        Before rebuilding the long fingers, the MANUS wrist and four long-
        finger MCPs are fitted to the neutral L20 wrist/metacarpals using one
        rigid similarity transform (translation, proper rotation, and one
        uniform scale). This puts the complete long-finger coordinate space in
        the L20 palm frame; independently normalizing each segment would only
        fix bone lengths and would leave the palm scale/orientation mismatch.

        The thumb uses the established four-point geometry and is
        intentionally excluded from long-finger palm registration.
        """
        source = np.asarray(keypoints, dtype=np.float64)
        if source.shape != (25, 3):
            raise ValueError(f"expected native keypoints with shape (25, 3), got {source.shape}")
        if not np.isfinite(source).all():
            raise ValueError("native keypoints contain non-finite coordinates")
        if (
            self.native_neutral_keypoints is None
            or self.native_long_segment_lengths is None
            or self.native_long_segment_directions is None
        ):
            raise ValueError(
                "native L20 geometry is unavailable; construct via "
                "L20RetargetGeometry.from_retargeter()"
            )
        neutral = np.asarray(self.native_neutral_keypoints, dtype=np.float64)
        lengths = np.asarray(self.native_long_segment_lengths, dtype=np.float64)
        fallback = np.asarray(self.native_long_segment_directions, dtype=np.float64)
        if neutral.shape != (25, 3) or lengths.shape != (4, 5) or fallback.shape != (4, 5, 3):
            raise ValueError("invalid native L20 geometry shapes")

        # Keep the wrist and thumb compatible with the established 21-point
        # target builder.  The native thumb occupies the same slots 1..4.
        target = source.copy()
        target[0] = source[0]
        target[1:5] = self._fixed_chain_target(
            source[0:5], neutral[0:5], self.segment_lengths[0], self.segment_directions[0]
        )[1:5]
        if self.thumb_target_offset_m is not None:
            thumb_offset = np.asarray(self.thumb_target_offset_m, dtype=np.float64)
            if thumb_offset.shape != (3,) or not np.isfinite(thumb_offset).all():
                raise ValueError("thumb_target_offset_m must contain three finite values")
            # Keep CMC fixed. A common translation of all four points would be
            # removed by full_hand_origin=mcp and would only affect the overlay.
            target[2:5] += thumb_offset

        long_offset = None
        if self.long_finger_target_offset_m is not None:
            long_offset = np.asarray(self.long_finger_target_offset_m, dtype=np.float64)
            if long_offset.shape != (4, 3) or not np.isfinite(long_offset).all():
                raise ValueError(
                    "long_finger_target_offset_m must have shape (4, 3) "
                    "with finite values"
                )

        # Register all four long-finger chains in one palm-space transform.
        # Do this after the thumb source has been copied so the thumb path is
        # byte-for-byte unchanged by native-25 palm registration.
        registered = _register_native_long_fingers_to_l20_palm(source, neutral)
        for finger_index, slots in enumerate(NATIVE_L20_LONG_FINGER_SLOTS):
            root = slots[0]
            target[root] = neutral[root]
            previous = target[root].copy()
            for segment_index, (from_slot, to_slot) in enumerate(
                zip(slots[:-1], slots[1:]), start=1
            ):
                direction = _direction_or_fallback(
                    registered[to_slot] - registered[from_slot],
                    fallback[finger_index, segment_index],
                )
                previous = previous + direction * lengths[finger_index, segment_index]
                target[to_slot] = previous
            if long_offset is not None:
                # Translate the complete target chain. This is a position
                # offset, not a change to any target bone length.
                target[np.asarray(slots, dtype=np.int64)] += long_offset[finger_index]
        return target

    def native25_target_frame_rotations(
        self,
        source_keypoints: np.ndarray,
        frame_rotations: np.ndarray,
    ) -> np.ndarray:
        """Apply the long-finger palm registration to five source frames.

        The thumb remains in its calibrated CMC frame. The four long-finger
        frames receive the same proper rotation as their point chains during
        Native-25 palm registration; translation and uniform scale do not
        change orientation.
        """
        source = np.asarray(source_keypoints, dtype=np.float64)
        rotations = np.asarray(frame_rotations, dtype=np.float64)
        if source.shape != (25, 3) or not np.isfinite(source).all():
            raise ValueError("palm frame registration expects 25 finite source points")
        if rotations.shape != (5, 3, 3) or not np.isfinite(rotations).all():
            raise ValueError("Native-25 frame rotations must have shape (5, 3, 3)")
        if self.native_neutral_keypoints is None:
            raise ValueError("native L20 palm registration geometry is unavailable")

        registered = rotations.copy()
        row_rotation, _ = _native_palm_registration_components(
            source, np.asarray(self.native_neutral_keypoints, dtype=np.float64)
        )
        # Point registration is ``row_points @ row_rotation``. In column
        # convention, frame axes therefore receive its transpose.
        column_rotation = row_rotation.T
        registered[1:] = np.einsum("ij,njk->nik", column_rotation, rotations[1:])
        return registered

    def _fixed_chain_target(
        self,
        source: np.ndarray,
        neutral: np.ndarray,
        lengths: np.ndarray,
        fallback: np.ndarray,
    ) -> np.ndarray:
        """Build the existing four-point fixed-length chain for the thumb."""
        result = np.asarray(source, dtype=np.float64).copy()
        result[0] = source[0]
        result[1] = neutral[1]
        previous = result[1].copy()
        for segment_index, (from_index, to_index) in enumerate(
            zip(range(1, 4), range(2, 5)), start=1
        ):
            direction = _direction_or_fallback(
                source[to_index] - source[from_index], fallback[segment_index]
            )
            previous = previous + direction * lengths[segment_index]
            result[to_index] = previous
        return result


def _l20_target_segment_geometry(
    robot: Any,
    link_naming: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return neutral L20 segment lengths and directions for every finger."""
    neutral_keypoints = _robot_keypoints_from_fk(robot, link_naming, np.zeros(robot.model.nq, dtype=np.float64))
    lengths = np.empty((5, 4), dtype=np.float64)
    directions = np.empty((5, 4, 3), dtype=np.float64)
    for finger_index in range(5):
        start = 1 + 4 * finger_index
        chain_indices = (0, start, start + 1, start + 2, start + 3)
        for segment_index, (from_index, to_index) in enumerate(
            zip(chain_indices[:-1], chain_indices[1:])
        ):
            vector = neutral_keypoints[to_index] - neutral_keypoints[from_index]
            length = float(np.linalg.norm(vector))
            if length <= 1e-8:
                raise ValueError(
                    "L20 target segment length is degenerate: "
                    f"finger={finger_index}, segment={segment_index}"
                )
            lengths[finger_index, segment_index] = length
            directions[finger_index, segment_index] = vector / length
    return lengths, directions


def _native_l20_long_segment_geometry(
    native_keypoints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return fixed lengths/directions for the four native long-finger chains.

    ``native_keypoints`` is the 25-point L20 FK layout.  The first segment
    (wrist -> metacarpals) is retained for diagnostics; the target builder
    anchors metacarpals and uses segments 1..4 to follow MANUS directions.
    """
    points = np.asarray(native_keypoints, dtype=np.float64)
    if points.shape != (25, 3):
        raise ValueError(f"expected native L20 keypoints with shape (25, 3), got {points.shape}")
    lengths = np.empty((4, 5), dtype=np.float64)
    directions = np.empty((4, 5, 3), dtype=np.float64)
    for finger_index, slots in enumerate(NATIVE_L20_LONG_FINGER_SLOTS):
        chain = np.concatenate(([0], np.asarray(slots, dtype=np.int64)))
        for segment_index, (from_index, to_index) in enumerate(
            zip(chain[:-1], chain[1:])
        ):
            vector = points[to_index] - points[from_index]
            length = float(np.linalg.norm(vector))
            if length <= 1e-8:
                raise ValueError(
                    "L20 native target segment length is degenerate: "
                    f"finger={finger_index}, segment={segment_index}"
                )
            lengths[finger_index, segment_index] = length
            directions[finger_index, segment_index] = vector / length
    return lengths, directions


def _register_native_long_fingers_to_l20_palm(
    source: np.ndarray,
    neutral: np.ndarray,
) -> np.ndarray:
    """Map a native MANUS palm into the neutral L20 palm coordinate space.

    The five references are wrist plus the four long-finger MCPs. A single
    Umeyama-style proper similarity fit is used for all four fingers, so their
    relative spread, palm orientation, and scale stay coherent while the
    downstream builder replaces only the individual L20 bone lengths. The
    result keeps the source array's wrist/thumb untouched and transforms only
    the four long-finger chains.
    """
    values = np.asarray(source, dtype=np.float64)
    l20 = np.asarray(neutral, dtype=np.float64)
    if values.shape != (25, 3) or l20.shape != (25, 3):
        raise ValueError("native palm registration expects two arrays with shape (25, 3)")
    if not np.isfinite(values).all() or not np.isfinite(l20).all():
        raise ValueError("native palm registration received non-finite keypoints")

    row_rotation, scale = _native_palm_registration_components(values, l20)
    if scale <= 1e-12:
        return values.copy()

    refs = np.asarray(NATIVE_PALM_REFERENCE_SLOTS, dtype=np.int64)
    source_refs = values[refs]
    target_refs = l20[refs]
    source_center = np.mean(source_refs, axis=0)
    target_center = np.mean(target_refs, axis=0)

    registered = values.copy()
    long_slots = np.asarray(L20_25_LONG_FINGER_SLOTS, dtype=np.int64).reshape(-1)
    registered[long_slots] = (
        (values[long_slots] - source_center) @ row_rotation * scale + target_center
    )
    return registered


def _native_palm_registration_components(
    source: np.ndarray,
    neutral: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return the proper row-vector palm rotation and uniform fit scale."""
    refs = np.asarray(NATIVE_PALM_REFERENCE_SLOTS, dtype=np.int64)
    source_refs = source[refs]
    target_refs = neutral[refs]
    source_centered = source_refs - np.mean(source_refs, axis=0)
    target_centered = target_refs - np.mean(target_refs, axis=0)
    source_energy = float(np.sum(source_centered ** 2))
    if source_energy <= 1e-12:
        # A collapsed palm cannot define a similarity frame.
        return np.eye(3, dtype=np.float64), 0.0

    covariance = source_centered.T @ target_centered
    left, singular_values, right_transpose = np.linalg.svd(covariance)
    row_rotation = left @ right_transpose
    if np.linalg.det(row_rotation) < 0.0:
        left[:, -1] *= -1.0
        singular_values[-1] *= -1.0
        row_rotation = left @ right_transpose
    scale = float(np.sum(singular_values) / source_energy)
    if not np.isfinite(scale) or scale <= 1e-12:
        return np.eye(3, dtype=np.float64), 0.0
    return row_rotation, scale


def native_l20_keypoints_from_fk(
    robot: Any,
    link_naming: dict[str, Any],
    qpos: np.ndarray,
) -> np.ndarray:
    """Return L20 FK in the native 25-point MANUS/L20 layout.

    Long fingers use ``metacarpals, proximal, middle, distal, tip``.  The
    ``flex_link_naming.dip`` role resolves the mechanically mimicked distal
    link, so the returned point is the actual L20 FK point rather than an
    independently invented DOF.
    """
    return _native_l20_keypoints_from_fk(robot, link_naming, qpos)


def robot_keypoints_from_fk(
    robot: Any,
    link_naming: dict[str, Any],
    qpos: np.ndarray,
) -> np.ndarray:
    """Return L20 FK landmarks in the standard 21-point layout."""
    return _robot_keypoints_from_fk(robot, link_naming, qpos)


def _robot_keypoints_from_fk(
    robot: Any,
    link_naming: dict[str, Any],
    qpos: np.ndarray,
) -> np.ndarray:
    """Return robot FK landmarks in the standard 21-point layout."""
    values = np.asarray(qpos, dtype=np.float64)
    robot.compute_forward_kinematics(values)
    prefix = str(link_naming.get("prefix", ""))
    fingers = list(link_naming.get("fingers", []))
    if len(fingers) != 5:
        raise ValueError("retargeter link_naming must define five fingers")

    points = np.empty((21, 3), dtype=np.float64)
    points[0] = _link_pose(robot, prefix + str(link_naming["palm"]))
    for finger_index, finger in enumerate(fingers):
        start = 1 + 4 * finger_index
        for point_offset, role in enumerate(("link1", "pip", "dip", "tip")):
            link_name = prefix + _link_name_for_role(link_naming, role, finger_index, str(finger))
            points[start + point_offset] = _link_pose(robot, link_name)
    return points


def _native_l20_keypoints_from_fk(
    robot: Any,
    link_naming: dict[str, Any],
    qpos: np.ndarray,
) -> np.ndarray:
    """Resolve L20 links into a 25-point native layout."""
    values = np.asarray(qpos, dtype=np.float64)
    robot.compute_forward_kinematics(values)
    prefix = str(link_naming.get("prefix", ""))
    fingers = list(link_naming.get("fingers", []))
    if len(fingers) != 5:
        raise ValueError("retargeter link_naming must define five fingers")

    points = np.empty((25, 3), dtype=np.float64)
    points[0] = _link_pose(robot, prefix + str(link_naming["palm"]))
    for finger_index, finger in enumerate(fingers):
        if finger_index == 0:
            start = 1
            for point_offset, role in enumerate(("link1", "pip", "dip", "tip")):
                link_name = prefix + _link_name_for_role(
                    link_naming, role, finger_index, str(finger)
                )
                points[start + point_offset] = _link_pose(robot, link_name)
            continue

        slots = NATIVE_L20_LONG_FINGER_SLOTS[finger_index - 1]
        roles = ("link1", "pip", "dip", "native_distal", "tip")
        for point_offset, role in enumerate(roles):
            if role == "native_distal":
                flex_naming = link_naming.get("flex_link_naming", {})
                value = flex_naming.get("dip")
                if value is None:
                    raise ValueError(
                        "optimizer.link_naming.flex_link_naming.dip is required "
                        "for native 25-point L20 FK"
                    )
                link_name = prefix + _link_name_from_value(
                    value, finger_index, str(finger)
                )
            else:
                link_name = prefix + _link_name_for_role(
                    link_naming, role, finger_index, str(finger)
                )
            points[slots[point_offset]] = _link_pose(robot, link_name)
    return points


def _link_pose(robot: Any, link_name: str) -> np.ndarray:
    """Resolve a link name and return its world position."""
    try:
        link_index = robot.get_link_index(link_name)
    except Exception as exc:
        raise ValueError(f"unknown L20 link: {link_name}") from exc
    return np.asarray(robot.get_link_pose(link_index)[:3, 3], dtype=np.float64)


def _link_name_for_role(
    link_naming: dict[str, Any],
    role: str,
    finger_index: int,
    finger: str,
) -> str:
    return _link_name_from_value(link_naming[role], finger_index, finger)


def _link_name_from_value(value: Any, finger_index: int, finger: str) -> str:
    """Resolve a scalar/list link-name template from a naming block."""
    if isinstance(value, (list, tuple)):
        value = value[finger_index]
    return str(value).format(finger=finger)


def _direction_or_fallback(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > 1e-8:
        return vector / norm
    fallback_norm = float(np.linalg.norm(fallback))
    if fallback_norm <= 1e-8:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    return fallback / fallback_norm
