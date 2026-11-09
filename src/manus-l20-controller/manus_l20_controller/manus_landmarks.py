"""Strict MANUS raw-skeleton conversion for the L20 canonical 25-point layout.

MANUS raw node ids are not a stable skeleton contract.  The ROS message also
publishes semantic ``chain_type`` and ``joint_type`` fields, so this module
uses those fields and produces the canonical 25 points expected by the L20
retargeting path.
It has no ROS dependency and is deliberately suitable for recorded-bag tests.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


FINGER_CHAINS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
FINGER_SLOTS = {
    "Thumb": (1, 2, 3, 4),
    "Index": (5, 6, 7, 8),
    "Middle": (9, 10, 11, 12),
    "Ring": (13, 14, 15, 16),
    "Pinky": (17, 18, 19, 20),
}

# The generic 21-point companion follows MediaPipe's anatomy.  The thumb is intentionally
# different from the long fingers: its four slots are CMC/MCP/IP/TIP, while
# long-finger slots are MCP/PIP/DIP/TIP.  MANUS names the four thumb nodes
# MCP/PIP/DIP/TIP; they are assigned in order to the MediaPipe thumb slots.
MEDIAPIPE_21_JOINTS = {
    "Thumb": ("CMC", "MCP", "IP", "TIP"),
    "Index": ("MCP", "PIP", "DIP", "TIP"),
    "Middle": ("MCP", "PIP", "DIP", "TIP"),
    "Ring": ("MCP", "PIP", "DIP", "TIP"),
    "Pinky": ("MCP", "PIP", "DIP", "TIP"),
}

# L20's canonical 25-point contract: wrist followed by the calibrated thumb
# chain and the complete five-point long-finger chains. MANUS names the raw
# thumb nodes MCP/PIP/DIP/TIP, but the L20 mapping intentionally interprets
# those four positions as CMC/MCP/IP/TIP.
L20_25_JOINTS = {
    "Thumb": ("CMC", "MCP", "IP", "TIP"),
    "Index": ("MCP", "PIP", "IP", "DIP", "TIP"),
    "Middle": ("MCP", "PIP", "IP", "DIP", "TIP"),
    "Ring": ("MCP", "PIP", "IP", "DIP", "TIP"),
    "Pinky": ("MCP", "PIP", "IP", "DIP", "TIP"),
}
NATIVE_MANUS_JOINTS = {
    "Thumb": ("MCP", "PIP", "DIP", "TIP"),
    "Index": ("MCP", "PIP", "IP", "DIP", "TIP"),
    "Middle": ("MCP", "PIP", "IP", "DIP", "TIP"),
    "Ring": ("MCP", "PIP", "IP", "DIP", "TIP"),
    "Pinky": ("MCP", "PIP", "IP", "DIP", "TIP"),
}
L20_25_SLOTS = {}
_native_offset = 1
for _native_chain in FINGER_CHAINS:
    _native_count = len(NATIVE_MANUS_JOINTS[_native_chain])
    L20_25_SLOTS[_native_chain] = tuple(
        range(_native_offset, _native_offset + _native_count)
    )
    _native_offset += _native_count

# Keep the calibrated MANUS-to-L20 orientation as the default. The Retargeter
# subsequently estimates a palm frame and applies side-specific transforms.
TRANSFORMS = {
    "identity": np.eye(3, dtype=np.float64),
    "manus_to_l20": np.diag([1.0, -1.0, 1.0]),
    "manus_y_up_to_rh": np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
        dtype=np.float64,
    ),
}

_CHAIN_ALIASES = {chain.lower(): chain for chain in FINGER_CHAINS}
_CHAIN_ALIASES["hand"] = "Hand"
_JOINT_ALIASES = {joint.lower(): joint for joint in ("MCP", "PIP", "IP", "DIP", "TIP")}


def manus_raw_nodes_to_mediapipe(
    raw_nodes: Iterable[object],
    *,
    transform: str = "manus_to_l20",
) -> np.ndarray:
    """Build the generic 21-point companion for compatibility callers.

    The thumb slots are ``CMC, MCP, IP, TIP`` and receive MANUS's
    ``MCP, PIP, DIP, TIP`` nodes in order. Long-finger slots use the ordinary
    ``MCP, PIP, DIP, TIP`` contract. The active L20 runtime does not use this
    compatibility view; it uses ``manus_raw_nodes_to_l20_25``. Incomplete,
    duplicate, non-finite, or degenerate skeletons raise ``ValueError``;
    callers must drop that frame rather than sending invented zero points to
    the optimizer.
    """
    matrix = TRANSFORMS.get(transform)
    if matrix is None:
        raise ValueError(f"unknown MANUS coordinate transform: {transform!r}")

    chains: dict[str, dict[str, np.ndarray]] = {chain: {} for chain in FINGER_CHAINS}
    hand_root: np.ndarray | None = None
    for node in raw_nodes:
        chain = _canonical_chain(getattr(node, "chain_type", ""))
        joint = _canonical_joint(getattr(node, "joint_type", ""))
        position = _node_position(node)

        if chain == "Hand":
            if hand_root is None:
                hand_root = position
            continue
        if chain not in chains or joint is None:
            continue
        if joint in chains[chain]:
            raise ValueError(f"duplicate MANUS node for {chain}/{joint}")
        chains[chain][joint] = position

    landmarks = np.empty((21, 3), dtype=np.float64)
    for chain, slots in FINGER_SLOTS.items():
        chain_nodes = chains[chain]
        required = ("MCP", "PIP", "DIP", "TIP")
        missing = [joint for joint in required if joint not in chain_nodes]
        if missing:
            raise ValueError(
                f"MANUS raw_nodes missing {chain} joints required for MediaPipe "
                f"conversion: {missing}"
            )
        landmarks[list(slots)] = [chain_nodes[joint] for joint in required]

    # A MANUS Hand/root node is preferred. Some firmware profiles do not send
    # it, where the *native MCP* centroid is a deterministic wrist
    # approximation. The native MCP centroid is stable across finger motion.
    if hand_root is None:
        mcp_points = [chains[name].get("MCP") for name in FINGER_CHAINS[1:]]
        if any(point is None for point in mcp_points):
            raise ValueError(
                "MANUS Hand root is missing and native long-finger MCP nodes "
                "are unavailable for wrist fallback"
            )
        hand_root = np.mean(np.asarray(mcp_points, dtype=np.float64), axis=0)
    landmarks[0] = hand_root
    validate_mediapipe_landmarks(landmarks)
    return landmarks @ matrix.T


def manus_raw_nodes_to_l20_25(raw_nodes: Iterable[object]) -> np.ndarray:
    """Return the canonical L20 wrist + 25-point skeleton.

    The result is a ``(25, 3)`` array with this fixed semantic layout:

    ``wrist; thumb CMC/MCP/IP/TIP; index/middle/ring/pinky MCP/PIP/IP/DIP/TIP``.

    The thumb values come from MANUS's raw MCP/PIP/DIP/TIP nodes in that order;
    the first value is the established L20 CMC interpretation. The result is
    used by both the unified IK objective and the MuJoCo overlay.
    """
    chains: dict[str, dict[str, np.ndarray]] = {chain: {} for chain in FINGER_CHAINS}
    hand_root: np.ndarray | None = None
    for node in raw_nodes:
        chain = _canonical_chain(getattr(node, "chain_type", ""))
        joint = _canonical_joint(getattr(node, "joint_type", ""))
        position = _node_position(node)
        if chain == "Hand":
            if hand_root is None:
                hand_root = position
            continue
        if chain not in chains or joint is None:
            continue
        if joint in chains[chain]:
            raise ValueError(f"duplicate MANUS node for {chain}/{joint}")
        chains[chain][joint] = position

    landmarks = np.empty((25, 3), dtype=np.float64)
    for chain, slots in L20_25_SLOTS.items():
        chain_nodes = chains[chain]
        joints = NATIVE_MANUS_JOINTS[chain]
        missing = [joint for joint in joints if joint not in chain_nodes]
        if missing:
            raise ValueError(
                f"MANUS raw_nodes missing native {chain} joints: {missing}"
            )
        landmarks[list(slots)] = [chain_nodes[joint] for joint in joints]
    landmarks[0] = hand_root if hand_root is not None else np.mean(
        landmarks[[5, 10, 15, 20]], axis=0
    )
    validate_native_l20_landmarks(landmarks)
    return landmarks


def manus_raw_nodes_to_l20_tip_rotations(
    raw_nodes: Iterable[object],
    *,
    transform: str = "manus_to_l20",
) -> np.ndarray:
    """Return the five MANUS fingertip frames in the selected L20 basis.

    The order is thumb, index, middle, ring, and pinky. MANUS publishes each
    node orientation as an ``xyzw`` quaternion. The basis conversion can
    include a reflection, so orientations are converted by conjugation
    ``M @ R @ M.T`` rather than by multiplying a quaternion by the point
    transform.
    """
    matrix = TRANSFORMS.get(transform)
    if matrix is None:
        raise ValueError(f"unknown MANUS coordinate transform: {transform!r}")

    rotations: dict[str, np.ndarray] = {}
    for node in raw_nodes:
        chain = _canonical_chain(getattr(node, "chain_type", ""))
        joint = _canonical_joint(getattr(node, "joint_type", ""))
        if chain not in FINGER_CHAINS or joint != "TIP":
            continue
        if chain in rotations:
            raise ValueError(f"duplicate MANUS fingertip frame for {chain}")
        rotations[chain] = _node_orientation_matrix(node)

    missing = [chain for chain in FINGER_CHAINS if chain not in rotations]
    if missing:
        raise ValueError(f"MANUS raw_nodes missing fingertip frames: {missing}")

    return np.stack([
        matrix @ rotations[chain] @ matrix.T
        for chain in FINGER_CHAINS
    ])


# Compatibility alias for tools and recorded-bag tests that used the earlier
# descriptive name. The returned layout is now the canonical L20 25-point map.
manus_raw_nodes_to_native_manus = manus_raw_nodes_to_l20_25


def manus_raw_nodes_to_palm_frame_reference(
    raw_nodes: Iterable[object],
    *,
    transform: str = "manus_to_l20",
) -> np.ndarray:
    """Return stable MANUS palm-frame references in the L20 input frame.

    The returned points are ``[wrist, index MCP, middle MCP]``. They are kept
    separate from the 21-point thumb companion so palm-frame estimation always
    uses stable native MANUS MCP references.
    """
    matrix = TRANSFORMS.get(transform)
    if matrix is None:
        raise ValueError(f"unknown MANUS coordinate transform: {transform!r}")
    native = manus_raw_nodes_to_l20_25(raw_nodes)
    references = native[[0, 5, 10]].copy()
    references -= references[0:1]
    return references @ matrix.T


def validate_mediapipe_landmarks(
    landmarks: np.ndarray,
) -> None:
    """Raise ``ValueError`` unless landmarks are usable by the retargeter."""
    values = np.asarray(landmarks, dtype=np.float64)
    if values.shape != (21, 3):
        raise ValueError(f"expected MANUS landmarks with shape (21, 3), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("MANUS landmarks contain non-finite coordinates")

    # Four coincident points on one finger have previously resulted from a
    # partial MANUS stream.  Such a frame makes palm-frame estimation unstable.
    for chain, slots in FINGER_SLOTS.items():
        points = values[list(slots)]
        segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if np.any(segment_lengths <= 1e-7):
            raise ValueError(f"MANUS {chain} landmarks are degenerate")

    palm_width = np.linalg.norm(values[17] - values[5])
    if palm_width <= 1e-7:
        raise ValueError("MANUS palm landmarks are degenerate")


def validate_native_l20_landmarks(landmarks: np.ndarray) -> None:
    """Raise ``ValueError`` unless the canonical 25-point skeleton is usable."""
    values = np.asarray(landmarks, dtype=np.float64)
    if values.shape != (25, 3):
        raise ValueError(
            f"expected native L20 landmarks with shape (25, 3), got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise ValueError("native L20 landmarks contain non-finite coordinates")

    chains = ((1, 2, 3, 4), (5, 6, 7, 8, 9),
              (10, 11, 12, 13, 14), (15, 16, 17, 18, 19),
              (20, 21, 22, 23, 24))
    for chain_index, slots in enumerate(chains):
        segment_lengths = np.linalg.norm(np.diff(values[list(slots)], axis=0), axis=1)
        if np.any(segment_lengths <= 1e-7):
            raise ValueError(f"native L20 chain {chain_index} is degenerate")

    palm_width = np.linalg.norm(values[20] - values[5])
    if palm_width <= 1e-7:
        raise ValueError("native L20 palm landmarks are degenerate")


def _canonical_chain(value: object) -> str | None:
    return _CHAIN_ALIASES.get(str(value).strip().lower())


def _canonical_joint(value: object) -> str | None:
    return _JOINT_ALIASES.get(str(value).strip().lower())


def _node_position(node: object) -> np.ndarray:
    try:
        position = node.pose.position
        values = np.asarray([position.x, position.y, position.z], dtype=np.float64)
    except AttributeError as exc:
        raise ValueError("MANUS raw node does not contain pose.position") from exc
    if not np.isfinite(values).all():
        raise ValueError("MANUS raw node contains non-finite coordinates")
    return values


def _node_orientation_matrix(node: object) -> np.ndarray:
    """Convert a MANUS ROS quaternion to a normalized proper rotation matrix."""
    try:
        quaternion = node.pose.orientation
        x, y, z, w = np.asarray(
            [quaternion.x, quaternion.y, quaternion.z, quaternion.w],
            dtype=np.float64,
        )
    except AttributeError as exc:
        raise ValueError("MANUS raw node does not contain pose.orientation") from exc
    if not np.isfinite([x, y, z, w]).all():
        raise ValueError("MANUS raw node contains a non-finite orientation")
    norm = float(np.linalg.norm([x, y, z, w]))
    if norm <= 1e-8:
        raise ValueError("MANUS raw node contains a zero-length orientation")
    x, y, z, w = np.asarray([x, y, z, w], dtype=np.float64) / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
