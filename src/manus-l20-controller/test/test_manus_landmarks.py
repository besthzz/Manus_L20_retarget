from types import SimpleNamespace

import numpy as np
import pytest

from manus_l20_controller.manus_landmarks import (
    L20_25_JOINTS,
    MEDIAPIPE_21_JOINTS,
    manus_raw_nodes_to_mediapipe,
    manus_raw_nodes_to_l20_25,
    manus_raw_nodes_to_palm_frame_reference,
)


def _node(chain, joint, xyz):
    point = SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2])
    return SimpleNamespace(
        chain_type=chain,
        joint_type=joint,
        pose=SimpleNamespace(position=point),
    )


def _complete_nodes(with_hand_root=True):
    nodes = []
    if with_hand_root:
        nodes.append(_node("Hand", "Wrist", (0.0, 0.0, 0.0)))
    for finger_index, finger in enumerate(("Thumb", "Index", "Middle", "Ring", "Pinky")):
        x = 0.02 * finger_index
        nodes.extend([
            _node(finger, "MCP", (x, 0.00, 0.00)),
            _node(finger, "PIP", (x, 0.02, 0.00)),
            _node(finger, "IP", (x, 0.04, 0.00)),
            _node(finger, "DIP", (x, 0.05, 0.00)),
            _node(finger, "TIP", (x, 0.07, 0.00)),
        ])
    return nodes


def test_semantic_mapping_ignores_raw_node_order_and_uses_dip():
    nodes = list(reversed(_complete_nodes()))
    landmarks = manus_raw_nodes_to_mediapipe(nodes, transform="identity")
    assert landmarks.shape == (21, 3)
    np.testing.assert_allclose(landmarks[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(landmarks[7], [0.02, 0.05, 0.0])
    np.testing.assert_allclose(landmarks[8], [0.02, 0.07, 0.0])


def test_native_25_keeps_standard_21_companion_for_thumb_pipeline():
    landmarks = manus_raw_nodes_to_mediapipe(_complete_nodes(), transform="identity")
    assert MEDIAPIPE_21_JOINTS["Thumb"] == ("CMC", "MCP", "IP", "TIP")
    assert MEDIAPIPE_21_JOINTS["Index"] == ("MCP", "PIP", "DIP", "TIP")
    # Native five-point long-finger data is supplied through the separate
    # 25-point contract. The accompanying 21-point array remains conventional
    # so it cannot alter the calibrated thumb optimizer semantics.
    np.testing.assert_allclose(landmarks[5], [0.02, 0.00, 0.0])
    np.testing.assert_allclose(landmarks[6], [0.02, 0.02, 0.0])
    np.testing.assert_allclose(landmarks[7], [0.02, 0.05, 0.0])
    np.testing.assert_allclose(landmarks[8], [0.02, 0.07, 0.0])


def test_l20_25_uses_the_single_canonical_contract():
    landmarks = manus_raw_nodes_to_l20_25(_complete_nodes())
    assert landmarks.shape == (25, 3)
    assert L20_25_JOINTS["Thumb"] == ("CMC", "MCP", "IP", "TIP")
    assert L20_25_JOINTS["Index"] == ("MCP", "PIP", "IP", "DIP", "TIP")
    # The raw MANUS thumb MCP/PIP/DIP/TIP values populate the canonical
    # CMC/MCP/IP/TIP slots; index keeps both IP and DIP.
    np.testing.assert_allclose(landmarks[1], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(landmarks[2], [0.0, 0.02, 0.0])
    np.testing.assert_allclose(landmarks[3], [0.0, 0.05, 0.0])
    np.testing.assert_allclose(landmarks[4], [0.0, 0.07, 0.0])
    np.testing.assert_allclose(landmarks[7], [0.02, 0.04, 0.0])
    np.testing.assert_allclose(landmarks[8], [0.02, 0.05, 0.0])
    np.testing.assert_allclose(landmarks[9], [0.02, 0.07, 0.0])


def test_palm_frame_reference_uses_native_mcp_not_layout_slots():
    references = manus_raw_nodes_to_palm_frame_reference(
        _complete_nodes(), transform="identity"
    )
    assert references.shape == (3, 3)
    np.testing.assert_allclose(references[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(references[1], [0.02, 0.0, 0.0])
    np.testing.assert_allclose(references[2], [0.04, 0.0, 0.0])


def test_missing_joint_is_rejected_instead_of_zero_filling():
    nodes = [node for node in _complete_nodes() if not (
        node.chain_type == "Ring" and node.joint_type == "DIP"
    )]
    with pytest.raises(ValueError, match="Ring joints"):
        manus_raw_nodes_to_mediapipe(nodes, transform="identity")


def test_duplicate_joint_is_rejected():
    nodes = _complete_nodes() + [_node("Index", "MCP", (0.02, 0.0, 0.0))]
    with pytest.raises(ValueError, match="duplicate MANUS node for Index/MCP"):
        manus_raw_nodes_to_mediapipe(nodes, transform="identity")


def test_non_finite_joint_is_rejected():
    nodes = _complete_nodes()
    for node in nodes:
        if node.chain_type == "Index" and node.joint_type == "MCP":
            node.pose.position.z = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        manus_raw_nodes_to_mediapipe(nodes, transform="identity")


def test_degenerate_finger_is_rejected():
    nodes = _complete_nodes()
    for node in nodes:
        if node.chain_type == "Index" and node.joint_type == "PIP":
            node.pose.position.y = 0.0
    with pytest.raises(ValueError, match="Index landmarks are degenerate"):
        manus_raw_nodes_to_mediapipe(nodes, transform="identity")


def test_missing_hand_root_uses_mcp_centroid():
    landmarks = manus_raw_nodes_to_mediapipe(
        _complete_nodes(with_hand_root=False), transform="identity"
    )
    np.testing.assert_allclose(landmarks[0], [0.05, 0.0, 0.0])
