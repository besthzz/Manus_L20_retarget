import numpy as np

from manus_l20_controller.l20_geometry import (
    L20RetargetGeometry,
    _register_native_long_fingers_to_l20_palm,
    _native_l20_long_segment_geometry,
    native_l20_keypoints_from_fk,
    scale_native_manus_long_fingers,
)


def test_full_hand_target_rebuilds_l20_length_finger_chains():
    neutral = np.zeros((21, 3), dtype=np.float64)
    segment_lengths = np.ones((5, 4), dtype=np.float64)
    segment_directions = np.zeros((5, 4, 3), dtype=np.float64)
    segment_directions[:, :, 1] = 1.0

    # Give each L20 root a stable neutral anchor.
    for finger_index in range(5):
        neutral[1 + 4 * finger_index] = [float(finger_index), 0.0, 0.0]

    geometry = L20RetargetGeometry(
        neutral_keypoints=neutral,
        segment_lengths=segment_lengths,
        segment_directions=segment_directions,
    )

    source = np.zeros((21, 3), dtype=np.float64)
    for finger_index in range(5):
        start = 1 + 4 * finger_index
        source[start] = [float(finger_index), 0.0, 0.0]
        source[start + 1] = [float(finger_index), 2.0, 0.0]
        source[start + 2] = [float(finger_index), 2.0, 3.0]
        source[start + 3] = [float(finger_index), 5.0, 3.0]

    target = geometry.full_hand_target_keypoints(source)

    for finger_index in range(5):
        start = 1 + 4 * finger_index
        np.testing.assert_allclose(target[start], neutral[start])
        np.testing.assert_allclose(target[start + 1], neutral[start] + [0.0, 1.0, 0.0])
        np.testing.assert_allclose(target[start + 2], neutral[start] + [0.0, 1.0, 1.0])
        np.testing.assert_allclose(target[start + 3], neutral[start] + [0.0, 2.0, 1.0])


def test_full_hand_target_uses_neutral_fallback_for_degenerate_segment():
    neutral = np.zeros((21, 3), dtype=np.float64)
    neutral[5] = [2.0, 0.0, 0.0]
    segment_lengths = np.ones((5, 4), dtype=np.float64)
    segment_directions = np.zeros((5, 4, 3), dtype=np.float64)
    segment_directions[:, :, 2] = 1.0
    geometry = L20RetargetGeometry(
        neutral_keypoints=neutral,
        segment_lengths=segment_lengths,
        segment_directions=segment_directions,
    )

    source = np.zeros((21, 3), dtype=np.float64)
    source[5] = [10.0, 0.0, 0.0]
    source[6] = source[5]
    source[7] = [10.0, 0.0, 2.0]
    source[8] = [10.0, 0.0, 4.0]

    target = geometry.full_hand_target_keypoints(source)

    np.testing.assert_allclose(target[5], neutral[5])
    np.testing.assert_allclose(target[6], neutral[5] + [0.0, 0.0, 1.0])


def test_native_manus_long_fingers_scale_independently_about_wrist():
    native = np.zeros((25, 3), dtype=np.float64)
    for finger_index, slots in enumerate(((5, 6, 7, 8, 9), (10, 11, 12, 13, 14),
                                           (15, 16, 17, 18, 19), (20, 21, 22, 23, 24))):
        for point_index, slot in enumerate(slots, start=1):
            native[slot] = [float(finger_index), 0.0, float(point_index)]

    target_lengths = np.asarray([2.0, 3.0, 4.0, 5.0])
    scaled = scale_native_manus_long_fingers(native, target_lengths)

    for finger_index, slots in enumerate(((5, 6, 7, 8, 9), (10, 11, 12, 13, 14),
                                           (15, 16, 17, 18, 19), (20, 21, 22, 23, 24))):
        scaled_points = np.vstack([scaled[0], scaled[list(slots)]])
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(scaled_points, axis=0), axis=1).sum(),
            target_lengths[finger_index],
        )
        native_points = np.vstack([native[0], native[list(slots)]])
        scale_factor = target_lengths[finger_index] / np.linalg.norm(
            np.diff(native_points, axis=0), axis=1
        ).sum()
        np.testing.assert_allclose(
            scaled[slots[1]] - scaled[0],
            (native[slots[1]] - native[0]) * scale_factor,
        )


def test_native_25_target_matches_each_manus_long_segment_with_l20_lengths():
    neutral = np.zeros((25, 3), dtype=np.float64)
    # Neutral L20 chains are straight along +Z, with a distinct length for
    # every segment so an index mix-up is observable in this test.
    native_lengths = np.asarray(
        [[0.5, 1.0, 1.1, 1.2, 1.3],
         [0.6, 1.4, 1.5, 1.6, 1.7],
         [0.7, 1.8, 1.9, 2.0, 2.1],
         [0.8, 2.2, 2.3, 2.4, 2.5]],
        dtype=np.float64,
    )
    native_directions = np.zeros((4, 5, 3), dtype=np.float64)
    native_directions[:, :, 2] = 1.0
    for finger_index, slots in enumerate(((5, 6, 7, 8, 9), (10, 11, 12, 13, 14),
                                           (15, 16, 17, 18, 19), (20, 21, 22, 23, 24))):
        neutral[slots[0]] = [float(finger_index + 1), 0.0, 0.0]
        for offset, slot in enumerate(slots[1:], start=1):
            neutral[slot] = neutral[slots[0]] + [0.0, 0.0, native_lengths[finger_index, 1:offset + 1].sum()]

    # Use different MANUS directions for each corresponding segment.  The
    # generated target must keep those directions while adopting L20 lengths.
    source = neutral.copy()
    source[0] = 0.0
    for finger_index, slots in enumerate(((5, 6, 7, 8, 9), (10, 11, 12, 13, 14),
                                           (15, 16, 17, 18, 19), (20, 21, 22, 23, 24))):
        direction = np.asarray([1.0, float(finger_index + 1), 1.0], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        point = source[slots[0]].copy()
        for slot in slots[1:]:
            point = point + direction
            source[slot] = point

    thumb_lengths = np.ones((5, 4), dtype=np.float64)
    thumb_fallback = np.zeros((5, 4, 3), dtype=np.float64)
    thumb_fallback[:, :, 2] = 1.0
    geometry = L20RetargetGeometry(
        neutral_keypoints=neutral[:21].copy(),
        segment_lengths=thumb_lengths,
        segment_directions=thumb_fallback,
        native_neutral_keypoints=neutral,
        native_long_segment_lengths=native_lengths,
        native_long_segment_directions=native_directions,
    )
    target = geometry.native_25_target_keypoints(source)

    for finger_index, slots in enumerate(((5, 6, 7, 8, 9), (10, 11, 12, 13, 14),
                                           (15, 16, 17, 18, 19), (20, 21, 22, 23, 24))):
        actual = np.linalg.norm(np.diff(target[list(slots)], axis=0), axis=1)
        np.testing.assert_allclose(actual, native_lengths[finger_index, 1:])
        for from_slot, to_slot in zip(slots[:-1], slots[1:]):
            source_direction = source[to_slot] - source[from_slot]
            source_direction /= np.linalg.norm(source_direction)
            target_direction = target[to_slot] - target[from_slot]
            target_direction /= np.linalg.norm(target_direction)
            np.testing.assert_allclose(target_direction, source_direction)


def test_native_long_segment_geometry_reads_wrist_to_tip_chain():
    native = np.zeros((25, 3), dtype=np.float64)
    for finger_index, slots in enumerate(((5, 6, 7, 8, 9), (10, 11, 12, 13, 14),
                                           (15, 16, 17, 18, 19), (20, 21, 22, 23, 24))):
        for offset, slot in enumerate(slots, start=1):
            native[slot] = [float(finger_index), 0.0, float(offset)]
    lengths, directions = _native_l20_long_segment_geometry(native)
    np.testing.assert_allclose(lengths[:, 0], np.sqrt(1.0 + np.arange(4, dtype=np.float64) ** 2))
    np.testing.assert_allclose(lengths[:, 1:], 1.0)
    np.testing.assert_allclose(directions[:, 1:, 2], 1.0)


def test_native_thumb_target_offset_moves_downstream_points_only():
    neutral = np.zeros((25, 3), dtype=np.float64)
    native_lengths = np.ones((4, 5), dtype=np.float64)
    native_directions = np.zeros((4, 5, 3), dtype=np.float64)
    native_directions[:, :, 2] = 1.0
    geometry = L20RetargetGeometry(
        neutral_keypoints=np.zeros((21, 3), dtype=np.float64),
        segment_lengths=np.ones((5, 4), dtype=np.float64),
        segment_directions=np.zeros((5, 4, 3), dtype=np.float64),
        native_neutral_keypoints=neutral,
        native_long_segment_lengths=native_lengths,
        native_long_segment_directions=native_directions,
        thumb_target_offset_m=np.asarray([0.0, 0.0, -0.01]),
    )
    source = np.zeros((25, 3), dtype=np.float64)
    source[1:5] = np.asarray([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 3.0],
    ])

    target = geometry.native_25_target_keypoints(source)

    np.testing.assert_allclose(target[1], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(target[2:5], [
        [0.0, 0.0, 0.99],
        [0.0, 0.0, 1.99],
        [0.0, 0.0, 2.99],
    ])


def test_native_long_finger_target_offset_translates_complete_chain():
    neutral = np.zeros((25, 3), dtype=np.float64)
    native_lengths = np.ones((4, 5), dtype=np.float64)
    native_directions = np.zeros((4, 5, 3), dtype=np.float64)
    native_directions[:, :, 2] = 1.0
    long_offsets = np.zeros((4, 3), dtype=np.float64)
    long_offsets[1] = [0.01, 0.0, -0.02]
    geometry = L20RetargetGeometry(
        neutral_keypoints=np.zeros((21, 3), dtype=np.float64),
        segment_lengths=np.ones((5, 4), dtype=np.float64),
        segment_directions=np.zeros((5, 4, 3), dtype=np.float64),
        native_neutral_keypoints=neutral,
        native_long_segment_lengths=native_lengths,
        native_long_segment_directions=native_directions,
        long_finger_target_offset_m=long_offsets,
    )
    source = np.zeros((25, 3), dtype=np.float64)
    source[10:15] = np.asarray([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 3.0],
        [0.0, 0.0, 4.0],
    ])

    target = geometry.native_25_target_keypoints(source)

    np.testing.assert_allclose(target[10], [0.01, 0.0, -0.02])
    np.testing.assert_allclose(target[11:15], [
        [0.01, 0.0, 0.98],
        [0.01, 0.0, 1.98],
        [0.01, 0.0, 2.98],
        [0.01, 0.0, 3.98],
    ])
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(target[10:15], axis=0), axis=1),
        1.0,
    )
    np.testing.assert_allclose(target[5:10], [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 2.0],
        [0.0, 0.0, 3.0],
        [0.0, 0.0, 4.0],
    ])


def test_native_palm_registration_restores_scale_and_keeps_thumb_untouched():
    neutral = np.zeros((25, 3), dtype=np.float64)
    roots = (5, 10, 15, 20)
    root_positions = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                      [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0])
    for root, position in zip(roots, root_positions):
        neutral[root] = position
        for offset in range(1, 5):
            neutral[root + offset] = neutral[root] + [0.0, 0.0, float(offset)]

    angle = np.deg2rad(30.0)
    rotation = np.asarray([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    source = neutral @ rotation.T / 2.5
    source[1:5] = np.asarray([[3.0, 3.0, 3.0], [3.0, 3.1, 3.0],
                               [3.0, 3.2, 3.0], [3.0, 3.3, 3.0]])

    registered = _register_native_long_fingers_to_l20_palm(source, neutral)
    np.testing.assert_allclose(registered[[0, *roots]], neutral[[0, *roots]], atol=1e-10)
    for root in roots:
        np.testing.assert_allclose(
            registered[root + 1:root + 5] - registered[root],
            neutral[root + 1:root + 5] - neutral[root],
            atol=1e-10,
        )
    np.testing.assert_allclose(registered[1:5], source[1:5])


def test_native_l20_fk_resolves_mimicked_distal_role():
    class Frame:
        def __init__(self, position):
            self.position = np.eye(4)
            self.position[:3, 3] = position

    class FakeModel:
        nq = 1

    class FakeRobot:
        model = FakeModel()

        def __init__(self):
            self.frames = {}
            for index, name in enumerate((
                "hand_base_link", "thumb_metacarpals", "thumb_middle",
                "thumb_distal", "thumb_tip", "index_metacarpals",
                "index_proximal", "index_middle", "index_distal", "index_tip",
                "middle_metacarpals", "middle_proximal", "middle_middle", "middle_distal", "middle_tip",
                "ring_metacarpals", "ring_proximal", "ring_middle", "ring_distal", "ring_tip",
                "pinky_metacarpals", "pinky_proximal", "pinky_middle", "pinky_distal", "pinky_tip",
            )):
                self.frames[name] = Frame([0.0, 0.0, float(index)])

        def compute_forward_kinematics(self, _qpos):
            return None

        def get_link_index(self, name):
            return name

        def get_link_pose(self, name):
            return self.frames[name].position

    robot = FakeRobot()
    naming = {
        "prefix": "",
        "palm": "hand_base_link",
        "fingers": ["thumb", "index", "middle", "ring", "pinky"],
        "link1": ["thumb_metacarpals", "{finger}_metacarpals", "{finger}_metacarpals", "{finger}_metacarpals", "{finger}_metacarpals"],
        "pip": ["thumb_middle", "{finger}_proximal", "{finger}_proximal", "{finger}_proximal", "{finger}_proximal"],
        "dip": ["thumb_distal", "{finger}_middle", "{finger}_middle", "{finger}_middle", "{finger}_middle"],
        "tip": "{finger}_tip",
        "flex_link_naming": {"dip": ["thumb_distal", "{finger}_distal", "{finger}_distal", "{finger}_distal", "{finger}_distal"]},
    }
    points = native_l20_keypoints_from_fk(robot, naming, np.zeros(1))
    assert points.shape == (25, 3)
    np.testing.assert_allclose(points[8], [0.0, 0.0, 8.0])
