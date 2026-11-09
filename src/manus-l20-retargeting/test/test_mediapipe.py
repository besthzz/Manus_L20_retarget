import numpy as np

from manus_l20_retargeting.mediapipe import apply_mediapipe_transformations


def test_native_25_transform_preserves_point_count():
    native = np.zeros((25, 3), dtype=np.float64)
    native[5] = [1.0, 0.0, 0.0]
    native[10] = [0.0, 1.0, 0.0]
    native[6] = [1.0, 0.0, 1.0]
    native[11] = [0.0, 1.0, 1.0]

    transformed = apply_mediapipe_transformations(native, hand_type="left")

    assert transformed.shape == (25, 3)
    np.testing.assert_allclose(transformed[0], [0.0, 0.0, 0.0])
