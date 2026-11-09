import numpy as np
import pytest

from manus_l20_retargeting.opt import FingerGroupLPFilter


def test_finger_group_filter_uses_separate_alphas():
    filt = FingerGroupLPFilter(
        thumb_alpha=0.20,
        long_finger_alpha=0.10,
        thumb_indices=np.array([0, 1]),
        long_finger_indices=np.array([2, 3]),
        fallback_alpha=0.50,
    )

    assert np.allclose(filt.next(np.zeros(4)), 0.0)
    result = filt.next(np.ones(4) * 2.0)

    assert np.allclose(result[:2], 0.4)
    assert np.allclose(result[2:], 0.2)


def test_finger_group_filter_reset_and_common_override():
    filt = FingerGroupLPFilter(
        thumb_alpha=0.20,
        long_finger_alpha=0.10,
        thumb_indices=np.array([0]),
        long_finger_indices=np.array([1]),
        fallback_alpha=0.50,
    )

    filt.next(np.zeros(2))
    filt.alpha = 1.0
    assert np.allclose(filt.next(np.ones(2)), 1.0)

    filt.reset()
    assert np.allclose(filt.next(np.ones(2) * 3.0), 3.0)


@pytest.mark.parametrize("value", [0.0, -0.1, 1.1])
def test_finger_group_filter_rejects_invalid_alpha(value):
    with pytest.raises(ValueError):
        FingerGroupLPFilter(
            thumb_alpha=value,
            long_finger_alpha=0.10,
            thumb_indices=np.array([0]),
            long_finger_indices=np.array([1]),
            fallback_alpha=0.20,
        )
