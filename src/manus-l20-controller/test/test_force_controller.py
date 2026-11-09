import time

import numpy as np

from manus_l20_controller.force_controller import ForceControlConfig, PerFingerAdmittance


def _target() -> np.ndarray:
    target = np.zeros((25, 3), dtype=np.float64)
    for start in (1, 5, 10, 15, 20):
        for slot in range(start, start + (4 if start == 1 else 5)):
            target[slot, 0] = float(slot - start + 1)
    return target * 0.01


def _controller(**kwargs) -> PerFingerAdmittance:
    values = dict(enabled=True, force_filter_alpha=1.0, force_timeout_sec=1.0)
    values.update(kwargs)
    return PerFingerAdmittance(ForceControlConfig.from_mapping(values))


def _step(controller: PerFingerAdmittance, target: np.ndarray) -> np.ndarray:
    controller._last_update = time.monotonic() - 0.1
    return controller.step(target)


def test_disabled_does_not_change_target():
    controller = PerFingerAdmittance(ForceControlConfig.from_mapping({}))
    target = _target()
    np.testing.assert_array_equal(controller.step(target), target)


def test_force_moves_only_one_finger_downstream():
    controller = _controller(
        target_force={"thumb": 0.0, "index": 10.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}
    )
    target = _target()
    controller.update_force([0.0, 30.0, 0.0, 0.0, 0.0])
    corrected = _step(controller, target)
    np.testing.assert_array_equal(corrected[5], target[5])
    assert np.all(corrected[6:10, 0] > target[6:10, 0])
    np.testing.assert_array_equal(corrected[10:], target[10:])


def test_low_force_closes_and_root_stays_anchored():
    controller = _controller(target_force={"index": 20.0})
    target = _target()
    controller.update_force([0.0, 0.0, 0.0, 0.0, 0.0])
    corrected = _step(controller, target)
    np.testing.assert_array_equal(corrected[5], target[5])
    assert np.all(corrected[6:10, 0] < target[6:10, 0])


def test_max_force_and_compliance_offset_are_bounded():
    controller = _controller(
        target_force={"index": 10.0},
        max_force={"index": 11.0},
        admittance_gain=10.0,
        max_open_velocity=10.0,
        max_compliance_offset={"index": 0.01},
    )
    target = _target()
    controller.update_force([0.0, 100.0, 0.0, 0.0, 0.0])
    corrected = _step(controller, target)
    assert np.linalg.norm(corrected[6] - target[6]) <= 0.010000001


def test_invalid_force_does_not_accumulate():
    controller = _controller()
    target = _target()
    controller.update_force([100.0, 100.0, 100.0, 100.0, 100.0])
    _step(controller, target)
    before = controller.offsets.copy()
    controller.update_force([-1.0] * 5, valid=False)
    _step(controller, target)
    np.testing.assert_array_equal(controller.offsets, before)
