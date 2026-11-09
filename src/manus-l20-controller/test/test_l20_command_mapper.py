from pathlib import Path

import numpy as np

from manus_l20_controller.l20_command_mapper import L20CommandMapper, L20CommandRateLimiter
from manus_l20_controller.l20_sdk_layout import sdk_command_from_control_command


def _config():
    slots = [{"fixed_command": 17} for _ in range(20)]
    slots[0] = {
        "joint": "thumb_cmc_pitch",
        "min_rad": 0.0,
        "max_rad": 1.0,
        "min_command": 255,
        "max_command": 0,
    }
    slots[15] = {
        "joint": "thumb_mcp",
        "multiplier": 1.0142,
        "min_rad": 0.0,
        "max_rad": 1.0142,
        "min_command": 255,
        "max_command": 0,
    }
    slots[5] = {
        "joint": "thumb_cmc_roll",
        "min_rad": -1.0,
        "max_rad": 1.0,
        "min_command": 255,
        "max_command": 0,
    }
    slots[10] = {
        "joint": "thumb_cmc_yaw",
        "min_rad": -1.0,
        "max_rad": 1.0,
        "min_command": 255,
        "max_command": 0,
    }
    return {
        "slots": slots,
        "safe_command": [255] * 20,
        "safety": {
            "min_command": [10] * 20,
            "max_command": [250] * 20,
            "max_delta_per_cycle": 4,
        },
    }


def test_l20_mapper_applies_mimic_multiplier_and_slot_direction():
    mapper = L20CommandMapper(_config())
    command = mapper.command_from_qpos(
        np.asarray([0.5, 0.5, 0.0, 0.5]),
        {
            "thumb_cmc_pitch": 0,
            "thumb_mcp": 1,
            "thumb_cmc_roll": 2,
            "thumb_cmc_yaw": 2,
        },
    )
    assert command.shape == (20,)
    assert command[0] == 128
    assert command[15] == 128
    assert command[1] == 17


def test_rate_limiter_bounds_then_limits_per_frame_delta():
    mapper = L20CommandMapper(_config())
    limiter = L20CommandRateLimiter(mapper)
    limiter.reset(np.asarray([100] * 20))
    first = limiter.apply(np.asarray([255] * 20))
    second = limiter.apply(np.asarray([0] * 20))
    assert np.all(first == 104)
    assert np.all(second == 100)


def test_qpos_targets_accept_rate_limiter_numpy_command():
    mapper = L20CommandMapper(_config())
    limiter = L20CommandRateLimiter(mapper)
    command = limiter.apply(np.asarray([128] * 20, dtype=np.uint8))

    targets = mapper.qpos_targets_from_command(command)

    assert np.isclose(targets["thumb_cmc_pitch"], 127.0 / 255.0)
    assert np.isclose(targets["thumb_mcp"], 127.0 / 255.0)


def test_l20_thumb_roll_and_yaw_match_the_control_command_layout():
    config_path = Path(__file__).parents[1] / "config" / "l20_command_left.yaml"
    mapper = L20CommandMapper.from_yaml(config_path)

    assert mapper.slots[5]["joint"] == "thumb_cmc_roll"
    assert mapper.slots[10]["joint"] == "thumb_cmc_yaw"


def test_sdk_layout_adapter_swaps_only_thumb_roll_and_yaw_slots():
    command = np.arange(20, dtype=np.uint8)

    adapted = sdk_command_from_control_command(command)

    assert adapted[5] == 10
    assert adapted[10] == 5
    assert np.array_equal(adapted[[0, 1, 6, 9, 15, 19]], command[[0, 1, 6, 9, 15, 19]])
