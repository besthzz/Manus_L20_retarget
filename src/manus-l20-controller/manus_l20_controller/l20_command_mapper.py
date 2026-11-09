"""Map L20 optimizer qpos vectors to LinkerHand L20 SDK command bytes.

This module intentionally contains no retargeting logic.  It only converts the
named joints produced by the URDF-backed optimizer into the 20-byte L20 SDK
layout, preserving the physical mimic ratios declared by the L20 URDF.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml


COMMAND_LENGTH = 20


def clamp_u8(value: float | int) -> int:
    return max(0, min(255, int(round(float(value)))))


def _u8_vector(value: object, *, field_name: str) -> np.ndarray:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != COMMAND_LENGTH:
        raise ValueError(f"{field_name} must contain exactly {COMMAND_LENGTH} values")
    return np.asarray([clamp_u8(item) for item in value], dtype=np.uint8)


def _angle_from_command(value: int, slot: Mapping[str, Any]) -> float:
    """Convert one calibrated command byte into its source joint angle."""
    fraction = (int(value) - slot["min_command"]) / (
        slot["max_command"] - slot["min_command"]
    )
    return slot["min_rad"] + fraction * (slot["max_rad"] - slot["min_rad"])


class L20CommandMapper:
    """Configurable conversion from named qpos values to a L20 command vector.

    A slot either has ``fixed_command`` (reserved/held channels) or a joint
    source plus calibrated angular and command ranges.  A source multiplier is
    used for L20's mechanically coupled distal slots, so the command sent to
    the SDK agrees with the FK model used by the optimizer.
    """

    def __init__(self, config: Mapping[str, Any]):
        self.config = dict(config)
        raw_slots = self.config.get("slots")
        if not isinstance(raw_slots, list) or len(raw_slots) != COMMAND_LENGTH:
            raise ValueError(f"slots must define exactly {COMMAND_LENGTH} L20 command slots")
        self.slots = [self._parse_slot(index, value) for index, value in enumerate(raw_slots)]
        self.safe_command = _u8_vector(
            self.config.get("safe_command"), field_name="safe_command"
        )
        safety = self.config.get("safety", {})
        self.min_command = _u8_vector(
            safety.get("min_command", [0] * COMMAND_LENGTH), field_name="safety.min_command"
        )
        self.max_command = _u8_vector(
            safety.get("max_command", [255] * COMMAND_LENGTH), field_name="safety.max_command"
        )
        if np.any(self.min_command > self.max_command):
            raise ValueError("safety.min_command must not exceed safety.max_command")
        self.max_delta_per_cycle = int(safety.get("max_delta_per_cycle", 4))
        if not 0 <= self.max_delta_per_cycle <= 255:
            raise ValueError("safety.max_delta_per_cycle must be within [0, 255]")

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "L20CommandMapper":
        path = Path(yaml_path).expanduser().resolve()
        with path.open("r", encoding="utf-8") as handle:
            return cls(yaml.safe_load(handle) or {})

    def required_joint_names(self) -> list[str]:
        return sorted({slot["joint"] for slot in self.slots if "joint" in slot})

    def command_from_qpos(
        self,
        qpos: np.ndarray,
        joint_qpos_indices: Mapping[str, int],
    ) -> np.ndarray:
        """Return an unclamped L20 command vector from an optimizer qpos.

        ``joint_qpos_indices`` comes from
        ``RobotWrapper.qpos_indices_by_joint_name``.  Keeping index resolution
        in the robot wrapper means this code remains correct when the URDF
        declaration order changes or two joints share a mimic qpos slot.
        """
        values = np.asarray(qpos, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError(f"qpos must be a finite one-dimensional vector, got {values.shape}")

        command = np.empty(COMMAND_LENGTH, dtype=np.uint8)
        for index, slot in enumerate(self.slots):
            if "fixed_command" in slot:
                command[index] = slot["fixed_command"]
                continue
            joint_name = slot["joint"]
            try:
                qpos_index = int(joint_qpos_indices[joint_name])
            except KeyError as exc:
                raise ValueError(f"no qpos index was resolved for L20 joint '{joint_name}'") from exc
            if not 0 <= qpos_index < values.size:
                raise ValueError(
                    f"qpos index {qpos_index} for L20 joint '{joint_name}' is outside "
                    f"qpos size {values.size}"
                )
            angle = values[qpos_index] * slot["multiplier"] + slot["offset_rad"]
            angle = float(np.clip(angle, slot["min_rad"], slot["max_rad"]))
            fraction = (angle - slot["min_rad"]) / (slot["max_rad"] - slot["min_rad"])
            command[index] = clamp_u8(
                slot["min_command"] + fraction * (slot["max_command"] - slot["min_command"])
            )
        return command

    def qpos_targets_from_command(self, command: np.ndarray) -> dict[str, float]:
        """Invert calibrated command slots into named qpos targets."""
        values = _u8_vector(command, field_name="command")
        targets: dict[str, float] = {}
        for value, slot in zip(values, self.slots):
            if "joint" not in slot:
                continue
            angle = _angle_from_command(value, slot)
            targets[slot["joint"]] = (angle - slot["offset_rad"]) / slot["multiplier"]
        return targets

    def clamp_command(self, command: np.ndarray) -> np.ndarray:
        values = np.asarray(command, dtype=np.int16)
        if values.shape != (COMMAND_LENGTH,):
            raise ValueError(f"L20 command must have shape ({COMMAND_LENGTH},), got {values.shape}")
        return np.clip(values, self.min_command, self.max_command).astype(np.uint8)

    @staticmethod
    def _parse_slot(index: int, raw_slot: object) -> dict[str, Any]:
        if not isinstance(raw_slot, Mapping):
            raise ValueError(f"slots[{index}] must be a mapping")
        slot = dict(raw_slot)
        if "fixed_command" in slot:
            if "joint" in slot:
                raise ValueError(f"slots[{index}] cannot define both fixed_command and joint")
            return {"fixed_command": clamp_u8(slot["fixed_command"])}

        required = ("joint", "min_rad", "max_rad", "min_command", "max_command")
        missing = [key for key in required if key not in slot]
        if missing:
            raise ValueError(f"slots[{index}] is missing {missing}")
        min_rad = float(slot["min_rad"])
        max_rad = float(slot["max_rad"])
        if not np.isfinite([min_rad, max_rad]).all() or max_rad <= min_rad:
            raise ValueError(f"slots[{index}] needs finite min_rad < max_rad")
        multiplier = float(slot.get("multiplier", 1.0))
        if not np.isfinite(multiplier) or abs(multiplier) <= 1e-12:
            raise ValueError(f"slots[{index}] needs a finite non-zero multiplier")
        min_command = clamp_u8(slot["min_command"])
        max_command = clamp_u8(slot["max_command"])
        if min_command == max_command:
            raise ValueError(f"slots[{index}] needs distinct min_command and max_command")
        return {
            "joint": str(slot["joint"]),
            "multiplier": multiplier,
            "offset_rad": float(slot.get("offset_rad", 0.0)),
            "min_rad": min_rad,
            "max_rad": max_rad,
            "min_command": min_command,
            "max_command": max_command,
        }


class L20CommandRateLimiter:
    """Per-slot command bounds and maximum-step safety filter."""

    def __init__(self, mapper: L20CommandMapper):
        self._mapper = mapper
        self._last: np.ndarray | None = None

    def reset(self, command: np.ndarray | None = None) -> None:
        self._last = None if command is None else self._mapper.clamp_command(command)

    def apply(self, command: np.ndarray) -> np.ndarray:
        target = self._mapper.clamp_command(command).astype(np.int16)
        if self._last is None:
            self._last = target.astype(np.uint8)
            return self._last.copy()
        previous = self._last.astype(np.int16)
        delta = np.clip(
            target - previous,
            -self._mapper.max_delta_per_cycle,
            self._mapper.max_delta_per_cycle,
        )
        self._last = (previous + delta).astype(np.uint8)
        return self._last.copy()
