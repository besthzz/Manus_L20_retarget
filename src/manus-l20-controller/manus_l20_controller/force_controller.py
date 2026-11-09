"""Per-finger admittance position correction for Native-25 L20 targets."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Iterable

import numpy as np


FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
NATIVE_SLOTS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8, 9),
    (10, 11, 12, 13, 14),
    (15, 16, 17, 18, 19),
    (20, 21, 22, 23, 24),
)


def _five(value: object, default: float) -> np.ndarray:
    if isinstance(value, dict):
        values = [value.get(name, default) for name in FINGER_NAMES]
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        values = []
    values = [float(item) for item in values[:5]]
    values.extend([default] * (5 - len(values)))
    return np.asarray(values, dtype=np.float64)


@dataclass
class ForceControlConfig:
    enabled: bool = False
    target_force: np.ndarray | None = None
    max_force: np.ndarray | None = None
    force_deadband: float = 3.0
    admittance_gain: float = 0.002
    max_open_velocity: float = 0.10
    max_close_velocity: float = 0.05
    max_compliance_offset: np.ndarray | None = None
    force_filter_alpha: float = 0.35
    force_timeout_sec: float = 0.25
    position_weight: float = 1.0

    @classmethod
    def from_mapping(cls, value: object) -> "ForceControlConfig":
        data = value if isinstance(value, dict) else {}
        config = cls(
            enabled=bool(data.get("enabled", False)),
            target_force=_five(data.get("target_force"), 20.0),
            max_force=_five(data.get("max_force"), 40.0),
            force_deadband=max(0.0, float(data.get("force_deadband", 3.0))),
            admittance_gain=max(0.0, float(data.get("admittance_gain", 0.002))),
            max_open_velocity=max(0.0, float(data.get("max_open_velocity", 0.10))),
            max_close_velocity=max(0.0, float(data.get("max_close_velocity", 0.05))),
            max_compliance_offset=_five(data.get("max_compliance_offset"), 0.10),
            force_filter_alpha=float(data.get("force_filter_alpha", 0.35)),
            force_timeout_sec=max(0.0, float(data.get("force_timeout_sec", 0.25))),
            position_weight=max(0.0, float(data.get("position_weight", 1.0))),
        )
        config.force_filter_alpha = float(np.clip(config.force_filter_alpha, 0.0, 1.0))
        config.max_force = np.maximum(config.max_force, config.target_force)
        config.max_compliance_offset = np.abs(config.max_compliance_offset)
        return config


class PerFingerAdmittance:
    """Convert per-finger force error into bounded Native-25 target offsets."""

    def __init__(self, config: ForceControlConfig):
        self.config = config
        self.offsets = np.zeros((5, 3), dtype=np.float64)
        self._filtered_force: np.ndarray | None = None
        self._last_update = time.monotonic()
        self._last_force_time: float | None = None

    def reset(self) -> None:
        self.offsets.fill(0.0)
        self._filtered_force = None
        self._last_force_time = None
        self._last_update = time.monotonic()

    def update_force(self, force: Iterable[float] | None, valid: bool = True) -> None:
        values = _five(list(force) if force is not None else None, -1.0)
        if not valid or not np.isfinite(values).all() or np.any(values < 0.0):
            self._last_force_time = None
            return
        alpha = self.config.force_filter_alpha
        if self._filtered_force is None or alpha >= 1.0:
            self._filtered_force = values
        else:
            self._filtered_force += alpha * (values - self._filtered_force)
        self._last_force_time = time.monotonic()

    def step(self, target: np.ndarray) -> np.ndarray:
        """Return target plus bounded downstream offsets in meters."""
        values = np.asarray(target, dtype=np.float64)
        if values.shape != (25, 3) or not np.isfinite(values).all():
            raise ValueError(f"expected finite Native-25 target, got {values.shape}")
        now = time.monotonic()
        dt = float(np.clip(now - self._last_update, 0.0, 0.1))
        self._last_update = now
        force = self._filtered_force
        fresh = (
            force is not None
            and self._last_force_time is not None
            and now - self._last_force_time <= self.config.force_timeout_sec
        )
        if self.config.enabled and fresh and dt > 0.0:
            for finger_index, slots in enumerate(NATIVE_SLOTS):
                root = values[slots[0]]
                tip = values[slots[-1]]
                direction = tip - root
                norm = float(np.linalg.norm(direction))
                if norm <= 1e-9:
                    continue
                direction /= norm
                error = float(force[finger_index] - self.config.target_force[finger_index])
                if abs(error) <= self.config.force_deadband:
                    error = 0.0
                velocity = self.config.admittance_gain * error
                if error > 0.0:
                    velocity = min(velocity, self.config.max_open_velocity)
                else:
                    velocity = max(velocity, -self.config.max_close_velocity)
                self.offsets[finger_index] += direction * velocity * dt
                limit = self.config.max_compliance_offset[finger_index]
                magnitude = float(np.linalg.norm(self.offsets[finger_index]))
                if limit <= 0.0:
                    self.offsets[finger_index].fill(0.0)
                elif magnitude > limit:
                    self.offsets[finger_index] *= limit / magnitude
                if force[finger_index] >= self.config.max_force[finger_index]:
                    self.offsets[finger_index] += direction * self.config.max_open_velocity * dt
                    magnitude = float(np.linalg.norm(self.offsets[finger_index]))
                    if limit <= 0.0:
                        self.offsets[finger_index].fill(0.0)
                    elif magnitude > limit:
                        self.offsets[finger_index] *= limit / magnitude

        corrected = values.copy()
        for finger_index, slots in enumerate(NATIVE_SLOTS):
            # Keep CMC/MCP roots anchored. Only the distal target points move.
            corrected[np.asarray(slots[1:], dtype=np.int64)] += self.offsets[finger_index]
        return corrected
