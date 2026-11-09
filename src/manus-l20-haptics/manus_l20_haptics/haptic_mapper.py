from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


FINGER_COUNT = 5


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _five(values: Iterable[float] | None, *, default: float = 0.0) -> list[float]:
    if values is None:
        values = []
    out = [float(value) for value in values]
    if len(out) < FINGER_COUNT:
        out.extend([default] * (FINGER_COUNT - len(out)))
    return out[:FINGER_COUNT]


@dataclass
class HapticMappingConfig:
    normal_force_full_scale: float = 100.0
    approach_full_scale: float = 200.0
    attack_alpha: float = 1.0
    release_alpha: float = 1.0
    contact_threshold: float = 0.0
    contact_min_intensity: float = 0.10
    use_approach: bool = False
    max_intensity: float = 1.0
    invert_fingers: bool = False


class HapticMapper:
    """Convert five L20 force readings into five MANUS motor intensities."""

    def __init__(self, config: HapticMappingConfig | None = None) -> None:
        self.config = config or HapticMappingConfig()
        self._smoothed = [0.0] * FINGER_COUNT

    def reset(self) -> None:
        self._smoothed = [0.0] * FINGER_COUNT

    def update(
        self,
        normal_force: Iterable[float] | None,
        approach_increment: Iterable[float] | None = None,
    ) -> list[float]:
        cfg = self.config
        normal = _five(normal_force)
        approach = _five(approach_increment)
        normal_full = max(float(cfg.normal_force_full_scale), 1e-6)
        approach_full = max(float(cfg.approach_full_scale), 1e-6)
        max_intensity = clamp(float(cfg.max_intensity))
        threshold = clamp(float(cfg.contact_threshold), 0.0, max_intensity)
        contact_min_intensity = clamp(
            float(cfg.contact_min_intensity), 0.0, max_intensity
        )
        attack = clamp(float(cfg.attack_alpha))
        release = clamp(float(cfg.release_alpha))

        if cfg.invert_fingers:
            normal.reverse()
            approach.reverse()

        targets: list[float] = []
        for force, approach_value in zip(normal, approach):
            raw = max(0.0, force) / normal_full
            if cfg.use_approach:
                raw = max(raw, max(0.0, approach_value) / approach_full)
            raw = clamp(raw, 0.0, max_intensity)
            targets.append(
                0.0
                if raw <= 0.0 or raw < threshold
                else max(raw, contact_min_intensity)
            )

        output: list[float] = []
        for index, target in enumerate(targets):
            current = self._smoothed[index]
            alpha = attack if target > current else release
            current = clamp(current + alpha * (target - current), 0.0, max_intensity)
            self._smoothed[index] = current
            output.append(current)
        return output
