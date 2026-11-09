"""MANUS-to-L20 retargeting module.

Provides canonical MANUS 25-point hand retargeting to L20 joint angles.

Main classes:
- Retargeter: High-level unified interface (recommended)
- BaseOptimizer: Low-level optimizer access

Example:
    from manus_l20_retargeting import Retargeter

    retargeter = Retargeter.from_yaml("config/adaptive_manus.yaml", hand_side="right")
    qpos = retargeter.retarget(raw_keypoints)  # (21, 3) -> L20 independent qpos
"""

from .retarget import Retargeter
from .opt import BaseOptimizer, FingerGroupLPFilter, LPFilter
from .mediapipe import apply_mediapipe_transformations

__all__ = [
    "Retargeter",
    "BaseOptimizer",
    "FingerGroupLPFilter",
    "LPFilter",
    "apply_mediapipe_transformations",
]
