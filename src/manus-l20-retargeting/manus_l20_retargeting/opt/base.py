"""Base classes and utilities for hand retargeting optimizers."""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import nlopt
import numpy as np
import yaml

from ..robot import RobotWrapper


@dataclass
class TimingStats:
    """Timing statistics for optimizer performance analysis."""
    preprocess_ms: float = 0.0
    fk_ms: float = 0.0
    jacobian_ms: float = 0.0
    gradient_ms: float = 0.0
    nlopt_ms: float = 0.0
    total_ms: float = 0.0
    call_count: int = 0
    iter_counts: List[int] = field(default_factory=list)
    # Per-frame iteration losses: list of lists, each inner list is losses per iteration
    iter_losses: List[List[float]] = field(default_factory=list)
    # Current frame's iteration losses (temporary storage during optimization)
    _current_iter_losses: List[float] = field(default_factory=list)

    def reset(self):
        """Reset all timing statistics."""
        self.preprocess_ms = 0.0
        self.fk_ms = 0.0
        self.jacobian_ms = 0.0
        self.gradient_ms = 0.0
        self.nlopt_ms = 0.0
        self.total_ms = 0.0
        self.call_count = 0
        self.iter_counts = []
        self.iter_losses = []
        self._current_iter_losses = []

    def start_frame(self):
        """Start recording for a new frame."""
        self._current_iter_losses = []

    def record_iter_loss(self, loss: float):
        """Record loss for current iteration."""
        self._current_iter_losses.append(loss)

    def end_frame(self, num_evals: int):
        """End recording for current frame."""
        self.iter_counts.append(num_evals)
        self.iter_losses.append(self._current_iter_losses.copy())
        self._current_iter_losses = []

    def get_last_iter_losses(self) -> List[float]:
        """Get iteration losses for the last frame."""
        if self.iter_losses:
            return self.iter_losses[-1]
        return []

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'preprocess_ms': self.preprocess_ms,
            'fk_ms': self.fk_ms,
            'jacobian_ms': self.jacobian_ms,
            'gradient_ms': self.gradient_ms,
            'nlopt_ms': self.nlopt_ms,
            'total_ms': self.total_ms,
            'call_count': self.call_count,
        }

    def get_avg(self) -> Dict[str, float]:
        """Get average timing per call."""
        if self.call_count == 0:
            return self.to_dict()
        return {
            'preprocess_ms': self.preprocess_ms / self.call_count,
            'fk_ms': self.fk_ms / self.call_count,
            'jacobian_ms': self.jacobian_ms / self.call_count,
            'gradient_ms': self.gradient_ms / self.call_count,
            'nlopt_ms': self.nlopt_ms / self.call_count,
            'total_ms': self.total_ms / self.call_count,
            'call_count': self.call_count,
        }

    def get_iter_stats(self) -> Dict[str, float]:
        """Get iteration count statistics."""
        if not self.iter_counts:
            return {}
        arr = np.array(self.iter_counts)
        return {
            'min': int(np.min(arr)),
            'max': int(np.max(arr)),
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'median': float(np.median(arr)),
            'p90': float(np.percentile(arr, 90)),
            'p99': float(np.percentile(arr, 99)),
        }


# Package root for URDF path resolution
_THIS_FILE = Path(__file__).resolve()
_PACKAGE_ROOT = _THIS_FILE.parent.parent

# Unit conversion: internal computations use cm
M_TO_CM = 100.0
CM_TO_M = 0.01


def huber_loss_np(x: np.ndarray, delta: float = 2.0) -> np.ndarray:
    """Huber loss function (smooth L1 loss)."""
    abs_x = np.abs(x)
    return np.where(
        abs_x <= delta,
        0.5 * x ** 2,
        delta * (abs_x - 0.5 * delta)
    )


def huber_loss_grad_np(x: np.ndarray, delta: float = 2.0) -> np.ndarray:
    """Gradient of Huber loss w.r.t. x (numpy version)."""
    abs_x = np.abs(x)
    return np.where(abs_x <= delta, x, delta * np.sign(x))


class LPFilter:
    """Low-pass filter for smoothing joint positions."""

    def __init__(self, alpha: float):
        """Initialize filter.

        Args:
            alpha: Filter coefficient (0 < alpha <= 1).
                   Smaller = smoother but more latency.
        """
        self.alpha = alpha
        self.y = None
        self.is_init = False

    def next(self, x: np.ndarray) -> np.ndarray:
        """Apply filter to new value."""
        if not self.is_init:
            self.y = x.copy()
            self.is_init = True
            return self.y.copy()
        self.y = self.y + self.alpha * (x - self.y)
        return self.y.copy()

    def reset(self):
        """Reset filter state."""
        self.y = None
        self.is_init = False


class FingerGroupLPFilter:
    """Low-pass filter with separate coefficients for thumb and long fingers.

    The filter operates on independent qpos indices rather than assuming a
    fixed qpos declaration order.  ``alpha`` remains as a compatibility
    override for callers such as the MuJoCo diagnostic path that need to
    disable filtering for the complete hand.
    """

    def __init__(
        self,
        thumb_alpha: float,
        long_finger_alpha: float,
        thumb_indices: np.ndarray,
        long_finger_indices: np.ndarray,
        fallback_alpha: float,
    ):
        self.thumb_alpha = self._validate_alpha(thumb_alpha, "thumb_alpha")
        self.long_finger_alpha = self._validate_alpha(
            long_finger_alpha, "long_finger_alpha"
        )
        self._fallback_alpha = self._validate_alpha(fallback_alpha, "fallback_alpha")
        self.thumb_indices = np.asarray(thumb_indices, dtype=np.int64)
        self.long_finger_indices = np.asarray(long_finger_indices, dtype=np.int64)
        if self.thumb_indices.ndim != 1 or self.long_finger_indices.ndim != 1:
            raise ValueError("finger qpos indices must be one-dimensional")
        overlap = np.intersect1d(self.thumb_indices, self.long_finger_indices)
        if overlap.size:
            raise ValueError(
                "thumb and long-finger filter qpos indices overlap: "
                f"{overlap.tolist()}"
            )
        if self.thumb_indices.size == 0 or self.long_finger_indices.size == 0:
            raise ValueError(
                "finger-group low-pass filtering requires non-empty thumb and "
                "long-finger qpos groups"
            )
        self.y = None
        self.is_init = False

    @staticmethod
    def _validate_alpha(value: float, name: str) -> float:
        value = float(value)
        if not np.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError(f"{name} must be in (0, 1], got {value}")
        return value

    @property
    def alpha(self) -> float:
        """Legacy common-alpha view, returning the thumb coefficient."""
        return self.thumb_alpha

    @alpha.setter
    def alpha(self, value: float) -> None:
        """Set one coefficient for every qpos group."""
        value = self._validate_alpha(value, "alpha")
        self.thumb_alpha = value
        self.long_finger_alpha = value
        self._fallback_alpha = value

    def next(self, x: np.ndarray) -> np.ndarray:
        """Apply the group-specific filters to a qpos vector."""
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError(f"expected a one-dimensional qpos vector, got {values.shape}")
        if np.any(self.thumb_indices < 0) or np.any(self.thumb_indices >= values.size):
            raise IndexError("thumb filter qpos index is outside the qpos vector")
        if np.any(
            self.long_finger_indices < 0
        ) or np.any(self.long_finger_indices >= values.size):
            raise IndexError("long-finger filter qpos index is outside the qpos vector")

        if not self.is_init:
            self.y = values.copy()
            self.is_init = True
            return self.y.copy()

        self.y[self.thumb_indices] += self.thumb_alpha * (
            values[self.thumb_indices] - self.y[self.thumb_indices]
        )
        self.y[self.long_finger_indices] += self.long_finger_alpha * (
            values[self.long_finger_indices] - self.y[self.long_finger_indices]
        )
        assigned = np.zeros(values.size, dtype=bool)
        assigned[self.thumb_indices] = True
        assigned[self.long_finger_indices] = True
        other_indices = np.flatnonzero(~assigned)
        if other_indices.size:
            self.y[other_indices] += self._fallback_alpha * (
                values[other_indices] - self.y[other_indices]
            )
        return self.y.copy()

    def reset(self):
        """Reset all filter state."""
        self.y = None
        self.is_init = False


class BaseOptimizer(ABC):
    """Base class for hand retargeting optimizers.

    All parameters are read from configuration dict (loaded from YAML).
    """

    # MediaPipe keypoint indices
    MP_ORIGIN_IDX = 0  # Wrist
    MP_MCP_INDICES = [1, 5, 9, 13, 17]
    MP_TIP_INDICES = [4, 8, 12, 16, 20]  # Fingertips
    # Standard MediaPipe anatomy: index 2/3 are thumb MCP/IP, whereas the
    # corresponding slots on long fingers are PIP/DIP.
    MP_PIP_INDICES = [2, 6, 10, 14, 18]
    MP_DIP_INDICES = [3, 7, 11, 15, 19]

    def __init__(self, config: dict):
        """Initialize optimizer from configuration dict.

        Args:
            config: Configuration dict (typically loaded from YAML)
        """
        self.config = config

        # Extract optimizer config
        opt_config = config.get('optimizer', {})
        self.hand_side = opt_config.get('hand_side', 'right').lower()
        if self.hand_side not in ['right', 'left']:
            raise ValueError(f"hand_side must be 'right' or 'left', got {self.hand_side}")

        # Extract retarget config
        retarget_config = config.get('retarget', {})
        self.keypoint_layout = str(retarget_config.get('keypoint_layout', 'l20_native_25'))
        if self.keypoint_layout != 'l20_native_25':
            raise ValueError(
                "retarget.keypoint_layout must be 'l20_native_25' for the MANUS-L20 stack, "
                f"got {self.keypoint_layout!r}"
            )
        # Generic 21-point helpers remain available for compatibility;
        # the active L20 path uses the canonical 25-point objective below.
        self._full_origin_indices = list(self.MP_MCP_INDICES)
        self._root_direction_origins = list(self.MP_MCP_INDICES)
        self._root_direction_targets = list(self.MP_PIP_INDICES)
        self._full_first_indices = list(self.MP_PIP_INDICES)
        self._full_second_indices = list(self.MP_DIP_INDICES)
        self._distal_indices = list(self.MP_DIP_INDICES)
        self.huber_delta = retarget_config.get('huber_delta', 2.0)
        self.norm_delta = retarget_config.get('norm_delta', 0.04)

        # The MANUS-L20 runtime must always use the configured L20 URDF. The
        # bundled alternate hand descriptions are retained as reference assets only;
        # silently falling back to it would produce a valid-looking but wrong
        # kinematic model when an L20 environment variable is missing.
        urdf_override = opt_config.get('urdf_path')
        if not urdf_override:
            raise RuntimeError(
                "optimizer.urdf_path is required for the MANUS-L20 runtime; "
                "set L20_LEFT_URDF or L20_RIGHT_URDF before loading Retargeter"
            )
        urdf_path = Path(os.path.expanduser(os.path.expandvars(str(urdf_override))))
        if not urdf_path.is_absolute():
            yaml_dir = config.get('__yaml_dir')
            if yaml_dir is None:
                raise RuntimeError(
                    "optimizer.urdf_path is relative but config['__yaml_dir'] not set; "
                    "use Retargeter.from_yaml or set __yaml_dir explicitly"
                )
            urdf_path = (Path(yaml_dir) / urdf_path).resolve()
        if not urdf_path.exists():
            raise FileNotFoundError(f"optimizer.urdf_path not found: {urdf_path}")
        urdf_path = str(urdf_path)
        self.use_mimic_joints = bool(opt_config.get('use_mimic_joints', False))
        self.robot = RobotWrapper(
            urdf_path,
            hand_side=self.hand_side,
            use_mimic_joints=self.use_mimic_joints,
        )
        self.num_joints = self.robot.model.nq

        # Setup NLopt optimizer
        self.opt = nlopt.opt(nlopt.LD_SLSQP, self.num_joints)
        self.opt.set_maxeval(50)      # Reduced from 1000 for faster convergence with warm-start
        self.opt.set_ftol_abs(1e-4)   # Relaxed from 1e-6 for faster convergence
        self.opt.set_lower_bounds(self.robot.joint_limits[:, 0].tolist())
        self.opt.set_upper_bounds(self.robot.joint_limits[:, 1].tolist())

        # Link names are resolved from config; the active configuration targets L20.
        self._resolve_link_names(config)

        # Build link indices
        self._build_link_indices()

        # Store last solution for warm start
        self.last_qpos = None

    # Default link-name scheme for generic configurations. get_link_index
    # additionally tries the "{hand_side}_" prefix, so these unprefixed names
    # resolve to right_palm_link / right_finger1_link3 / ... on the bundled hands.
    _DEFAULT_LINK_NAMING = {
        "prefix": "",
        "palm": "palm_link",
        "fingers": ["finger1", "finger2", "finger3", "finger4", "finger5"],
        "tip": "{finger}_tip_link",
        "pip": "{finger}_link3",
        "dip": "{finger}_link4",
        "link1": "{finger}_link1",
    }


    def _resolve_link_names(self, config: dict):
        """Resolve the optimizer's required link names from config.

        Hand URDFs name their links differently — older models use
        ``right_finger1_link3`` while another model uses ``r_index_finger_middle`` — so
        ``optimizer.link_naming`` maps the optimizer's logical roles (palm and the
        per-finger tip / PIP / DIP / link1) onto whatever the URDF actually calls
        them, keeping the retargeting code URDF-agnostic. Omitting the block
        uses the generic fallback naming.

        ``fingers`` is ordered thumb..pinky. ``prefix`` is prepended to every
        name (e.g. ``r_``); per-finger templates use ``{finger}``.  A role may
        alternatively be an explicit five-element list, which is useful for a
        hand whose thumb names differ from its other fingers.
        """
        naming = dict(self._DEFAULT_LINK_NAMING)
        naming.update((config.get('optimizer') or {}).get('link_naming') or {})
        fingers = naming["fingers"]
        if len(fingers) != 5:
            raise ValueError(
                f"optimizer.link_naming.fingers must list exactly 5 fingers "
                f"(thumb..pinky), got {fingers!r}"
            )
        prefix = naming["prefix"]

        def per_finger(value, role):
            if isinstance(value, (list, tuple)):
                if len(value) != 5:
                    raise ValueError(
                        f"optimizer.link_naming.{role} must be a template or a "
                        f"five-element thumb..pinky list, got {value!r}"
                    )
                templates = value
            elif isinstance(value, str):
                templates = [value] * 5
            else:
                raise ValueError(
                    f"optimizer.link_naming.{role} must be a string or a list, "
                    f"got {type(value).__name__}"
                )
            return [prefix + template.format(finger=f) for template, f in zip(templates, fingers)]

        self.origin_link_name = prefix + naming["palm"]
        self.task_link_names = per_finger(naming["tip"], "tip")
        self.link3_names = per_finger(naming["pip"], "pip")
        self.link4_names = per_finger(naming["dip"], "dip")
        self.link1_names = per_finger(naming["link1"], "link1")

        flex_naming = (config.get("optimizer") or {}).get("flex_link_naming") or {}
        self.flex_link3_names = per_finger(
            flex_naming.get("pip", naming["pip"]),
            "flex_link_naming.pip",
        )
        self.flex_link4_names = per_finger(
            flex_naming.get("dip", naming["dip"]),
            "flex_link_naming.dip",
        )

    def _build_link_indices(self):
        """Build link indices for FK computation."""
        # Collect all needed link names
        all_link_names = (
            [self.origin_link_name] +
            self.task_link_names +
            self.link3_names +
            self.link4_names
        )
        self.computed_link_names = list(dict.fromkeys(all_link_names))
        self.computed_link_indices = [
            self.robot.get_link_index(name) for name in self.computed_link_names
        ]

        # Build index mappings
        self.origin_indices = [
            self.computed_link_names.index(self.origin_link_name)
            for _ in range(5)
        ]
        self.task_indices = [
            self.computed_link_names.index(name) for name in self.task_link_names
        ]
        self.link3_indices = [
            self.computed_link_names.index(name) for name in self.link3_names
        ]
        self.link4_indices = [
            self.computed_link_names.index(name) for name in self.link4_names
        ]

    @classmethod
    def from_yaml(cls, yaml_path: str, hand_side: str = None) -> "BaseOptimizer":
        """Create optimizer from YAML configuration file.

        Args:
            yaml_path: Path to YAML configuration file
            hand_side: Optional hand side override ('left' or 'right')

        Returns:
            Optimizer instance
        """
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)

        # Override hand_side if provided
        if hand_side is not None:
            if 'optimizer' not in config:
                config['optimizer'] = {}
            config['optimizer']['hand_side'] = hand_side

        return cls.from_config(config)

    @classmethod
    def from_config(cls, config: dict) -> "BaseOptimizer":
        """Create optimizer from configuration dict.

        Args:
            config: Configuration dict

        Returns:
            Optimizer instance
        """
        from .adaptive_analytical import AdaptiveOptimizerAnalytical
        from .vector import VectorOptimizer

        registry = {
            'AdaptiveOptimizerAnalytical': AdaptiveOptimizerAnalytical,
            'VectorOptimizer': VectorOptimizer,
        }
        opt_type = config.get('optimizer', {}).get('type', 'AdaptiveOptimizerAnalytical')

        if opt_type not in registry:
            raise ValueError(
                f"Unknown optimizer type: {opt_type}. "
                f"Supported: {sorted(registry)}"
            )
        return registry[opt_type](config)

    @abstractmethod
    def solve(
        self,
        mediapipe_keypoints: np.ndarray,
        last_qpos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve for joint angles.

        Args:
            mediapipe_keypoints: (21, 3) MediaPipe keypoints in wrist frame
            last_qpos: Initial guess for optimization (warm start)

        Returns:
            qpos: (num_joints,) joint angles
        """
        pass

    @abstractmethod
    def compute_cost(
        self,
        qpos: np.ndarray,
        mediapipe_keypoints: np.ndarray,
    ) -> float:
        """Compute cost for given joint angles.

        Args:
            qpos: Joint angles
            mediapipe_keypoints: (21, 3) MediaPipe keypoints

        Returns:
            cost: Total loss value
        """
        pass

    # =========================================================================
    # Common helper methods (shared by subclasses)
    # =========================================================================

    def _get_init_qpos(self, last_qpos: Optional[np.ndarray]) -> np.ndarray:
        """Get initial qpos for optimization (clipped to joint limits).

        Args:
            last_qpos: Optional last qpos from caller

        Returns:
            Initial qpos for optimization
        """
        if last_qpos is not None:
            init_qpos = np.asarray(last_qpos, dtype=np.float64)
        elif self.last_qpos is not None:
            init_qpos = self.last_qpos
        else:
            init_qpos = self.robot.joint_limits.mean(axis=1)

        return np.clip(
            init_qpos,
            self.robot.joint_limits[:, 0],
            self.robot.joint_limits[:, 1]
        )

    def _get_reg_qpos(self, last_qpos: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Get regularization qpos for norm_delta term.

        Args:
            last_qpos: Optional last qpos from caller

        Returns:
            Regularization qpos or None
        """
        if last_qpos is not None:
            return np.asarray(last_qpos, dtype=np.float64)
        elif self.last_qpos is not None:
            return self.last_qpos
        return None

    def _run_optimization(self, objective_fn, init_qpos: np.ndarray) -> np.ndarray:
        """Run NLopt optimization and update last_qpos.

        Args:
            objective_fn: NLopt objective function
            init_qpos: Initial qpos

        Returns:
            Optimized qpos
        """
        self.opt.set_min_objective(objective_fn)
        try:
            qpos = self.opt.optimize(init_qpos.tolist())
            qpos = np.array(qpos, dtype=np.float32)
        except RuntimeError as e:
            print(f"[{self.__class__.__name__}] Optimization failed: {e}")
            qpos = np.array(init_qpos, dtype=np.float32)
        self.last_qpos = qpos.astype(np.float64)
        return qpos

    def _compute_tip_vectors(self, keypoints: np.ndarray, scaling: float = 1.0) -> np.ndarray:
        """Compute wrist->tip vectors.

        Args:
            keypoints: (21, 3) MediaPipe keypoints in meters
            scaling: Global scaling factor

        Returns:
            vectors: (5, 3) tip vectors in cm
        """
        wrist = keypoints[self.MP_ORIGIN_IDX]
        vectors = np.array([
            keypoints[idx] - wrist for idx in self.MP_TIP_INDICES
        ]) * scaling * M_TO_CM
        return vectors.astype(np.float64)

    def _compute_tip_dirs(self, keypoints: np.ndarray) -> np.ndarray:
        """Compute the final active-link->tip direction vectors (normalized).

        Args:
            keypoints: (21, 3) MediaPipe keypoints

        Returns:
            tip_dirs: (5, 3) normalized direction vectors
        """
        tip_dirs = []
        for base_idx, tip_idx in zip(self._distal_indices, self.MP_TIP_INDICES):
            dir_vec = keypoints[tip_idx] - keypoints[base_idx]
            norm = np.linalg.norm(dir_vec)
            tip_dirs.append(dir_vec / (norm + 1e-8))
        return np.array(tip_dirs, dtype=np.float64)

    def _compute_root_pip_vectors(self, keypoints: np.ndarray) -> np.ndarray:
        """Compute the MCP->PIP/root direction vectors for five fingers.

        This helper uses the standard CMC/MCP->PIP contract for generic
        21-point callers. The active L20 path uses canonical 25-point segment
        directions instead.
        """
        origins = keypoints[self._root_direction_origins]
        pips = keypoints[self._root_direction_targets]
        return ((pips - origins) * M_TO_CM).astype(np.float64)

    def _compute_full_hand_vectors(
        self,
        keypoints: np.ndarray,
        scaling: np.ndarray,
        origin: str | list[str] | tuple[str, ...] = "wrist",
    ) -> np.ndarray:
        """Compute full-hand vectors from the wrist or each finger's MCP.

        Args:
            keypoints: (21, 3) MediaPipe keypoints in meters
            scaling: (5, 3) scaling factors for each finger and segment
            origin: ``wrist`` preserves the global-hand loss. ``mcp``
                compares each finger in its local MCP frame. A five-entry
                sequence selects the reference independently for
                thumb/index/middle/ring/pinky.

        Returns:
            vectors: (15, 3) vectors in cm for the 21-point thumb companion.
        """
        if isinstance(origin, str):
            origin_by_finger = [origin] * 5
        else:
            origin_by_finger = list(origin)
        if len(origin_by_finger) != 5 or any(
            value not in ("wrist", "mcp") for value in origin_by_finger
        ):
            raise ValueError(
                "full hand origin must be 'wrist', 'mcp', or five entries "
                "ordered thumb/index/middle/ring/pinky"
            )
        origins = np.repeat(keypoints[self.MP_ORIGIN_IDX][None, :], 5, axis=0)
        mcp_mask = np.asarray([value == "mcp" for value in origin_by_finger])
        origins[mcp_mask] = keypoints[self._full_origin_indices][mcp_mask]

        first_vectors = (keypoints[self._full_first_indices] - origins) * scaling[:, 0:1]

        second_vectors = (keypoints[self._full_second_indices] - origins) * scaling[:, 1:2]

        tip_vectors = (keypoints[self.MP_TIP_INDICES] - origins) * scaling[:, 2:3]

        # Concatenate and convert to cm
        vectors = np.vstack([first_vectors, second_vectors, tip_vectors]) * M_TO_CM
        return vectors.astype(np.float64)
