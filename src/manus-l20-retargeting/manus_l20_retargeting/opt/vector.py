"""Key-vector-based retargeting optimizer."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .base import BaseOptimizer, M_TO_CM, huber_loss_np, huber_loss_grad_np


class VectorOptimizer(BaseOptimizer):
    """Key-vector-based retargeting optimizer.

    Minimizes distances between corresponding human-robot vector pairs.
    Each vector is defined by an (origin_link, task_link) pair on the robot,
    matched to a corresponding (origin_kp, task_kp) pair of MediaPipe keypoints.

    Reference:
        arxiv 2506.11916, dex-retargeting VectorOptimizer

    Loss:
        L(q) = (1/N) * sum_i Huber( ||robot_vec[i] - scale[i] * target_vec[i]|| )
             + norm_delta * ||q - q_prev||^2

        robot_vec[i] = FK(task_link[i]) - FK(origin_link[i])
        target_vec[i] = mp_kp[task_kp[i]] - mp_kp[origin_kp[i]]

    The MANUS-L20 runtime does not select this optimizer. It remains available
    for experiments that provide an explicit ``retarget.key_vectors`` list.
    """

    def __init__(self, config: dict):
        super().__init__(config)

        retarget_config = config.get('retarget', {})

        kv_config = retarget_config.get('key_vectors', self._default_key_vectors())
        if not kv_config:
            raise ValueError("key_vectors must be a non-empty list")

        mp_kp_max = 20  # MediaPipe hand: 21 keypoints indexed 0..20
        for i, kv in enumerate(kv_config):
            for key in ('origin', 'task', 'origin_kp', 'task_kp'):
                if key not in kv:
                    raise ValueError(f"key_vectors[{i}] missing required field '{key}'")
            if not isinstance(kv['origin'], str) or not isinstance(kv['task'], str):
                raise ValueError(f"key_vectors[{i}]: 'origin' and 'task' must be strings")
            for key in ('origin_kp', 'task_kp'):
                if not isinstance(kv[key], int) or not (0 <= kv[key] <= mp_kp_max):
                    raise ValueError(
                        f"key_vectors[{i}]: '{key}' must be int in [0, {mp_kp_max}], "
                        f"got {kv[key]!r}"
                    )
            if 'scale' in kv and not isinstance(kv['scale'], (int, float)):
                raise ValueError(
                    f"key_vectors[{i}]: 'scale' must be numeric, "
                    f"got {type(kv['scale']).__name__}"
                )

        self._origin_link_names_kv: List[str] = [kv['origin'] for kv in kv_config]
        self._task_link_names_kv: List[str] = [kv['task'] for kv in kv_config]
        self._origin_kp_indices = np.array(
            [kv['origin_kp'] for kv in kv_config], dtype=int
        )
        self._task_kp_indices = np.array(
            [kv['task_kp'] for kv in kv_config], dtype=int
        )
        self._vector_scalings = np.array(
            [kv.get('scale', 1.0) for kv in kv_config], dtype=np.float64
        )
        self.num_vectors = len(kv_config)

        # Deduplicate links to avoid redundant FK/Jacobian computations.
        all_link_names = list(dict.fromkeys(
            self._origin_link_names_kv + self._task_link_names_kv
        ))
        self._kv_computed_link_names = all_link_names
        self._kv_computed_link_indices = [
            self.robot.get_link_index(name) for name in all_link_names
        ]
        self._kv_origin_indices = np.array(
            [all_link_names.index(name) for name in self._origin_link_names_kv],
            dtype=int,
        )
        self._kv_task_indices = np.array(
            [all_link_names.index(name) for name in self._task_link_names_kv],
            dtype=int,
        )

    @staticmethod
    def _default_key_vectors() -> list:
        """Return the historical 15-vector configuration.

        Custom L20 configurations should provide explicit link names because
        these defaults refer to the original generic hand description.
        """
        return [
            {'origin': 'palm_link', 'task': 'finger1_link3', 'origin_kp': 0, 'task_kp': 2, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger1_link4', 'origin_kp': 0, 'task_kp': 3, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger1_tip_link', 'origin_kp': 0, 'task_kp': 4, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger2_link3', 'origin_kp': 0, 'task_kp': 6, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger2_link4', 'origin_kp': 0, 'task_kp': 7, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger2_tip_link', 'origin_kp': 0, 'task_kp': 8, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger3_link3', 'origin_kp': 0, 'task_kp': 10, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger3_link4', 'origin_kp': 0, 'task_kp': 11, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger3_tip_link', 'origin_kp': 0, 'task_kp': 12, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger4_link3', 'origin_kp': 0, 'task_kp': 14, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger4_link4', 'origin_kp': 0, 'task_kp': 15, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger4_tip_link', 'origin_kp': 0, 'task_kp': 16, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger5_link3', 'origin_kp': 0, 'task_kp': 18, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger5_link4', 'origin_kp': 0, 'task_kp': 19, 'scale': 1.0},
            {'origin': 'palm_link', 'task': 'finger5_tip_link', 'origin_kp': 0, 'task_kp': 20, 'scale': 1.0},
        ]

    def _compute_target_vectors(self, keypoints: np.ndarray) -> np.ndarray:
        """Compute scaled target vectors from 21-point keypoints in meters."""
        origin_kp = keypoints[self._origin_kp_indices]
        task_kp = keypoints[self._task_kp_indices]
        vectors = (task_kp - origin_kp) * self._vector_scalings[:, None] * M_TO_CM
        return vectors.astype(np.float64)

    def _loss_and_grad(
        self,
        qpos: np.ndarray,
        target_vectors: np.ndarray,
        last_qpos: Optional[np.ndarray],
    ) -> tuple[float, np.ndarray]:
        """Compute vector loss and its analytical gradient."""
        qpos = np.asarray(qpos, dtype=np.float64)
        self.robot.compute_forward_kinematics(qpos)
        positions = np.array([
            self.robot.get_link_pose(index)[:3, 3]
            for index in self._kv_computed_link_indices
        ], dtype=np.float64) * M_TO_CM
        jacobians = self.robot.compute_all_jacobians_batch(
            qpos, self._kv_computed_link_indices
        ) * M_TO_CM

        origin_pos = positions[self._kv_origin_indices]
        task_pos = positions[self._kv_task_indices]
        robot_vectors = task_pos - origin_pos
        difference = robot_vectors - target_vectors
        distances = np.linalg.norm(difference, axis=1)

        total_loss = np.mean(huber_loss_np(distances, self.huber_delta))
        huber_grad = huber_loss_grad_np(distances, self.huber_delta)
        difference_normalized = difference / (distances[:, None] + 1e-8)

        total_grad = np.zeros(self.num_joints, dtype=np.float64)
        for index in range(self.num_vectors):
            jacobian_difference = (
                jacobians[self._kv_task_indices[index]]
                - jacobians[self._kv_origin_indices[index]]
            )
            total_grad += (
                huber_grad[index] / self.num_vectors
            ) * (difference_normalized[index] @ jacobian_difference)

        if last_qpos is not None:
            delta = qpos - last_qpos
            total_loss += self.norm_delta * np.sum(delta ** 2)
            total_grad += 2.0 * self.norm_delta * delta

        return total_loss, total_grad

    def _get_objective(
        self,
        target_vectors: np.ndarray,
        last_qpos: Optional[np.ndarray],
    ):
        target_vectors = np.asarray(target_vectors, dtype=np.float64)
        if last_qpos is not None:
            last_qpos = np.asarray(last_qpos, dtype=np.float64)

        def objective(x: np.ndarray, grad_out: np.ndarray) -> float:
            loss, gradient = self._loss_and_grad(
                np.asarray(x, dtype=np.float64), target_vectors, last_qpos
            )
            if grad_out.size > 0:
                grad_out[:] = gradient
            return float(loss)

        return objective

    def solve(
        self,
        mediapipe_keypoints: np.ndarray,
        last_qpos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve for joint angles from 21-point keypoints."""
        mediapipe_keypoints = np.asarray(mediapipe_keypoints, dtype=np.float64)
        if mediapipe_keypoints.shape != (21, 3):
            raise ValueError(f"Expected shape (21, 3), got {mediapipe_keypoints.shape}")

        target_vectors = self._compute_target_vectors(mediapipe_keypoints)
        reg_qpos = self._get_reg_qpos(last_qpos)
        init_qpos = self._get_init_qpos(last_qpos)
        objective_fn = self._get_objective(target_vectors, reg_qpos)
        return self._run_optimization(objective_fn, init_qpos)

    def compute_cost(
        self,
        qpos: np.ndarray,
        mediapipe_keypoints: np.ndarray,
    ) -> float:
        """Compute vector loss for a qpos/keypoint pair."""
        target_vectors = self._compute_target_vectors(
            np.asarray(mediapipe_keypoints, dtype=np.float64)
        )
        loss, _ = self._loss_and_grad(
            np.asarray(qpos, dtype=np.float64), target_vectors, None
        )
        return float(loss)
