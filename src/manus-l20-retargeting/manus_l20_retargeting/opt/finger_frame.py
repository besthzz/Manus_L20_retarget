"""Geodesic orientation loss helpers for Native-25 fingertip frames."""

from __future__ import annotations

import numpy as np


def so3_log(rotation: np.ndarray) -> np.ndarray:
    """Return the rotation vector for a proper 3x3 rotation matrix."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("SO(3) logarithm expects a finite 3x3 matrix")
    cosine = float(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    antisymmetric = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=np.float64,
    )
    if angle < 1e-7:
        return 0.5 * antisymmetric
    if np.pi - angle < 1e-5:
        values, vectors = np.linalg.eigh((matrix + np.eye(3)) * 0.5)
        axis = vectors[:, int(np.argmax(values))]
        if np.linalg.norm(antisymmetric) > 1e-7:
            if np.dot(axis, antisymmetric) < 0.0:
                axis = -axis
        else:
            pivot = int(np.argmax(np.abs(axis)))
            if axis[pivot] < 0.0:
                axis = -axis
        return angle * axis / np.linalg.norm(axis)
    return (angle / (2.0 * np.sin(angle))) * antisymmetric


def _right_jacobian_inverse(rotation_vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(rotation_vector, dtype=np.float64)
    angle = float(np.linalg.norm(vector))
    x, y, z = vector
    skew = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )
    if angle < 1e-5:
        coefficient = 1.0 / 12.0 + angle * angle / 720.0
    else:
        half = 0.5 * angle
        coefficient = (1.0 - half / np.tan(half)) / (angle * angle)
    return np.eye(3) + 0.5 * skew + coefficient * (skew @ skew)


def orientation_loss_and_grad(
    target_rotation: np.ndarray,
    actual_rotation: np.ndarray,
    world_angular_jacobian: np.ndarray,
    weight: float,
    tolerance_rad: float,
) -> tuple[float, np.ndarray]:
    """Return the squared geodesic SO(3) error and joint-space gradient."""
    target = np.asarray(target_rotation, dtype=np.float64)
    actual = np.asarray(actual_rotation, dtype=np.float64)
    jacobian = np.asarray(world_angular_jacobian, dtype=np.float64)
    if target.shape != (3, 3) or actual.shape != (3, 3):
        raise ValueError("orientation loss expects two 3x3 rotations")
    if jacobian.ndim != 2 or jacobian.shape[0] != 3:
        raise ValueError("world angular Jacobian must have shape (3, nq)")
    if (
        not np.isfinite(target).all()
        or not np.isfinite(actual).all()
        or not np.isfinite(jacobian).all()
        or not np.isfinite(weight)
        or weight < 0.0
        or not np.isfinite(tolerance_rad)
        or tolerance_rad <= 0.0
    ):
        raise ValueError("orientation loss parameters must be finite and valid")

    error = so3_log(target @ actual.T)
    inverse_tolerance_squared = 1.0 / (tolerance_rad * tolerance_rad)
    loss = 0.5 * weight * float(np.dot(error, error)) * inverse_tolerance_squared
    gradient = -weight * inverse_tolerance_squared * (
        error @ _right_jacobian_inverse(error) @ jacobian
    )
    return loss, gradient
