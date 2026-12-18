"""Standing pose interpolation from the v5.2 SMPL module."""

from __future__ import annotations

import numpy as np
from q1_kinematics_np import quat_wxyz_to_mat


def interpolate_rotation(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        return quat_wxyz_to_mat(a + weight * (b - a))
    angle = np.arccos(np.clip(dot, 0.0, 1.0))
    q = (np.sin((1.0 - weight) * angle) * a + np.sin(weight * angle) * b) / np.sin(angle)
    return quat_wxyz_to_mat(q)
