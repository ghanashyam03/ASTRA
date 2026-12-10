"""Small, allocation-light vector helpers for hot loops in the physics core."""

from __future__ import annotations

import numpy as np


def cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product of two 3-vectors.

    Numerically identical to ``np.cross(a, b)`` for 3-element inputs, but avoids
    ``np.cross``'s general-axis overhead, which dominates small-vector workloads
    such as Lambert solves inside global optimizers.
    """
    a0, a1, a2 = float(a[0]), float(a[1]), float(a[2])
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], dtype=np.float64)
