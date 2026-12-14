"""Checks shared by the public models and state constructors."""

import numpy as np


def axes(d):
    if type(d) is not int or d not in (2, 3):
        raise ValueError("dimensions must be 2 or 3")
    return d


def interval(dt):
    if not 0 < dt < np.inf:
        raise ValueError("dt must be positive and finite")
    return float(dt)


def scale(value):
    if not 0 <= value < np.inf:
        raise ValueError("Standard deviations must be finite and nonnegative")
    return float(value)


def covariance(matrix, dimension, *, positive=False):
    a = np.asarray(matrix, dtype=float)
    if a.shape != (dimension, dimension) or not np.isfinite(a).all():
        raise ValueError("Covariance must be finite and match the vector dimension")
    if not np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Covariance must be symmetric")
    eigenvalues = np.linalg.eigvalsh(a)
    if positive and eigenvalues[0] <= 0:
        raise ValueError("Measurement covariance must be positive definite")
    if eigenvalues[0] < -1e-12 * max(1, eigenvalues[-1]):
        raise ValueError("Covariance must be positive semidefinite")
    return a
