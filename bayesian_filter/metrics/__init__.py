"""Assignment errors for unordered sets and trajectory errors for paired data."""

import numpy as np

from .gospa import GOSPA, _positions, calculate_gospa


def calculate_ospa(targets, tracks, c=10.0, p=2, *, dimensions=2):
    """OSPA is GOSPA with alpha=1 normalized by the larger cardinality."""
    score = calculate_gospa(targets, tracks, c, p, 1, dimensions=dimensions)
    count = max(len(_positions(targets, dimensions)), len(_positions(tracks, dimensions)))
    return score.distance / count ** (1 / p) if count else 0.0


def rmse(reference, estimates, *, axis=None):
    """Root mean squared error over paired, equally shaped arrays."""
    truth, estimated = np.asarray(reference, float), np.asarray(estimates, float)
    if truth.shape != estimated.shape or not truth.size:
        raise ValueError("Expected nonempty arrays with the same shape")
    errors = estimated - truth
    if not np.isfinite(errors).all():
        raise ValueError("Errors must be finite")
    return np.sqrt(np.mean(errors**2, axis=axis))


__all__ = ["GOSPA", "calculate_gospa", "calculate_ospa", "rmse"]
