"""Finite moment states for polynomial score matching."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .._checks import covariance
from .._polynomial import combine, powers
from .gaussian import Gaussian


@dataclass(frozen=True)
class ScoreMoments:
    """Mean and central moments indexed by exponent tuples, including m[0] = 1."""

    mean: np.ndarray
    central_moments: Mapping[tuple[int, ...], float]
    detection: object | None = None

    def __post_init__(self):
        mean = np.asarray(self.mean, dtype=float)
        if mean.ndim != 1 or not mean.size or not np.isfinite(mean).all():
            raise ValueError("Expected a finite mean vector")
        n = len(mean)
        m = dict(self.central_moments)
        degree = max(map(sum, m), default=0)
        if (
            degree < 2
            or m.keys() != set(powers(n, degree))
            or not np.isfinite(list(m.values())).all()
        ):
            raise ValueError("Expected all finite central moments through the tracked degree")
        if m[(0,) * n] != 1 or any(m[e] != 0 for e in powers(n, 1)[1:]):
            raise ValueError("Expected unit mass and zero first central moments")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "central_moments", MappingProxyType(m))
        covariance(self.covariance, n)

    @property
    def covariance(self):
        axes = powers(len(self.mean), 1)[1:]
        return np.array([[self.central_moments[combine(i, j)] for j in axes] for i in axes])

    def moments(self):
        """Return the Gaussian with the same mean and covariance."""
        return Gaussian(self.mean, self.covariance, self.detection)
