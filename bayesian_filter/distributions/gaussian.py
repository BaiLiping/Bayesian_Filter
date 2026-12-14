"""State moments shared by filters. Tracker-specific metadata is optional."""

from dataclasses import dataclass

import numpy as np

from ..association.gating import gaussian_logpdf


@dataclass(frozen=True)
class Gaussian:
    """Vector mean and covariance. An optional detection can travel with a track."""

    mean: np.ndarray
    covariance: np.ndarray
    detection: object | None = None

    def __post_init__(self):
        # Keep construction lightweight for large batches of association hypotheses.
        m = np.asarray(self.mean, dtype=float)
        p = np.asarray(self.covariance, dtype=float)
        if m.ndim != 1 or not m.size or p.shape != (m.size, m.size):
            raise ValueError("Expected a vector mean and a matching square covariance")
        if not np.isfinite(m).all() or not np.isfinite(p).all():
            raise ValueError("State moments must be finite")
        object.__setattr__(self, "mean", m)
        object.__setattr__(self, "covariance", p)

    def logpdf(self, points):
        return gaussian_logpdf(np.asarray(points) - self.mean, self.covariance)

    def sample(self, rng, count=1):
        return rng.multivariate_normal(
            self.mean, self.covariance, size=count, check_valid="raise"
        )
