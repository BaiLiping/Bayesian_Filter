"""Weighted samples, moments and low-variance resampling."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from ..measurement import wrap
from .gaussian import Gaussian


def normalize_weights(weights):
    w = np.asarray(weights, dtype=float)
    total = w.sum()
    if w.ndim != 1 or not 0 < total < np.inf or np.any(w < 0):
        raise ValueError("Weights must be a nonnegative vector with positive finite mass")
    return w / total


def normalize_log_weights(log_weights):
    """Normalize in log space. An impossible sample can have weight -inf."""
    log_w = np.asarray(log_weights, dtype=float)
    total = logsumexp(log_w)
    if log_w.ndim != 1 or not np.isfinite(total):
        raise ValueError("Log weights must have positive finite total mass")
    return np.exp(log_w - total)


def systematic(weights, rng, count=None):
    """Return ancestor indices. The input samples are never changed."""
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or not len(w) or not np.all(w >= 0):
        raise ValueError("Expected a nonempty vector of nonnegative weights")
    count = len(w) if count is None else count
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("Expected a positive sample count")
    cdf = np.cumsum(w)
    if not 0 < cdf[-1] < np.inf:
        raise ValueError("Expected finite positive weight")
    if abs(cdf[-1] - 1) > 1e-12:
        cdf /= cdf[-1]
    cdf[-1] = 1.0
    positions = (rng.random() + np.arange(count)) / count
    return np.searchsorted(cdf, positions, side="right")


def weighted_mean(weights, samples, angles=()):
    """Normalized weights can be signed for an unscented transform."""
    mean = weights @ samples
    for i in angles:
        mean[i] = np.arctan2(weights @ np.sin(samples[:, i]), weights @ np.cos(samples[:, i]))
    return mean


def deviations(samples, mean, angles=()):
    delta = samples - mean
    for i in angles:
        delta[..., i] = wrap(delta[..., i])
    return delta


def moments(prob, means, covariances=None, *, angles=()):
    """Match normalized samples or conditional Gaussians by total covariance."""
    prob, means = np.asarray(prob), np.asarray(means)
    mean = weighted_mean(prob, means, angles)
    delta = deviations(means, mean, angles)
    cov = (delta.T * prob) @ delta
    if covariances is not None:
        cov += np.einsum("i,ijk->jk", prob, covariances)
    return Gaussian(mean, (cov + cov.T) / 2)


@dataclass(frozen=True)
class Particles:
    """One row per sample. Weights are normalized on construction."""

    samples: np.ndarray
    weights: np.ndarray | None = None

    def __post_init__(self):
        x = np.asarray(self.samples, dtype=float)
        if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
            raise ValueError("Expected a finite, nonempty matrix of particles")
        w = (
            np.full(len(x), 1 / len(x))
            if self.weights is None
            else normalize_weights(self.weights)
        )
        if len(x) != len(w):
            raise ValueError("Each particle requires a weight")
        object.__setattr__(self, "samples", x)
        object.__setattr__(self, "weights", w)

    @property
    def effective_size(self):
        return float(1 / (self.weights @ self.weights))

    def moments(self, *, angles=()):
        return moments(self.weights, self.samples, angles=angles)

    def resample(self, rng, count=None):
        return Particles(self.samples[systematic(self.weights, rng, count)])
