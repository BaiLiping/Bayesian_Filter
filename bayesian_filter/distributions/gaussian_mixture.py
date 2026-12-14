"""Gaussian mixtures. Keep intensity mass separate from normalized weights."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .gaussian import Gaussian
from .particles import normalize_weights


def moment_match(states, weights):
    """Preserve both within-component covariance and the spread of component means."""
    probabilities = normalize_weights(weights)
    if len(states) != len(probabilities):
        raise ValueError("Expected one weight per state")
    if len(states) == 1:
        return states[0]
    means = np.stack([state.mean for state in states])
    mean = probabilities @ means
    delta = means - mean
    within = np.stack([state.covariance for state in states])
    covariance = np.einsum("i,ijk->jk", probabilities, within) + delta.T @ (
        probabilities[:, None] * delta
    )
    strongest = states[int(np.argmax(probabilities))]
    return Gaussian(mean, covariance, strongest.detection)


@dataclass(frozen=True)
class GaussianMixture:
    components: tuple[Gaussian, ...]
    weights: np.ndarray

    def __post_init__(self):
        w = normalize_weights(self.weights)
        components = tuple(self.components)
        if len(components) != len(w) or len({c.mean.shape for c in components}) != 1:
            raise ValueError("Expected one weight per component and matching dimensions")
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "weights", w)

    def moments(self):
        return moment_match(self.components, self.weights)

    def logpdf(self, points):
        terms = [
            np.log(w) + c.logpdf(points)
            for c, w in zip(self.components, self.weights, strict=True)
            if w
        ]
        return logsumexp(terms, axis=0)

    def sample(self, rng, count=1):
        indices = rng.choice(len(self.components), size=count, p=self.weights)
        out = np.empty((count, len(self.components[0].mean)))
        for i in np.unique(indices):
            mask = indices == i
            out[mask] = self.components[i].sample(rng, mask.sum())
        return out
