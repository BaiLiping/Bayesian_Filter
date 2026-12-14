"""Distribution, log-space normalization and resampling reference checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import multivariate_normal

from bayesian_filter.distributions import (
    Gaussian,
    GaussianMixture,
    Particles,
    moment_match,
    moments,
    normalize_log_weights,
    normalize_weights,
    systematic,
)


def test_weighted_mixture_preserves_conditional_and_between_state_uncertainty():
    a = Gaussian([-1.0, 0.0], np.eye(2), "a")
    b = Gaussian([3.0, 0.0], 2 * np.eye(2), "b")
    mixture = GaussianMixture([a, b], [1, 3])
    expected = mixture.moments()
    assert_allclose(expected.mean, [2.0, 0.0])
    assert_allclose(expected.covariance, np.diag([4.75, 1.75]))
    assert expected.detection == "b"
    samples = mixture.sample(np.random.default_rng(42), 40000)
    assert_allclose(samples.mean(axis=0), expected.mean, atol=0.03)
    assert_allclose(np.cov(samples.T), expected.covariance, atol=0.08)
    z = np.array([[0, 1], [1, -1]])
    pdf = sum(
        w * multivariate_normal.pdf(z, c.mean, c.covariance)
        for w, c in zip(mixture.weights, mixture.components, strict=True)
    )
    assert_allclose(np.exp(mixture.logpdf(z)), pdf)
    assert moment_match([a], [0.3]) is a


def test_log_space_and_deterministic_resampling():
    assert_allclose(normalize_log_weights([-10000, -10000, -np.inf]), [0.5, 0.5, 0])
    rng = np.random.default_rng(42)
    original = Particles([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]], [1, 0, 3])
    assert original.effective_size == pytest.approx(1.6)
    assert_array_equal(systematic(original.weights, rng, 4), [0, 2, 2, 2])
    sampled = original.resample(rng, 4)
    assert_allclose(sampled.weights, 0.25)
    assert_allclose(sampled.moments().mean, [2.25, 3.0])
    assert_allclose(original.weights, [0.25, 0, 0.75])


def test_wrapped_moments_and_within_covariance():
    x = np.array([[1.0, -np.pi + 0.1], [1.0, np.pi - 0.1]])
    result = moments([0.5, 0.5], x, [np.eye(2), np.eye(2)], angles=(1,))
    assert abs(result.mean[1]) == pytest.approx(np.pi)
    assert_allclose(result.covariance, np.diag([1.0, 1.01]), atol=1e-14)


@pytest.mark.parametrize(
    "weights", [[], [-0.1, 1.1], [0.0, 0.0], [np.nan], [np.inf], [[1.0, 2.0]]]
)
def test_bad_weights(weights):
    with pytest.raises(ValueError):
        normalize_weights(weights)
    with pytest.raises(ValueError):
        systematic(weights, np.random.default_rng(0))


@pytest.mark.parametrize(
    "invalid",
    [
        lambda: Gaussian([1, 2], np.eye(1)),
        lambda: Particles([[1, 2]], [0.1, 0.9]),
        lambda: Particles([]),
        lambda: GaussianMixture([Gaussian([0], [[1]])], [0.5, 0.5]),
        lambda: normalize_log_weights([-np.inf, -np.inf]),
        lambda: systematic([1], np.random.default_rng(0), 0),
    ],
)
def test_invalid_distributions(invalid):
    with pytest.raises(ValueError):
        invalid()
