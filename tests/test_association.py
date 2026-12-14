"""Compare against enumeration, analytic likelihoods and frame-level metrics."""

from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import chi2, multivariate_normal

from bayesian_filter.association import (
    chi_square_gate,
    gaussian_likelihood,
    gaussian_logpdf,
    mahalanobis_squared,
    sum_product,
)
from bayesian_filter.metrics import calculate_gospa, calculate_ospa, rmse


@pytest.mark.parametrize("d", [1, 2, 3, 5])
def test_gate_and_correlated_likelihoods(d):
    assert chi_square_gate(0.95, d) == pytest.approx(chi2.ppf(0.95, d))
    p = np.eye(d) + 0.2 * np.ones((d, d))
    r = np.array([np.zeros(d), np.ones(d), np.full(d, 30.0)])
    expected = multivariate_normal.logpdf(r, cov=p)
    assert_allclose(gaussian_logpdf(r, p), expected)
    assert_allclose(gaussian_likelihood(mahalanobis_squared(r, p), p), np.exp(expected))
    assert gaussian_logpdf(r, p, gate=chi_square_gate(0.95, d))[2] == -np.inf
    assert_allclose(mahalanobis_squared(r, p), np.sum((r @ np.linalg.inv(p)) * r, axis=1))
    assert_allclose(
        mahalanobis_squared(r[1], np.stack((p, 2 * p))), [d / (1 + 0.2 * d), d / (2 + 0.4 * d)]
    )
    assert gaussian_logpdf(np.empty((0, d)), p).shape == (0,)


def test_tree_assignment_agrees_with_enumeration():
    hits = np.array([[0.15, 0.28, 0], [0, 0.32, 0.6]])
    misses = np.array([0.22, 0.13])
    unused = np.array([0.1, 0.8, 0.42])
    expected = np.zeros((2, 4))
    total = 0.0
    for a, b in product(range(-1, 3), repeat=2):
        if a == b and a >= 0:
            continue
        score = np.prod([unused[j] for j in range(3) if j not in (a, b)])
        for i, j in enumerate((a, b)):
            score *= misses[i] if j == -1 else hits[i, j]
        expected[0, a + 1] += score
        expected[1, b + 1] += score
        total += score
    result = sum_product(misses, hits, unused)
    assert result.converged
    assert_allclose(np.column_stack([result.miss, result.hit]), expected / total)
    assert_allclose(result.hit.sum(axis=0) + result.unused, 1.0)
    assert_array_equal(result.to_track[hits == 0], 0.0)


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (4, 0), (2, 3)])
def test_empty_graph(shape):
    n, m = shape
    g = sum_product(np.ones(n), np.zeros(shape), np.ones(m))
    assert g.iterations == 0 and g.converged
    assert_array_equal(g.miss, np.ones(n))
    assert_array_equal(g.unused, np.ones(m))


def test_raw_and_clutter_normalized_weights_agree():
    rng = np.random.default_rng(18)
    for _ in range(25):
        n, m = rng.integers(1, 6, size=2)
        misses = rng.uniform(0.1, 0.8, n)
        hits = rng.uniform(0.0, 0.5, (n, m)) * (rng.random((n, m)) > 0.25)
        clutter = rng.uniform(0.01, 0.3, m)
        births = rng.uniform(0.01, 0.3, m)
        raw = sum_product(misses, hits, births + clutter, tolerance=1e-12, convergence="mixed")
        scaled = sum_product(misses, hits / clutter, 1 + births / clutter, tolerance=1e-12)
        assert raw.converged and scaled.converged
        for key in ["miss", "hit", "unused"]:
            assert_allclose(getattr(raw, key), getattr(scaled, key), atol=1e-10)


def test_dominant_edge_and_iteration_limit():
    result = sum_product([0.1], [[1e25, 2]], [1.0, 2.0])
    assert result.to_measurement[0, 0] == pytest.approx(1e25 / 1.1)
    g = sum_product([0.03, 0.02], [[1, 5], [2, 2]], [0.05, 0.05], max_iterations=1)
    assert not g.converged and g.iterations == 1
    assert_allclose(g.miss + g.hit.sum(axis=1), 1)
    assert_allclose(g.unused + g.hit.sum(axis=0), 1)


@pytest.mark.parametrize(
    "invalid",
    [
        lambda: chi_square_gate(1.0, 3),
        lambda: chi_square_gate(0.8, 0),
        lambda: sum_product([0.0], [[1.0]], [1.0]),
        lambda: sum_product([0.2], [1.0], [1.0]),
        lambda: sum_product([0.2], [[1.0]], [0.0]),
        lambda: sum_product([0.2], [[-1.0]], [1.0]),
        lambda: calculate_ospa([], [], c=0.0),
        lambda: rmse([1, 2], [1]),
    ],
)
def test_errors(invalid):
    with pytest.raises(ValueError):
        invalid()


def test_metrics_on_empty_unbalanced_and_truncated_sets():
    assert calculate_ospa([], []) == 0
    assert calculate_ospa([], [[0, 0]]) == 10
    assert calculate_ospa([[0, 0], [3, 4]], [[0, 0]]) == pytest.approx(np.sqrt(50))
    assert calculate_ospa([[0, 0]], [[20, 0]], c=3, p=1) == 3
    result = calculate_gospa([[0, 0], [3, 4]], [[0, 0]])
    assert (result.assignment, result.missed, result.false) == ({0: 0}, 50, 0)
    assert calculate_gospa([[0, 0, 1]], [[0, 0, 4]], dimensions=3).distance == 3
    assert_allclose(rmse([[1, 2], [3, 4]], [[0, 4], [2, 6]], axis=0), [1, 2])
