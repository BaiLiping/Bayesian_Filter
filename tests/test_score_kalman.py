"""Gaussian limits, nonlinear moment evolution and independent SKF references."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad_vec

from bayesian_filter import Gaussian, KalmanFilter, ScoreKalmanFilter, ScoreMoments
from bayesian_filter.filters._score import closure_map, score_match
from bayesian_filter.measurement import (
    Cartesian,
    LinearMeasurement,
    PolynomialMeasurement,
    RangeBearing,
)
from bayesian_filter.motion import ConstantVelocity, CoordinatedTurn, PolynomialMotion, Static


def test_quadratic_update_once_and_known_coordinate():
    motion = Static(2)
    sensor = Cartesian(covariance=[[1, 0.3], [0.3, 0.8]])
    solver = ScoreKalmanFilter(motion, sensor)
    kalman = KalmanFilter(motion, sensor)
    prior = Gaussian([1, 2], np.diag([1, 0]), detection=object())
    actual = expected = prior
    for z in ([3, 1], [1, 5]):
        actual = solver.update(actual, z)
        expected = kalman.update(expected, z)
        assert isinstance(actual, Gaussian)
        assert actual.detection is prior.detection
        assert_allclose(actual.mean, expected.mean, atol=1e-13)
        assert_allclose(actual.covariance, expected.covariance, atol=1e-13)


@pytest.mark.parametrize("order", [3, 4])
def test_higher_order_gaussian_limit_and_recentering(order):
    motion = Static(2, drift_std=0.1)
    sensor = Cartesian(covariance=[[0.4, 0.1], [0.1, 0.7]])
    solver = ScoreKalmanFilter(motion, sensor, order=order)
    kalman = KalmanFilter(motion, sensor)
    prior = Gaussian([80, -20], [[0.3, -0.1], [-0.1, 0.5]], detection=object())
    actual = expected = prior
    for z in ([80.2, -19.5], None, [179.7, -120.1]):
        actual = solver.step(actual, z, dt=0.5)
        expected = kalman.step(expected, z, dt=0.5)
        assert isinstance(actual, ScoreMoments)
        assert actual.moments().detection is prior.detection
        assert_allclose(actual.mean, expected.mean, atol=1e-11, rtol=0)
        assert_allclose(actual.covariance, expected.covariance, atol=1e-11)
        p = expected.covariance
        assert_allclose(actual.central_moments[(3, 0)], 0, atol=1e-11)
        assert_allclose(actual.central_moments[(2, 2)], p[0, 0] * p[1, 1] + 2 * p[0, 1] ** 2)


def test_linear_transition_preserves_non_gaussian_moments():
    motion = ConstantVelocity(2, 0.3)
    solver = ScoreKalmanFilter(motion, Cartesian(), order=3)
    # Independent Gaussian positions and velocities except for skew in vx.
    gaussian = solver.update(Gaussian(np.zeros(4), np.eye(4)), [0, 0])
    moments = dict(gaussian.central_moments)
    moments[(0, 0, 3, 0)] = 0.2
    state = ScoreMoments(gaussian.mean, moments)
    pred = solver.predict(state, 0.5)
    reference = KalmanFilter(motion, Cartesian()).predict(state.moments(), 0.5)
    assert_allclose(pred.covariance, reference.covariance)
    assert_allclose(pred.central_moments[(3, 0, 0, 0)], 0.5**3 * 0.2)
    assert_allclose(pred.central_moments[(4, 0, 0, 0)], 3 * reference.covariance[0, 0] ** 2)
    assert state.central_moments[(3, 0, 0, 0)] == 0


def test_prediction_with_quadratic_drift_and_additive_noise():
    # X is constant and Y(t) = Y(0) + t X² + 0.2 W(t). These moments are exact.
    motion = PolynomialMotion({(2, 0): [0, 1]}, diffusion=[[0], [0.2]])
    solver = ScoreKalmanFilter(motion, LinearMeasurement([[0, 1]], [[0.5]]), order=3)
    mean, variance, t = 0.3, 0.08, 0.2
    prior = Gaussian([mean, 0.5], np.diag([variance, 0.1]))
    pred = solver.step(prior, None, dt=t)
    assert_allclose(pred.mean, [mean, 0.5 + t * (mean**2 + variance)], atol=1e-12)
    assert_allclose(pred.covariance[0, 1], 2 * t * mean * variance)
    assert_allclose(
        pred.covariance[1, 1],
        0.1 + t**2 * (2 * variance**2 + 4 * mean**2 * variance) + 0.04 * t,
    )
    assert_allclose(pred.central_moments[(2, 1)], 2 * t * variance**2)
    post = solver.update(pred, [0.55])
    assert not np.allclose(post.covariance, solver.update(pred.moments(), [0.55]).covariance)


def test_cubic_drift_needs_two_layers_of_closure():
    # At t=0, dE[X²]/dt = -2 E[X⁴] = -6 for a standard normal prior.
    motion = PolynomialMotion({(3,): [-1]})
    solver = ScoreKalmanFilter(motion, LinearMeasurement([[1]], [[1]]))
    dt = 1e-6
    pred = solver.predict(Gaussian([0], [[1]]), dt)
    assert_allclose((pred.covariance[0, 0] - 1) / dt, -6.0, atol=2e-5)


def test_quadratic_sensor_against_numerical_bayes_integral():
    motion = PolynomialMotion({(0,): [0]})
    sensor = PolynomialMeasurement({(2,): [1]}, [[0.5]])
    solver = ScoreKalmanFilter(motion, sensor, order=4)
    prior = Gaussian([0.5], [[0.04]])
    post = solver.update(prior, [0.4])

    def integrand(x):
        density = np.exp(-0.5 * ((x - 0.5) ** 2 / 0.04 + (0.4 - x**2) ** 2 / 0.5))
        return density * np.array([1, x, x**2, x**3])

    values, _ = quad_vec(integrand, -np.inf, np.inf)
    _, m, second, third = values / values[0]
    assert_allclose(post.mean, [m], atol=1e-6)
    assert_allclose(post.covariance, [[second - m**2]], atol=1e-6)
    assert_allclose(post.central_moments[(3,)], third - 3 * m * second + 2 * m**3, atol=3e-6)


def test_polynomial_sensor_cross_terms_and_batch_projection():
    sensor = PolynomialMeasurement(
        {(0, 0): [1, 2], (1, 1): [3, 0], (0, 2): [0, -0.5]}, np.eye(2)
    )
    assert_allclose(sensor.project([[1, 2], [3, -1]]), [[7, 0], [-8, 1.5]])
    assert_allclose(sensor.jacobian([1, 2]), [[6, 3], [0, -2]])


def test_invalid_truncated_covariance_is_rejected():
    sensor = PolynomialMeasurement({(2, 0): [1], (0, 2): [1]}, [[1]])
    solver = ScoreKalmanFilter(Static(), sensor, order=4)
    with pytest.raises(ValueError, match="positive semidefinite"):
        solver.update(Gaussian([0, 0], np.eye(2)), [1])
    with pytest.raises(ValueError, match="Singular score"):
        solver.update(Gaussian([0, 0], np.diag([0, 1])), [1])


def test_directional_equations_against_arxiv_v2_companion():
    # Central moments of a 60/40 mixture with offsets -0.1 and 0.15, variance 0.02 each.
    # References from skf.numerics score_match_precomp, stein_closure_general,
    # iterative_refine_update(n_refine=0) and raw_to_centered.
    m = {(0,): 1, (1,): 0, (2,): 0.035, (3,): 0.00075, (4,): 0.0032625}
    energy = score_match(m, 3)
    assert_allclose(
        list(energy.values()), [0.371024734982332, 14.3992932862191, -3.53356890459364]
    )
    assert_allclose(closure_map(energy, 5) @ list(m.values()), [-6.64676903443934e-5])
    solver = ScoreKalmanFilter(
        PolynomialMotion({(0,): [0]}),
        LinearMeasurement([[1]], [[0.1]]),
        order=3,
        recovery="directional",
    )
    posterior = solver.update(ScoreMoments([0.3], m), [0.4])
    assert_allclose(posterior.mean, [0.27575141865257])
    assert_allclose(
        [posterior.central_moments[(j,)] for j in (2, 3, 4)],
        [0.0247092169182456, 0.0015049550621635, 0.00200952081372819],
    )


def test_incompatible_inputs():
    with pytest.raises(TypeError):
        ScoreKalmanFilter(CoordinatedTurn(), Cartesian())
    with pytest.raises(TypeError):
        ScoreKalmanFilter(ConstantVelocity(), RangeBearing())
    with pytest.raises(ValueError):
        ScoreKalmanFilter(Static(), Cartesian(), order=1)
    with pytest.raises(ValueError):
        ScoreKalmanFilter(Static(), PolynomialMeasurement({(1, 1): [1]}, [[1]]), order=3)
    with pytest.raises(ValueError):
        PolynomialMotion({(1, 0): [1, 2]}, diffusion=[[1]])
    with pytest.raises(ValueError):
        PolynomialMeasurement({(-1, 0): [1]}, [[1]])
    solver = ScoreKalmanFilter(Static(), Cartesian(), order=3)
    prior = Gaussian([0, 0], np.eye(2))
    with pytest.raises(ValueError):
        solver.predict(prior, dt=0)
    with pytest.raises(ValueError):
        solver.update(prior, [1, np.nan])
    with pytest.raises(ValueError):
        solver.predict(ScoreKalmanFilter(Static(), Cartesian(), order=4).predict(prior))
