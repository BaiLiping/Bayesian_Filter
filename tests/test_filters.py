"""Independent linear Gaussian checks, nonlinear measurements and sampling."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import multivariate_normal

from bayesian_filter import (
    ExtendedKalmanFilter,
    Gaussian,
    KalmanFilter,
    ParticleFilter,
    Particles,
    ScoreKalmanFilter,
    UnscentedKalmanFilter,
)
from bayesian_filter.filters import linearized_update
from bayesian_filter.measurement import Cartesian, LinearMeasurement, RangeBearing
from bayesian_filter.motion import (
    ConstantAcceleration,
    ConstantVelocity,
    CoordinatedTurn,
    Static,
)


@pytest.mark.parametrize(
    "filter_class",
    [KalmanFilter, ExtendedKalmanFilter, UnscentedKalmanFilter, ScoreKalmanFilter],
)
@pytest.mark.parametrize("d", [2, 3])
def test_information_form_reference(filter_class, d):
    # A single channel sees a combination of position and velocity.
    motion = ConstantVelocity(d, 0.3)
    n = 2 * d
    h = np.array([np.arange(1.0, n + 1)])
    obs = LinearMeasurement(h, [[0.4]])
    solver = filter_class(motion, obs)
    x = Gaussian(np.linspace(-0.2, 0.3, n), np.eye(n))
    prediction = solver.step(x, None, dt=0.7)
    f = motion.matrix(0.7)
    m = f @ x.mean
    p = f @ f.T + motion.process_covariance(0.7)
    assert_allclose(prediction.mean, m, atol=1e-13)
    assert_allclose(prediction.covariance, p, atol=1e-13)
    posterior = solver.step(x, [1.5], dt=0.7)
    precision = np.linalg.inv(p)
    cov = np.linalg.inv(precision + h.T @ h / 0.4)
    mean = cov @ (precision @ m + h[0] * 1.5 / 0.4)
    assert_allclose(posterior.mean, mean, atol=2e-12)
    assert_allclose(posterior.covariance, cov, atol=2e-12)


@pytest.mark.parametrize("kind", [ExtendedKalmanFilter, UnscentedKalmanFilter])
def test_radar_bearing_crossing_wrap_and_fixed_height(kind):
    radar = RangeBearing(3, azimuth_std_deg=0.2)
    solver = kind(Static(3), radar)
    x = Gaussian([-50, 0.1, 3], np.diag([0.01, 0.04, 0.0]))
    y = solver.step(x, radar.project([-50, -0.1, 3]))
    assert -0.1 < y.mean[1] < 0.1
    assert y.mean[2] == 3
    assert y.covariance[1, 1] < 0.04
    assert np.linalg.eigvalsh(y.covariance).min() >= -1e-12


def test_turning_ukf_heading_straddles_branch_cut():
    solver = UnscentedKalmanFilter(CoordinatedTurn(0, 0), Cartesian())
    x = Gaussian([0, 0, np.pi - 0.01, 3, 0.02], np.diag([0.01, 0.01, 0.04, 0.01, 0.001]))
    y = solver.predict(x)
    assert y.mean[2] == pytest.approx(-np.pi + 0.01)
    assert y.mean[0] < -2.8
    assert y.covariance[2, 2] == pytest.approx(0.041)


def test_ukf_nonlinear_moments_against_quadratic():
    class SquareSensor:
        measurement_dim = 1
        angle_indices = ()
        covariance = np.eye(1)

        def project(self, state):
            return state[..., :1] ** 2

        residual = staticmethod(np.subtract)

    # x ~ N(2,1) and y=x²+v give E[y]=5, Cov[x,y]=4, Var[y]=19.
    solver = UnscentedKalmanFilter(Static(), SquareSensor(), alpha=1.0, beta=2.0, kappa=-1.0)
    posterior = solver.update(Gaussian([2.0, 0.0], np.eye(2)), [6.0])
    assert_allclose(posterior.mean, [2.0 + 4 / 19, 0])
    assert_allclose(posterior.covariance, np.diag([1 - 16 / 19, 1]))


def test_batched_update_per_observation_covariance():
    p = np.diag([3.0, 1.0, 2.0])
    h = np.array([[1.0, 0, 0], [0.5, 0.4, 0.7]])
    r = np.array([[[1, 0.2], [0.2, 2]], [[2, 0.1], [0.1, 1]]])
    z = np.array([[1.0, 2.0], [20.0, 30.0]])
    pdf, gain, cov = linearized_update(p, h, r, z, gate=25.0)
    assert pdf[1] == 0
    assert pdf[0] == pytest.approx(multivariate_normal.pdf(z[0], cov=h @ p @ h.T + r[0]))
    for j in range(2):
        expected = np.linalg.inv(np.linalg.inv(p) + h.T @ np.linalg.solve(r[j], h))
        assert_allclose(cov[j], expected)
        assert_allclose(gain[j], expected @ h.T @ np.linalg.inv(r[j]))


def test_particle_update_agrees_with_analytic_kalman_posterior():
    rng = np.random.default_rng(42)
    prior = Gaussian([0, 1], np.eye(2))
    pf = ParticleFilter(Static(), Cartesian(), seed=7)
    posterior = pf.update(Particles(prior.sample(rng, 60000)), [1.0, 2.0])
    assert_allclose(posterior.moments().mean, [0.5, 1.5], atol=0.015)
    assert_allclose(posterior.moments().covariance, 0.5 * np.eye(2), atol=0.015)


def test_resampling_before_prediction_leaves_old_snapshot_unchanged():
    samples = np.array([[1.0, 2.0, 3.0, 4.0], [6.0, 5.0, 4.0, 3.0]])
    prior = Particles(samples, [1.0, 0.0])
    solver = ParticleFilter(ConstantVelocity(2, 0), Cartesian(), resample_ratio=0.9, seed=5)
    new = solver.predict(prior)
    assert_allclose(new.samples, [[4.0, 6.0, 3.0, 4.0]] * 2)
    assert_allclose(new.weights, [0.5, 0.5])
    assert_array_equal(prior.weights, [1.0, 0.0])
    assert_array_equal(prior.samples, samples)


def test_incompatible_inputs_rejected():
    with pytest.raises(TypeError):
        KalmanFilter(ConstantVelocity(), RangeBearing())
    with pytest.raises(ValueError):
        ExtendedKalmanFilter(ConstantVelocity(3), Cartesian(2))
    with pytest.raises(ValueError):
        KalmanFilter(ConstantVelocity(), LinearMeasurement([[1]], [[1]]))
    with pytest.raises(ValueError):
        UnscentedKalmanFilter(Static(), Cartesian(), alpha=0)
    solver = KalmanFilter(ConstantAcceleration(), Cartesian())
    with pytest.raises(ValueError):
        solver.predict(Gaussian([0, 0], np.eye(2)))
    with pytest.raises(ValueError):
        solver.update(Gaussian(np.zeros(6), np.eye(6)), [0, np.nan])
