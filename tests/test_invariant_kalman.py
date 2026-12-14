"""Independent SE(2) exponential, invariant error dynamics and map frame checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from bayesian_filter import Gaussian, InvariantKalmanFilter
from bayesian_filter.measurement import Cartesian, RangeBearing, wrap
from bayesian_filter.motion import ConstantVelocity, PlanarOdometry


def frame(angle):
    return expm([[0, -angle, 0], [angle, 0, 0], [0, 0, 0]])


@pytest.mark.parametrize("rate", [0.0, 1e-10, 0.6, -0.8])
def test_log_error_propagation(rate):
    speed, dt = 2.5, 0.7
    motion = PlanarOdometry(speed, rate, position_std=0.1, heading_std=0.04)
    solver = InvariantKalmanFilter(motion, Cartesian())
    state = Gaussian([1, 2, 3.1], np.diag([0.3, 0.8, 0.2]), object())
    predicted = solver.step(state, None, dt)

    # Integrate the pose and the continuous left-invariant error separately.
    increment = expm(dt * np.array([[0, -rate, speed], [rate, 0, 0], [0, 0, 0]]))
    initial = frame(3.1)
    xy = state.mean[:2] + initial[:2, :2] @ increment[:2, 2]
    heading = wrap(3.1 + rate * dt)
    assert_allclose(predicted.mean, [*xy, heading], atol=1e-13)
    f = expm(dt * np.array([[0, rate, 0], [-rate, 0, speed], [0, 0, 0]]))
    local = f @ initial.T @ state.covariance @ initial @ f.T
    local += dt * np.diag([0.1**2, 0.1**2, 0.04**2])
    assert_allclose(predicted.covariance, frame(heading) @ local @ frame(heading).T, atol=1e-13)
    assert predicted.detection is state.detection


def test_varying_odometry_only_overrides_one_interval():
    motion = PlanarOdometry(speed=1.0, position_std=0.1)
    solver = InvariantKalmanFilter(motion, Cartesian())
    state = Gaussian([0, 0, 0], np.zeros((3, 3)))
    state = solver.step(state, None, dt=0.5, control=(2.0, 0.0))
    state = solver.predict(state, control=(0.0, np.pi / 2))
    state = solver.step(state, [1, 1])
    assert_allclose(state.mean, [1, 1, np.pi / 2], atol=1e-13)
    assert state.covariance[0, 0] == pytest.approx(0.025 / 1.025)
    assert solver.motion is motion


def test_finite_correction_crosses_heading_wrap():
    p = np.array([[1, 0.2, 0.45], [0.2, 0.6, -0.1], [0.45, -0.1, 0.5]])
    r = np.array([[0.4, 0.15], [0.15, 0.2]])
    state = Gaussian([0, -1, 3.04], p, object())
    solver = InvariantKalmanFilter(PlanarOdometry(0), Cartesian(covariance=r))
    z = [1.4, -1.7]
    result = solver.update(state, z)

    # Solve in world axes using information form, then exponentiate the
    # correction about the prior position and transport the covariance.
    h = np.eye(2, 3)
    cov = np.linalg.inv(np.linalg.inv(p) + h.T @ np.linalg.solve(r, h))
    dx, dy, turn = cov @ h.T @ np.linalg.solve(r, z - state.mean[:2])
    correction = expm([[0, -turn, dx], [turn, 0, dy], [0, 0, 0]])
    assert_allclose(result.mean[:2], state.mean[:2] + correction[:2, 2], atol=1e-13)
    assert result.mean[2] == pytest.approx(3.04 + turn - 2 * np.pi)
    assert_allclose(result.covariance, frame(turn) @ cov @ frame(turn).T, atol=1e-13)
    assert result.detection is state.detection


def test_change_of_world_frame():
    angle, shift = 2.4, np.array([3.0, -7.0])
    transform = frame(angle)
    rotation = transform[:2, :2]

    def move(state):
        mean = [*(rotation @ state.mean[:2] + shift), wrap(state.mean[2] + angle)]
        return Gaussian(mean, transform @ state.covariance @ transform.T)

    motion = PlanarOdometry(2.0, 0.5, 0.01, 0.02)
    r = np.array([[0.6, 0.1], [0.1, 0.2]])
    original = InvariantKalmanFilter(motion, Cartesian(covariance=r))
    moved = InvariantKalmanFilter(motion, Cartesian(covariance=rotation @ r @ rotation.T))
    state = Gaussian([0, 0, 0.3], np.diag([1.0, 0.2, 0.3]))
    other = move(state)
    for z in ([1.2, 0.1], None, [2.4, 1.0], [3.3, 1.8]):
        state = original.step(state, z, dt=0.5)
        other = moved.step(other, None if z is None else rotation @ z + shift, dt=0.5)
        expected = move(state)
        assert_allclose(other.mean, expected.mean, atol=1e-13)
        assert_allclose(other.covariance, expected.covariance, atol=1e-13)


def test_known_heading_reduces_to_cartesian_update():
    solver = InvariantKalmanFilter(PlanarOdometry(0), Cartesian(std=1.0))
    state = Gaussian([0, 0, 1.2], np.diag([1, 3, 0]))
    result = solver.step(state, [2, -4])
    assert_allclose(result.mean, [1, -3, 1.2])
    assert_allclose(result.covariance, np.diag([0.5, 0.75, 0]), atol=1e-13)


def test_incompatible_inputs():
    motion = PlanarOdometry(1.0)
    with pytest.raises(TypeError):
        InvariantKalmanFilter(ConstantVelocity(), Cartesian())
    with pytest.raises(TypeError):
        InvariantKalmanFilter(motion, RangeBearing())
    with pytest.raises(ValueError):
        InvariantKalmanFilter(motion, Cartesian(3))
    solver = InvariantKalmanFilter(motion, Cartesian())
    state = Gaussian(np.zeros(3), np.eye(3))
    with pytest.raises(ValueError):
        solver.predict(state, 0)
    with pytest.raises(ValueError):
        solver.step(state, None, control=(1, np.inf))
    with pytest.raises(ValueError):
        solver.predict(Gaussian([0, 0], np.eye(2)))
    with pytest.raises(ValueError):
        solver.update(state, [1, np.nan])
