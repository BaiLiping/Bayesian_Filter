"""Geometry round trips, analytic Jacobians and stochastic models."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from bayesian_filter.measurement import (
    Cartesian,
    LinearMeasurement,
    RangeBearing,
    spherical,
    wrap,
)
from bayesian_filter.motion import (
    ConstantAcceleration,
    ConstantVelocity,
    CoordinatedTurn,
    PlanarOdometry,
    Static,
)


def finite_difference(function, point):
    eps = 1e-5
    return np.column_stack(
        [
            (function(point + d) - function(point - d)) / (2 * eps)
            for d in eps * np.eye(len(point))
        ]
    )


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("kind", [Static, ConstantVelocity, ConstantAcceleration])
def test_linear_kinematics_and_shared_disturbance(kind, d):
    motion = kind(d, 0.3)
    x = np.arange(1.0, motion.state_dim + 1)
    dt = 1.7
    expected = x.copy()
    if kind != Static:
        expected[:d] += dt * x[d : 2 * d]
    if kind == ConstantAcceleration:
        expected[:d] += 0.5 * dt**2 * x[2 * d :]
        expected[d : 2 * d] += dt * x[2 * d :]
    assert_allclose(motion.transition(x, dt), expected)
    assert_allclose(motion.transition(np.stack((x, x)), dt), [expected, expected])
    b = motion.noise_factor(dt)
    assert_allclose(b @ b.T, motion.process_covariance(dt))
    assert_allclose(
        finite_difference(lambda y: motion.transition(y, dt), x), motion.matrix(dt), atol=1e-9
    )
    with pytest.raises(ValueError):
        motion.matrix(0)


def test_velocity_noise_couples_position_and_velocity():
    q = ConstantVelocity(3, 2.0).process_covariance(0.5)
    assert_allclose(q[:3, 3:], 0.25 * np.eye(3))
    assert_allclose(q[3:, 3:], np.eye(3))
    assert_allclose(q[:3, :3], np.eye(3) / 16)


@pytest.mark.parametrize("rate", [0.0, 1e-10, -0.6, 0.8])
def test_turn_jacobian_and_batch(rate):
    x = np.array([1.0, 2.0, 0.4, 6.0, rate])
    model = CoordinatedTurn()

    def f(state):
        return model.transition(state, 0.3)

    assert_allclose(finite_difference(f, x), model.jacobian(x, 0.3), atol=1e-8)
    assert_allclose(f(np.stack([x, x])), np.stack([f(x), f(x)]))
    if rate == 0:
        assert_allclose(f(x)[:2], x[:2] + 1.8 * np.array([np.cos(0.4), np.sin(0.4)]))
    assert_array_equal(x, [1.0, 2.0, 0.4, 6.0, rate])


@pytest.mark.parametrize("rate", [0.0, 1e-10, -0.6])
def test_planar_odometry(rate):
    motion = PlanarOdometry(3.0, rate, position_std=0.2, heading_std=0.05)
    poses = np.array([[1.0, 2.0, 0.4], [2.0, -3.0, -3.1]])
    dt = 0.5
    turn_states = np.column_stack((poses, [[3.0, rate]] * len(poses)))
    expected = CoordinatedTurn().transition(turn_states, dt)[:, :3]
    assert_allclose(motion.transition(poses, dt), expected)
    numerical = finite_difference(lambda x: motion.transition(x, dt), poses[0])
    assert_allclose(motion.jacobian(poses[0], dt), numerical, atol=1e-9)
    assert_allclose(motion.process_covariance(dt), dt * np.diag([0.2**2, 0.2**2, 0.05**2]))


@pytest.mark.parametrize("d", [2, 3])
def test_range_azimuth_elevation(d):
    radar = RangeBearing(
        d, (4.0, -7.0, 2.0)[:d], sensor_yaw=1.2, range_std=0.5, azimuth_std_deg=2.0
    )
    x = np.arange(1.0, 2 * d + 1)
    points = np.stack((x, -x))
    assert_allclose(radar.inverse(radar.project(points)), points[:, :d], atol=1e-12)
    assert_allclose(radar.jacobian(x), finite_difference(radar.project, x), atol=1e-8)
    assert_allclose(np.diag(radar.covariance)[:2], [0.25, np.deg2rad(2.0) ** 2])
    z = radar.project(x)
    shifted = z.copy()
    shifted[1] += 2 * np.pi
    assert_allclose(radar.residual(shifted, z), 0, atol=1e-14)
    with pytest.raises(ValueError):
        radar.project(radar.sensor_position)
    with pytest.raises(ValueError):
        radar.inverse([1])
    assert abs(wrap(-2 * np.pi + 0.3) - 0.3) < 1e-14


def test_spherical_marks_singular_rows_and_handles_empty_batches():
    _, h, valid = spherical([[0.0, 0.0, 4.0], [1.0, 1.0, 0.0]])
    assert_array_equal(valid, [False, True])
    assert_array_equal(h[0], 0.0)
    assert spherical(np.empty((0, 3)))[1].shape == (0, 3, 3)


@pytest.mark.parametrize(
    "model",
    [
        lambda: Static(4),
        lambda: ConstantVelocity(2, -0.2),
        lambda: ConstantAcceleration(2, np.nan),
        lambda: CoordinatedTurn(np.inf),
        lambda: PlanarOdometry(np.inf),
        lambda: PlanarOdometry(1, np.nan),
        lambda: PlanarOdometry(1, heading_std=-0.1),
        lambda: Cartesian(std=-1),
        lambda: Cartesian(covariance=[[1, 1], [0, 1]]),
        lambda: RangeBearing(3, (1, 1)),
        lambda: RangeBearing(azimuth_std_deg=0),
        lambda: LinearMeasurement([[0, 1]], [[0]]),
    ],
)
def test_invalid_models(model):
    with pytest.raises(ValueError):
        model()
