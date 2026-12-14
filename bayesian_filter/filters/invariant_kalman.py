"""Left-invariant extended Kalman filter for planar odometry and position fixes."""

from dataclasses import replace

import numpy as np

from ..distributions import Gaussian
from ..measurement import Cartesian
from ..motion import PlanarOdometry
from ..motion.planar_odometry import retract
from .kalman import Filter, condition_gaussian, symmetric


def _frame(heading):
    """Map [forward, left, turn] errors to [dx, dy, d_heading] in the world."""
    c, s = np.cos(heading), np.sin(heading)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _world_state(mean, local_covariance, detection):
    frame = _frame(mean[2])
    return Gaussian(mean, symmetric(frame @ local_covariance @ frame.T), detection)


class InvariantKalmanFilter(Filter):
    """Estimate [x, y, heading] on SE(2) with PlanarOdometry and 2D Cartesian fixes.

    The public Gaussian uses world axes. Internally the error is the logarithm
    of estimated_pose⁻¹ @ true_pose, expressed in the estimated body frame.
    See Barrau and Bonnabel, arXiv:1410.1465, Section 4.2.3.
    """

    def __init__(self, motion, measurement):
        if not isinstance(motion, PlanarOdometry) or not isinstance(measurement, Cartesian):
            raise TypeError("InvariantKalmanFilter requires PlanarOdometry and Cartesian")
        super().__init__(motion, measurement)

    def step(self, state, observation, dt=1.0, *, control=None):
        """Advance with optional (speed, yaw_rate) and apply a fix if present."""
        prior = self.predict(state, dt, control=control)
        return prior if observation is None else self.update(prior, observation)

    def predict(self, state, dt=1.0, *, control=None):
        """Override the motion's (speed, yaw_rate) for just this interval."""
        self._check(state)
        motion = self.motion
        if control is not None:
            speed, yaw_rate = control
            motion = replace(motion, speed=speed, yaw_rate=yaw_rate)
        mean = motion.transition(state.mean, dt)
        # A body increment U conjugates the error by U⁻¹. Its adjoint is
        # the motion Jacobian at the identity rotated into the new body axes.
        f = _frame(-motion.yaw_rate * dt) @ motion.jacobian(np.zeros(3), dt)
        frame = _frame(state.mean[2])
        prior = frame.T @ state.covariance @ frame
        # Position noise is isotropic, so Q is identical in either frame.
        predicted = f @ prior @ f.T + motion.process_covariance(dt)
        return _world_state(mean, predicted, state.detection)

    def update(self, state, observation):
        self._check(state)
        z = self._observation(observation)
        frame = _frame(state.mean[2])
        rotation = frame[:2, :2]
        prior = frame.T @ state.covariance @ frame
        residual = rotation.T @ (z - state.mean[:2])
        noise = rotation.T @ self.measurement.covariance @ rotation
        # The invariant position residual has the constant Jacobian [I₂ 0].
        gain, posterior = condition_gaussian(prior, np.eye(2, 3), noise, prior[:2, :2] + noise)
        mean = retract(state.mean, gain @ residual)
        return _world_state(mean, posterior, state.detection)
