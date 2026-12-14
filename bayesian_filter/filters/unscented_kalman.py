"""Scaled unscented transform with circular means and wrapped deviations."""

import numpy as np

from ..distributions import Gaussian
from ..distributions.particles import deviations, weighted_mean
from .kalman import Filter, symmetric, wrap_state


class UnscentedKalmanFilter(Filter):
    """Additive-noise UKF. Regenerate sigma points after prediction to include Q."""

    def __init__(self, motion, measurement, *, alpha=1.0, beta=2.0, kappa=0.0):
        super().__init__(motion, measurement)
        n = motion.state_dim
        scale = alpha**2 * (n + kappa)
        if not 0 < scale < np.inf or alpha <= 0 or not 0 <= beta < np.inf:
            raise ValueError("Require alpha > 0, beta >= 0 and n + kappa > 0")
        self.scale = scale
        self.mean_weights = np.full(2 * n + 1, 0.5 / scale)
        self.mean_weights[0] = 1 - n / scale
        self.cov_weights = self.mean_weights.copy()
        self.cov_weights[0] += 1 - alpha**2 + beta

    def _points(self, state):
        self._check(state)
        # Singular covariances occur when a coordinate is known exactly.
        values, vectors = np.linalg.eigh(state.covariance)
        offsets = (vectors * np.sqrt(self.scale * np.maximum(values, 0.0))).T
        x = state.mean
        return wrap_state(np.vstack((x, x + offsets, x - offsets)), self.motion.angle_indices)

    def _transform(self, values, angles, noise):
        mean = weighted_mean(self.mean_weights, values, angles)
        delta = deviations(values, mean, angles)
        cov = (delta.T * self.cov_weights) @ delta + noise
        return mean, symmetric(cov), delta

    def predict(self, state, dt=1.0):
        values = self.motion.transition(self._points(state), dt)
        mean, cov, _ = self._transform(
            values, self.motion.angle_indices, self.motion.process_covariance(dt)
        )
        return Gaussian(mean, cov, state.detection)

    def update(self, state, observation):
        z = self._observation(observation)
        points = self._points(state)
        model = self.measurement
        predicted, s, dz = self._transform(
            model.project(points), model.angle_indices, model.covariance
        )
        dx = deviations(points, state.mean, self.motion.angle_indices)
        cross = (dx.T * self.cov_weights) @ dz
        gain = np.linalg.solve(s, cross.T).T
        mean = wrap_state(
            state.mean + gain @ model.residual(z, predicted), self.motion.angle_indices
        )
        return Gaussian(mean, symmetric(state.covariance - gain @ s @ gain.T), state.detection)
