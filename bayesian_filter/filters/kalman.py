"""Shared Gaussian prediction and conditioning, including batched likelihoods."""

import numpy as np

from .._checks import covariance
from ..association import gaussian_likelihood
from ..distributions import Gaussian
from ..measurement import Cartesian, LinearMeasurement, wrap
from ..motion import LinearMotion


def symmetric(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) / 2


def predict_moments(mean, covariance, transition, noise):
    """Predict first and second moments given a process covariance."""
    return transition @ mean, transition @ covariance @ transition.T + noise


def predict_gaussian(state, transition, noise):
    """Propagate a Gaussian with a transition matrix and process covariance Q."""
    mean, cov = predict_moments(state.mean, state.covariance, transition, noise)
    return Gaussian(mean, cov, state.detection)


def joseph_covariance(prior, gain, jacobian, noise):
    """Stable covariance update for a fixed gain, including batched matrices."""
    residual = np.eye(prior.shape[-1]) - gain @ jacobian
    return residual @ prior @ residual.swapaxes(-1, -2) + gain @ noise @ gain.swapaxes(-1, -2)


def condition_gaussian(prior, jacobian, noise, innovation_covariance):
    """Reuse an innovation covariance already computed by the gate."""
    gain = np.linalg.solve(innovation_covariance, jacobian @ prior).T
    return gain, joseph_covariance(prior, gain, jacobian, noise)


def cartesian_update(covariance, noise, delta, gate=np.inf):
    """Update a position-first Gaussian for many candidate Cartesian observations.

    Slicing the position block avoids constructing a dense selection matrix.
    One solve and one Joseph update serve all competing measurements.
    """
    d = len(noise)
    innovation = covariance[:d, :d] + noise
    precision = np.linalg.solve(innovation, np.eye(d))
    gain = covariance[:, :d] @ precision
    residual = np.eye(len(covariance))
    residual[:, :d] -= gain
    posterior = residual @ covariance @ residual.T + gain @ noise @ gain.T
    distances = np.sum(delta * (delta @ precision), axis=-1)
    likelihoods = gaussian_likelihood(distances, innovation, gate=gate)
    return likelihoods, gain, symmetric(posterior)


def linearized_update(covariance, jacobian, noise, delta, gate=np.inf):
    """Gated Gaussian density, gain and Joseph covariance for supplied innovations.

    Leading dimensions broadcast. The gain and covariance depend only on the
    linearization, even when several measurements are scored at once.
    """
    cross = covariance @ jacobian.swapaxes(-1, -2)
    s = jacobian @ cross + noise
    precision = np.linalg.inv(s)
    gain = cross @ precision
    posterior = joseph_covariance(covariance, gain, jacobian, noise)
    distance = np.einsum("...i,...ij,...j->...", delta, precision, delta)
    log_scale = delta.shape[-1] * np.log(2 * np.pi) + np.linalg.slogdet(s)[1]
    density = np.where(distance <= gate, np.exp(-0.5 * (log_scale + distance)), 0.0)
    return density, gain, symmetric(posterior)


def wrap_state(state, angles):
    for i in angles:
        state[..., i] = wrap(state[..., i])
    return state


class Filter:
    """A model pair with separate state and observation dimensions."""

    def __init__(self, motion, measurement):
        if getattr(measurement, "dimensions", motion.dimensions) != motion.dimensions:
            raise ValueError("Motion and sensor spatial dimensions differ")
        if getattr(measurement, "state_dim", motion.state_dim) != motion.state_dim:
            raise ValueError("Observation matrix width must equal the state dimension")
        self.motion = motion
        self.measurement = measurement

    def _check(self, state):
        if state.mean.shape != (self.motion.state_dim,) or not np.isfinite(state.mean).all():
            raise ValueError("Expected a finite state matching the motion model")
        covariance(state.covariance, self.motion.state_dim)

    def _observation(self, z):
        value = np.asarray(z, dtype=float)
        if value.shape != (self.measurement.measurement_dim,) or not np.isfinite(value).all():
            raise ValueError("Expected one finite measurement vector")
        return value

    def step(self, state, observation, dt=1.0):
        """Advance one interval, then condition on a measurement if present."""
        prior = self.predict(state, dt)
        return prior if observation is None else self.update(prior, observation)


class ExtendedKalmanFilter(Filter):
    """First-order Gaussian prediction and correction with additive noise."""

    def predict(self, state, dt=1.0):
        self._check(state)
        f = self.motion.jacobian(state.mean, dt)
        mean = self.motion.transition(state.mean, dt)
        cov = f @ state.covariance @ f.T + self.motion.process_covariance(dt)
        return Gaussian(mean, symmetric(cov), state.detection)

    def update(self, state, observation):
        self._check(state)
        model = self.measurement
        z = self._observation(observation)
        delta = model.residual(z, model.project(state.mean))
        if isinstance(model, Cartesian):
            _, gain, posterior = cartesian_update(state.covariance, model.covariance, delta)
        else:
            h = model.jacobian(state.mean)
            s = h @ state.covariance @ h.T + model.covariance
            gain, posterior = condition_gaussian(state.covariance, h, model.covariance, s)
            posterior = symmetric(posterior)
        mean = wrap_state(state.mean + gain @ delta, self.motion.angle_indices)
        return Gaussian(mean, posterior, state.detection)


class KalmanFilter(ExtendedKalmanFilter):
    """Linear Gaussian filter with an explicit linearity check."""

    def __init__(self, motion, measurement):
        if not isinstance(motion, LinearMotion) or not isinstance(
            measurement, (Cartesian, LinearMeasurement)
        ):
            raise TypeError("KalmanFilter requires linear motion and measurements")
        super().__init__(motion, measurement)
