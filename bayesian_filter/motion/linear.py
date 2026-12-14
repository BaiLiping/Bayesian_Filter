"""Kinematics with independent, piecewise constant disturbances on each axis."""

from dataclasses import dataclass

import numpy as np

from .._checks import axes, interval, scale


class LinearMotion:
    """Linear models share a transition matrix and a factor B with Q = B Bᵀ."""

    angle_indices = ()

    def transition(self, state, dt):
        return np.asarray(state) @ self.matrix(dt).T

    def jacobian(self, state, dt):
        return self.matrix(dt)

    def noise_factor(self, dt):
        return self.std * self.gain(dt)

    def process_covariance(self, dt):
        gain = self.gain(dt)
        return self.std**2 * (gain @ gain.T)


@dataclass(frozen=True)
class Static(LinearMotion):
    """Fixed xy or xyz point, optionally with a random walk in metres per √second."""

    dimensions: int = 2
    drift_std: float = 0.0

    def __post_init__(self):
        axes(self.dimensions)
        scale(self.drift_std)

    @property
    def state_dim(self):
        return self.dimensions

    @property
    def std(self):
        return self.drift_std

    def matrix(self, dt):
        interval(dt)
        return np.eye(self.dimensions)

    def gain(self, dt):
        return np.sqrt(interval(dt)) * np.eye(self.dimensions)


@dataclass(frozen=True)
class ConstantVelocity(LinearMotion):
    """State [position, velocity]. A single acceleration draw drives both blocks."""

    dimensions: int = 2
    acceleration_std: float = 0.1

    def __post_init__(self):
        axes(self.dimensions)
        scale(self.acceleration_std)

    @property
    def state_dim(self):
        return 2 * self.dimensions

    @property
    def std(self):
        return self.acceleration_std

    def matrix(self, dt):
        d = self.dimensions
        transition = np.eye(2 * d)
        transition[:d, d:] = interval(dt) * np.eye(d)
        return transition

    def gain(self, dt):
        dt = interval(dt)
        eye = np.eye(self.dimensions)
        return np.vstack((0.5 * dt**2 * eye, dt * eye))


@dataclass(frozen=True)
class ConstantAcceleration(LinearMotion):
    """State [position, velocity, acceleration] with one random jerk per interval."""

    dimensions: int = 2
    jerk_std: float = 0.1

    def __post_init__(self):
        axes(self.dimensions)
        scale(self.jerk_std)

    @property
    def state_dim(self):
        return 3 * self.dimensions

    @property
    def std(self):
        return self.jerk_std

    def matrix(self, dt):
        dt = interval(dt)
        return np.kron([[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]], np.eye(self.dimensions))

    def gain(self, dt):
        dt = interval(dt)
        eye = np.eye(self.dimensions)
        return np.vstack((dt**3 / 6 * eye, dt**2 / 2 * eye, dt * eye))
