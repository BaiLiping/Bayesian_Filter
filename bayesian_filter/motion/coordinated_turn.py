"""Planar turn at constant speed with a continuous limit as turn rate goes to zero."""

from dataclasses import dataclass

import numpy as np

from .._checks import interval, scale
from ..measurement import wrap


@dataclass(frozen=True)
class CoordinatedTurn:
    """[x, y, heading, speed, yaw rate] in metres, seconds and radians.

    Independent acceleration disturbances affect speed and yaw rate at step end.
    """

    acceleration_std: float = 0.1
    turn_acceleration_std: float = 0.005
    dimensions = 2
    state_dim = 5
    angle_indices = (2,)

    def __post_init__(self):
        scale(self.acceleration_std)
        scale(self.turn_acceleration_std)

    def transition(self, state, dt):
        dt = interval(dt)
        out = np.array(state, dtype=float, copy=True)
        yaw, speed, rate = np.moveaxis(out[..., 2:], -1, 0)
        half = dt * rate / 2
        distance = speed * dt * np.sinc(half / np.pi)
        out[..., 0] += distance * np.cos(yaw + half)
        out[..., 1] += distance * np.sin(yaw + half)
        out[..., 2] = wrap(yaw + 2 * half)
        return out

    def jacobian(self, state, dt):
        dt = interval(dt)
        _, _, yaw, speed, rate = state
        half = dt * rate / 2
        unit = np.array([np.cos(yaw + half), np.sin(yaw + half)])
        normal = np.array([-unit[1], unit[0]])
        sinc = np.sinc(half / np.pi)
        derivative = (
            -half / 3 + half**3 / 30 if abs(half) < 1e-4 else (np.cos(half) - sinc) / half
        )
        f = np.eye(5)
        f[:2, 2] = speed * dt * sinc * normal
        f[:2, 3] = dt * sinc * unit
        f[:2, 4] = speed * dt**2 / 2 * (derivative * unit + sinc * normal)
        f[2, 4] = dt
        return f

    def noise_factor(self, dt):
        dt = interval(dt)
        b = np.zeros((5, 2))
        b[3, 0] = dt * self.acceleration_std
        b[4, 1] = dt * self.turn_acceleration_std
        return b

    def process_covariance(self, dt):
        b = self.noise_factor(dt)
        return b @ b.T
