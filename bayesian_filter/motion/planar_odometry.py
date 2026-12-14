"""Planar pose kinematics from a forward speed and a yaw rate."""

from dataclasses import dataclass

import numpy as np

from .._checks import interval, scale
from ..measurement import wrap


def retract(pose, delta):
    """Compose a pose or rows of poses with Exp([forward, left, turn]) on SE(2)."""
    forward, left, turn = delta
    result = np.array(pose, dtype=float, copy=True)
    if not result.ndim or result.shape[-1] != 3:
        raise ValueError("Expected planar poses [x, y, heading]")
    # The translation block of the exponential is sinc(turn/2) R(turn/2).
    angle = result[..., 2] + turn / 2
    factor = np.sinc(turn / (2 * np.pi))
    c, s = factor * np.cos(angle), factor * np.sin(angle)
    result[..., 0] += c * forward - s * left
    result[..., 1] += s * forward + c * left
    result[..., 2] = wrap(result[..., 2] + turn)
    return result


@dataclass(frozen=True)
class PlanarOdometry:
    """Pose [x, y, heading] with known speed (m/s) and yaw rate (rad/s).

    Independent position and heading disturbances are applied at interval
    end. Standard deviations are in metres and radians per square root second.
    """

    speed: float = 0.0
    yaw_rate: float = 0.0
    position_std: float = 0.0
    heading_std: float = 0.0
    dimensions = 2
    state_dim = 3
    angle_indices = (2,)

    def __post_init__(self):
        rates = np.asarray([self.speed, self.yaw_rate])
        if rates.shape != (2,) or not np.isfinite(rates).all():
            raise ValueError("Speed and yaw rate must be finite")
        scale(self.position_std)
        scale(self.heading_std)

    def transition(self, state, dt):
        dt = interval(dt)
        return retract(state, (self.speed * dt, 0.0, self.yaw_rate * dt))

    def jacobian(self, state, dt):
        dx, dy, _ = self.transition([0, 0, state[2]], dt)
        f = np.eye(3)
        f[:2, 2] = [-dy, dx]
        return f

    def noise_factor(self, dt):
        return np.sqrt(interval(dt)) * np.diag(
            [self.position_std, self.position_std, self.heading_std]
        )

    def process_covariance(self, dt):
        b = self.noise_factor(dt)
        return b @ b.T
