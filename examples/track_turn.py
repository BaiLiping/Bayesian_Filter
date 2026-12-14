"""A planar target turns through the ±π heading boundary."""

import numpy as np

from bayesian_filter import Gaussian, UnscentedKalmanFilter
from bayesian_filter.measurement import Cartesian
from bayesian_filter.motion import CoordinatedTurn


def run():
    motion = CoordinatedTurn(acceleration_std=0.15, turn_acceleration_std=0.01)
    solver = UnscentedKalmanFilter(motion, Cartesian(std=0.5))
    # A two-coordinate sensor observes a five-coordinate state.
    state = Gaussian([10.0, 0.0, 3.1, 2.0, 0.15], np.diag([1.0, 1.0, 0.04, 0.04, 0.01]))
    for xy in ([8.1, -0.1], [6.2, -0.4], [4.0, -1.1]):
        state = solver.step(state, xy, dt=1.0)
    return state.mean


if __name__ == "__main__":
    print("Final [x, y, heading, speed, yaw rate]", run().round(3))
