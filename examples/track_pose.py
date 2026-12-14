"""Use position fixes to correct a heading error while driving around a bend."""

import numpy as np

from bayesian_filter import Gaussian, InvariantKalmanFilter
from bayesian_filter.measurement import Cartesian
from bayesian_filter.motion import PlanarOdometry


def run():
    motion = PlanarOdometry(speed=2.0, yaw_rate=0.25, position_std=0.05, heading_std=0.02)
    solver = InvariantKalmanFilter(motion, Cartesian(std=0.2))
    # The vehicle starts facing +x, but our initial estimate is off by 0.2 rad.
    state = Gaussian([0, 0, 0.2], np.diag([0.3**2, 0.3**2, 0.35**2]))
    fixes = [[1.04, 0.02], [2.0, 0.3], None, [3.79, 1.02], [4.70, 1.57]]
    for xy in fixes:
        state = solver.step(state, xy, dt=0.5)
    return state


if __name__ == "__main__":
    print("Final [x, y, heading]", run().mean.round(3))
