"""Track a noisy position measurement with a cubic Score Kalman filter."""

import numpy as np
from scipy.integrate import solve_ivp

from bayesian_filter import Gaussian, ScoreKalmanFilter
from bayesian_filter.measurement import LinearMeasurement
from bayesian_filter.motion import PolynomialMotion


def run(seed=42):
    # State [position, velocity]. The restoring force includes -0.6 position².
    motion = PolynomialMotion(
        drift={(0, 1): [1, -0.3], (1, 0): [0, -1], (2, 0): [0, -0.6]},
        diffusion=[[0], [0.4]],
    )
    sensor = LinearMeasurement([[1, 0]], [[0.3**2]])
    solver = ScoreKalmanFilter(motion, sensor, order=3)
    state = Gaussian([0.3, 0], 0.15**2 * np.eye(2))

    def dynamics(t, x):
        position, velocity = x
        return [velocity, -0.3 * velocity - position - 0.6 * position**2]

    dt = 0.15
    times = dt * np.arange(1, 26)
    truth = solve_ivp(dynamics, (0, times[-1]), state.mean, t_eval=times, rtol=1e-9, atol=1e-12)
    observations = truth.y[0] + np.random.default_rng(seed).normal(0, 0.3, len(times))
    for z in observations:
        state = solver.step(state, [z], dt)
    return state


if __name__ == "__main__":
    posterior = run()
    print("Estimated position and velocity", posterior.mean)
    print("Third central moment of position", posterior.central_moments[(3, 0)])
