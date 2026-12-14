"""Compare EKF, UKF and particles on the same 3D radar scans."""

import numpy as np

from bayesian_filter import (
    ExtendedKalmanFilter,
    Gaussian,
    ParticleFilter,
    Particles,
    UnscentedKalmanFilter,
)
from bayesian_filter.measurement import RangeBearing
from bayesian_filter.metrics import rmse
from bayesian_filter.motion import ConstantVelocity


def run(seed=7):
    sensor_rng, init_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    )
    motion = ConstantVelocity(dimensions=3, acceleration_std=0.15)
    radar = RangeBearing(
        dimensions=3,
        sensor_position=(0, 0, 10),
        range_std=0.8,
        azimuth_std_deg=0.7,
        elevation_std_deg=0.7,
    )
    x0 = Gaussian([35.0, 18.0, 4.0, 2.0, 0.5, 0.1], np.diag([4.0, 4.0, 4.0, 0.25, 0.25, 0.04]))
    solvers = {
        "EKF": ExtendedKalmanFilter(motion, radar),
        "UKF": UnscentedKalmanFilter(motion, radar),
        "PF": ParticleFilter(motion, radar, seed=seed),
    }
    states = {"EKF": x0, "UKF": x0, "PF": Particles(x0.sample(init_rng, 4096))}
    truth = np.array([36.0, 17.0, 5.0, 1.9, 0.7, 0.2])
    reference = []
    estimates = {name: [] for name in solvers}
    for scan in range(40):
        truth = motion.transition(truth, 0.5)
        reference.append(truth[:3])
        # Drop two observations. Every filter still predicts at both timestamps.
        z = (
            None
            if scan in (14, 15)
            else sensor_rng.multivariate_normal(radar.project(truth), radar.covariance)
        )
        for name, solver in solvers.items():
            state = solver.step(states[name], z, dt=0.5)
            states[name] = state
            estimate = state.moments() if isinstance(state, Particles) else state
            estimates[name].append(estimate.mean[:3])

    return {
        name: np.linalg.norm(rmse(reference, trajectory, axis=0))
        for name, trajectory in estimates.items()
    }


if __name__ == "__main__":
    for method, error in run().items():
        print(f"{method:3s}   3D position RMSE   {error:.3f} m")
