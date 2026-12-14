"""Bootstrap filtering with Gaussian observation noise and log-space weights."""

import numpy as np

from ..association import gaussian_logpdf
from ..distributions import Particles, normalize_log_weights
from .kalman import Filter, wrap_state


class ParticleFilter(Filter):
    """Return weighted posteriors. Resample before the next prediction as needed."""

    def __init__(self, motion, measurement, *, seed=None, resample_ratio=0.5):
        super().__init__(motion, measurement)
        if not 0 <= resample_ratio <= 1:
            raise ValueError("resample_ratio must be in [0,1]")
        self.resample_ratio = resample_ratio
        self.rng = np.random.default_rng(seed)

    def _check(self, state):
        if state.samples.shape[1] != self.motion.state_dim:
            raise ValueError("Particle dimension must match the motion model")

    def predict(self, state, dt=1.0):
        self._check(state)
        b = self.motion.noise_factor(dt)
        if state.effective_size < len(state.samples) * self.resample_ratio:
            state = state.resample(self.rng)
        x = self.motion.transition(state.samples, dt)
        x += self.rng.standard_normal((len(x), b.shape[1])) @ b.T
        return Particles(wrap_state(x, self.motion.angle_indices), state.weights)

    def update(self, state, observation):
        self._check(state)
        z = self._observation(observation)
        model = self.measurement
        delta = model.residual(z, model.project(state.samples))
        with np.errstate(divide="ignore"):
            log_w = np.log(state.weights) + gaussian_logpdf(delta, model.covariance)
        return Particles(state.samples, normalize_log_weights(log_w))
