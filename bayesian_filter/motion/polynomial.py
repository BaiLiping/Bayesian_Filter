"""Continuous-time models for moment propagation."""

import numpy as np

from .._polynomial import check_polynomial


class PolynomialMotion:
    """Itô dynamics dx = f(x) dt + B dW with polynomial drift and constant B.

    Map each exponent tuple to its vector coefficient in f. The optional
    diffusion matrix B has one row per state and one column per noise source.
    Pass dimensions when a Cartesian sensor observes a position block.
    """

    angle_indices = ()

    def __init__(self, drift, diffusion=None, *, dimensions=None):
        n = self.state_dim = len(next(iter(drift), ()))
        self.drift = check_polynomial(drift, n, n)
        self.dimensions = n if dimensions is None else dimensions
        if not isinstance(self.dimensions, int) or not 1 <= self.dimensions <= n:
            raise ValueError("Spatial dimensions must be between 1 and the state dimension")
        b = np.zeros((n, 0)) if diffusion is None else np.asarray(diffusion, dtype=float)
        if b.ndim != 2 or b.shape[0] != n or not np.isfinite(b).all():
            raise ValueError("Expected a finite diffusion matrix with one row per state")
        self.diffusion = b
