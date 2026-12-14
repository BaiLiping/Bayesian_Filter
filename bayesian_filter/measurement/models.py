"""Measurement models with rows of samples and covariance in native units."""

import numpy as np

from .._checks import axes
from .._checks import covariance as check_covariance
from .._polynomial import check_polynomial, powers, translate
from .spherical import cartesian, innovation, observe, spherical


class LinearMeasurement:
    """An arbitrary full-state linear observation z = H x + v."""

    angle_indices = ()

    def __init__(self, matrix, covariance):
        h = np.asarray(matrix, dtype=float)
        if h.ndim != 2 or not all(h.shape) or not np.isfinite(h).all():
            raise ValueError("Expected a finite observation matrix")
        self.matrix = h
        self.measurement_dim, self.state_dim = h.shape
        self.covariance = check_covariance(covariance, self.measurement_dim, positive=True)

    def project(self, state):
        return np.asarray(state) @ self.matrix.T

    def jacobian(self, state):
        return self.matrix

    @staticmethod
    def residual(observed, expected):
        return np.subtract(observed, expected, dtype=float)


class PolynomialMeasurement:
    """Vector polynomial g(x) with additive Gaussian measurement noise.

    Each exponent tuple maps to a coefficient vector, one entry per channel.
    For example, {(2, 0): [1], (0, 2): [1]} measures squared range in 2D.
    """

    angle_indices = ()

    def __init__(self, coefficients, covariance):
        n = self.state_dim = len(next(iter(coefficients), ()))
        self.measurement_dim = len(covariance)
        self.coefficients = check_polynomial(coefficients, n, self.measurement_dim)
        self.covariance = check_covariance(covariance, self.measurement_dim, positive=True)

    def project(self, state):
        x = np.asarray(state, dtype=float)
        if not x.ndim or x.shape[-1] != self.state_dim:
            raise ValueError("State must match the polynomial measurement")
        return sum(
            np.prod(x**alpha, axis=-1, keepdims=True) * value
            for alpha, value in self.coefficients.items()
        )

    def jacobian(self, state):
        coefficients = translate(self.coefficients, state)
        zero = np.zeros(self.measurement_dim)
        return np.column_stack(
            [coefficients.get(e, zero) for e in powers(self.state_dim, 1)[1:]]
        )

    residual = staticmethod(np.subtract)


class Cartesian:
    """Observe the leading position coordinates of a state."""

    angle_indices = ()

    def __init__(self, dimensions=2, std=1.0, *, covariance=None):
        self.dimensions = self.measurement_dim = axes(dimensions)
        if covariance is None:
            std = np.broadcast_to(np.asarray(std, dtype=float), (dimensions,))
            if not np.all(std > 0):
                raise ValueError("Measurement standard deviations must be positive")
            covariance = np.diag(std**2)
        self.covariance = check_covariance(covariance, dimensions, positive=True)

    def project(self, state):
        x = np.asarray(state)
        if not x.ndim or x.shape[-1] < self.dimensions:
            raise ValueError("State has too few position coordinates")
        return x[..., : self.dimensions]

    def jacobian(self, state):
        return np.eye(self.dimensions, len(state))

    @staticmethod
    def residual(observed, expected):
        return np.subtract(observed, expected, dtype=float)


class RangeBearing:
    """Range and azimuth in 2D, plus elevation in 3D. Input and output angles are radians.

    Standard deviations ending in _deg are converted at construction. Sensor yaw
    is in radians. A supplied covariance is in metres and radians.
    """

    angle_indices = (1,)

    def __init__(
        self,
        dimensions=2,
        sensor_position=None,
        sensor_yaw=0.0,
        *,
        range_std=1.0,
        azimuth_std_deg=1.0,
        elevation_std_deg=1.0,
        covariance=None,
    ):
        self.dimensions = self.measurement_dim = axes(dimensions)
        if sensor_position is None:
            sensor_position = np.zeros(dimensions)
        self.sensor_position = np.asarray(sensor_position, dtype=float)
        self.sensor_yaw = float(sensor_yaw)
        if (
            self.sensor_position.shape != (dimensions,)
            or not np.isfinite(self.sensor_position).all()
            or not np.isfinite(self.sensor_yaw)
        ):
            raise ValueError("Expected one finite sensor coordinate per axis and finite yaw")
        if covariance is None:
            angles = (azimuth_std_deg, elevation_std_deg)[: dimensions - 1]
            std = np.array([range_std, *np.deg2rad(angles)])
            if not np.all(std > 0):
                raise ValueError("Measurement standard deviations must be positive")
            covariance = np.diag(std**2)
        self.covariance = check_covariance(covariance, dimensions, positive=True)

    def project(self, state):
        x = np.asarray(state)
        if not x.ndim or x.shape[-1] < self.dimensions:
            raise ValueError("State has too few position coordinates")
        return observe(x[..., : self.dimensions], self)

    def jacobian(self, state):
        _, h, valid = spherical(np.asarray(state)[: self.dimensions] - self.sensor_position)
        if not valid:
            raise ValueError("Azimuth is undefined on the sensor axis")
        return np.pad(h, ((0, 0), (0, len(state) - self.dimensions)))

    def inverse(self, observations):
        return cartesian(observations, self)

    residual = staticmethod(innovation)
