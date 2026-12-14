"""Score Kalman filter for Euclidean states, following arXiv:2605.16644v2."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .._checks import interval
from .._polynomial import combine, expansion, powers, translate
from ..distributions import Gaussian, ScoreMoments
from ..measurement import Cartesian, LinearMeasurement, PolynomialMeasurement
from ..motion import LinearMotion, PolynomialMotion
from ._moment_prediction import linear_moments, propagate
from ._score import recover, score_match
from .kalman import Filter, predict_gaussian, symmetric


def _quadratic_update(state, model, observation):
    """Analytic information update in coordinates x = mean + root @ u.

    The prior precision of u is identity even for deterministic coordinates
    in x. Recover the mean displacement and covariance with one factorization.
    """
    values, vectors = np.linalg.eigh(state.covariance)
    root = vectors * np.sqrt(np.maximum(values, 0.0))
    h = model.jacobian(state.mean) @ root
    innovation = observation - model.project(state.mean)
    weighted = np.linalg.solve(model.covariance, h).T
    precision = np.eye(len(state.mean)) + weighted @ h
    result = cho_solve(cho_factor(precision), np.column_stack((weighted @ innovation, root.T)))
    return Gaussian(
        state.mean + root @ result[:, 0], symmetric(root @ result[:, 1:]), state.detection
    )


def _add_likelihood(energy, center, model, observation):
    """Add (g(x) - z)' R^-1 (g(x) - z) / 2 once, omitting the constant."""
    zero = (0,) * len(center)
    if isinstance(model, PolynomialMeasurement):
        terms = translate(model.coefficients, center)
    else:
        axes = powers(len(center), 1)[1:]
        terms = dict(zip(axes, model.jacobian(center).T, strict=True))
    terms[zero] = model.project(center) - observation
    coefficients = np.stack(list(terms.values()))
    products = coefficients @ np.linalg.solve(model.covariance, coefficients.T) / 2
    for i, alpha in enumerate(terms):
        for j, beta in enumerate(terms):
            power = combine(alpha, beta)
            if power != zero:
                energy[power] += products[i, j]


class ScoreKalmanFilter(Filter):
    """Polynomial score matching with Stein moment closure and recovery.

    Start with a Gaussian. Order 2 returns a Gaussian. Higher orders return
    ScoreMoments through degree 2 * order - 2. Pass the entire state back
    to the next step so higher moments survive between measurements.

    The default recovery includes constant and cross-coordinate Stein tests.
    Use recovery="directional" for the companion code's truncated row set.
    """

    def __init__(self, motion, measurement, *, order=2, recovery="full"):
        if not isinstance(motion, (LinearMotion, PolynomialMotion)):
            raise TypeError("ScoreKalmanFilter requires linear or polynomial motion")
        if not isinstance(measurement, (Cartesian, LinearMeasurement, PolynomialMeasurement)):
            raise TypeError("ScoreKalmanFilter requires linear or polynomial measurements")
        super().__init__(motion, measurement)
        if not isinstance(order, (int, np.integer)) or order < 2:
            raise ValueError("Score order must be an integer of at least 2")
        if recovery not in ("full", "directional"):
            raise ValueError("Expected full or directional Stein recovery")
        degree = (
            max(map(sum, measurement.coefficients))
            if isinstance(measurement, PolynomialMeasurement)
            else 1
        )
        if 2 * degree > order:
            raise ValueError("Score order must be at least twice the measurement degree")
        self._linear_sensor = degree <= 1
        self.order = int(order)
        self.degree = 2 * self.order - 2
        self.recovery = recovery

    def _check(self, state):
        if not isinstance(state, (Gaussian, ScoreMoments)):
            raise TypeError("ScoreKalmanFilter expects a Gaussian or ScoreMoments")
        super()._check(state)
        if (
            isinstance(state, ScoreMoments)
            and max(map(sum, state.central_moments)) != self.degree
        ):
            raise ValueError("State moment degree must match the filter order")

    def _moments(self, state):
        if isinstance(state, ScoreMoments):
            return state.central_moments
        return linear_moments(self.degree, state.covariance)

    def _has_gaussian_moments(self, state):
        # Only take the analytic shortcut for an exact match. Even small
        # deviations in a high-order moment can affect a subsequent score fit.
        return isinstance(state, Gaussian) or state.central_moments == linear_moments(
            self.degree, state.covariance
        )

    def _from_gaussian(self, state):
        if self.order == 2:
            return state
        return ScoreMoments(state.mean, self._moments(state), state.detection)

    def predict(self, state, dt=1.0):
        self._check(state)
        dt = interval(dt)
        if isinstance(self.motion, LinearMotion):
            f = self.motion.matrix(dt)
            q = self.motion.process_covariance(dt)
            if self.order == 2 or self._has_gaussian_moments(state):
                return self._from_gaussian(predict_gaussian(state, f, q))
            mean = f @ state.mean
            moments = linear_moments(self.degree, q, f, self._moments(state))
        else:
            mean, moments = propagate(
                self.motion, state.mean, self._moments(state), self.order, dt
            )
        prediction = ScoreMoments(mean, moments, state.detection)
        return prediction.moments() if self.order == 2 else prediction

    def update(self, state, observation):
        self._check(state)
        z = self._observation(observation)
        if self.order == 2 or (
            self.recovery == "full"
            and self._linear_sensor
            and self._has_gaussian_moments(state)
        ):
            return self._from_gaussian(_quadratic_update(state, self.measurement, z))

        energy = score_match(self._moments(state), self.order)
        _add_likelihood(energy, state.mean, self.measurement, z)
        values = recover(energy, self.degree, directional=self.recovery == "directional")

        # Recovery is relative to the predicted mean. Shift every moment to
        # the posterior mean before using it in a new fit or prediction.
        n = len(state.mean)
        shift = values[1 : n + 1]
        basis = powers(n, self.degree)
        raw = dict(zip(basis, values, strict=True))
        centered = {a: 0.0 for a in basis[1 : n + 1]}
        centered[basis[0]] = 1.0
        for alpha in basis[n + 1 :]:
            centered[alpha] = sum(c * raw[b] for b, c in expansion(alpha, -shift))
        return ScoreMoments(state.mean + shift, centered, state.detection)
