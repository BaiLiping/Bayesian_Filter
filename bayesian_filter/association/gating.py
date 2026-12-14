"""Squared Mahalanobis gates and Gaussian likelihoods in measurement space."""

import numpy as np
from scipy.special import gammaincinv


def chi_square_gate(probability: float, measurement_dim: int) -> float:
    """Squared gate with the chosen coverage under a Gaussian innovation model."""
    if not 0 < probability < 1 or type(measurement_dim) is not int or measurement_dim < 1:
        raise ValueError("Expected probability in (0,1) and a positive measurement dimension")
    return float(2 * gammaincinv(measurement_dim / 2, probability))


def mahalanobis_squared(residual, covariance):
    """Broadcast over leading axes. Vectors occupy the last axis."""
    delta = np.asarray(residual, dtype=float)
    root = np.linalg.cholesky(covariance)
    if not delta.ndim or delta.shape[-1] != root.shape[-1]:
        raise ValueError("Residual width must match the covariance")
    if root.ndim == 2 and delta.ndim == 2:
        # Many observations with one innovation covariance share a single solve.
        white = np.linalg.solve(root, delta.T).T
    else:
        # Equal array ranks avoid NumPy 1.x interpreting a matrix RHS as vectors.
        batch = np.broadcast_shapes(root.shape[:-2], delta.shape[:-1])
        rhs = np.broadcast_to(delta, batch + delta.shape[-1:])
        white = np.linalg.solve(root, rhs[..., None])[..., 0]
    return np.sum(white**2, axis=-1)


def gaussian_logpdf(residual, covariance, *, gate=np.inf):
    """Log likelihood of zero-mean errors, with -inf outside the squared gate."""
    if not gate > 0:
        raise ValueError("gate must be positive")
    distance = mahalanobis_squared(residual, covariance)
    log_det = np.linalg.slogdet(covariance)[1]
    normalizer = np.shape(residual)[-1] * np.log(2 * np.pi)
    return np.where(distance <= gate, -0.5 * (distance + log_det + normalizer), -np.inf)


def gaussian_likelihood(distance_sq, covariance, *, gate=np.inf):
    """Reuse squared distances when a gate already whitened the innovations."""
    if not gate > 0:
        raise ValueError("gate must be positive")
    distance_sq = np.asarray(distance_sq)
    d = np.shape(covariance)[-1]
    normalizer = (2 * np.pi) ** (d / 2) * np.sqrt(np.linalg.det(covariance))
    return np.where(distance_sq <= gate, np.exp(-0.5 * distance_sq) / normalizer, 0.0)
