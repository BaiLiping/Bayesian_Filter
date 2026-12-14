"""One-to-one, single-scan sum-product association for point targets."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Marginals:
    """Track rows, observation columns. Messages are likelihood ratios."""

    miss: np.ndarray
    hit: np.ndarray
    unused: np.ndarray
    to_measurement: np.ndarray
    to_track: np.ndarray
    iterations: int
    converged: bool


def _others(values):
    """Sum a row excluding each recipient without subtracting nearly equal numbers."""
    sums = np.zeros_like(values)
    sums[:, 1:] = np.cumsum(values[:, :-1], axis=1)
    sums[:, :-1] += np.cumsum(values[:, :0:-1], axis=1)[:, ::-1]
    return sums


def sum_product(
    miss, hit, unused_weight, *, max_iterations=1000, tolerance=1e-8, convergence="relative"
):
    """Match N tracks to M measurements. A zero hit weight removes that edge.

    Use either raw measurement weights with unused_weight = birth + clutter,
    or divide both hit and unused weights by the corresponding clutter intensity.
    The unused marginal includes births and clutter. With mixed convergence the
    tolerance is absolute for messages smaller than one and relative otherwise.
    """
    miss = np.asarray(miss, dtype=float)
    hit = np.asarray(hit, dtype=float)
    unused_weight = np.asarray(unused_weight, dtype=float)
    if (
        miss.ndim != 1
        or unused_weight.ndim != 1
        or hit.shape != (miss.size, unused_weight.size)
    ):
        raise ValueError("Expected N misses, N × M hits and M unused weights")
    if not (np.all(miss > 0) and np.all(unused_weight > 0) and np.all(hit >= 0)) or not all(
        np.isfinite(a).all() for a in (miss, hit, unused_weight)
    ):
        raise ValueError(
            "Expected positive miss and unused weights, nonnegative hits, all finite"
        )
    if type(max_iterations) is not int or max_iterations < 1 or not 0 < tolerance < np.inf:
        raise ValueError("Expected positive iteration limit and tolerance")
    if convergence not in ("relative", "mixed"):
        raise ValueError("convergence must be relative or mixed")

    edges = hit > 0
    nu = edges.astype(float)
    phi = np.zeros_like(hit)
    iterations = 0
    converged = True
    if edges.any():
        for _ in range(max_iterations):
            iterations += 1
            phi = hit / (miss[:, None] + _others(hit * nu))
            updated = edges / (unused_weight + _others(phi.T).T)
            scale = (
                np.where(edges, updated, 1.0)
                if convergence == "relative"
                else np.maximum(1.0, updated)
            )
            change = np.max(np.abs(updated - nu) / scale)
            nu = updated
            if change <= tolerance:
                break
        else:
            converged = False
    weighted = hit * nu
    assigned = weighted / (miss + weighted.sum(axis=1))[:, None]
    # At the iteration limit the two sides can disagree. Return surplus to misses.
    assigned /= np.maximum(1.0, assigned.sum(axis=0))
    return Marginals(
        np.maximum(0.0, 1 - assigned.sum(axis=1)),
        assigned,
        np.maximum(0.0, 1 - assigned.sum(axis=0)),
        phi,
        nu,
        iterations,
        converged,
    )
