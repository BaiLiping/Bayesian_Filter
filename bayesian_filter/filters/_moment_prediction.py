"""Prediction of central moments under linear transitions and polynomial SDEs."""

from collections import defaultdict

import numpy as np
from scipy.integrate import solve_ivp

from .._polynomial import combine, lower, powers, translate
from ._score import closure_map, score_match


def linear_moments(degree, noise, transition=None, moments=None):
    """Moments of F x + w for centered x and independent Gaussian w.

    With no transition, this initializes all moments of a Gaussian prior.
    Conditional on x, Gaussian integration by parts gives
    T[beta+e_i] = (F x)_i T[beta] + sum_j beta_j Q_ij T[beta-e_j].
    """
    n = len(noise)
    zero = (0,) * n
    axes = powers(n, 1)[1:]
    conditional = {zero: {zero: 1.0}}
    result = {zero: 1.0}
    for alpha in powers(n, degree)[1:]:
        i = next(i for i, count in enumerate(alpha) if count)
        beta = lower(alpha, i)
        terms = defaultdict(float)
        for j, axis in enumerate(axes):
            if transition is not None and transition[i, j]:
                for power, weight in conditional[beta].items():
                    terms[combine(power, axis)] += transition[i, j] * weight
            if beta[j] and noise[i, j]:
                for power, weight in conditional[lower(beta, j)].items():
                    terms[power] += beta[j] * noise[i, j] * weight
        conditional[alpha] = terms
        if transition is None:
            result[alpha] = terms.get(zero, 0.0)
        else:
            result[alpha] = sum(c * moments[a] for a, c in terms.items())
    return result


def propagate(motion, mean, moments, order, dt):
    """Integrate Dynkin's moment equations in a moving mean frame (Appendix H)."""
    n, degree = len(mean), 2 * order - 2
    excess = max(0, max(map(sum, motion.drift)) - 1)
    basis = powers(n, degree)
    index = {a: j for j, a in enumerate(powers(n, degree + excess))}
    closures = []
    if excess:
        energy = score_match(moments, order)
        closures = [closure_map(energy, degree + j) for j in range(1, excess + 1)]

    # Only moments of degree >= 2 evolve alongside the mean. Precompute
    # each nonzero partial derivative and the constant diffusion term.
    higher = basis[n + 1 :]
    derivatives = [
        (row, i, a[i], lower(a, i)) for row, a in enumerate(higher) for i in range(n) if a[i]
    ]
    half_cov = motion.diffusion @ motion.diffusion.T / 2
    diffusion = np.zeros((len(higher), len(basis)))
    for row, i, weight, beta in derivatives:
        for j, count in enumerate(beta):
            if count:
                diffusion[row, index[lower(beta, j)]] += weight * count * half_cov[i, j]

    def rhs(_, state):
        m = np.r_[1.0, np.zeros(n), state[n:]]
        rate = diffusion @ m
        for transform in closures:
            m = np.concatenate((m, transform @ m))
        drift = translate(motion.drift, state[:n])
        mean_rate = sum(value * m[index[a]] for a, value in drift.items())
        drift[basis[0]] -= mean_rate
        for row, i, weight, beta in derivatives:
            rate[row] += weight * sum(
                value[i] * m[index[combine(beta, a)]] for a, value in drift.items() if value[i]
            )
        return np.concatenate((mean_rate, rate))

    initial = np.r_[mean, [moments[a] for a in higher]]
    result = solve_ivp(rhs, (0, dt), initial, method="DOP853", rtol=1e-9, atol=1e-12)
    if not result.success:
        raise ValueError(f"Moment prediction failed. {result.message}")
    final = result.y[:, -1]
    return final[:n], dict(zip(basis, np.r_[1.0, np.zeros(n), final[n:]], strict=True))
