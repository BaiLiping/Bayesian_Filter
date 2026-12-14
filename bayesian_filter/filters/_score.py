"""Score matching and Stein equations from Iwasaki et al., arXiv:2605.16644v2."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .._polynomial import combine, lower, powers


def score_match(moments, order):
    """Fit the nonconstant energy coefficients from centered moments (eq. 8)."""
    n = len(next(iter(moments)))
    basis = powers(n, order)[1:]
    gram = np.zeros((len(basis), len(basis)))
    rhs = np.zeros(len(basis))
    for i in range(n):
        derivatives = [(j, a[i], lower(a, i)) for j, a in enumerate(basis) if a[i]]
        for j, c, alpha in derivatives:
            if alpha[i]:
                rhs[j] += c * alpha[i] * moments[lower(alpha, i)]
            for k, d, beta in derivatives:
                gram[j, k] += c * d * moments[combine(alpha, beta)]

    # Diagonal scaling keeps the different monomial degrees comparable.
    scale = np.sqrt(np.where(gram.diagonal() > 0, gram.diagonal(), 1.0))
    gram /= np.outer(scale, scale)
    rhs /= scale
    try:
        solution = cho_solve(cho_factor(gram), rhs)
    except np.linalg.LinAlgError:
        solution, _, rank, _ = np.linalg.lstsq(gram, rhs, rcond=1e-10)
        if rank < len(basis):
            raise ValueError(
                "Singular score fit. Check the covariance and moment order"
            ) from None
    return dict(zip(basis, solution / scale, strict=True))


def _stein_matrix(energy, degree, *, directional, closure=False):
    """Rows for E[x**beta * partial_i E(x) - partial_i x**beta] = 0 (eq. 12).

    Columns include the unit moment. Drop products above the requested degree.
    Closure only needs rows involving the highest degree being solved for.
    """
    n = len(next(iter(energy)))
    index = {a: j for j, a in enumerate(powers(n, degree))}
    first = degree + 1 - max(map(sum, energy)) if closure else 0
    last = degree if directional and not closure else degree - 1
    tests = [b for b in powers(n, last) if sum(b) >= first]
    rows = [(b, i) for b in tests for i in range(n) if b[i] or not directional]
    gradient = [
        [(lower(a, i), a[i] * c) for a, c in energy.items() if a[i] and c] for i in range(n)
    ]
    matrix = np.zeros((len(rows), len(index)))
    for row, (beta, i) in enumerate(rows):
        if beta[i]:
            matrix[row, index[lower(beta, i)]] = -beta[i]
        for alpha, value in gradient[i]:
            column = index.get(combine(alpha, beta))
            if column is not None:
                matrix[row, column] += value
    return matrix


def recover(energy, degree, *, directional):
    """Fix unit mass and solve for all posterior moments about the old center."""
    matrix = _stein_matrix(energy, degree, directional=directional)
    values, _, rank, _ = np.linalg.lstsq(matrix[:, 1:], -matrix[:, 0], rcond=1e-10)
    if rank < len(values):
        raise ValueError(
            "Rank-deficient Stein recovery. Check state scaling or lower the order"
        )
    return np.r_[1.0, values]


def closure_map(energy, degree):
    """Map all lower moments to the next layer, holding the score fixed."""
    n = len(next(iter(energy)))
    known = len(powers(n, degree - 1))
    for directional in (True, False):
        matrix = _stein_matrix(energy, degree, directional=directional, closure=True)
        # Solve once for the linear map used by every ODE evaluation.
        transform, _, rank, _ = np.linalg.lstsq(
            matrix[:, known:], -matrix[:, :known], rcond=1e-10
        )
        if rank == len(transform):
            return transform
    raise ValueError("Rank-deficient Stein closure. Check state scaling or lower the order")
