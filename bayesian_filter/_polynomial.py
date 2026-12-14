"""Polynomials indexed by tuples of coordinate exponents."""

from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import comb, prod
from operator import add

import numpy as np


@lru_cache(maxsize=32)
def powers(n, degree):
    """Total-degree order, with the constant followed by the n coordinates."""
    return tuple(
        tuple(axes.count(i) for i in range(n))
        for k in range(degree + 1)
        for axes in combinations_with_replacement(range(n), k)
    )


def combine(alpha, beta):
    return tuple(map(add, alpha, beta))


def lower(alpha, i):
    return (*alpha[:i], alpha[i] - 1, *alpha[i + 1 :])


def expansion(alpha, offset):
    """Yield the terms of (x + offset)**alpha by the binomial theorem."""
    for beta in product(*(range(k + 1) for k in alpha)):
        weight = prod(
            comb(k, j) * t ** (k - j) for k, j, t in zip(alpha, beta, offset, strict=True)
        )
        yield beta, weight


def translate(coefficients, offset):
    """Coefficients of a vector polynomial in coordinates x - offset."""
    result = {}
    for alpha, value in coefficients.items():
        for beta, weight in expansion(alpha, offset):
            result[beta] = result.get(beta, 0.0) + weight * value
    return result


def check_polynomial(coefficients, n, width):
    result = {}
    for alpha, vector in coefficients.items():
        if (
            not isinstance(alpha, tuple)
            or len(alpha) != n
            or any(not isinstance(k, (int, np.integer)) or k < 0 for k in alpha)
        ):
            raise ValueError("Expected one nonnegative integer exponent per state coordinate")
        value = np.asarray(vector, dtype=float)
        if value.shape != (width,) or not np.isfinite(value).all():
            raise ValueError(f"Expected finite coefficient vectors of length {width}")
        result[alpha] = value
    if not result or n == 0 or width == 0:
        raise ValueError("Expected a nonempty polynomial")
    return result
