"""Bernoulli function B(x) = x / (e^x - 1) and its derivative (TDD 5.11.6, Appendix B.4).

The pair (B(x), B(-x)) is evaluated with one exponential through the identity B(-x) = B(x) + x applied
on |x| (so that no cancellation occurs), and B'(-x) = -1 - B'(x).

Branches for a >= 0 (a = |x|):
    B(a):   a < 1e-4  -> 1 - a/2 + a^2/12 - a^4/720         (series)
            a > 40    -> a e^-a                              (e^a - 1 = e^a to round-off)
            otherwise -> a / expm1(a)
    B'(a):  a < 0.1   -> -1/2 + a/6 - a^3/180 + a^5/5040 - a^7/151200   (series; ASSUMPTION A-0201)
            a > 40    -> e^-a (1 - a)
            otherwise -> B(a) (1 - a - B(a)) / a
The TDD switches the B' series at 1e-3 with three terms; the extended series up to a = 0.1 removes the
cancellation in 1 - a - B(a) (relative error <= 2e-16 instead of ~2e-13 near the switch).

Two implementations with identical results: NumPy (vectorised reference) and Numba (scalar, @njit),
used by the compiled edge kernels.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

X_SERIES_B = 1e-4
X_SERIES_DB = 0.1
X_LARGE = 40.0


def _pos_branch(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(B(a), B'(a)) for a >= 0, vectorised."""
    B = np.empty_like(a)
    dB = np.empty_like(a)
    s = a < X_SERIES_B
    big = a > X_LARGE
    mid = ~(s | big)
    a2 = a[s] * a[s]
    B[s] = 1.0 - 0.5 * a[s] + a2 / 12.0 - a2 * a2 / 720.0
    B[big] = a[big] * np.exp(-a[big])
    B[mid] = a[mid] / np.expm1(a[mid])
    sd = a < X_SERIES_DB
    bigd = big
    midd = ~(sd | bigd)
    x = a[sd]
    x2 = x * x
    dB[sd] = -0.5 + x * (1.0 / 6.0 + x2 * (-1.0 / 180.0 + x2 * (1.0 / 5040.0 - x2 / 151200.0)))
    dB[bigd] = np.exp(-a[bigd]) * (1.0 - a[bigd])
    Bm = B[midd]
    dB[midd] = Bm * (1.0 - a[midd] - Bm) / a[midd]
    return B, dB


def bernoulli_pair(x) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return B(x), B(-x), B'(x), B'(-x) (NumPy, vectorised, no overflow for any finite x)."""
    x = np.asarray(x, dtype=float)
    a = np.abs(x)
    Bp, dBp = _pos_branch(a)          # B(|x|), B'(|x|)
    Bm = Bp + a                       # B(-|x|)
    dBm = -1.0 - dBp                  # B'(-|x|)
    pos = x >= 0.0
    return (np.where(pos, Bp, Bm), np.where(pos, Bm, Bp),
            np.where(pos, dBp, dBm), np.where(pos, dBm, dBp))


def bernoulli(x) -> np.ndarray:
    """B(x) only."""
    return bernoulli_pair(x)[0]


@njit(cache=True, fastmath=False)
def bernoulli_pair_scalar(x: float) -> tuple[float, float, float, float]:
    """Numba scalar version of :func:`bernoulli_pair`."""
    a = abs(x)
    if a < X_SERIES_B:
        a2 = a * a
        Bp = 1.0 - 0.5 * a + a2 / 12.0 - a2 * a2 / 720.0
    elif a > X_LARGE:
        Bp = a * math.exp(-a)
    else:
        Bp = a / math.expm1(a)
    if a < X_SERIES_DB:
        a2 = a * a
        dBp = -0.5 + a * (1.0 / 6.0 + a2 * (-1.0 / 180.0 + a2 * (1.0 / 5040.0 - a2 / 151200.0)))
    elif a > X_LARGE:
        dBp = math.exp(-a) * (1.0 - a)
    else:
        dBp = Bp * (1.0 - a - Bp) / a
    Bm = Bp + a
    dBm = -1.0 - dBp
    if x >= 0.0:
        return Bp, Bm, dBp, dBm
    return Bm, Bp, dBm, dBp


@njit(cache=True)
def bernoulli_pair_numba(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Numba array version (loop over the scalar kernel)."""
    n = x.size
    B, Bm, dB, dBm = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        B[i], Bm[i], dB[i], dBm[i] = bernoulli_pair_scalar(x[i])
    return B, Bm, dB, dBm
