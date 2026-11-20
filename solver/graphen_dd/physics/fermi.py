"""Analytic complete Fermi-Dirac integrals of order 0 and 1 (fast paths and verification references).

Definitions (non-normalised; Gamma(1) = Gamma(2) = 1 so they coincide with the normalised forms):

    F0(eta) = int_0^inf  1 / (1 + exp(x - eta)) dx = ln(1 + e^eta)
    F1(eta) = int_0^inf  x / (1 + exp(x - eta)) dx = -Li2(-e^eta)

dF1/deta = F0, dF0/deta = 1/(1 + e^-eta).  Degeneracy factors gamma_j = F_j(eta) e^-eta -> 1 for
eta -> -inf (Boltzmann limit); ln(gamma) is evaluated without overflow/underflow for any eta.
All functions are vectorised over NumPy arrays.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import expit, spence

_PI2_6 = math.pi ** 2 / 6.0
_SERIES_K = np.arange(1, 61, dtype=float)
_SERIES_C = (-1.0) ** (_SERIES_K + 1) / _SERIES_K ** 2       # F1/x = sum_k c_k x^(k-1), x = e^eta <= 0.5


def _f1_over_x_small(x: np.ndarray) -> np.ndarray:
    """F1(eta)/e^eta for x = e^eta in [0, 0.5] by the alternating series (60 terms, error < 1e-19)."""
    out = np.zeros_like(x)
    for c in _SERIES_C[::-1]:            # Horner in x
        out = out * x + c
    return out


def _f1_nonpos(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(F1, ln gamma_1) for eta <= 0."""
    x = np.exp(eta)
    small = x <= 0.5
    ratio = np.empty_like(x)
    ratio[small] = _f1_over_x_small(x[small])
    xs = x[~small]
    ratio[~small] = -spence(1.0 + xs) / xs          # -Li2(-x)/x, accurate for 0.5 < x <= 1
    return x * ratio, np.log(ratio)


def fd1(eta) -> np.ndarray:
    """F1(eta) = -Li2(-e^eta)."""
    eta = np.asarray(eta, dtype=float)
    out = np.empty_like(eta)
    neg = eta <= 0.0
    out[neg] = _f1_nonpos(eta[neg])[0]
    ep = eta[~neg]
    out[~neg] = 0.5 * ep ** 2 + _PI2_6 - _f1_nonpos(-ep)[0]     # reflection F1(e) + F1(-e) = e^2/2 + pi^2/6
    return out


def fd1_log_gamma(eta) -> np.ndarray:
    """ln gamma_1 = ln F1(eta) - eta (stable for all eta)."""
    eta = np.asarray(eta, dtype=float)
    out = np.empty_like(eta)
    neg = eta <= 0.0
    out[neg] = _f1_nonpos(eta[neg])[1]
    ep = eta[~neg]
    out[~neg] = np.log(0.5 * ep ** 2 + _PI2_6 - _f1_nonpos(-ep)[0]) - ep
    return out


def fd0(eta) -> np.ndarray:
    """F0(eta) = ln(1 + e^eta)."""
    return np.logaddexp(0.0, np.asarray(eta, dtype=float))


def fd0_log_gamma(eta) -> np.ndarray:
    """ln gamma_0 = ln F0(eta) - eta (stable for all eta)."""
    eta = np.asarray(eta, dtype=float)
    out = np.empty_like(eta)
    neg = eta <= 0.0
    x = np.exp(eta[neg])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(x > 0.0, np.log1p(x) / np.where(x > 0.0, x, 1.0), 1.0)
    out[neg] = np.log(r)
    ep = eta[~neg]
    out[~neg] = np.log(ep + np.log1p(np.exp(-ep))) - ep
    return out


def dfd0(eta) -> np.ndarray:
    """dF0/deta = logistic(eta)."""
    return expit(np.asarray(eta, dtype=float))


def fd0_inverse(F) -> np.ndarray:
    """Inverse of F0: eta = ln(e^F - 1) (stable for small and large F)."""
    F = np.asarray(F, dtype=float)
    out = np.empty_like(F)
    big = F > 30.0
    out[big] = F[big] + np.log1p(-np.exp(-F[big]))
    out[~big] = np.log(np.expm1(F[~big]))
    return out
