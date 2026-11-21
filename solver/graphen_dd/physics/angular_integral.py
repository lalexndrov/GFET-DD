"""Screened-Coulomb angular integral for charged-impurity scattering (TDD 4.6 item 2, 04 sec. 2.2).

    I(x, r_s) = int_0^{2 pi}  a(theta) exp(-4 x sin(theta/2)) / (2 sin(theta/2) + 4 r_s)^2  d theta

with a(theta) = sin^2(theta) for graphene (chiral factor (1 + cos)/2 times transport factor (1 - cos), constant
1/2 dropped) and a(theta) = 1 - cos(theta) for a parabolic (non-chiral) band.  x = k_F d is the reduced distance of
the impurity plane, r_s the interaction parameter (Thomas-Fermi wave vector q_TF = 4 r_s k_F).  The remote
suppression factor is G(x, r_s) = I(0, r_s) / I(x, r_s).

``AngularIntegralTable`` tabulates ln I(x) on x in [0, 40] once per (r_s, chirality) and evaluates I and dI/dx
from the same cubic Hermite polynomial (exact node slopes from quadrature), as the statistics engine does.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

_X, _W = leggauss(20)


def _theta_nodes(x_max: float):
    """Quadrature nodes/weights on t = theta/2 in [0, pi/2] (integral over [0, 2 pi] = 4 x integral over t)."""
    # pieces graded towards t = 0, where exp(-4 x sin t) varies on the scale 1/(4x)
    inner = np.geomspace(1e-6, 1.0, 40) * (math.pi / 2)
    e = np.concatenate([[0.0], inner])
    mid, half = 0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] - e[:-1])
    t = (mid[:, None] + half[:, None] * _X[None, :]).ravel()
    w = (half[:, None] * _W[None, :]).ravel()
    return t, w


_T, _WT = _theta_nodes(40.0)


def angular_integral(x, rs: float, chiral: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(I(x, r_s), dI/dx) by direct quadrature (vectorised over x)."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    s = np.sin(_T)
    theta = 2.0 * _T
    a = np.sin(theta) ** 2 if chiral else 1.0 - np.cos(theta)
    base = a / (2.0 * s + 4.0 * rs) ** 2
    ex = np.exp(-4.0 * np.outer(x, s))
    # d theta = 2 dt and the integrand is symmetric about theta = pi: factor 4 overall
    I = 4.0 * (ex * base) @ _WT
    dI = 4.0 * (ex * (base * (-4.0 * s))) @ _WT
    return I, dI


class AngularIntegralTable:
    """Hermite table of L(x) = ln I(x, r_s) on x in [0, x_max]; linear-in-log extrapolation beyond."""

    def __init__(self, rs: float, chiral: bool = True, x_max: float = 40.0):
        self.rs, self.chiral = float(rs), bool(chiral)
        x = np.unique(np.concatenate([np.linspace(0.0, 4.0, 401), np.linspace(4.0, x_max, 721)]))
        I, dI = angular_integral(x, rs, chiral)
        self.x = x
        self.L = np.log(I)
        self.m = dI / I
        h = np.diff(x)
        L0, L1, m0, m1 = self.L[:-1], self.L[1:], self.m[:-1], self.m[1:]
        dL = (L1 - L0) / h
        self.coef = np.stack([L0, m0, (3 * dL - 2 * m0 - m1) / h, (m0 + m1 - 2 * dL) / h ** 2], axis=1)
        self.I0 = float(I[0])

    def eval(self, x) -> tuple[np.ndarray, np.ndarray]:
        """(I(x), dI/dx) for x >= 0."""
        x = np.asarray(x, dtype=float)
        xs = np.clip(x, 0.0, self.x[-1])
        i = np.clip(np.searchsorted(self.x, xs, side="right") - 1, 0, self.x.size - 2)
        s = xs - self.x[i]
        c = self.coef[i]
        L = c[:, 0] + s * (c[:, 1] + s * (c[:, 2] + s * c[:, 3])) if c.ndim == 2 else None
        dL = c[:, 1] + s * (2 * c[:, 2] + 3 * s * c[:, 3])
        beyond = x > self.x[-1]
        L = np.where(beyond, self.L[-1] + self.m[-1] * (x - self.x[-1]), L)
        dL = np.where(beyond, self.m[-1], dL)
        I = np.exp(L)
        return I, I * dL

    def G(self, x) -> np.ndarray:
        """Remote suppression factor G = I(0)/I(x)."""
        return self.I0 / self.eval(x)[0]


@lru_cache(maxsize=64)
def table(rs: float, chiral: bool = True) -> AngularIntegralTable:
    """Cached table for an interaction parameter (rounded to 1e-9)."""
    return AngularIntegralTable(rs, chiral)


def get_table(rs: float, chiral: bool = True) -> AngularIntegralTable:
    return table(round(float(rs), 9), bool(chiral))
