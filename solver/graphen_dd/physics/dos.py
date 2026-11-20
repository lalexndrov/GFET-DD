"""Sheet densities of states D(E) of the transport-sheet materials (TDD 4.4, PS 3.1).

Every DOS is a full, two-sided function D(E) [J^-1 m^-2] on an energy axis with an arbitrary origin,
plus two band reference energies:

* ``E_c`` - lower edge of the electron states (graphene: the Dirac point; gapped: conduction-band edge),
* ``E_v`` - upper edge of the hole states   (graphene: the Dirac point; gapped: valence-band edge).

Electrons occupy the states above E_c, holes the empty states below E_v.  The statistics engine
only needs the one-sided band DOS

    g_n(eps) = D(E_c + eps),   g_p(eps) = D(E_v - eps),   eps >= 0,

because n = int_0^inf g_n(eps) f(eps/kT - eta_n) deps and p = int_0^inf g_p(eps) f(eps/kT - eta_p) deps
with eta_n = (E_Fn - E_c)/kT and eta_p = (E_v - E_Fp)/kT (TDD 4.1).  For a broadened Dirac cone the
split at the Dirac point is a convention; the net charge p - n is exact for any split.

All energies in J, DOS values in J^-1 m^-2.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
from scipy.special import erf

from graphen_dd.constants import HBAR, M_E, V_F_GRAPHENE


class DOS(ABC):
    """Abstract two-sided sheet DOS."""

    E_c: float = 0.0
    E_v: float = 0.0
    #: name of an analytic statistics fast path ('dirac', 'parabolic') or None
    analytic: str | None = None

    @abstractmethod
    def D(self, E) -> np.ndarray:
        """Full DOS at energies E [J] -> [J^-1 m^-2]."""

    def g_n(self, eps) -> np.ndarray:
        """Electron band DOS at eps = E - E_c >= 0."""
        return self.D(self.E_c + np.asarray(eps, dtype=float))

    def g_p(self, eps) -> np.ndarray:
        """Hole band DOS at eps = E_v - E >= 0."""
        return self.D(self.E_v - np.asarray(eps, dtype=float))

    def breakpoints_n(self) -> np.ndarray:
        """Energies eps >= 0 [J] where g_n is not smooth (quadrature breakpoints)."""
        return np.empty(0)

    def breakpoints_p(self) -> np.ndarray:
        """Energies eps >= 0 [J] where g_p is not smooth."""
        return np.empty(0)

    @property
    def E_g(self) -> float:
        """Band gap E_c - E_v [J] (0 for Dirac materials)."""
        return self.E_c - self.E_v


class DiracDOS(DOS):
    """Clean Dirac cone, D(E) = 2|E| / (pi hbar^2 v_F^2) (g_s = g_v = 2), Dirac point at E = 0 (model S1)."""

    analytic = "dirac"

    def __init__(self, v_F: float = V_F_GRAPHENE):
        self.v_F = float(v_F)
        self.slope = 2.0 / (math.pi * HBAR ** 2 * self.v_F ** 2)     # [J^-2 m^-2]

    def D(self, E):
        return self.slope * np.abs(np.asarray(E, dtype=float))

    def __repr__(self) -> str:
        return f"DiracDOS(v_F={self.v_F:g} m/s)"


class BroadenedDiracDOS(DOS):
    """Dirac cone convolved with a Gaussian of standard deviation sigma (puddle disorder, model S1b).

    Closed form of the convolution of |E| with N(0, sigma^2):
        D(E) = slope * [ sigma sqrt(2/pi) exp(-E^2 / (2 sigma^2)) + E erf(E / (sqrt(2) sigma)) ].
    """

    def __init__(self, sigma: float, v_F: float = V_F_GRAPHENE):
        if sigma <= 0.0:
            raise ValueError("sigma must be > 0 (use DiracDOS for the clean cone)")
        self.sigma = float(sigma)
        self.v_F = float(v_F)
        self.slope = 2.0 / (math.pi * HBAR ** 2 * self.v_F ** 2)

    def D(self, E):
        E = np.asarray(E, dtype=float)
        s = self.sigma
        return self.slope * (s * math.sqrt(2.0 / math.pi) * np.exp(-0.5 * (E / s) ** 2) + E * erf(E / (math.sqrt(2.0) * s)))

    def __repr__(self) -> str:
        return f"BroadenedDiracDOS(sigma={self.sigma:.4g} J, v_F={self.v_F:g} m/s)"


class PuddleDiracDOS(BroadenedDiracDOS):
    """Dirac cone with Gaussian electron-hole puddles, model S1p (default for disordered graphene, DEV-003).

    The local Dirac point fluctuates as v ~ N(0, sigma^2).  The *average* DOS D(E) is the same Gaussian
    convolution as S1b (so the net charge and C_q are identical), but the carrier densities are averages
    of the clean-cone densities over the puddles (see ``statistics.puddle_dirac_statistics``):
    n + p at the charge-neutrality point equals sigma^2/(pi hbar^2 v_F^2) + 2 n_i(T).
    """

    def __repr__(self) -> str:
        return f"PuddleDiracDOS(sigma={self.sigma:.4g} J, v_F={self.v_F:g} m/s)"


def puddle_sigma_for_n0(n0: float, T: float, v_F: float = V_F_GRAPHENE) -> float:
    """sigma [J] of model S1p giving n + p = n0 [m^-2] at the charge-neutrality point at temperature T.

    Inverts n0 = sigma^2/(pi hbar^2 v_F^2) + 2 n_i(T), n_i = N_g pi^2/12.
    """
    from graphen_dd.physics.closed_form import dirac_ni_clean

    excess = n0 - 2.0 * dirac_ni_clean(T, v_F)
    if excess <= 0.0:
        raise ValueError("n0 is below the thermal density 2 n_i of clean graphene")
    return HBAR * v_F * math.sqrt(math.pi * excess)


class Parabolic2DDOS(DOS):
    """Gapped 2D semiconductor with parabolic bands (model S2), origin at midgap.

    D = g_v m*_e / (pi hbar^2) for E >= E_g/2, g_v m*_h / (pi hbar^2) for E <= -E_g/2, 0 in the gap
    (spin degeneracy 2 included).  Masses in units of m_0, E_g in J.
    """

    analytic = "parabolic"

    def __init__(self, m_e: float, m_h: float, E_g: float, g_v: int = 1):
        self.m_e, self.m_h, self.g_v = float(m_e), float(m_h), int(g_v)
        self.E_c, self.E_v = 0.5 * float(E_g), -0.5 * float(E_g)
        self.D_e = self.g_v * self.m_e * M_E / (math.pi * HBAR ** 2)
        self.D_h = self.g_v * self.m_h * M_E / (math.pi * HBAR ** 2)

    def D(self, E):
        E = np.asarray(E, dtype=float)
        return np.where(E >= self.E_c, self.D_e, 0.0) + np.where(E <= self.E_v, self.D_h, 0.0)

    def g_n(self, eps):
        return np.full_like(np.asarray(eps, dtype=float), self.D_e)

    def g_p(self, eps):
        return np.full_like(np.asarray(eps, dtype=float), self.D_h)

    def __repr__(self) -> str:
        return f"Parabolic2DDOS(m_e={self.m_e:g}, m_h={self.m_h:g}, E_g={self.E_g:.4g} J, g_v={self.g_v})"


class TabulatedDOS(DOS):
    """DOS given as a table (E_i, D_i), piecewise-linear in between (model S3).

    Outside the table the DOS is extended by ``tail``: 'constant' (hold the end value; ASSUMPTION,
    default for measured band-like tables) or 'linear' (continue the end slope; Dirac-like tables).
    Negative extrapolated values are clipped to 0.  E_c, E_v locate the band references on the
    table's energy axis.
    """

    def __init__(self, E, D, E_c: float, E_v: float, tail: str = "constant"):
        E = np.asarray(E, dtype=float)
        D = np.asarray(D, dtype=float)
        if E.ndim != 1 or E.shape != D.shape or E.size < 2 or np.any(np.diff(E) <= 0):
            raise ValueError("E must be strictly increasing and match D")
        if np.any(D < 0):
            raise ValueError("DOS values must be >= 0")
        if tail not in ("constant", "linear"):
            raise ValueError("tail must be 'constant' or 'linear'")
        if E_c < E_v:
            raise ValueError("E_c must be >= E_v")
        self.E_tab, self.D_tab, self.tail = E, D, tail
        self.E_c, self.E_v = float(E_c), float(E_v)

    def D(self, E):
        E = np.asarray(E, dtype=float)
        out = np.interp(E, self.E_tab, self.D_tab)
        if self.tail == "linear":
            lo, hi = E < self.E_tab[0], E > self.E_tab[-1]
            s0 = (self.D_tab[1] - self.D_tab[0]) / (self.E_tab[1] - self.E_tab[0])
            s1 = (self.D_tab[-1] - self.D_tab[-2]) / (self.E_tab[-1] - self.E_tab[-2])
            out = np.where(lo, self.D_tab[0] + s0 * (E - self.E_tab[0]), out)
            out = np.where(hi, self.D_tab[-1] + s1 * (E - self.E_tab[-1]), out)
        return np.maximum(out, 0.0)

    def breakpoints_n(self):
        eps = self.E_tab - self.E_c
        return eps[eps > 0.0]

    def breakpoints_p(self):
        eps = self.E_v - self.E_tab
        return eps[eps > 0.0]

    def __repr__(self) -> str:
        return f"TabulatedDOS({self.E_tab.size} points, tail={self.tail})"
