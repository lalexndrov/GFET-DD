"""Carrier-statistics engine: sheet densities as functions of the reduced Fermi level (TDD 4.4, 5.11.6).

For one carrier with one-sided band DOS g(eps), eps >= 0 (see ``graphen_dd.physics.dos``):

    n(eta) = int_0^inf g(eps) f(eps/kT - eta) deps = N_ref * F(eta),
    N_ref  = int_0^inf g(eps) exp(-eps/kT) deps       (Boltzmann effective density),

so that F(eta) -> e^eta and gamma(eta) = F(eta) e^-eta -> 1 for eta -> -inf for every DOS.
For the clean Dirac cone N_ref = N_g and F = F1; for a parabolic band N_ref = N_c and F = F0.

Every model exposes the protocol of TDD 7.4 / 14.4:

    N_ref                       reference (effective) density [m^-2]
    F(eta), dF(eta)             n / N_ref and its derivative            [-]
    log_gamma, dlog_gamma       ln F - eta and its derivative            [-]
    inverse(F)                  eta(F)
    eval(eta) -> (F, dF, log_gamma, dlog_gamma)   all four in one pass

Implementations
---------------
* ``TabulatedStatistics`` (mandatory master path, any DOS): F and dF are computed once by composite
  Gauss-Legendre quadrature on an eta grid (default [-60, 600]); L = ln F is stored as a piecewise cubic
  Hermite polynomial using the exact slopes L' = dF/F at the nodes (C^1, O(h^4)).  Every returned
  derivative is the derivative of the same polynomial, so residuals and Jacobians are consistent to
  round-off.  Outside the grid: Boltzmann tail L = eta + const below, power-law tail L = L_N + s ln(eta/eta_N)
  above (value- and slope-continuous).
* ``puddle_dirac_statistics`` (model S1p): ``TabulatedStatistics.from_moments`` with puddle-averaged
  clean-cone densities (owner decision DEV-003, option C).
* ``DiracStatistics`` / ``ParabolicStatistics``: analytic fast paths (F1, F0) used for verification
  and for clean / undisordered cases.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import expit, log_expit

from graphen_dd.constants import K_B, T_DEFAULT, Q_E
from graphen_dd.physics import fermi
from graphen_dd.physics.closed_form import dirac_Ng
from graphen_dd.physics.dos import DOS, BroadenedDiracDOS, PuddleDiracDOS

_GL_N = 16
_GL_X, _GL_W = leggauss(_GL_N)


def default_eta_grid() -> np.ndarray:
    """Non-uniform eta grid: step 0.25 on [-60, -20], 0.02 on [-20, 40], 0.25 on [40, 600] (5401 nodes)."""
    return np.unique(np.concatenate([
        np.linspace(-60.0, -20.0, 161),
        np.linspace(-20.0, 40.0, 3001),
        np.linspace(40.0, 600.0, 2241),
    ]))


def fd_quadrature(g: Callable[[np.ndarray], np.ndarray], eta: float, breakpoints=()) -> tuple[float, float]:
    """Return (I_F, I_dF) = (int_0^inf g(x) f(x - eta) dx, int_0^inf g(x) f (1 - f) dx), x in units of kT.

    Composite 16-point Gauss-Legendre: pieces of length 1 on [max(0, eta-30), max(eta, 0) + 50] (where
    the Fermi function varies), pieces of length <= 4 on [0, eta - 30] (f = 1 to 1e-13), plus the
    DOS breakpoints.  The truncation at max(eta, 0) + 50 discards < e^-50 relative.
    """
    a = max(eta, 0.0)
    upper = a + 50.0
    lo_fine = max(0.0, eta - 30.0)
    edges = [np.linspace(lo_fine, upper, int(math.ceil(upper - lo_fine)) + 1)]
    if lo_fine > 0.0:
        edges.append(np.linspace(0.0, lo_fine, int(math.ceil(lo_fine / 4.0)) + 1))
    bp = np.asarray(breakpoints, dtype=float)
    if bp.size:
        edges.append(bp[(bp > 0.0) & (bp < upper)])
    e = np.unique(np.concatenate(edges))
    mid, half = 0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] - e[:-1])
    x = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
    w = (half[:, None] * _GL_W[None, :]).ravel()
    gx = g(x)
    f = expit(eta - x)
    fm = expit(x - eta)
    return float(np.dot(w, gx * f)), float(np.dot(w, gx * f * fm))


class TabulatedStatistics:
    """Tabulated Fermi-Dirac statistics of one carrier for an arbitrary band DOS (TDD 4.4 master path)."""

    def __init__(self, g: Callable[[np.ndarray], np.ndarray], T: float = T_DEFAULT, breakpoints=(),
                 eta_grid: np.ndarray | None = None, name: str = ""):
        """g: one-sided band DOS g(eps) [J^-1 m^-2] for eps [J] >= 0; breakpoints in J."""
        self.T = float(T)
        self.kT = K_B * self.T
        self.name = name
        kT = self.kT

        def gx(x):  # DOS in kT units: int g(eps) deps = int g(x kT) kT dx
            return g(x * kT) * kT

        bpx = np.asarray(breakpoints, dtype=float) / kT
        # Boltzmann effective density N_ref = int g e^{-x} dx (pieces of length 1 up to x = 60)
        e = np.unique(np.concatenate([np.linspace(0.0, 60.0, 61), bpx[(bpx > 0) & (bpx < 60)]]))
        mid, half = 0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] - e[:-1])
        x = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
        w = (half[:, None] * _GL_W[None, :]).ravel()
        self.N_ref = float(np.dot(w, gx(x) * np.exp(-x)))
        if not self.N_ref > 0.0:
            raise ValueError("band DOS has no states")

        grid = default_eta_grid() if eta_grid is None else np.asarray(eta_grid, dtype=float)
        IF = np.empty_like(grid)
        IdF = np.empty_like(grid)
        for i, et in enumerate(grid):
            IF[i], IdF[i] = fd_quadrature(gx, float(et), bpx)
        self._build(grid, IF / self.N_ref, IdF / self.N_ref)

    @classmethod
    def from_moments(cls, moments: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]], N_ref: float,
                     T: float = T_DEFAULT, eta_grid: np.ndarray | None = None, name: str = "") -> "TabulatedStatistics":
        """Tabulate a carrier whose density is not a one-sided DOS integral.

        moments(eta) must return (n(eta), dn/deta) in m^-2 for an array of eta; N_ref is the Boltzmann
        normalisation lim_{eta->-inf} n e^-eta [m^-2].
        """
        self = cls.__new__(cls)
        self.T, self.kT, self.name, self.N_ref = float(T), K_B * float(T), name, float(N_ref)
        grid = default_eta_grid() if eta_grid is None else np.asarray(eta_grid, dtype=float)
        n, dn = moments(grid)
        self._build(grid, np.asarray(n) / self.N_ref, np.asarray(dn) / self.N_ref)
        return self

    def _build(self, grid: np.ndarray, F: np.ndarray, dF: np.ndarray) -> None:
        """Hermite coefficients of L = ln F from node values F and exact node derivatives dF."""
        self.eta_nodes = grid
        self.L_nodes = np.log(F)
        self.m_nodes = dF / F                                   # exact slope of L = ln F at the nodes
        if np.any(np.diff(self.L_nodes) <= 0.0) or np.any(self.m_nodes <= 0.0):
            raise ValueError("tabulated ln F is not strictly increasing")
        # cubic Hermite coefficients per cell: L(eta) = c0 + c1 s + c2 s^2 + c3 s^3, s = eta - eta_i
        h = np.diff(grid)
        L0, L1, m0, m1 = self.L_nodes[:-1], self.L_nodes[1:], self.m_nodes[:-1], self.m_nodes[1:]
        dL = (L1 - L0) / h
        self.coef = np.stack([L0, m0, (3.0 * dL - 2.0 * m0 - m1) / h, (m0 + m1 - 2.0 * dL) / h ** 2], axis=1)
        # tails
        self._lo_shift = self.L_nodes[0] - grid[0]               # L = eta + shift
        self._hi_s = grid[-1] * self.m_nodes[-1]                 # L = L_N + s ln(eta / eta_N)
        if grid[-1] <= 0.0 or self._hi_s <= 0.0:
            raise ValueError("eta grid must extend to positive eta")

    # --- core evaluation ------------------------------------------------------------
    def _L(self, eta) -> tuple[np.ndarray, np.ndarray]:
        """(L, dL/deta) with L = ln F."""
        eta = np.asarray(eta, dtype=float)
        L = np.empty_like(eta)
        dL = np.empty_like(eta)
        g = self.eta_nodes
        lo, hi = eta < g[0], eta > g[-1]
        mid = ~(lo | hi)
        L[lo] = eta[lo] + self._lo_shift
        dL[lo] = 1.0
        L[hi] = self.L_nodes[-1] + self._hi_s * np.log(eta[hi] / g[-1])
        dL[hi] = self._hi_s / eta[hi]
        em = eta[mid]
        i = np.clip(np.searchsorted(g, em, side="right") - 1, 0, g.size - 2)
        s = em - g[i]
        c = self.coef[i]
        L[mid] = c[:, 0] + s * (c[:, 1] + s * (c[:, 2] + s * c[:, 3]))
        dL[mid] = c[:, 1] + s * (2.0 * c[:, 2] + 3.0 * s * c[:, 3])
        return L, dL

    def eval(self, eta):
        """(F, dF, log_gamma, dlog_gamma) at eta, from the same polynomial."""
        eta = np.asarray(eta, dtype=float)
        L, dL = self._L(eta)
        F = np.exp(L)
        return F, F * dL, L - eta, dL - 1.0

    def F(self, eta):
        return np.exp(self._L(eta)[0])

    def dF(self, eta):
        L, dL = self._L(eta)
        return np.exp(L) * dL

    def log_gamma(self, eta):
        return self._L(eta)[0] - np.asarray(eta, dtype=float)

    def dlog_gamma(self, eta):
        return self._L(eta)[1] - 1.0

    def inverse(self, F, tol: float = 1e-14, max_iter: int = 60) -> np.ndarray:
        """eta(F) by safeguarded Newton on the monotone Hermite cubic of the containing cell."""
        y = np.log(np.asarray(F, dtype=float))
        out = np.empty_like(y)
        g, Ln = self.eta_nodes, self.L_nodes
        lo, hi = y < Ln[0], y > Ln[-1]
        mid = ~(lo | hi)
        out[lo] = y[lo] - self._lo_shift
        out[hi] = g[-1] * np.exp((y[hi] - Ln[-1]) / self._hi_s)
        ym = y[mid]
        i = np.clip(np.searchsorted(Ln, ym, side="right") - 1, 0, g.size - 2)
        a, b = np.zeros_like(ym), g[i + 1] - g[i]
        c = self.coef[i]
        s = np.clip((ym - Ln[i]) / np.maximum(self.m_nodes[i], 1e-300), 0.0, b)
        for _ in range(max_iter):
            r = c[:, 0] + s * (c[:, 1] + s * (c[:, 2] + s * c[:, 3])) - ym
            a = np.where(r < 0.0, s, a)
            b = np.where(r > 0.0, s, b)
            d = c[:, 1] + s * (2.0 * c[:, 2] + 3.0 * s * c[:, 3])
            s_new = s - r / d
            bad = ~((s_new > a) & (s_new < b))
            s_new = np.where(bad, 0.5 * (a + b), s_new)
            done = np.abs(s_new - s) <= tol * np.maximum(1.0, np.abs(g[i] + s))
            s = s_new
            if np.all(done):
                break
        out[mid] = g[i] + s
        return out

    def __repr__(self) -> str:
        return f"TabulatedStatistics({self.name or 'dos'}, T={self.T:g} K, N_ref={self.N_ref:.4e} m^-2)"


class _AnalyticStatistics:
    """Common helpers of the analytic fast paths."""

    T: float
    N_ref: float

    def eval(self, eta):
        eta = np.asarray(eta, dtype=float)
        F, dF, lg = self.F(eta), self.dF(eta), self.log_gamma(eta)
        return F, dF, lg, self._ratio(eta, F, dF) - 1.0

    def _ratio(self, eta, F, dF):
        return dF / F

    def dlog_gamma(self, eta):
        eta = np.asarray(eta, dtype=float)
        return self._ratio(eta, self.F(eta), self.dF(eta)) - 1.0


class DiracStatistics(_AnalyticStatistics):
    """Clean Dirac cone (S1): n = N_g F1(eta), N_g = (2/pi)(kT/(hbar v_F))^2."""

    def __init__(self, T: float = T_DEFAULT, v_F: float = 1.0e6):
        self.T, self.v_F = float(T), float(v_F)
        self.N_ref = dirac_Ng(self.T, self.v_F)

    def F(self, eta):
        return fermi.fd1(eta)

    def dF(self, eta):
        return fermi.fd0(eta)

    def log_gamma(self, eta):
        return fermi.fd1_log_gamma(eta)

    def _ratio(self, eta, F, dF):
        # F0/F1 = exp(ln gamma_0 - ln gamma_1): stable also where F underflows
        return np.exp(fermi.fd0_log_gamma(eta) - fermi.fd1_log_gamma(eta))

    def inverse(self, F, tol: float = 1e-15, max_iter: int = 80):
        y = np.log(np.asarray(F, dtype=float))
        # initial guess: Boltzmann for small F, degenerate sqrt(2F) for large F
        Fv = np.exp(y)
        eta = np.where(Fv < 1.0, y, np.sqrt(np.maximum(2.0 * Fv - math.pi ** 2 / 3.0, 1e-30)))
        for _ in range(max_iter):
            r = fermi.fd1_log_gamma(eta) + eta - y
            step = r / self._ratio(eta, None, None)
            eta = eta - step
            if np.all(np.abs(step) <= tol * np.maximum(1.0, np.abs(eta))):
                break
        return eta

    def __repr__(self) -> str:
        return f"DiracStatistics(T={self.T:g} K, N_g={self.N_ref:.4e} m^-2)"


class ParabolicStatistics(_AnalyticStatistics):
    """2D parabolic band (S2): n = N_c ln(1 + e^eta), N_c = DOS * kT."""

    def __init__(self, D_band: float, T: float = T_DEFAULT):
        """D_band: band DOS [J^-1 m^-2] (spin included)."""
        self.T = float(T)
        self.N_ref = float(D_band) * K_B * self.T

    def F(self, eta):
        return fermi.fd0(eta)

    def dF(self, eta):
        return fermi.dfd0(eta)

    def log_gamma(self, eta):
        return fermi.fd0_log_gamma(eta)

    def _ratio(self, eta, F, dF):
        eta = np.asarray(eta, dtype=float)
        return np.exp(log_expit(eta) - fermi.fd0_log_gamma(eta) - eta)

    def inverse(self, F):
        return fermi.fd0_inverse(F)

    def __repr__(self) -> str:
        return f"ParabolicStatistics(T={self.T:g} K, N_c={self.N_ref:.4e} m^-2)"


_GH_N = 120
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(_GH_N)
_GH_W = _GH_W / math.sqrt(2.0 * math.pi)                 # expectation over a standard normal variable


def puddle_dirac_statistics(sigma: float, T: float = T_DEFAULT, v_F: float = 1.0e6, eta_grid=None,
                            name: str = "") -> TabulatedStatistics:
    """Model S1p: clean-cone densities averaged over Gaussian local potential fluctuations (puddles).

        n(eta) = N_g < F1(eta - v) >,  v ~ N(0, s^2),  s = sigma / kT        (p analogous with eta_p)

    Net charge and C_q equal those of the DOS convolution S1b with the same sigma; n + p additionally
    counts the carriers inside the puddles: n + p (eta = 0) = sigma^2/(pi hbar^2 v_F^2) + 2 n_i(T)
    exactly (F1(x) + F1(-x) = x^2/2 + pi^2/6).  The averages are evaluated by 120-node Gauss-Hermite
    quadrature (F1 is smooth).  Boltzmann normalisation: N_ref = N_g exp(s^2/2).
    """
    kT = K_B * float(T)
    s = float(sigma) / kT
    Ng = dirac_Ng(T, v_F)

    def moments(eta):
        x = eta[:, None] - s * _GH_X[None, :]
        return Ng * (fermi.fd1(x) @ _GH_W), Ng * (fermi.fd0(x) @ _GH_W)

    st = TabulatedStatistics.from_moments(moments, Ng * math.exp(0.5 * s * s), T, eta_grid,
                                          name or f"PuddleDirac(sigma={sigma / Q_E * 1e3:.4g} meV)")
    st.sigma = float(sigma)
    return st


# --- factories ---------------------------------------------------------------------------
def carrier_statistics(dos: DOS, carrier: str, T: float = T_DEFAULT, path: str = "tabulated", eta_grid=None):
    """Statistics model of one carrier ('n' or 'p') of a DOS.

    path = 'tabulated' (default, any DOS) or 'analytic' (only for DOS with dos.analytic set).
    """
    if carrier not in ("n", "p"):
        raise ValueError("carrier must be 'n' or 'p'")
    if path == "analytic":
        if dos.analytic == "dirac":
            return DiracStatistics(T, dos.v_F)
        if dos.analytic == "parabolic":
            return ParabolicStatistics(dos.D_e if carrier == "n" else dos.D_h, T)
        raise ValueError(f"no analytic statistics for {dos!r}")
    if path != "tabulated":
        raise ValueError("path must be 'tabulated' or 'analytic'")
    if isinstance(dos, PuddleDiracDOS):                       # S1p: symmetric, same for n and p
        return puddle_dirac_statistics(dos.sigma, T, dos.v_F, eta_grid)
    g = dos.g_n if carrier == "n" else dos.g_p
    bp = dos.breakpoints_n() if carrier == "n" else dos.breakpoints_p()
    return TabulatedStatistics(g, T, bp, eta_grid, name=f"{dos!r}:{carrier}")


class SheetStatistics:
    """Electron and hole statistics of one sheet material (both share the DOS and T)."""

    def __init__(self, dos: DOS, T: float = T_DEFAULT, path: str = "tabulated", eta_grid=None):
        self.dos, self.T = dos, float(T)
        self.kT = K_B * self.T
        self.n = carrier_statistics(dos, "n", T, path, eta_grid)
        symmetric = dos.analytic == "dirac" or isinstance(dos, BroadenedDiracDOS)
        self.p = self.n if symmetric else carrier_statistics(dos, "p", T, path, eta_grid)

    def reduced_levels(self, E_F) -> tuple[np.ndarray, np.ndarray]:
        """(eta_n, eta_p) at equilibrium for a Fermi level E_F [J] on the DOS energy axis."""
        E_F = np.asarray(E_F, dtype=float)
        return (E_F - self.dos.E_c) / self.kT, (self.dos.E_v - E_F) / self.kT

    def densities(self, E_F) -> tuple[np.ndarray, np.ndarray]:
        """Equilibrium (n, p) [m^-2] at Fermi level E_F [J]."""
        en, ep = self.reduced_levels(E_F)
        return self.n.N_ref * self.n.F(en), self.p.N_ref * self.p.F(ep)

    def quantum_capacitance(self, E_F) -> np.ndarray:
        """C_q = e^2/kT [N_n F'(eta_n) + N_p F'(eta_p)] [F/m^2] at equilibrium (TDD B.7)."""
        en, ep = self.reduced_levels(E_F)
        return Q_E ** 2 / self.kT * (self.n.N_ref * self.n.dF(en) + self.p.N_ref * self.p.dF(ep))
