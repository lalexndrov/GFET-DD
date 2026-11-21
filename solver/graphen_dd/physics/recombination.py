"""Generation-recombination models on Gamma (TDD 4.7, App. B.6; PS 3.3).

All models are vectorised over sheet vertices and return the net recombination rate R (> 0: recombination) and
its derivatives w.r.t. (psi, phi_n, phi_p) in scaled units:

    R [mu0 N0 U_T / L0^2 = N0 / t0],   tau [t0],   densities [N0],   potentials [U_T].

Required properties (tested): R = 0 <=> phi_n = phi_p;  sign(R) = sign(phi_p - phi_n);  differentiable.

Models
------
R1  Fermi-level relaxation (zero gap): phi* solves  p(phi*) - n(phi*) = p - n  at fixed psi (local net charge
    conserved); R = [p - p(phi*)] / tau_r.  phi* lies between phi_n and phi_p; it is found by a vectorised,
    bracketed Newton iteration and differentiated implicitly (d phi*/dx = -(dg/dx)/g').  tau_r -> 0 enforces a
    single Fermi level (Meric model).
R2  SRH (statistics consistent): R = n p (1 - e^-(phi_p - phi_n)) / [tau_p (n + n1) + tau_n (p + p1)].
R3  direct:  R = B n p (1 - e^-(phi_p - phi_n)).
R4  Auger:   R = (C_n n + C_p p) n p (1 - e^-(phi_p - phi_n)).

The models receive a ``density`` callable: density(eta_n, eta_p) -> (n, dn, p, dp) for the vertices they act on
(with dn = dn/deta_n, dp = dp/deta_p), and the vertex arrays psi, phi_n, phi_p, c_n, c_p (eta definitions TDD 4.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

DensityFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


@dataclass
class FermiLevelRelaxation:
    """R1 with relaxation time tau_r (scaled by t0)."""

    tau: float
    max_iter: int = 60
    tol: float = 1e-14

    name = "R1"

    def solve_phi_star(self, density: DensityFn, psi, phin, phip, c_n, c_p):
        """phi* (vertex array) and the densities at phi*."""
        n, _, p, _ = density(psi - phin + c_n, phip - psi + c_p)
        target = p - n
        lo, hi = np.minimum(phin, phip), np.maximum(phin, phip)
        x = 0.5 * (lo + hi)
        active = hi > lo
        for _ in range(self.max_iter):
            if not np.any(active):
                break
            ns, dns, ps, dps = density(psi - x + c_n, x - psi + c_p)
            g = ps - ns - target
            gp = dps + dns                                   # > 0
            lo = np.where(g < 0.0, x, lo)
            hi = np.where(g > 0.0, x, hi)
            xn = x - g / gp
            bad = ~((xn > lo) & (xn < hi))
            xn = np.where(bad, 0.5 * (lo + hi), xn)
            step = np.abs(xn - x)
            x = np.where(active, xn, x)
            active &= step > self.tol * np.maximum(1.0, np.abs(x))
        x = np.where(hi > lo, x, phin)                         # phi_n == phi_p -> phi* = phi_n exactly
        return x

    def evaluate(self, density: DensityFn, psi, phin, phip, c_n, c_p):
        n, dn, p, dp = density(psi - phin + c_n, phip - psi + c_p)
        x = self.solve_phi_star(density, psi, phin, phip, c_n, c_p)
        ns, dns, ps, dps = density(psi - x + c_n, x - psi + c_p)
        gp = dps + dns
        # implicit derivatives of phi*: g = p(phi*) - n(phi*) - p + n
        dg = np.stack([-dps - dns + dp + dn, -dn, -dp], axis=1)          # d g / d(psi, phi_n, phi_p)
        dx = -dg / gp[:, None]
        # R = (p - p*)/tau = (n - n*)/tau; the minority-carrier form avoids cancellation in degenerate vertices
        use_n = n < p
        R = np.where(use_n, n - ns, p - ps) / self.tau
        dR_p = np.stack([-dp + dps - dps * dx[:, 0], -dps * dx[:, 1], dp - dps * dx[:, 2]], axis=1)
        dR_n = np.stack([dn - dns + dns * dx[:, 0], -dn + dns * dx[:, 1], dns * dx[:, 2]], axis=1)
        dR = np.where(use_n[:, None], dR_n, dR_p) / self.tau
        return R, dR


def _np_factor(n, dn, p, dp, phin, phip):
    """Common factor A = n p (1 - e^-(phi_p - phi_n)) and its derivatives w.r.t. (psi, phi_n, phi_p)."""
    e = np.exp(-(phip - phin))
    om = -np.expm1(-(phip - phin))                    # 1 - e^-d, accurate near d = 0
    A = n * p * om
    # n(psi, phin): dn/dpsi = dn, dn/dphin = -dn;  p(psi, phip): dp/dpsi = -dp, dp/dphip = dp
    dA_dpsi = (dn * p - n * dp) * om
    dA_dphin = -dn * p * om - n * p * e
    dA_dphip = n * dp * om + n * p * e
    return A, np.stack([dA_dpsi, dA_dphin, dA_dphip], axis=1)


def _dens_derivs(dn, dp):
    """d n / d(psi, phi_n, phi_p) and d p / d(psi, phi_n, phi_p)."""
    z = np.zeros_like(dn)
    return np.stack([dn, -dn, z], axis=1), np.stack([-dp, z, dp], axis=1)


@dataclass
class SRH:
    """R2 Shockley-Read-Hall with lifetimes tau_n, tau_p [t0] and trap densities n1, p1 [N0]."""

    tau_n: float
    tau_p: float
    n1: float
    p1: float

    name = "R2"

    def evaluate(self, density: DensityFn, psi, phin, phip, c_n, c_p):
        n, dn, p, dp = density(psi - phin + c_n, phip - psi + c_p)
        A, dA = _np_factor(n, dn, p, dp, phin, phip)
        D = self.tau_p * (n + self.n1) + self.tau_n * (p + self.p1)
        Jn, Jp = _dens_derivs(dn, dp)
        dD = self.tau_p * Jn + self.tau_n * Jp
        R = A / D
        dR = dA / D[:, None] - (A / D ** 2)[:, None] * dD
        return R, dR


@dataclass
class DirectRecombination:
    """R3 radiative/direct band-to-band recombination, coefficient B [L0^2 / (N0 t0) scaled]."""

    B: float

    name = "R3"

    def evaluate(self, density: DensityFn, psi, phin, phip, c_n, c_p):
        n, dn, p, dp = density(psi - phin + c_n, phip - psi + c_p)
        A, dA = _np_factor(n, dn, p, dp, phin, phip)
        return self.B * A, self.B * dA


@dataclass
class Auger:
    """R4 sheet Auger recombination with coefficients C_n, C_p (scaled)."""

    C_n: float
    C_p: float

    name = "R4"

    def evaluate(self, density: DensityFn, psi, phin, phip, c_n, c_p):
        n, dn, p, dp = density(psi - phin + c_n, phip - psi + c_p)
        A, dA = _np_factor(n, dn, p, dp, phin, phip)
        Jn, Jp = _dens_derivs(dn, dp)
        c = self.C_n * n + self.C_p * p
        dc = self.C_n * Jn + self.C_p * Jp
        return c * A, c[:, None] * dA + A[:, None] * dc


def srh_for_material(material, scaling, tau_s: float = 1e-9, E_t: float = 0.0) -> SRH:
    """Statistics-consistent SRH defaults (TDD 4.7 R2, D3: tau = 1 ns): tau_n = tau_p = tau, trap level E_t [J]
    relative to midgap, n1 = n(E_F = E_t), p1 = p(E_F = E_t) of the material statistics (scaled)."""
    kT = scaling.kT
    Eg = material.E_g
    eta_n = (E_t - 0.5 * Eg) / kT          # (E_F - E_c)/kT with E_F = E_t
    eta_p = (-0.5 * Eg - E_t) / kT         # (E_v - E_F)/kT
    n1 = material.stats.n.N_ref * float(material.stats.n.eval(np.array([eta_n]))[0][0]) / scaling.N0
    p1 = material.stats.p.N_ref * float(material.stats.p.eval(np.array([eta_p]))[0][0]) / scaling.N0
    t = tau_s / scaling.t0
    return SRH(t, t, n1, p1)
