"""Degenerate (excess-chemical-potential) Scharfetter-Gummel edge flux on Gamma (TDD 5.3, 5.11.6, App. B.3/B.5).

All quantities are scaled (TDD 4.11): potentials in U_T, densities in N0 (any common unit), fluxes in the
flux scale of the dimension.  For an edge (k, l), oriented k -> l:

    electrons:  psit_k = psi_k + c_k + ln gamma_n(eta_k),        eta_k = psi_k - phin_k + c_n,k
                F  = T mu [ n_l B(d) - n_k B(-d) ],   d = psit_l - psit_k
    holes:      psit_k = psi_k + c_k - ln gamma_p(eta_k),        eta_k = phip_k - psi_k + c_p,k
                F  = T mu [ p_k B(d) - p_l B(-d) ],   d = psit_l - psit_k

with the band/prefactor constants (TDD App. B.3, 5.11.2)

    electrons: c_k = c_n,k + ln(N_k/N0)          (c_n = (chi - Phi0)/kT)
    holes:     c_k = -c_p,k - ln(N_k/N0)         (c_p = (Phi0 - chi - E_g)/kT)

F is the *outward* current flux from cell k (electron current k -> l is positive when electrons move
l -> k).  If the quasi-Fermi potentials of k and l are equal, d = ln(n_l/n_k) (electrons) or
ln(p_k/p_l) (holes) exactly and F = 0 to round-off for any psi and any statistics (test T-3).

Derivatives are returned w.r.t. the local variables x = (psi_k, psi_l, phi_k, phi_l[, phi'_k, phi'_l]),
where phi is the quasi-Fermi potential of the same carrier and the optional phi' that of the other
carrier (only through the mobility, when mu depends on the total density).  With eta' = d eta / d psi
(= +1 electrons, -1 holes) and the statistics derivatives dens' = d dens / d eta, (ln gamma)' :

    d dens_k / d psi_k = s dens'_k,     d dens_k / d phi_k = -s dens'_k,      s = +1 (n), -1 (p)
    d psit_k / d psi_k = 1 + (ln gamma)'_k,   d psit_k / d phi_k = -(ln gamma)'_k     (both carriers)

``classical=True`` gives the classical Boltzmann SG scheme (ln gamma = 0 in psit).  It is consistent
only for Boltzmann statistics and is kept for tests and for the illustration of the degenerate error.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from graphen_dd.core.bernoulli import bernoulli_pair, bernoulli_pair_scalar


def carrier_vertex_state(carrier: str, stats, psi, phi, c_band, lnN):
    """Vertex quantities entering the edge kernel, for one carrier and one statistics model.

    carrier 'n': eta = psi - phi + c_band (c_band = c_n);  'p': eta = phi - psi + c_band (c_band = c_p).
    lnN = ln(N_ref/N0) of the statistics model (scaled density prefactor).
    Returns (eta, dens, ddens, lng, dlng, c) with dens = exp(lnN) F(eta) and c the psit constant.
    """
    psi, phi = np.asarray(psi, dtype=float), np.asarray(phi, dtype=float)
    eta = psi - phi + c_band if carrier == "n" else phi - psi + c_band
    F, dF, lng, dlng = stats.eval(eta)
    pref = np.exp(lnN)
    c = c_band + lnN if carrier == "n" else -c_band - lnN
    return eta, pref * F, pref * dF, lng, dlng, c + np.zeros_like(eta)


def effective_potential(carrier: str, psi, c, lng):
    """Effective potential psit [U_T] of electrons ('n') or holes ('p')."""
    return psi + c + lng if carrier == "n" else psi + c - lng


def edge_flux(carrier: str, T, mu, psi_k, psi_l, c_k, c_l, dens_k, dens_l, ddens_k, ddens_l,
              lng_k, lng_l, dlng_k, dlng_l, dmu=None, classical: bool = False):
    """Degenerate SG flux of one carrier on E edges (NumPy reference implementation).

    Parameters (all arrays of shape (E,), scaled units)
    ----------
    carrier          'n' or 'p'
    T                edge transmissibility sigma_kl / h_kl
    mu               edge mobility
    psi_k, psi_l     electrostatic potentials
    c_k, c_l         band/prefactor constants of the effective potential (see module docstring)
    dens_k, dens_l   carrier densities n or p
    ddens_k, ddens_l derivatives of the densities w.r.t. their reduced Fermi level eta
    lng_*, dlng_*    ln gamma(eta) and its eta-derivative
    dmu              optional (E, 4) or (E, 6) derivatives of mu w.r.t. x (see module docstring)
    classical        classical Boltzmann SG (ln gamma dropped from psit)

    Returns
    -------
    F  (E,)      outward current flux from k
    dF (E, m)    derivatives w.r.t. x, m = 4 or 6 (columns psi_k, psi_l, phi_k, phi_l, phi'_k, phi'_l)
    """
    if carrier not in ("n", "p"):
        raise ValueError("carrier must be 'n' or 'p'")
    sgn = 1.0 if carrier == "n" else -1.0
    if classical:
        lng_k = lng_l = dlng_k = dlng_l = 0.0
    psit_k = psi_k + c_k + sgn * lng_k
    psit_l = psi_l + c_l + sgn * lng_l
    d = psit_l - psit_k
    Bd, Bmd, dBd, dBmd = bernoulli_pair(d)
    c = T * mu
    if carrier == "n":
        # F = c [n_l B(d) - n_k B(-d)]
        G = dens_l * Bd - dens_k * Bmd
        dG_dk = -Bmd                                  # d G / d dens_k
        dG_dl = Bd                                    # d G / d dens_l
        dG_dd = dens_l * dBd + dens_k * dBmd          # d G / d d
    else:
        # F = c [p_k B(d) - p_l B(-d)]
        G = dens_k * Bd - dens_l * Bmd
        dG_dk = Bd
        dG_dl = -Bmd
        dG_dd = dens_k * dBd + dens_l * dBmd
    F = c * G
    m = 4 if dmu is None else dmu.shape[1]
    dF = np.zeros(F.shape + (m,))
    # density derivatives: d dens_k/d psi_k = sgn ddens_k, d dens_k/d phi_k = -sgn ddens_k
    # effective potentials: d psit/d psi = 1 + dlng, d psit/d phi = -dlng; d = psit_l - psit_k
    a_k = 1.0 + dlng_k
    a_l = 1.0 + dlng_l
    dF[:, 0] = c * (dG_dk * sgn * ddens_k - dG_dd * a_k)
    dF[:, 1] = c * (dG_dl * sgn * ddens_l + dG_dd * a_l)
    dF[:, 2] = c * (-dG_dk * sgn * ddens_k + dG_dd * dlng_k)
    dF[:, 3] = c * (-dG_dl * sgn * ddens_l - dG_dd * dlng_l)
    if dmu is not None:
        dF += (T * G)[:, None] * dmu
    return F, dF


def edge_flux_n(T, mu, psi_k, psi_l, c_k, c_l, n_k, n_l, dn_k, dn_l, lng_k, lng_l, dlng_k, dlng_l,
                dmu=None, classical=False):
    """Electron flux (see :func:`edge_flux`)."""
    return edge_flux("n", T, mu, psi_k, psi_l, c_k, c_l, n_k, n_l, dn_k, dn_l, lng_k, lng_l, dlng_k, dlng_l,
                     dmu, classical)


def edge_flux_p(T, mu, psi_k, psi_l, c_k, c_l, p_k, p_l, dp_k, dp_l, lng_k, lng_l, dlng_k, dlng_l,
                dmu=None, classical=False):
    """Hole flux (see :func:`edge_flux`)."""
    return edge_flux("p", T, mu, psi_k, psi_l, c_k, c_l, p_k, p_l, dp_k, dp_l, lng_k, lng_l, dlng_k, dlng_l,
                     dmu, classical)


# --- Numba production kernel -------------------------------------------------------------------
@njit(parallel=True, cache=True)
def edge_flux_numba(sgn, T, mu, psi_k, psi_l, c_k, c_l, dens_k, dens_l, ddens_k, ddens_l,
                    lng_k, lng_l, dlng_k, dlng_l, dmu, F, dF):
    """Compiled edge loop writing into preallocated F (E,) and dF (E, m).

    sgn = +1.0 (electrons) or -1.0 (holes); dmu has shape (E, m) (zeros for a constant mobility).
    Results agree with :func:`edge_flux` to round-off.
    """
    E = T.size
    m = dF.shape[1]
    for e in prange(E):
        psit_k = psi_k[e] + c_k[e] + sgn * lng_k[e]
        psit_l = psi_l[e] + c_l[e] + sgn * lng_l[e]
        d = psit_l - psit_k
        Bd, Bmd, dBd, dBmd = bernoulli_pair_scalar(d)
        c = T[e] * mu[e]
        if sgn > 0.0:
            G = dens_l[e] * Bd - dens_k[e] * Bmd
            dG_dk = -Bmd
            dG_dl = Bd
            dG_dd = dens_l[e] * dBd + dens_k[e] * dBmd
        else:
            G = dens_k[e] * Bd - dens_l[e] * Bmd
            dG_dk = Bd
            dG_dl = -Bmd
            dG_dd = dens_k[e] * dBd + dens_l[e] * dBmd
        F[e] = c * G
        a_k = 1.0 + dlng_k[e]
        a_l = 1.0 + dlng_l[e]
        dF[e, 0] = c * (dG_dk * sgn * ddens_k[e] - dG_dd * a_k)
        dF[e, 1] = c * (dG_dl * sgn * ddens_l[e] + dG_dd * a_l)
        dF[e, 2] = c * (-dG_dk * sgn * ddens_k[e] + dG_dd * dlng_k[e])
        dF[e, 3] = c * (-dG_dl * sgn * ddens_l[e] - dG_dd * dlng_l[e])
        for j in range(4, m):
            dF[e, j] = 0.0
        tg = T[e] * G
        for j in range(m):
            dF[e, j] += tg * dmu[e, j]


def edge_flux_compiled(carrier: str, T, mu, psi_k, psi_l, c_k, c_l, dens_k, dens_l, ddens_k, ddens_l,
                       lng_k, lng_l, dlng_k, dlng_l, dmu=None, classical: bool = False, out=None):
    """Convenience wrapper around :func:`edge_flux_numba` with the signature of :func:`edge_flux`."""
    E = np.asarray(T).size
    m = 4 if dmu is None else dmu.shape[1]
    if dmu is None:
        dmu = np.zeros((E, 4))
    if classical:
        z = np.zeros(E)
        lng_k = lng_l = dlng_k = dlng_l = z
    F, dF = (np.empty(E), np.empty((E, m))) if out is None else out
    arrs = [np.ascontiguousarray(np.broadcast_to(np.asarray(a, dtype=float), (E,)))
            for a in (T, mu, psi_k, psi_l, c_k, c_l, dens_k, dens_l, ddens_k, ddens_l, lng_k, lng_l, dlng_k, dlng_l)]
    edge_flux_numba(1.0 if carrier == "n" else -1.0, *arrs, np.ascontiguousarray(dmu, dtype=float), F, dF)
    return F, dF
