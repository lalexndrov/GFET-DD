"""Thermionic / thermionic-field-emission heterojunction edge kernel (TDD 4.5, 5.11.6; PS 3.3).

For a Gamma edge (k, l) joining two materials with a band offset, the edge current replaces the SG flux:

    holes:      F^p_kl = + v_b N_b [G_b(eta_b,k) - G_b(eta_b,l)] T,   eta_b,i = (E_v,b - E_Fp,i)/kT = c_p,b - psi_b + phi_p,i
    electrons:  F^n_kl = - v_b N_b [G_b(eta_b,k) - G_b(eta_b,l)] T,   eta_b,i = (E_Fn,i - E_c,b)/kT = psi_b - phi_n,i + c_n,b

(conventional current from k to l, scaled like the SG fluxes).  b is the barrier side of the carrier: the material with
the lower valence-band edge (holes) or the higher conduction-band edge (electrons), fixed per edge from the band
constants at construction.  psi_b is the potential at the material interface: with vertex-centred dual cells the
material boundary lies at the edge midpoint, so psi_b = (psi_k + psi_l)/2 (second-order interface value; 'midpoint',
default, A-1003) or the barrier-side vertex value ('vertex', first order in h).  Both emission terms use the barrier-side statistics
N_b G_b (n = N_ref F(eta)) and its 2D emission velocity v_b = sqrt(kT / (2 pi m*)), so the flux vanishes exactly
for phi_k = phi_l and reduces to e v N_b [exp(eta_b,k) - exp(eta_b,l)] in the Boltzmann limit (A-1001).

TFE (energy-resolved, degenerate): carriers below the barrier top tunnel through the triangular barrier of the barrier
side with WKB transmission exp(-beta u^(3/2)), u = depth below the barrier top in kT:

    F = A [G(eta_k) - G(eta_l) + D(eta_k) - D(eta_l)],   D(eta) = int_0^U exp(-beta u^1.5) / (1 + exp(-eta - u)) du,

U = max(dE, 0)/kT the step height between the band edges of the two sides (tunnelling window), beta =
4 sqrt(2 m_t) (kT)^(3/2) / (3 hbar e F_loc) the (A-1002); Boltzmann limit: F = A (e^eta_k - e^eta_l)(1 + delta).  F_loc = |psi_m - psi_i| / d is
the mean field on the barrier side over the first vertex m at a path distance d >= l_F (default 5 nm, about the
tunnelling width) from the interface point (A-1004; a one-edge field would sample the near-singular junction field and
make TFE mesh dependent).  One extra Jacobian column psi_m per junction edge.
"""

from __future__ import annotations

import math

import numpy as np

from graphen_dd.constants import HBAR, M_E, Q_E

_XG, _WG = np.polynomial.legendre.leggauss(64)


def emission_velocity(kT: float, m_eff: float) -> float:
    """2D half-Maxwellian emission velocity sqrt(kT / (2 pi m*)) [m/s] (m_eff in m0)."""
    return math.sqrt(kT / (2.0 * math.pi * m_eff * M_E))


def tfe_window(eta: np.ndarray, U: np.ndarray, beta: np.ndarray):
    """(D, dD/deta, dD/dU, dD/dbeta), D = int_0^U exp(-beta u^1.5) / (1 + exp(-eta - u)) du (U <= 0 gives 0).

    Fixed 64-point Gauss-Legendre rule on [0, U]; the derivatives are those of the discrete rule (exact Jacobian)."""
    from scipy.special import expit

    U = np.maximum(np.asarray(U, float), 0.0)
    eta, beta = np.asarray(eta, float), np.asarray(beta, float)
    t = 0.5 * (_XG[None, :] + 1.0)
    u = U[:, None] * t
    w = 0.5 * U[:, None] * _WG[None, :]
    tr = np.exp(-np.minimum(beta[:, None] * u ** 1.5, 700.0))
    f = expit(eta[:, None] + u)
    g = tr * f
    D = np.sum(w * g, axis=1)
    dDe = np.sum(w * g * (1.0 - f), axis=1)
    g_u = g * (1.0 - f) - 1.5 * beta[:, None] * np.sqrt(u) * g
    dDU = np.sum(0.5 * _WG[None, :] * (g + u * g_u), axis=1) * (U > 0)
    dDb = -np.sum(w * g * u ** 1.5, axis=1)
    return D, dDe, dDU, dDb


def wkb_beta(F_Vm: np.ndarray, kT: float, m_tun: float) -> np.ndarray:
    """beta = 4 sqrt(2 m_t) (kT)^1.5 / (3 hbar e F)."""
    return 4.0 * np.sqrt(2.0 * np.asarray(m_tun, float) * M_E) * kT ** 1.5 / (3.0 * HBAR * Q_E * np.asarray(F_Vm, float))


class HeteroJunctionEdges:
    """TE/TFE data of the junction edges of one sheet (built by SheetDD)."""

    def __init__(self, sheet, edges: np.ndarray, kind: np.ndarray, scaling, barrier_point: str = "midpoint",
                 l_field_nm: float = 5.0):
        g = sheet.graph
        if barrier_point not in ("midpoint", "vertex"):
            raise ValueError(barrier_point)
        self.wb = 0.5 if barrier_point == "midpoint" else 1.0      # weight of psi_b (rest on psi_o)
        self.e = np.asarray(edges, np.int64)
        self.tfe = np.asarray(kind) == 2
        k, l = g.edges[self.e, 0], g.edges[self.e, 1]
        self.k, self.l = k, l
        kT = scaling.kT
        self.side = {}
        for car in ("n", "p"):
            if car == "p":                      # lower E_v = smaller c_p at equal psi
                b_is_l = sheet.c_p[l] < sheet.c_p[k]
            else:                               # higher E_c = smaller c_n
                b_is_l = sheet.c_n[l] < sheet.c_n[k]
            b = np.where(b_is_l, l, k)
            o = np.where(b_is_l, k, l)
            v, N, mt = np.empty(b.size), np.empty(b.size), np.empty(b.size)
            for i, vb in enumerate(b):
                mat = sheet.materials[int(g.mat_v[vb])]
                m = _carrier_mass(mat, car)
                v[i] = (emission_velocity(kT, m) if m is not None else 2.0 * mat.stats.dos.v_F / math.pi)
                mt[i] = m if m is not None else 0.0
                N[i] = (mat.stats.n if car == "n" else mat.stats.p).N_ref
            # vertex m on the barrier side at path distance >= l_F from the interface point (for F_loc); -1 if the
            # sheet ends first
            mnb = np.full(b.size, -1, np.int64)
            hbm = np.ones(b.size)
            lF = l_field_nm * 1e-9 / scaling.L0
            for i, (bb, oo, e0) in enumerate(zip(b, o, self.e)):
                prev, cur = oo, bb
                dist = (1.0 - self.wb) * g.h[e0] if self.wb < 1.0 else 0.0
                while True:
                    cand = np.nonzero((g.edges[:, 0] == cur) | (g.edges[:, 1] == cur))[0]
                    nxt = [(g.edges[ce, 1] if g.edges[ce, 0] == cur else g.edges[ce, 0], ce) for ce in cand]
                    nxt = [(vv, ce) for vv, ce in nxt if vv != prev]
                    if not nxt:
                        break
                    vv, ce = nxt[0]
                    dist += g.h[ce]
                    prev, cur = cur, vv
                    if dist >= lF - 1e-12:
                        mnb[i], hbm[i] = vv, dist
                        break
            self.side[car] = {"b": b, "o": o, "b_is_l": b_is_l, "v": v * scaling.L0 / (scaling.mu0 * scaling.U_T),
                              "N": N / scaling.N0, "m_tun": mt, "m": mnb, "h_bm": hbm}
        self.has_tfe = bool(np.any(self.tfe))

    def flux(self, car: str, sheet, psiG, phi, scaling):
        """(F (J,), dF (J, 6) on (psi_k, psi_l, phi_k, phi_l, -, -), dF/dpsi_m (J,), m (J,))."""
        s = self.side[car]
        b, o, bl = s["b"], s["o"], s["b_is_l"]
        k, l = self.k, self.l
        J = b.size
        wb = self.wb
        psi_i = wb * psiG[b] + (1.0 - wb) * psiG[o]          # interface potential
        if car == "p":
            cb = sheet.c_p[b]
            eta_k = cb - psi_i + phi[k]
            eta_l = cb - psi_i + phi[l]
            sgn, deta_dpsi, deta_dphi = 1.0, -1.0, 1.0
        else:
            cb = sheet.c_n[b]
            eta_k = psi_i - phi[k] + cb
            eta_l = psi_i - phi[l] + cb
            sgn, deta_dpsi, deta_dphi = -1.0, 1.0, -1.0
        Gk, dGk, Gl, dGl = (np.empty(J) for _ in range(4))
        for mid in np.unique(sheet.graph.mat_v[b]):
            sel = sheet.graph.mat_v[b] == mid
            st = sheet.materials[int(mid)].stats
            st = st.p if car == "p" else st.n
            a = st.eval(eta_k[sel])
            Gk[sel], dGk[sel] = a[0], a[1]
            a = st.eval(eta_l[sel])
            Gl[sel], dGl[sel] = a[0], a[1]
        A = sgn * s["v"] * s["N"]
        tf = self.tfe & (s["m"] >= 0) & (s["m_tun"] > 0)
        Dk = np.zeros(J)
        Dl = np.zeros(J)
        dDk = np.zeros(J)
        dDl = np.zeros(J)
        dF_dpsib_t = np.zeros(J)
        dF_dpsio_t = np.zeros(J)
        dF_dpsim = np.zeros(J)
        if np.any(tf):
            kT = scaling.kT
            # step height in kT: holes U = (E_v,o - E_v,b)/kT, electrons U = (E_c,b - E_c,o)/kT
            if car == "p":
                U = (sheet.c_p[o] - psiG[o]) - (sheet.c_p[b] - psiG[b])
                dU_dpsio, dU_dpsib = -1.0, 1.0
            else:
                U = (-sheet.c_n[b] - psiG[b]) - (-sheet.c_n[o] - psiG[o])
                dU_dpsio, dU_dpsib = 1.0, -1.0
            m = np.where(s["m"] >= 0, s["m"], b)
            x = (psiG[m] - psi_i) / s["h_bm"]
            eps = 1e-6
            Fhat = np.sqrt(x ** 2 + eps ** 2)
            dF_dx = x / Fhat
            beta = wkb_beta(Fhat * scaling.U_T / scaling.L0, kT, np.where(s["m_tun"] > 0, s["m_tun"], 1.0))
            Ut = np.where(tf, U, 0.0)
            Dk, dDk, dUk, dbk = tfe_window(eta_k, Ut, beta)
            Dl, dDl, dUl, dbl = tfe_window(eta_l, Ut, beta)
            dF_dU = A * (dUk - dUl)
            dF_dx_ = A * (dbk - dbl) * (-beta / Fhat) * dF_dx
            dF_dpsim = np.where(tf, dF_dx_ / s["h_bm"], 0.0)
            dF_dpsib_t = np.where(tf, dF_dU * dU_dpsib - wb * dF_dx_ / s["h_bm"], 0.0)
            dF_dpsio_t = np.where(tf, dF_dU * dU_dpsio - (1.0 - wb) * dF_dx_ / s["h_bm"], 0.0)
        F = A * (Gk - Gl + Dk - Dl)
        dF_deta_k = A * (dGk + dDk)
        dF_deta_l = -A * (dGl + dDl)
        dF_dpsii = (dF_deta_k + dF_deta_l) * deta_dpsi
        d_psib = wb * dF_dpsii + dF_dpsib_t
        d_psio = (1.0 - wb) * dF_dpsii + dF_dpsio_t
        dF = np.zeros((J, 6))
        dF[:, 0] = np.where(bl, d_psio, d_psib)
        dF[:, 1] = np.where(bl, d_psib, d_psio)
        dF[:, 2] = dF_deta_k * deta_dphi
        dF[:, 3] = dF_deta_l * deta_dphi
        return F, dF, dF_dpsim, np.where(tf, s["m"], -1)


def _carrier_mass(mat, car: str):
    dos = mat.stats.dos
    if hasattr(dos, "m_e"):
        return dos.m_e if car == "n" else dos.m_h
    return None
