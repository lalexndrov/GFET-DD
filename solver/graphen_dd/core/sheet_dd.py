"""Surface drift-diffusion on Gamma: residual contributions and their derivatives (TDD 5.3, 5.11.4-5.11.7).

``SheetDD`` evaluates, for given (psi on Gamma, phi_n, phi_p) in scaled units,

* the vertex state (densities, degeneracy factors, sheet charge and derivatives),
* the SG edge fluxes F^n_kl, F^p_kl (outward current from k) and their local derivatives,
* the contact exchange terms (TDD 4.8, 5.11.5): ohmic with conductance split, + w g_n (phi_n - V_c),
  + w g_p (phi_p - V_c) (lumped line contacts and distributed footprints), and 2D thermionic (Schottky)
  - w J0n [exp(V_c - phi_n) - 1],  + w J0p [exp(phi_p - V_c) - 1],
* the list of ideal-contact (Dirichlet) vertices.

It does not know the global unknown vector: the assemblers (sheet-only problem, step 3; coupled problem,
step 5) scatter the local contributions through their assembly maps.  Residual sign convention (TDD 5.11.4):

    F_n,k = sum_l F^n_kl - |w_k| R_k + (contact outflow of electron current)
    F_p,k = sum_l F^p_kl + |w_k| R_k + (contact outflow of hole current)

Local derivative columns: edges (psi_k, psi_l, phi_k, phi_l, phi'_k, phi'_l) of the row carrier;
vertices (psi_k, phi_n,k, phi_p,k).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from graphen_dd.constants import PHI0_EV, Q_E
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sg_edge import edge_flux, edge_flux_compiled
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.physics.contacts import EdgeContact, FootprintContact, footprint_weights
from graphen_dd.physics.sheet_material import SheetMaterial


@dataclass
class SheetState:
    """Vertex state of Gamma (scaled: densities in N0, potentials in U_T)."""

    eta_n: np.ndarray
    eta_p: np.ndarray
    n: np.ndarray
    dn: np.ndarray          # d n / d eta_n
    lng_n: np.ndarray
    dlng_n: np.ndarray
    p: np.ndarray
    dp: np.ndarray          # d p / d eta_p
    lng_p: np.ndarray
    dlng_p: np.ndarray

    @property
    def sigma(self) -> np.ndarray:
        """Mobile sheet charge (p - n) in units of e N0."""
        return self.p - self.n

    @property
    def dsigma(self) -> np.ndarray:
        """(N, 3) derivatives of p - n w.r.t. (psi, phi_n, phi_p): (-dn - dp, +dn, +dp)  (TDD B.7)."""
        return np.stack([-self.dn - self.dp, self.dn, self.dp], axis=1)


@dataclass
class SheetEval:
    """Local residual contributions of one evaluation."""

    state: SheetState
    Fn_e: np.ndarray            # (E,) electron edge flux
    dFn_e: np.ndarray           # (E, 6)
    Fp_e: np.ndarray            # (E,) hole edge flux
    dFp_e: np.ndarray           # (E, 6)
    Fn_v: np.ndarray            # (N,) vertex terms of the electron rows (contacts; recombination later)
    dFn_v: np.ndarray           # (N, 3) w.r.t. (psi, phi_n, phi_p)
    Fp_v: np.ndarray
    dFp_v: np.ndarray
    contact_current: dict = field(default_factory=dict)   # terminal -> exchange-contact terminal current (scaled)
    R: np.ndarray | None = None                           # (N,) net recombination rate (scaled), if any
    contact_flux: np.ndarray | None = None                # (N,) current leaving Gamma into contacts per vertex
    te_dpsim: dict | None = None                          # carrier -> d F_kl / d psi_m of the TFE junction edges


class SheetDD:
    """Drift-diffusion contributions of one transport sheet."""

    def __init__(self, graph: SheetGraph, materials: list[SheetMaterial], mobility,
                 contacts: list[EdgeContact | FootprintContact],
                 scaling: Scaling = Scaling(), Phi0: float = PHI0_EV * Q_E, compiled: bool = True,
                 recombination=None, junctions: dict | None = None, barrier_point: str = "midpoint"):
        """recombination: None, one model for all materials, or {material id: model} (physics/recombination.py).
        junctions: {(mat_a, mat_b): 'sg' | 'te' | 'tfe'} edge treatment of heterojunction edges (unordered pairs of
        material ids; default 'sg' = effective-potential SG flux, TDD 4.5 (a)); 'te'/'tfe' use core/te_tfe_edge.py."""
        self.graph, self.materials, self.mobility = graph, materials, mobility
        if recombination is None or isinstance(recombination, dict):
            self.recombination = dict(recombination or {})
        else:
            self.recombination = {mid: recombination for mid in range(len(materials))}
        self.contacts, self.scaling, self.compiled = list(contacts), scaling, compiled
        N = graph.n_vertices
        kT = scaling.kT
        self.c_n, self.c_p = np.zeros(N), np.zeros(N)
        self.lnN_n, self.lnN_p = np.zeros(N), np.zeros(N)
        self._masks = []
        for mid, mat in enumerate(materials):
            m = graph.mat_v == mid
            cn, cp = mat.band_constants(kT, Phi0)
            self.c_n[m], self.c_p[m] = cn, cp
            self.lnN_n[m] = np.log(mat.stats.n.N_ref / scaling.N0)
            self.lnN_p[m] = np.log(mat.stats.p.N_ref / scaling.N0)
            self._masks.append(m)
        if np.any(graph.mat_v >= len(materials)) or np.any(graph.mat_v < 0):
            raise ValueError("graph.mat_v refers to an undefined material")
        self._c_target = (self.c_n.copy(), self.c_p.copy())
        self.band_scale = 1.0
        self._update_effective_constants()
        # heterojunction edges (TDD 4.5, 5.11.6)
        mk, ml = graph.mat_v[graph.edges[:, 0]], graph.mat_v[graph.edges[:, 1]]
        self.hetero_edges = np.nonzero(mk != ml)[0]
        kinds = np.zeros(graph.n_edges, dtype=np.int8)
        for (a, b), kind in (junctions or {}).items():
            code = {"sg": 0, "te": 1, "tfe": 2}[kind]
            sel = ((mk == a) & (ml == b)) | ((mk == b) & (ml == a))
            kinds[sel] = code
        self.kind_e = kinds
        self.hj = None
        te = np.nonzero(kinds > 0)[0]
        if te.size:
            from graphen_dd.core.te_tfe_edge import HeteroJunctionEdges
            self.hj = HeteroJunctionEdges(self, te, kinds[te], scaling, barrier_point)
        # contacts
        self.dirichlet_vertices: dict[str, np.ndarray] = {}
        self.lumped: list[tuple[str, np.ndarray, np.ndarray, float]] = []      # ohmic split: (term, v, w, G)
        self.schottky: list[tuple[str, np.ndarray, np.ndarray, float, float]] = []   # (term, v, w, J0n, J0p)
        for c in self.contacts:
            v = np.asarray(c.vertices, dtype=np.int64)
            if c.kind == "ideal":
                self.dirichlet_vertices[c.terminal] = v
                continue
            if isinstance(c, FootprintContact):
                w = footprint_weights(graph, v)
                if c.law == "ohmic":
                    self.lumped.append((c.terminal, v, w, scaling.L0 / (c.rho_c * scaling.g_line0)))
                else:
                    self.schottky.append((c.terminal, v, w, c.J0n * scaling.L0 / scaling.J0,
                                          c.J0p * scaling.L0 / scaling.J0))
                continue
            w = graph.line_weights(v)
            if c.kind == "lumped":
                self.lumped.append((c.terminal, v, w, 1.0 / c.R_CW / scaling.g_line0))
            else:
                self.schottky.append((c.terminal, v, w, c.J0n / scaling.J0, c.J0p / scaling.J0))
        self.mu_n_v, self.mu_p_v = mobility.vertex(graph)

    def _update_effective_constants(self):
        # effective-potential constants (TDD B.3): electrons c_n + lnN_n, holes -c_p - lnN_p
        self.cpsit_n = self.c_n + self.lnN_n
        self.cpsit_p = -self.c_p - self.lnN_p

    def apply_band_shifts(self, dE_c: np.ndarray, dE_v: np.ndarray) -> None:
        """Position-dependent band-edge shifts on Gamma (TDD 4.3: strain hook, user tables) [J], per vertex:
        dE_c raises the conduction-band edge (Dirac point for gapless sheets), dE_v raises the valence-band edge.
        eta_n = (E_Fn - E_c)/kT -> c_n - dE_c/kT;  eta_p = (E_v - E_Fp)/kT -> c_p + dE_v/kT.  Applied on top of the
        material constants (also to the band-offset continuation target)."""
        kT = self.scaling.kT
        dn, dp = -np.asarray(dE_c, float) / kT, np.asarray(dE_v, float) / kT
        cn, cp = self._c_target
        self._c_target = (cn + dn, cp + dp)
        self.c_n, self.c_p = self.c_n + dn, self.c_p + dp
        self._update_effective_constants()

    def set_band_scale(self, lam: float) -> None:
        """Continuation in the band offsets (TDD 13.2 step 10): c = c_ref + lam (c_target - c_ref), with c_ref the
        band constants of material 0 on every vertex (lam = 0: aligned band edges, lam = 1: target offsets)."""
        cn, cp = self._c_target
        m0 = self.graph.mat_v == 0
        ref_n = cn[m0][0] if np.any(m0) else 0.0
        ref_p = cp[m0][0] if np.any(m0) else 0.0
        self.c_n = ref_n + lam * (cn - ref_n)
        self.c_p = ref_p + lam * (cp - ref_p)
        self.band_scale = float(lam)
        self._update_effective_constants()

    # --- vertex state ------------------------------------------------------------------
    def state(self, psiG, phin, phip) -> SheetState:
        N = self.graph.n_vertices
        eta_n = psiG - phin + self.c_n
        eta_p = phip - psiG + self.c_p
        out = {k: np.empty(N) for k in ("n", "dn", "lng_n", "dlng_n", "p", "dp", "lng_p", "dlng_p")}
        for mat, m in zip(self.materials, self._masks):
            if not np.any(m):
                continue
            F, dF, lg, dlg = mat.stats.n.eval(eta_n[m])
            pref = np.exp(self.lnN_n[m])
            out["n"][m], out["dn"][m], out["lng_n"][m], out["dlng_n"][m] = pref * F, pref * dF, lg, dlg
            F, dF, lg, dlg = mat.stats.p.eval(eta_p[m])
            pref = np.exp(self.lnN_p[m])
            out["p"][m], out["dp"][m], out["lng_p"][m], out["dlng_p"][m] = pref * F, pref * dF, lg, dlg
        return SheetState(eta_n=eta_n, eta_p=eta_p, **out)

    # --- full evaluation -----------------------------------------------------------------
    def evaluate(self, psiG, phin, phip, V: dict[str, float]) -> SheetEval:
        """Local contributions at (psiG, phin, phip); V maps terminal -> scaled contact voltage."""
        g = self.graph
        st = self.state(psiG, phin, phip)
        k, l = g.edges[:, 0], g.edges[:, 1]
        mu_n, dmu_n, mu_p, dmu_p = self.mobility.edge(st, g, phin, phip)
        flux = edge_flux_compiled if self.compiled else edge_flux
        Fn, dFn = flux("n", g.T, mu_n, psiG[k], psiG[l], self.cpsit_n[k], self.cpsit_n[l], st.n[k], st.n[l],
                       st.dn[k], st.dn[l], st.lng_n[k], st.lng_n[l], st.dlng_n[k], st.dlng_n[l], dmu=dmu_n)
        Fp, dFp = flux("p", g.T, mu_p, psiG[k], psiG[l], self.cpsit_p[k], self.cpsit_p[l], st.p[k], st.p[l],
                       st.dp[k], st.dp[l], st.lng_p[k], st.lng_p[l], st.dlng_p[k], st.dlng_p[l], dmu=dmu_p)
        dFn, dFp = _pad6(dFn), _pad6(dFp)
        te_dm = None
        if self.hj is not None:
            te_dm = {}
            e = self.hj.e
            for car, phi, Fa, dFa in (("n", phin, Fn, dFn), ("p", phip, Fp, dFp)):
                F_, dF_, dm, _ = self.hj.flux(car, self, psiG, phi, self.scaling)
                Fa[e], dFa[e] = F_, dF_
                te_dm[car] = dm
        N = g.n_vertices
        Fn_v, Fp_v = np.zeros(N), np.zeros(N)
        dFn_v, dFp_v = np.zeros((N, 3)), np.zeros((N, 3))
        currents = {}
        cflux = np.zeros(N)
        for term, v, w, J0n, J0p in self.schottky:
            Vc = V[term]
            xn = np.exp(np.minimum(Vc - phin[v], 300.0))
            xp = np.exp(np.minimum(phip[v] - Vc, 300.0))
            Rn, Rp = -w * J0n * (xn - 1.0), w * J0p * (xp - 1.0)
            np.add.at(Fn_v, v, Rn)
            np.add.at(Fp_v, v, Rp)
            np.add.at(dFn_v[:, 1], v, w * J0n * xn)
            np.add.at(dFp_v[:, 2], v, w * J0p * xp)
            np.add.at(cflux, v, Rn + Rp)
            currents[term] = currents.get(term, 0.0) - float(np.sum(Rn + Rp))
        for term, v, w, G in self.lumped:
            Vc = V[term]
            a = self.mu_n_v[v] * st.n[v]
            b = self.mu_p_v[v] * st.p[v]
            s = a + b
            gn = G * a / s
            gp = G - gn
            dgn_dn = G * self.mu_n_v[v] * b / s ** 2          # d gn / d n
            dgn_dp = -G * self.mu_p_v[v] * a / s ** 2         # d gn / d p
            en, ep = phin[v] - Vc, phip[v] - Vc
            Rn, Rp = w * gn * en, w * gp * ep
            np.add.at(Fn_v, v, Rn)
            np.add.at(Fp_v, v, Rp)
            dn, dp = st.dn[v], st.dp[v]
            # n depends on (psi, phin) with derivatives (dn, -dn); p on (psi, phip) with (-dp, +dp)
            jn = np.stack([w * en * (dgn_dn * dn - dgn_dp * dp),
                           w * (gn - en * dgn_dn * dn),
                           w * en * dgn_dp * dp], axis=1)
            jp = np.stack([-w * ep * (dgn_dn * dn - dgn_dp * dp),
                           w * ep * dgn_dn * dn,
                           w * (gp - ep * dgn_dp * dp)], axis=1)
            np.add.at(dFn_v, v, jn)
            np.add.at(dFp_v, v, jp)
            np.add.at(cflux, v, Rn + Rp)
            currents[term] = currents.get(term, 0.0) - float(np.sum(Rn + Rp))   # current into the device (scaled)
        Rall = None
        if self.recombination:
            Rall = np.zeros(N)
            for mid, model in self.recombination.items():
                m = self._masks[mid]
                if not np.any(m):
                    continue
                R, dR = model.evaluate(self._density_fn(mid), psiG[m], phin[m], phip[m], self.c_n[m], self.c_p[m])
                a = g.area[m]
                Fn_v[m] -= a * R
                Fp_v[m] += a * R
                dFn_v[m] -= a[:, None] * dR
                dFp_v[m] += a[:, None] * dR
                Rall[m] = R
        return SheetEval(st, Fn, dFn, Fp, dFp, Fn_v, dFn_v, Fp_v, dFp_v, currents, Rall, cflux, te_dm)

    def _density_fn(self, mid: int):
        """density(eta_n, eta_p) -> (n, dn, p, dp) of material ``mid`` (scaled), for recombination models."""
        mat = self.materials[mid]
        pn = float(np.exp(self.lnN_n[self._masks[mid]][0]))
        pp = float(np.exp(self.lnN_p[self._masks[mid]][0]))

        def density(eta_n, eta_p):
            Fn, dFn, _, _ = mat.stats.n.eval(eta_n)
            Fp, dFp, _, _ = mat.stats.p.eval(eta_p)
            return pn * Fn, pn * dFn, pp * Fp, pp * dFp
        return density

    def divergence(self, ev: SheetEval) -> tuple[np.ndarray, np.ndarray]:
        """Edge-flux divergence per vertex (outward from k, inward to l) + vertex terms -> (F_n, F_p)."""
        g = self.graph
        N = g.n_vertices
        k, l = g.edges[:, 0], g.edges[:, 1]
        Fn = np.bincount(k, ev.Fn_e, N) - np.bincount(l, ev.Fn_e, N) + ev.Fn_v
        Fp = np.bincount(k, ev.Fp_e, N) - np.bincount(l, ev.Fp_e, N) + ev.Fp_v
        return Fn, Fp


def _pad6(dF: np.ndarray) -> np.ndarray:
    if dF.shape[1] == 6:
        return dF
    out = np.zeros((dF.shape[0], 6))
    out[:, :dF.shape[1]] = dF
    return out
