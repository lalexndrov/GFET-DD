"""Coupled assembly of bulk Poisson + surface drift-diffusion on Gamma.

Unknowns u = [psi (N_Omega) | phi_n (N_Gamma) | phi_p (N_Gamma)], scaled by U_T.  Residual:

    F_psi,i = (K psi)_i - lam |w_k| sigma_k [i = verts[k]] - sum_sheets lam |w_i| sigma_c,i + Robin terms
    F_n,k   = sum_l F^n_kl (+ vertex terms: contacts, recombination)
    F_p,k   = sum_l F^p_kl (+ vertex terms)

The CSR pattern (structurally symmetric, explicit diagonal) and all assembly maps are built once; the Jacobian
is a persistent CSR object whose ``data`` is refilled by one scatter-add per evaluation.

Dirichlet rows: electrode psi rows and ideal-contact phi rows are replaced by u - u_D; their
Jacobian rows become unit rows and the matching columns are zeroed in all other rows (keeps the psi block
symmetric).  This is exact once u satisfies the Dirichlet values, which ``prepare(u)`` enforces before a solve.
The pre-replacement residuals are kept as *reactions*: electrode charges and ideal-contact currents.

``EquilibriumPoisson`` solves the nonlinear Poisson equation in psi only for prescribed quasi-Fermi
potentials on the psi-psi sub-pattern.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from graphen_dd.constants import PHI0_EV, Q_E
from graphen_dd.core.charge import sheet_charge
from graphen_dd.core.dofmap import DofMap
from graphen_dd.core.pattern import ScatterPlan, SparsePattern
from graphen_dd.core.poisson import Electrode, RobinGap
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.diagnostics.hooks import NULL_BUS


def positions_or_absent(pattern: SparsePattern, rows, cols) -> np.ndarray:
    """Positions of broadcast (rows, cols); -1 where a column index is negative (structurally absent)."""
    rows, cols = np.broadcast_arrays(np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))
    pos = np.full(rows.shape, -1, dtype=np.int64)
    ok = cols >= 0
    pos[ok] = pattern.positions(rows[ok], cols[ok])
    return pos


class CoupledAssembler:
    """Residual and Jacobian of the coupled mixed-dimensional problem."""

    def __init__(self, K: sp.csr_array, sheet: SheetDD, electrodes: list[Electrode], V: dict[str, float],
                 robin: list[RobinGap] = (), sigma_fixed: np.ndarray | float = 0.0, scaling: Scaling = Scaling(),
                 Phi0: float = PHI0_EV * Q_E, dim: int = 2, charges=()):
        """charges: ChargeSheet list (physics/sheets.py): fixed, trap, D_it and offset (TOS) sheets."""
        self.K, self.sheet, self.scaling, self.Phi0, self.dim = sp.csr_array(K), sheet, scaling, Phi0, dim
        self.electrodes, self.robin = list(electrodes), list(robin)
        self.charges = list(charges)
        self.V = dict(V)
        self.sigma_fixed = sigma_fixed
        g = sheet.graph
        Nw, Ng, E = self.K.shape[0], g.n_vertices, g.n_edges
        if g.n_global != Nw:
            raise ValueError("sheet graph global ids do not match the bulk operator size")
        self.dofmap = dm = DofMap.coupled(Nw, Ng)
        on, op = dm.offset("phin"), dm.offset("phip")
        verts = g.verts.astype(np.int64)
        k, l = g.edges[:, 0].astype(np.int64), g.edges[:, 1].astype(np.int64)
        gk, gl = verts[k], verts[l]
        loc = np.arange(Ng, dtype=np.int64)
        couple = bool(sheet.mobility.couples_carriers)
        Kc = self.K.tocoo()
        self._K_rows, self._K_cols, self._K_vals = Kc.row.astype(np.int64), Kc.col.astype(np.int64), Kc.data
        # --- structural couplings -------------------------------------------------
        rows = [self._K_rows, verts, verts]
        cols = [self._K_cols, on + loc, op + loc]
        for o in (on, op):
            rows += [o + k, o + k, o + l, o + loc, o + k]
            cols += [gl, gk, gk, verts, o + l]
        rows.append(on + loc)
        cols.append(op + loc)
        if couple:
            rows += [on + k, on + l]
            cols += [op + l, op + k]
        self._te_cols = {}
        if sheet.hj is not None:                        # TFE junction edges: rows k, l <-> psi of the far neighbour m
            for car, o in (("n", on), ("p", op)):
                sd = sheet.hj.side[car]
                sel = sheet.hj.tfe & (sd["m"] >= 0) & (sd["m_tun"] > 0)
                if np.any(sel):
                    kk, ll = sheet.hj.k[sel], sheet.hj.l[sel]
                    mm = verts[sd["m"][sel]]
                    rows += [o + kk, o + ll]
                    cols += [mm, mm]
                    self._te_cols[car] = (sel, o + kk, o + ll, mm)
        for c in self.charges:                          # occupancy sheets: psi row <-> phi_F of the projected vertex
            if c.dynamic:
                rows.append(c.vertices)
                cols.append((op if c.fermi == "p" else on) + c.proj)
        self.pattern = P = SparsePattern(dm.n, np.concatenate(rows), np.concatenate(cols))
        # --- scatter plan -----------------------------------------------------------------------------
        plan = ScatterPlan(P)
        plan.add("K", P.positions(self._K_rows, self._K_cols))
        plan.add("sheet_charge", positions_or_absent(P, verts[:, None], np.stack([verts, on + loc, op + loc], 1)))
        rv = np.concatenate([np.asarray(r.vertices, np.int64) for r in self.robin]) if self.robin else np.empty(0, np.int64)
        plan.add("robin", P.positions(rv, rv))
        for car, (sel, rk, rl, mm) in self._te_cols.items():
            plan.add(f"te_{car}", P.positions(np.stack([rk, rl], 1), np.stack([mm, mm], 1)))
        for i, c in enumerate(self.charges):
            if c.dynamic:
                plan.add(f"chg{i}_psi", P.positions(c.vertices, c.vertices))
                plan.add(f"chg{i}_phi", P.positions(c.vertices, (op if c.fermi == "p" else on) + c.proj))
        absent = -np.ones(E, dtype=np.int64)
        for car, (o_s, o_o) in (("n", (on, op)), ("p", (op, on))):
            r = np.stack([o_s + k, o_s + l], axis=1)[:, :, None]
            c = np.stack([gk, gl, o_s + k, o_s + l, o_o + k if couple else absent, o_o + l if couple else absent],
                         axis=1)[:, None, :]
            plan.add(f"edge_{car}", positions_or_absent(P, r, c))
            plan.add(f"vertex_{car}", positions_or_absent(P, (o_s + loc)[:, None],
                                                          np.stack([verts, on + loc, op + loc], 1)))
        plan.freeze()
        self.plan = plan
        self._robin_w = np.concatenate([np.asarray(r.weights, float) for r in self.robin]) if self.robin else np.empty(0)
        # --- Dirichlet rows -------------------------------------------------------------------------------
        self._dir_psi = [(e, np.asarray(e.vertices, np.int64)) for e in self.electrodes]
        self._dir_phi = [(t, v.astype(np.int64)) for t, v in sheet.dirichlet_vertices.items()]
        dpsi = np.concatenate([v for _, v in self._dir_psi]) if self._dir_psi else np.empty(0, np.int64)
        dphi = np.concatenate([np.concatenate([on + v, op + v]) for _, v in self._dir_phi]) if self._dir_phi \
            else np.empty(0, np.int64)
        self.dir_dofs = np.concatenate([dpsi, dphi]).astype(np.int64)
        if np.unique(self.dir_dofs).size != self.dir_dofs.size:
            raise ValueError("a vertex belongs to two Dirichlet sets")
        self._dir_row_pos = P.row_positions(self.dir_dofs)
        self._dir_diag_pos = P.positions(self.dir_dofs, self.dir_dofs)
        colpos = P.col_positions(self.dir_dofs)
        self._dir_col_pos = colpos[~np.isin(colpos, self._dir_diag_pos)]
        self.data = P.new_data()
        self.J = P.to_csr(self.data)
        self.last = {}
        self.hooks = NULL_BUS

    # --- Dirichlet values ---------------------------------------------------------------------------
    def dirichlet_values(self) -> np.ndarray:
        vals = [np.full(v.size, e.psi_scaled(self.V[e.terminal], self.scaling, self.Phi0)) for e, v in self._dir_psi]
        vals += [np.full(2 * v.size, self.V[t]) for t, v in self._dir_phi]
        return np.concatenate(vals) if vals else np.empty(0)

    def prepare(self, u: np.ndarray) -> np.ndarray:
        """Return a copy of u with all Dirichlet values imposed."""
        u = np.array(u, dtype=float)
        u[self.dir_dofs] = self.dirichlet_values()
        return u

    # --- residual / Jacobian ------------------------------------------------------------------------
    def _charge_sheets(self, psi, phin, phip):
        """[(sigma^, d sigma^/dx)] of every ChargeSheet."""
        out = []
        for c in self.charges:
            phi = (phip if c.fermi == "p" else phin)[c.proj] if c.dynamic else None
            out.append(c.evaluate(psi[c.vertices], phi, self.scaling))
        return out

    def _poisson_part(self, psi, state, phin=None, phip=None):
        g = self.sheet.graph
        lam = self.scaling.lam
        sigma, dsig = sheet_charge(state, self.sigma_fixed)
        F_psi = self.K @ psi
        F_psi[g.verts] -= lam * g.area * sigma
        self._chg = self._charge_sheets(psi, phin, phip) if self.charges else []
        for c, (sc, _) in zip(self.charges, self._chg):
            np.add.at(F_psi, c.vertices, -lam * c.weights * sc)
        for r in self.robin:
            v = np.asarray(r.vertices, np.int64)
            psim = self.V[r.terminal] + (self.Phi0 - r.work_function) / self.scaling.kT
            F_psi[v] += np.asarray(r.weights) * (psi[v] - psim)
        return F_psi, sigma, dsig

    def residual_jacobian(self, u: np.ndarray, want_jac: bool = True, eliminate: bool = True):
        dm, sh = self.dofmap, self.sheet
        g = sh.graph
        psi, phin, phip = u[dm.slice("psi")], u[dm.slice("phin")], u[dm.slice("phip")]
        ev = sh.evaluate(psi[g.verts], phin, phip, self.V)
        F_psi, sigma, dsig = self._poisson_part(psi, ev.state, phin, phip)
        Fn, Fp = sh.divergence(ev)
        F = np.concatenate([F_psi, Fn, Fp])
        self.last = {"eval": ev, "sigma": sigma, "reaction": F.copy()}
        F[self.dir_dofs] = u[self.dir_dofs] - self.dirichlet_values()
        if not want_jac:
            return F, None
        lam = self.scaling.lam
        vals = {"K": self._K_vals, "sheet_charge": -lam * g.area[:, None] * dsig, "robin": self._robin_w,
                "edge_n": np.stack([ev.dFn_e, -ev.dFn_e], axis=1), "edge_p": np.stack([ev.dFp_e, -ev.dFp_e], axis=1),
                "vertex_n": ev.dFn_v, "vertex_p": ev.dFp_v}
        for i, (c, (_, dc)) in enumerate(zip(self.charges, self._chg)):
            if c.dynamic:
                vals[f"chg{i}_psi"] = lam * c.weights * dc
                vals[f"chg{i}_phi"] = -lam * c.weights * dc
        for car, (sel, *_r) in self._te_cols.items():
            d = ev.te_dpsim[car][sel]
            vals[f"te_{car}"] = np.stack([d, -d], axis=1)
        self.plan.assemble(vals, out=self.data)
        if eliminate:
            self.data[self._dir_col_pos] = 0.0
        self.data[self._dir_row_pos] = 0.0
        self.data[self._dir_diag_pos] = 1.0
        if self.hooks.active("on_assemble"):
            self.hooks.emit("on_assemble", F=F, J=self.J, dofmap=self.dofmap,
                            block_norms={f: float(np.linalg.norm(F[self.dofmap.slice(f)])) for f in self.dofmap.fields})
        return F, self.J

    # --- terminal quantities ----------------------------------------------------------------------------
    def terminal_quantities(self, u: np.ndarray) -> dict:
        """Electrode charges (scaled reactions incl. Robin metal charge), contact currents, total sheet charge.

        Charges are in units of eps0 U_T L0^(d-2) (multiply by ``charge_scale`` for C/m in 2D); currents in the
        flux scale (2D: J0, A/m).
        """
        self.residual_jacobian(u, want_jac=False)
        r = self.last["reaction"]
        dm, g = self.dofmap, self.sheet.graph
        psi = u[dm.slice("psi")]
        Q = {}
        for e, v in self._dir_psi:
            Q[e.terminal] = Q.get(e.terminal, 0.0) + float(np.sum(r[v]))
        for rb in self.robin:
            v = np.asarray(rb.vertices, np.int64)
            psim = self.V[rb.terminal] + (self.Phi0 - rb.work_function) / self.scaling.kT
            Q[rb.terminal] = Q.get(rb.terminal, 0.0) + float(np.sum(np.asarray(rb.weights) * (psim - psi[v])))
        I = dict(self.last["eval"].contact_current)
        on, op = dm.offset("phin"), dm.offset("phip")
        for t, v in self._dir_phi:
            I[t] = float(np.sum(r[on + v]) + np.sum(r[op + v]))
        Qs = float(self.scaling.lam * np.sum(g.area * self.last["sigma"]))
        Qc = {c.name: float(self.scaling.lam * np.sum(c.weights * sc)) for c, (sc, _) in zip(self.charges, self._chg)}
        return {"charge": Q, "current": I, "sheet_charge": Qs, "charge_sheets": Qc}


class EquilibriumPoisson:
    """Nonlinear Poisson problem in psi for prescribed quasi-Fermi potentials on Gamma."""

    def __init__(self, asm: CoupledAssembler, phi_n: np.ndarray | float = 0.0, phi_p: np.ndarray | float | None = None):
        """phi_n, phi_p: prescribed quasi-Fermi potentials on Gamma (scaled); phi_p defaults to phi_n."""
        self.asm = asm
        g = asm.sheet.graph
        Ng = g.n_vertices
        self.phin = np.broadcast_to(np.asarray(phi_n, dtype=float), (Ng,)).copy()
        self.phip = self.phin.copy() if phi_p is None else np.broadcast_to(np.asarray(phi_p, dtype=float), (Ng,)).copy()
        self.dofmap = None
        Nw = asm.K.shape[0]
        verts = g.verts.astype(np.int64)
        self.pattern = P = SparsePattern(Nw, asm._K_rows, asm._K_cols)
        plan = ScatterPlan(P)
        plan.add("K", P.positions(asm._K_rows, asm._K_cols))
        plan.add("cq", P.positions(verts, verts))
        rv = np.concatenate([np.asarray(r.vertices, np.int64) for r in asm.robin]) if asm.robin else np.empty(0, np.int64)
        plan.add("robin", P.positions(rv, rv))
        for i, c in enumerate(asm.charges):
            if c.dynamic:
                plan.add(f"chg{i}", P.positions(c.vertices, c.vertices))
        plan.freeze()
        self.plan = plan
        self.dir_dofs = np.concatenate([v for _, v in asm._dir_psi]) if asm._dir_psi else np.empty(0, np.int64)
        self._row_pos = P.row_positions(self.dir_dofs)
        self._diag_pos = P.positions(self.dir_dofs, self.dir_dofs)
        cp = P.col_positions(self.dir_dofs)
        self._col_pos = cp[~np.isin(cp, self._diag_pos)]
        self.data = P.new_data()
        self.J = P.to_csr(self.data)
        self.last = {}
        self._absK = abs(asm.K).tocsr()
        self._floor = 0.0

    def residual_floor(self) -> float:
        """Round-off level of ||F|| at the last evaluation (Newton convergence floor)."""
        return self._floor

    def dirichlet_values(self) -> np.ndarray:
        a = self.asm
        vals = [np.full(v.size, e.psi_scaled(a.V[e.terminal], a.scaling, a.Phi0)) for e, v in a._dir_psi]
        return np.concatenate(vals) if vals else np.empty(0)

    def prepare(self, psi: np.ndarray) -> np.ndarray:
        psi = np.array(psi, dtype=float)
        psi[self.dir_dofs] = self.dirichlet_values()
        return psi

    def initial_guess(self, metallic_sheet: bool = True) -> np.ndarray:
        """Start for the nonlinear Poisson problem from one linear solve.

        metallic_sheet = True: Laplace problem with the electrode values and psi = phi on Gamma (the sheet treated as a
        perfect screen at its Dirac point; the Newton correction is then a few U_T).  False: plain Laplace problem.
        Needed when electrode potentials are large compared with U_T (the componentwise update bound of the Newton
        method would otherwise need |V|/(5 U_T) iterations).
        """
        import scipy.sparse.linalg as spla

        K = self.asm.K
        n = K.shape[0]
        psi = self.prepare(np.zeros(n))
        fixed = self.dir_dofs
        if metallic_sheet:
            verts = self.asm.sheet.graph.verts.astype(np.int64)
            keep = ~np.isin(verts, fixed)
            psi[verts[keep]] = 0.5 * (self.phin + self.phip)[keep]
            fixed = np.concatenate([fixed, verts[keep]])
        free = np.setdiff1d(np.arange(n), fixed)
        psi[free] = spla.spsolve(K[free][:, free].tocsc(), -(K[free][:, fixed] @ psi[fixed]))
        return psi

    def residual_jacobian(self, psi: np.ndarray, want_jac: bool = True):
        a = self.asm
        g = a.sheet.graph
        st = a.sheet.state(psi[g.verts], self.phin, self.phip)
        F, sigma, dsig = a._poisson_part(psi, st, self.phin, self.phip)
        self.last = {"state": st, "sigma": sigma, "reaction": F.copy()}
        # round-off level of ||F|| (A-0303): 64 eps || sum of |row contributions| ||, stiffness and sheet carriers
        mag = self._absK @ np.abs(psi)
        mag[g.verts] += a.scaling.lam * g.area * (np.abs(st.n) + np.abs(st.p))
        self._floor = 64.0 * np.finfo(float).eps * float(np.linalg.norm(mag))
        F[self.dir_dofs] = psi[self.dir_dofs] - self.dirichlet_values()
        if not want_jac:
            return F, None
        vals = {"K": a._K_vals, "cq": -a.scaling.lam * g.area * dsig[:, 0], "robin": a._robin_w}
        for i, (c, (_, dc)) in enumerate(zip(a.charges, a._chg)):
            if c.dynamic:
                vals[f"chg{i}"] = a.scaling.lam * c.weights * dc
        self.plan.assemble(vals, out=self.data)
        self.data[self._col_pos] = 0.0
        self.data[self._row_pos] = 0.0
        self.data[self._diag_pos] = 1.0
        return F, self.J

    def full_state(self, psi: np.ndarray) -> np.ndarray:
        """Coupled vector [psi | phi | phi] for this equilibrium solution."""
        return np.concatenate([psi, self.phin, self.phip])

    def electrode_charges(self, psi: np.ndarray) -> dict:
        self.residual_jacobian(psi, want_jac=False)
        r = self.last["reaction"]
        Q = {}
        for e, v in self.asm._dir_psi:
            Q[e.terminal] = Q.get(e.terminal, 0.0) + float(np.sum(r[v]))
        a = self.asm
        for rb in a.robin:
            v = np.asarray(rb.vertices, np.int64)
            psim = a.V[rb.terminal] + (a.Phi0 - rb.work_function) / a.scaling.kT
            Q[rb.terminal] = Q.get(rb.terminal, 0.0) + float(np.sum(np.asarray(rb.weights) * (psim - psi[v])))
        return Q
