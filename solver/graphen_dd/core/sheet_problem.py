"""Sheet-only drift-diffusion problem with prescribed electrostatic potential (TDD 13.2 step 3).

Unknowns u = [phi_n (N_Gamma) | phi_p (N_Gamma)] (scaled by U_T); psi on Gamma is given.  This is the
transport half of the coupled problem and uses exactly the same local contributions (``SheetDD``),
fixed CSR pattern and scatter maps as the coupled assembler of step 5.
"""

from __future__ import annotations

import numpy as np

from graphen_dd.core.dofmap import DofMap
from graphen_dd.core.pattern import ScatterPlan, SparsePattern
from graphen_dd.core.sheet_dd import SheetDD


def _positions_or_absent(pattern: SparsePattern, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Positions of (rows, cols) broadcast together; -1 where the column index is negative."""
    rows, cols = np.broadcast_arrays(rows, cols)
    pos = np.full(rows.shape, -1, dtype=np.int64)
    ok = cols >= 0
    pos[ok] = pattern.positions(rows[ok], cols[ok])
    return pos


class SheetOnlyProblem:
    """F(u) = 0 for the carrier continuity equations on Gamma with prescribed psi."""

    def __init__(self, sheet: SheetDD, psiG: np.ndarray, V: dict[str, float]):
        self.sheet = sheet
        self.psiG = np.asarray(psiG, dtype=float)
        self.V = dict(V)
        g = sheet.graph
        N, E = g.n_vertices, g.n_edges
        self.dofmap = DofMap.sheet_only(N)
        on, op = self.dofmap.offset("phin"), self.dofmap.offset("phip")
        k, l = g.edges[:, 0].astype(np.int64), g.edges[:, 1].astype(np.int64)
        verts = np.arange(N, dtype=np.int64)
        couple = bool(sheet.mobility.couples_carriers)
        # --- structural couplings -----------------------------------------------------
        rows = [on + k, op + k, on + verts]
        cols = [on + l, op + l, op + verts]
        if couple:
            rows += [on + k, on + l]
            cols += [op + l, op + k]
        self.pattern = SparsePattern(self.dofmap.n, np.concatenate(rows), np.concatenate(cols))
        # --- scatter plan -----------------------------------------------------------------
        absent = -np.ones(E, dtype=np.int64)
        plan = ScatterPlan(self.pattern)
        for car, (o_same, o_other) in (("n", (on, op)), ("p", (op, on))):
            r = np.stack([o_same + k, o_same + l], axis=1)[:, :, None]                 # (E, 2, 1)
            other_k = o_other + k if couple else absent
            other_l = o_other + l if couple else absent
            c = np.stack([absent, absent, o_same + k, o_same + l, other_k, other_l], axis=1)[:, None, :]
            plan.add(f"edge_{car}", _positions_or_absent(self.pattern, r, c))
            rv = (o_same + verts)[:, None]
            cv = np.stack([-np.ones(N, np.int64), on + verts, op + verts], axis=1)
            plan.add(f"vertex_{car}", _positions_or_absent(self.pattern, rv, cv))
        plan.freeze()
        self.plan = plan
        # --- Dirichlet rows (ideal contacts) --------------------------------------------------
        self.dir_terms = sheet.dirichlet_vertices
        dv = np.concatenate(list(self.dir_terms.values())) if self.dir_terms else np.empty(0, np.int64)
        self.dir_rows = np.concatenate([on + dv, op + dv]).astype(np.int64)
        self.dir_row_pos = self.pattern.row_positions(self.dir_rows)
        self.dir_diag_pos = self.pattern.positions(self.dir_rows, self.dir_rows)
        self.data = self.pattern.new_data()
        self.J = self.pattern.to_csr(self.data)
        self.last_eval = None
        self.last_reaction = None

    def initial_guess(self) -> np.ndarray:
        """Linear interpolation of the contact voltages along the vertex numbering (2D/1D)."""
        g = self.sheet.graph
        N = g.n_vertices
        pts, vals = [], []
        for c in self.sheet.contacts:
            for v in c.vertices:
                pts.append(g.s[v] if g.s is not None else float(v))
                vals.append(self.V[c.terminal])
        s = g.s if g.s is not None else np.arange(N, dtype=float)
        order = np.argsort(pts)
        phi = np.interp(s, np.asarray(pts)[order], np.asarray(vals)[order]) if pts else np.zeros(N)
        return np.concatenate([phi, phi])

    def residual_jacobian(self, u: np.ndarray, want_jac: bool = True):
        """Scaled residual F(u) and (optionally) the Jacobian (persistent CSR object, data updated in place)."""
        sh = self.sheet
        g = sh.graph
        N = g.n_vertices
        phin, phip = u[:N], u[N:]
        ev = sh.evaluate(self.psiG, phin, phip, self.V)
        Fn, Fp = sh.divergence(ev)
        F = np.concatenate([Fn, Fp])
        self.last_reaction = F.copy()
        # magnitude of the summed contributions per row -> round-off level of the residual
        k, l = g.edges[:, 0], g.edges[:, 1]
        an, ap = np.abs(ev.Fn_e), np.abs(ev.Fp_e)
        mag = np.concatenate([np.bincount(k, an, N) + np.bincount(l, an, N) + np.abs(ev.Fn_v),
                              np.bincount(k, ap, N) + np.bincount(l, ap, N) + np.abs(ev.Fp_v)])
        self._floor = 64.0 * np.finfo(float).eps * float(np.linalg.norm(mag))
        # Dirichlet rows: phi - V_c
        for term, v in self.dir_terms.items():
            F[v] = phin[v] - self.V[term]
            F[N + v] = phip[v] - self.V[term]
        self.last_eval = ev
        if not want_jac:
            return F, None
        vals = {"edge_n": np.stack([ev.dFn_e, -ev.dFn_e], axis=1),
                "edge_p": np.stack([ev.dFp_e, -ev.dFp_e], axis=1),
                "vertex_n": ev.dFn_v, "vertex_p": ev.dFp_v}
        self.plan.assemble(vals, out=self.data)
        self.data[self.dir_row_pos] = 0.0
        self.data[self.dir_diag_pos] = 1.0
        return F, self.J

    def residual_floor(self) -> float:
        """Round-off level of ||F|| at the last evaluation: 64 eps ||sum_l |F_kl| + |vertex terms| ||_2."""
        return getattr(self, "_floor", 0.0)

    def terminal_currents(self, u: np.ndarray) -> dict[str, float]:
        """Terminal currents into the device [scaled flux units; 2D/1D: per unit width, times J0 -> A/m]."""
        F, _ = self.residual_jacobian(u, want_jac=False)
        N = self.sheet.graph.n_vertices
        out = dict(self.last_eval.contact_current)
        for term, v in self.dir_terms.items():
            out[term] = float(np.sum(self.last_reaction[v]) + np.sum(self.last_reaction[N + v]))
        return out
