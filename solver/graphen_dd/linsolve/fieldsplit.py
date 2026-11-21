"""FGMRES with a psi | Gamma block preconditioner (TDD 7.7 block preconditioner, 8.4 items 3-4; replaces PETSc
PCFIELDSPLIT, DEV-008).

Splits (from the DofMap): P = psi (bulk Poisson incl. the sheet rows, SPD after Dirichlet elimination), G = phi_n,
phi_p (transport on Gamma, small, nonsymmetric).  Block actions:

* psi block: one AMG V-cycle (pyamg classical Ruge-Stuben by default, A-1201: smoothed aggregation needs 27 -> 109
  FGMRES iterations for h = 5 -> 1.25 nm on the graded 2D meshes, Ruge-Stuben 10 -> 12; optional "sa")
* Gamma block: exact sparse LU (SuperLU; N_Gamma << N_Omega)
* coupling:  'multiplicative'  block Gauss-Seidel  z_P = M_P r_P,  z_G = A_GG^-1 (r_G - A_GP z_P)
             'schur'           block LDU with the approximate Schur complement S = A_PP - diag(A_PG diag(A_GG)^-1 A_GP)
                               (lumped C_q-like correction on the sheet rows):  y_G = A_GG^-1 r_G,
                               z_P = M_S (r_P - A_PG y_G),  z_G = y_G - A_GG^-1 A_GP z_P
             'additive'        block Jacobi

ReusePolicy.PRECONDITIONER keeps the AMG hierarchy while the psi-block diagonal changes by less than
``rebuild_tol`` (relative, max norm) since the last build; the Gamma LU is refactorised at every setup.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from graphen_dd.linsolve.api import BlockExtractor, LinearSolveResult, ReusePolicy
from graphen_dd.linsolve.krylov import fgmres


class FieldSplitFGMRES:
    name = "fieldsplit"

    def __init__(self, dofmap, coupling: str = "multiplicative", amg: str = "rs", tol: float = 1e-10,
                 restart: int = 60, maxiter: int = 600, reuse: ReusePolicy = ReusePolicy.PRECONDITIONER,
                 rebuild_tol: float = 0.2, amg_options: dict | None = None):
        if coupling not in ("multiplicative", "schur", "additive"):
            raise ValueError(coupling)
        self.dofmap, self.coupling, self.amg = dofmap, coupling, amg
        self.tol, self.restart, self.maxiter, self.reuse, self.rebuild_tol = tol, restart, maxiter, reuse, rebuild_tol
        self.amg_options = dict(amg_options or {})
        P = np.arange(dofmap.offset("psi"), dofmap.offset("psi") + dofmap.size("psi"))
        G = np.setdiff1d(np.arange(dofmap.n), P)
        self.P, self.G = P, G
        self._ml = None
        self._ex = None
        self._diag_built = None
        self.n_amg_builds = 0
        self.n_factorizations = 0
        self.last_info = {}

    def _build_amg(self, App):
        import pyamg

        t0 = time.perf_counter()
        opts = dict(self.amg_options)
        if self.amg == "sa":
            ml = pyamg.smoothed_aggregation_solver(sp.csr_matrix(App), max_coarse=200, **opts)
        elif self.amg == "rs":
            ml = pyamg.ruge_stuben_solver(sp.csr_matrix(App), max_coarse=200, **opts)
        else:
            raise ValueError(self.amg)
        self._ml = ml
        self._Mp = ml.aspreconditioner(cycle="V")
        self._diag_built = App.diagonal().copy()
        self.n_amg_builds += 1
        self.t_amg = time.perf_counter() - t0

    def setup(self, A, dofmap=None, opts: dict | None = None, reuse: ReusePolicy | None = None):
        t0 = time.perf_counter()
        A = sp.csr_array(A)
        P, G = self.P, self.G
        if self._ex is None or not self._ex["PP"].matches(A):
            self._ex = {k: BlockExtractor(A, r, c) for k, (r, c) in
                        {"PP": (P, P), "GG": (G, G), "PG": (P, G), "GP": (G, P)}.items()}
        ex = self._ex
        App = ex["PP"].extract(A)
        Agg = ex["GG"].extract(A, "csc")
        self._Apg, self._Agp = ex["PG"].extract(A), ex["GP"].extract(A)
        if self.coupling == "schur":
            dg = Agg.diagonal()
            corr = np.asarray((self._Apg.multiply(self._Agp.T)) @ (1.0 / dg)).ravel()
            App = (App - sp.diags_array(corr)).tocsr()
        policy = reuse or self.reuse
        d = App.diagonal()
        stale = (self._ml is None or policy != ReusePolicy.PRECONDITIONER or d.size != self._diag_built.size
                 or np.max(np.abs(d - self._diag_built)) > self.rebuild_tol * np.max(np.abs(self._diag_built)))
        if stale:
            self._build_amg(App)
        self._lu_g = spla.splu(Agg)
        self.n_factorizations += 1
        self._A = A
        self._t_setup = time.perf_counter() - t0
        return self

    def precondition(self, r: np.ndarray) -> np.ndarray:
        P, G = self.P, self.G
        z = np.empty_like(r)
        rp, rg = r[P], r[G]
        if self.coupling == "multiplicative":
            zp = self._Mp @ rp
            zg = self._lu_g.solve(rg - self._Agp @ zp)
        elif self.coupling == "schur":
            yg = self._lu_g.solve(rg)
            zp = self._Mp @ (rp - self._Apg @ yg)
            zg = yg - self._lu_g.solve(self._Agp @ zp)
        else:
            zp = self._Mp @ rp
            zg = self._lu_g.solve(rg)
        z[P], z[G] = zp, zg
        return z

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> LinearSolveResult:
        t0 = time.perf_counter()
        A = self._A
        x, info = fgmres(lambda v: A @ v, b, self.precondition, x0, self.tol, self.restart, self.maxiter)
        self.last_info = info
        return LinearSolveResult(x=x, iterations=info["iterations"], residual=info["residual"],
                                 timings={"setup": self._t_setup, "solve": time.perf_counter() - t0},
                                 stats={"converged": info["converged"], "amg_builds": self.n_amg_builds,
                                        "amg_levels": len(self._ml.levels), "coupling": self.coupling})

    def analyze(self, A) -> dict:
        App = sp.csr_array(A)[self.P][:, self.P]
        return {"n_psi": int(self.P.size), "n_gamma": int(self.G.size), "nnz_psi": int(App.nnz)}
