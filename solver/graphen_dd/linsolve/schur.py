"""Static condensation onto the nonlinear vertices (TDD 7.7 schur.py, 8.4 item 1, 5.12.5).

Only Gamma (and dynamic charge sheets off Gamma) carry nonlinearity; the bulk Poisson rows are linear with a
constant Jacobian block.  Ordering the unknowns as B (bulk psi) and S (psi at the nonlinear vertices, phi_n, phi_p),

    J = [[A_BB, A_BS], [A_SB, A_SS(u)]],   A_BB constant (stiffness, Dirichlet identity rows, Robin diagonals),

the Newton correction follows from the reduced dense system

    R = A_SS - A_SB A_BB^-1 A_BS,   R x_S = b_S - A_SB A_BB^-1 b_B,   x_B = A_BB^-1 (b_B - A_BS x_S).

Mode 'psi' (default) first eliminates the sparse Gamma-field block (phi_n, phi_p: sparse LU) and keeps a dense LU only
for psi_S (N_Gamma); mode 'full' factorises the dense |S| x |S| system (TDD 5.12.5 both variants).

A_BB is factorised once per mesh and the correction A_SB A_BB^-1 A_BS (non-zero only in the psi_S x psi_S block: the
Dirichlet-to-Neumann / capacitance matrix of the bulk) is computed once with one bulk solve per nonlinear vertex;
both are reused for all Newton iterations and bias points as long as A_BB is unchanged (checked by value).  Per
solve: at most two bulk triangular solves and one dense LAPACK solve of size N_Gamma (mode 'psi') or |S| = 3 N_Gamma
(+ off-Gamma charge vertices; mode 'full').
The iterates equal those of the full sparse Newton up to round-off.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from graphen_dd.linsolve.api import (BlockExtractor, LinearSolveResult, ReusePolicy, dense_blas_threads,
                                     relative_residual)


def nonlinear_vertices(asm) -> np.ndarray:
    """Global psi vertices with state-dependent Jacobian entries: Gamma plus dynamic charge-sheet vertices."""
    v = [asm.sheet.graph.verts.astype(np.int64)]
    for c in getattr(asm, "charges", ()):
        if c.dynamic:
            v.append(np.asarray(c.vertices, np.int64))
    return np.unique(np.concatenate(v))


class _BandedLU:
    """Solver for the sparse Gamma-field block: RCM-permuted banded LAPACK (gbsv) when the bandwidth is small (the
    sheet fields are chain-like in 2D/1D: bandwidth ~ 4 after RCM), SuperLU otherwise.  Fast for many right-hand
    sides (the condensation needs N_Gamma of them per Jacobian)."""

    def __init__(self, M, max_band: int = 64):
        from graphen_dd.diagnostics.spy import rcm_permutation

        M = sp.csr_array(M)
        p = rcm_permutation(M)
        Mp = sp.coo_array(M[p][:, p])
        lo, up = int(max(0, np.max(Mp.row - Mp.col))), int(max(0, np.max(Mp.col - Mp.row)))
        self.p = p
        if lo + up <= max_band:
            ab = np.zeros((lo + up + 1, M.shape[0]))
            ab[up + Mp.row - Mp.col, Mp.col] = Mp.data
            self.band, self.ab, self.lu = (lo, up), ab, None
        else:
            self.band, self.lu = None, spla.splu(sp.csc_array(M[p][:, p]))

    def solve(self, r: np.ndarray) -> np.ndarray:
        rp = r[self.p]
        y = sla.solve_banded(self.band, self.ab, rp, check_finite=False) if self.band else self.lu.solve(rp)
        out = np.empty_like(y)
        out[self.p] = y
        return out


class StaticCondensation:
    name = "condensed"

    def __init__(self, dofmap, s_vertices, mode: str = "psi", bulk: str = "pardiso", dense_limit: int = 12000,
                 chunk: int = 256, reuse: ReusePolicy = ReusePolicy.PATTERN, check_residual: bool = True):
        self.bulk = bulk
        if mode not in ("psi", "full"):
            raise ValueError(mode)
        self.dofmap, self.mode, self.chunk, self.reuse, self.check_residual = dofmap, mode, chunk, reuse, check_residual
        p0 = dofmap.offset("psi")
        sv = np.asarray(s_vertices, np.int64)
        others = np.setdiff1d(np.arange(dofmap.n), np.arange(p0, p0 + dofmap.size("psi")))
        self.S = np.concatenate([p0 + sv, others])
        self.ns = sv.size                                     # psi_S first, then the Gamma fields
        self.B = np.setdiff1d(np.arange(dofmap.n), self.S)
        if self.S.size > dense_limit:
            raise ValueError(f"|S| = {self.S.size} exceeds the dense limit {dense_limit} (TDD 5.12.5)")
        self._ABB_data = None
        self._ex = None
        self.n_bulk_factorizations = 0
        self.n_dense_factorizations = 0
        self.t_bulk = 0.0

    def _maps(self, A):
        if getattr(self, "_ex", None) is None or not self._ex["BB"].matches(A):
            B, S = self.B, self.S
            Sp, Sf = S[:self.ns], S[self.ns:]
            self._ex = {"BB": BlockExtractor(A, B, B), "BS": BlockExtractor(A, B, S), "SB": BlockExtractor(A, S, B),
                        "SS": BlockExtractor(A, S, S), "pp": BlockExtractor(A, Sp, Sp),
                        "pf": BlockExtractor(A, Sp, Sf), "fp": BlockExtractor(A, Sf, Sp),
                        "ff": BlockExtractor(A, Sf, Sf)}
            self._ABB_data = None

    def _bulk(self, A):
        """Factorise A_BB and the condensation correction when A_BB changed (once per mesh in practice)."""
        ex = self._ex
        dBB = ex["BB"].data(A)
        if self._ABB_data is not None and np.array_equal(self._ABB_data, dBB):
            return
        t0 = time.perf_counter()
        if self.bulk == "pardiso":
            from graphen_dd.linsolve.pardiso_backend import PardisoLU

            pl = PardisoLU(check_residual=False).setup(ex["BB"].extract(A))
            self._solve_B = lambda r: pl.solve(r).x
            self._pl_B = pl
        else:
            lu = spla.splu(ex["BB"].extract(A, "csc"), permc_spec="COLAMD")
            self._solve_B = lu.solve
        ABS = ex["BS"].extract(A, "csc")
        ASB = ex["SB"].extract(A)
        nz = np.nonzero(np.diff(ABS.indptr))[0]               # S columns coupled to the bulk (psi_S)
        corr = np.zeros((self.S.size, nz.size))
        for i in range(0, nz.size, self.chunk):
            cols = nz[i:i + self.chunk]
            Z = self._solve_B(ABS[:, cols].toarray())
            corr[:, i:i + cols.size] = ASB @ Z
        self._nz, self._corr = nz, corr
        self._ABB_data = dBB.copy()
        self.n_bulk_factorizations += 1
        self.t_bulk = time.perf_counter() - t0

    def setup(self, A, dofmap=None, opts: dict | None = None, reuse: ReusePolicy | None = None):
        t0 = time.perf_counter()
        A = sp.csr_array(A)
        self._maps(A)
        self._bulk(A)
        ex = self._ex
        self._ABS = ex["BS"].extract(A)
        self._ASB = ex["SB"].extract(A)
        if self.mode == "full":
            R = ex["SS"].extract(A).toarray()
            R[:, self._nz] -= self._corr
            with dense_blas_threads(R.shape[0]):
                self._lu_R = sla.lu_factor(R, check_finite=False)
        else:
            # eliminate the sparse Gamma-field block first: dense system only for psi_S (TDD 5.12.5)
            Rpp = ex["pp"].extract(A).toarray()
            Rpp[:, self._nz] -= self._corr[:self.ns]
            self._Rpf = ex["pf"].extract(A)
            self._lu_f = _BandedLU(ex["ff"].extract(A))
            self._W = self._lu_f.solve(ex["fp"].extract(A).toarray())
            with dense_blas_threads(Rpp.shape[0]):
                self._lu_R = sla.lu_factor(Rpp - self._Rpf @ self._W, check_finite=False)
        self.n_dense_factorizations += 1
        self._A = A
        self._t_setup = time.perf_counter() - t0
        return self

    def _solve_S(self, r: np.ndarray) -> np.ndarray:
        if self.mode == "full":
            return sla.lu_solve(self._lu_R, r, check_finite=False)
        ns = self.ns
        yf = self._lu_f.solve(r[ns:])
        xp = sla.lu_solve(self._lu_R, r[:ns] - self._Rpf @ yf, check_finite=False)
        return np.concatenate([xp, yf - self._W @ xp])

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> LinearSolveResult:
        t0 = time.perf_counter()
        b = np.asarray(b, float)
        bB = b[self.B]
        # the bulk rows are linear: after the first exact Newton step their residual is round-off, so the first bulk
        # solve is skipped (exactly zero contribution up to ||b_B|| <= 1e-15 ||b||)
        if np.linalg.norm(bB) > 1e-15 * np.linalg.norm(b):
            yB = self._solve_B(bB)
            rS = b[self.S] - self._ASB @ yB
        else:
            rS = b[self.S].copy()
        xS = self._solve_S(rS)
        xB = self._solve_B(bB - self._ABS @ xS)
        x = np.empty_like(b)
        x[self.S], x[self.B] = xS, xB
        res = relative_residual(self._A, x, b) if self.check_residual else float("nan")
        return LinearSolveResult(x=x, iterations=1, residual=res,
                                 timings={"setup": self._t_setup, "solve": time.perf_counter() - t0},
                                 stats={"n_S": int(self.S.size), "n_B": int(self.B.size), "mode": self.mode,
                                        "bulk_factorizations": self.n_bulk_factorizations})

    def analyze(self, A) -> dict:
        return {"n_S": int(self.S.size), "n_B": int(self.B.size),
                "dense_MB": self.S.size ** 2 * 8 / 2 ** 20}


def capacitance_matrix(K, s_vertices, dirichlet_vertices) -> np.ndarray:
    """Dirichlet-to-Neumann (capacitance) matrix C = K_SS - K_SB K_BB^-1 K_BS of the bulk with all electrodes
    grounded (TDD 8.4 item 1): charge at the S vertices [eps0 U_T per unit width, scaled] per unit potential.
    Row sums = coupling of each sheet vertex to all electrodes; multiplied by eps0/(|omega_k| L0) they give the local
    capacitance per unit sheet area."""
    K = sp.csr_array(K)
    n = K.shape[0]
    S = np.asarray(s_vertices, np.int64)
    D = np.asarray(dirichlet_vertices, np.int64)
    B = np.setdiff1d(np.arange(n), np.concatenate([S, D]))
    KBB = K[B][:, B].tocsc()
    lu = spla.splu(KBB)
    KBS = K[B][:, S].toarray()
    return K[S][:, S].toarray() - K[S][:, B] @ lu.solve(KBS)
