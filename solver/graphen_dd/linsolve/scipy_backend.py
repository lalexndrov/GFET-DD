"""SciPy SuperLU backend (TDD 7.7).

SuperLU in SciPy does not expose a reusable symbolic factorisation; ``ReusePolicy.PATTERN`` therefore reuses
only the column ordering choice and the CSC conversion map (data permutation without re-sorting).
Pattern reuse proper (symbolic analysis once per mesh) arrives with the UMFPACK/PARDISO/MUMPS backends of step 12.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from graphen_dd.linsolve.api import LinearSolveResult, ReusePolicy, pattern_key


class SciPySuperLU:
    """Sparse LU (SuperLU) with a cached CSR -> CSC data permutation."""

    name = "scipy-superlu"

    def __init__(self, permc_spec: str = "COLAMD", check_residual: bool = True,
                 reuse: ReusePolicy = ReusePolicy.PATTERN, refine_steps: int = 0):
        """refine_steps: classical iterative refinement steps x += LU^-1 (b - A x) after the solve (TDD 8.3 rule
        kappa_1 > 1e14; 0 keeps the plain LU solve)."""
        self.permc_spec = permc_spec
        self.refine_steps = refine_steps
        self.reuse = reuse
        self.n_factorizations = 0
        self.check_residual = check_residual
        self._csc_perm = None
        self._pattern_key = None
        self._lu = None
        self._A = None

    def _to_csc(self, A: sp.csr_array) -> sp.csc_array:
        key = pattern_key(A)
        if self._csc_perm is None or key != self._pattern_key:
            # permutation of the CSR data into CSC order (computed once per pattern)
            P = sp.csr_array((np.arange(A.nnz, dtype=np.float64), A.indices, A.indptr), shape=A.shape).tocsc()
            P.sort_indices()
            self._csc_perm = P.data.astype(np.int64)
            self._csc_indices, self._csc_indptr = P.indices, P.indptr
            self._pattern_key = key
        return sp.csc_array((A.data[self._csc_perm], self._csc_indices, self._csc_indptr), shape=A.shape)

    def setup(self, A, dofmap=None, opts: dict | None = None, reuse: ReusePolicy | None = None):
        t0 = time.perf_counter()
        A = sp.csr_array(A) if not isinstance(A, sp.csr_array) else A
        if (reuse or self.reuse) == ReusePolicy.NONE:
            self._csc_perm = None
        # the assemblers update J.data in place: keep a copy consistent with the factorisation (refinement, residual)
        self._A = A.copy() if (self.check_residual or self.refine_steps) else A
        self._lu = spla.splu(self._to_csc(A), permc_spec=self.permc_spec)
        self.n_factorizations += 1
        self._t_setup = time.perf_counter() - t0
        return self

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> LinearSolveResult:
        t0 = time.perf_counter()
        b = np.asarray(b, dtype=float)
        x = self._lu.solve(b)
        for _ in range(self.refine_steps):
            x = x + self._lu.solve(b - self._A @ x)
        t_solve = time.perf_counter() - t0
        res = float("nan")
        if self.check_residual:
            nb = np.linalg.norm(b)
            res = float(np.linalg.norm(self._A @ x - b) / nb) if nb > 0 else 0.0
        nnz_lu = int(self._lu.L.nnz + self._lu.U.nnz)
        return LinearSolveResult(x=x, iterations=1, residual=res,
                                 timings={"setup": self._t_setup, "solve": t_solve},
                                 stats={"nnz_LU": nnz_lu, "fill_ratio": nnz_lu / max(self._A.nnz, 1)})

    def analyze(self, A) -> dict:
        lu = spla.splu(sp.csc_array(A), permc_spec=self.permc_spec)
        return {"nnz_A": int(A.nnz), "nnz_LU": int(lu.L.nnz + lu.U.nnz), "ordering": self.permc_spec}
