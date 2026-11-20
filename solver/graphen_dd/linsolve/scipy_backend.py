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

from graphen_dd.linsolve.api import LinearSolveResult, ReusePolicy


class SciPySuperLU:
    """Sparse LU (SuperLU) with a cached CSR -> CSC data permutation."""

    name = "scipy-superlu"

    def __init__(self, permc_spec: str = "COLAMD", check_residual: bool = True):
        self.permc_spec = permc_spec
        self.check_residual = check_residual
        self._csc_perm = None
        self._pattern_key = None
        self._lu = None
        self._A = None

    def _to_csc(self, A: sp.csr_array) -> sp.csc_array:
        key = (A.shape, A.indptr.ctypes.data, A.indices.ctypes.data, A.nnz)
        if self._csc_perm is None or key != self._pattern_key:
            # permutation of the CSR data into CSC order (computed once per pattern)
            P = sp.csr_array((np.arange(A.nnz, dtype=np.float64), A.indices, A.indptr), shape=A.shape).tocsc()
            P.sort_indices()
            self._csc_perm = P.data.astype(np.int64)
            self._csc_indices, self._csc_indptr = P.indices, P.indptr
            self._pattern_key = key
        return sp.csc_array((A.data[self._csc_perm], self._csc_indices, self._csc_indptr), shape=A.shape)

    def setup(self, A, dofmap=None, opts: dict | None = None, reuse: ReusePolicy = ReusePolicy.PATTERN):
        t0 = time.perf_counter()
        A = sp.csr_array(A) if not isinstance(A, sp.csr_array) else A
        if reuse == ReusePolicy.NONE:
            self._csc_perm = None
        self._A = A
        self._lu = spla.splu(self._to_csc(A), permc_spec=self.permc_spec)
        self._t_setup = time.perf_counter() - t0
        return self

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> LinearSolveResult:
        t0 = time.perf_counter()
        x = self._lu.solve(np.asarray(b, dtype=float))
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
