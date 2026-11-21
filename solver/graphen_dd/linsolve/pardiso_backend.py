"""MKL PARDISO backend via pypardiso (TDD 7.7, 5.12.4).

The PARDISO phases are driven directly: 11 (symbolic analysis: ordering, fill-in), 22 (numeric factorisation), 33
(solve with iterative refinement).  ReusePolicy.PATTERN runs phase 11 once per CSR pattern (the assemblers keep
indptr/indices fixed for the life of a mesh), so a Newton iteration costs one numeric factorisation; NONE analyses
again at every setup.  If the refined residual of a pattern-reusing solve exceeds ``refactor_tol`` (the weighted
matching / scaling of phase 11 were computed for other values) the analysis is repeated once.

iparm (1-based, MKL documentation): 2 = fill-in reducing ordering (0 minimum degree / AMD, 2 METIS nested
dissection), 8 = max. refinement steps, 10 = pivot perturbation 10^-13, 11 = scaling, 13 = weighted matching,
18 = reports nnz(L+U) of the factors.
"""

from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

from graphen_dd.linsolve.api import LinearSolveResult, ReusePolicy, relative_residual

ORDERINGS = {"amd": 0, "metis": 2}


def _prepare_mkl_environment() -> None:
    """Set before MKL is loaded (first PardisoLU):

    * KMP_BLOCKTIME=0: idle MKL OpenMP threads sleep at once instead of spinning for 200 ms; otherwise they starve the
      OpenBLAS threads of SciPy's dense LAPACK (measured: dense LU 476 x 476 slowed from ~15 ms to ~200 ms right after
      a PARDISO call) - A-1202
    * PYPARDISO_MKL_RT: path of mkl_rt found once (pypardiso otherwise walks sys.prefix on every solver creation)
    """
    os.environ.setdefault("KMP_BLOCKTIME", "0")
    if "PYPARDISO_MKL_RT" not in os.environ:
        hits = sorted(glob.glob(os.path.join(sys.prefix, "Library", "bin", "mkl_rt*.dll"))
                      + glob.glob(os.path.join(sys.prefix, "lib", "libmkl_rt.so*")), key=len)
        if hits:
            os.environ["PYPARDISO_MKL_RT"] = hits[0]


class PardisoLU:
    """Real nonsymmetric PARDISO (mtype 11) with pattern reuse."""

    name = "pardiso"

    def __init__(self, ordering: str = "metis", reuse: ReusePolicy = ReusePolicy.PATTERN, refine_steps: int = 2,
                 refactor_tol: float = 1e-8, check_residual: bool = True):
        _prepare_mkl_environment()
        from pypardiso import PyPardisoSolver

        self._p = PyPardisoSolver(mtype=11)
        self.ordering, self.reuse = ordering, reuse
        self.refine_steps, self.refactor_tol, self.check_residual = refine_steps, refactor_tol, check_residual
        self._key = None
        self._A = None
        self.n_analyses = 0
        self.n_factorizations = 0
        self.stats = {}

    def _iparm(self):
        p = self._p
        p.iparm[:] = 0
        for i, v in ((1, 1), (2, ORDERINGS[self.ordering]), (8, self.refine_steps), (10, 13), (11, 1), (13, 1),
                     (18, -1)):
            p.set_iparm(i, v)

    def _call(self, phase: int, A, b=None):
        self._p.set_phase(phase)
        n = A.shape[0]
        rhs = np.zeros((n, 1)) if b is None else np.asfortranarray(np.asarray(b, float).reshape(n, -1))
        return self._p._call_pardiso(A, rhs)

    @staticmethod
    def _csr(A):
        A = A if isinstance(A, sp.csr_matrix) else sp.csr_matrix(A)
        if not A.has_sorted_indices:
            A.sort_indices()
        return A

    def analyze(self, A) -> dict:
        """Symbolic analysis only (phase 11): nnz(L+U) and peak memory of the chosen ordering."""
        A = self._csr(A)
        self._iparm()
        t0 = time.perf_counter()
        self._call(11, A)
        self.n_analyses += 1
        self._key = (A.indptr.copy(), A.indices.copy())
        p = self._p
        self.stats = {"nnz_A": int(A.nnz), "nnz_LU": int(p.get_iparm(18)), "ordering": self.ordering,
                      "peak_memory_kB": int(max(p.get_iparm(15), p.get_iparm(16) + p.get_iparm(17))),
                      "t_analysis": time.perf_counter() - t0}
        return dict(self.stats)

    def _same_pattern(self, A) -> bool:
        return (self._key is not None and np.array_equal(self._key[0], A.indptr)
                and np.array_equal(self._key[1], A.indices))

    def setup(self, A, dofmap=None, opts: dict | None = None, reuse: ReusePolicy | None = None):
        t0 = time.perf_counter()
        A = self._csr(A)
        policy = reuse or self.reuse
        if policy == ReusePolicy.NONE or not self._same_pattern(A):
            self.analyze(A)
        self._call(22, A)
        self.n_factorizations += 1
        self._A = A.copy()          # J.data is updated in place by the assemblers; keep the factorised values
        self._t_setup = time.perf_counter() - t0
        return self

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> LinearSolveResult:
        t0 = time.perf_counter()
        b = np.asarray(b, float)
        x = self._call(33, self._A, b).reshape(b.shape)
        res = relative_residual(self._A, x, b) if self.check_residual else float("nan")
        if self.check_residual and not res <= self.refactor_tol:       # stale matching/scaling: analyse again
            self.analyze(self._A)
            self._call(22, self._A)
            self.n_factorizations += 1
            x = self._call(33, self._A, b).reshape(b.shape)
            res = relative_residual(self._A, x, b)
        return LinearSolveResult(x=x, iterations=1, residual=res,
                                 timings={"setup": self._t_setup, "solve": time.perf_counter() - t0},
                                 stats={**self.stats, "fill_ratio": self.stats.get("nnz_LU", 0) / max(self._A.nnz, 1),
                                        "refinement_steps": int(self._p.get_iparm(7)),
                                        "perturbed_pivots": int(self._p.get_iparm(14))})

    def free(self):
        if self._A is not None:
            self._call(-1, self._A)
            self._key = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass
