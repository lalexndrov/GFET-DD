"""Linear-solver service interface (TDD 7.7).  Backends implement :class:`LinearSolver`.

Backends (Windows-native Python stack; PETSc is not used, owner decision DEV-008):

    'superlu'      SciPy SuperLU (linsolve/scipy_backend.py)
    'pardiso'      MKL PARDISO via pypardiso, symbolic analysis once per pattern (linsolve/pardiso_backend.py)
    'fieldsplit'   right-preconditioned FGMRES with a psi | Gamma block preconditioner: pyamg V-cycle on the psi block,
                   exact LU on the Gamma block (linsolve/fieldsplit.py; replaces PETSc PCFIELDSPLIT)
    'condensed'    static condensation onto the nonlinear vertices (linsolve/schur.py)

``make_solver(name, **options)`` builds a backend; ``ReuseRefinement`` (linsolve/reuse.py) wraps a direct backend
for ReusePolicy.FACTORIZATION_WITH_REFINEMENT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

import numpy as np


class ReusePolicy(Enum):
    NONE = "none"                                       # analyse and factorise every call
    PATTERN = "pattern"                                 # reuse symbolic analysis / ordering
    FACTORIZATION_WITH_REFINEMENT = "factorization"     # reuse the numeric factorisation, iterative refinement
    PRECONDITIONER = "preconditioner"                   # reuse the preconditioner (Krylov backends)


@dataclass
class LinearSolveResult:
    x: np.ndarray
    iterations: int = 1
    residual: float = float("nan")                      # ||A x - b|| / ||b||
    timings: dict = field(default_factory=dict)         # seconds: setup, solve
    stats: dict = field(default_factory=dict)           # backend specifics (nnz(L+U), fill ratio, ...)


class LinearSolver(Protocol):
    name: str
    reuse: ReusePolicy

    def setup(self, A, dofmap=None, opts: dict | None = None, reuse: ReusePolicy | None = None): ...

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> LinearSolveResult: ...

    def analyze(self, A) -> dict: ...


def relative_residual(A, x: np.ndarray, b: np.ndarray) -> float:
    nb = float(np.linalg.norm(b))
    return float(np.linalg.norm(A @ x - b) / nb) if nb > 0 else float(np.linalg.norm(A @ x))


def dense_blas_threads(n: int):
    """Context limiting the BLAS threads of a dense LAPACK call of order n (A-1202): SciPy's OpenBLAS starts one
    thread per logical CPU and competes with the MKL/OpenMP threads of PARDISO; for n < 1000 one thread is fastest,
    above that a quarter of the logical CPUs (measured on the 4-core / 8-thread development machine)."""
    import os

    from threadpoolctl import threadpool_limits

    return threadpool_limits(1 if n < 1000 else max(1, (os.cpu_count() or 4) // 4), user_api="blas")


def pattern_key(A) -> tuple:
    """Identity of a CSR pattern object (the assemblers keep indptr/indices fixed for the life of a mesh)."""
    return (A.shape, A.nnz, A.indptr.ctypes.data, A.indices.ctypes.data)


class BlockExtractor:
    """Sub-matrix A[rows][:, cols] of a fixed CSR pattern by a precomputed gather of A.data (no fancy indexing on the
    Newton path).  Built once per pattern; ``extract(A)`` returns a CSR array sharing the sub-pattern arrays."""

    def __init__(self, A, rows, cols):
        import scipy.sparse as sp

        A = sp.csr_array(A)
        idx = sp.csr_array((np.arange(1, A.nnz + 1, dtype=np.float64), A.indices, A.indptr), shape=A.shape)
        sub = idx[np.asarray(rows)][:, np.asarray(cols)].tocsr()
        sub.sort_indices()
        self.pos = sub.data.astype(np.int64) - 1
        self.indices, self.indptr, self.shape = sub.indices, sub.indptr, sub.shape
        self.key = (A.indptr.copy(), A.indices.copy())

    def matches(self, A) -> bool:
        return np.array_equal(self.key[0], A.indptr) and np.array_equal(self.key[1], A.indices)

    def data(self, A) -> np.ndarray:
        return A.data[self.pos]

    def extract(self, A, fmt: str = "csr"):
        import scipy.sparse as sp

        M = sp.csr_array((A.data[self.pos], self.indices, self.indptr), shape=self.shape)
        return M if fmt == "csr" else M.asformat(fmt)


def make_solver(name: str, **options) -> LinearSolver:
    if name == "superlu":
        from graphen_dd.linsolve.scipy_backend import SciPySuperLU
        return SciPySuperLU(**options)
    if name == "pardiso":
        from graphen_dd.linsolve.pardiso_backend import PardisoLU
        return PardisoLU(**options)
    if name == "fieldsplit":
        from graphen_dd.linsolve.fieldsplit import FieldSplitFGMRES
        return FieldSplitFGMRES(**options)
    if name == "condensed":
        from graphen_dd.linsolve.schur import StaticCondensation
        return StaticCondensation(**options)
    raise ValueError(f"unknown linear solver '{name}'")
