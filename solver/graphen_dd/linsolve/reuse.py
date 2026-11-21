"""ReusePolicy.FACTORIZATION_WITH_REFINEMENT (TDD 8.4 item 2: Newton-Krylov economy mode).

A direct backend is factorised only when needed: a new Jacobian is first solved by FGMRES preconditioned with the
previous LU; if that does not reach ``tol`` within ``max_inner`` iterations, the Jacobian is refactorised and solved
directly.  Late Newton iterations (small Jacobian changes) then cost a few triangular solves instead of a numeric
factorisation.
"""

from __future__ import annotations

import time

import numpy as np

from graphen_dd.linsolve.api import LinearSolveResult, ReusePolicy
from graphen_dd.linsolve.krylov import fgmres


class ReuseRefinement:
    def __init__(self, base, tol: float = 1e-12, max_inner: int = 8):
        self.base, self.tol, self.max_inner = base, tol, max_inner
        self.name = f"{base.name}+refinement"
        self.reuse = ReusePolicy.FACTORIZATION_WITH_REFINEMENT
        self._A = None
        self._fresh = False
        self.n_factorizations = 0
        self.n_reused = 0

    def setup(self, A, dofmap=None, opts: dict | None = None, reuse: ReusePolicy | None = None):
        self._A = A
        if (reuse or self.reuse) != ReusePolicy.FACTORIZATION_WITH_REFINEMENT or self.n_factorizations == 0:
            self._factor(A)
        else:
            self._fresh = False
        return self

    def _factor(self, A):
        self.base.setup(A)
        self.n_factorizations += 1
        self._fresh = True

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> LinearSolveResult:
        t0 = time.perf_counter()
        if not self._fresh:
            A = self._A
            x, info = fgmres(lambda v: A @ v, b, lambda v: self.base.solve(v).x, None, self.tol, self.max_inner,
                             self.max_inner)
            if info["converged"]:
                self.n_reused += 1
                return LinearSolveResult(x=x, iterations=info["iterations"], residual=info["residual"],
                                         timings={"solve": time.perf_counter() - t0},
                                         stats={"reused_factorization": True})
            self._factor(self._A)
        r = self.base.solve(b)
        r.stats = {**r.stats, "reused_factorization": False}
        return r

    def analyze(self, A) -> dict:
        return self.base.analyze(A)
