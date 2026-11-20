"""Problem wrapper in a permuted unknown ordering (ordering-invariance tests, ILU-type solvers)."""

from __future__ import annotations

import numpy as np


class PermutedProblem:
    """Exposes problem P in the ordering u_perm = u[perm] (F and J permuted consistently)."""

    def __init__(self, problem, perm: np.ndarray):
        self.problem = problem
        self.perm = np.asarray(perm, dtype=np.int64)
        self.inv = np.argsort(self.perm)

    def to_original(self, up: np.ndarray) -> np.ndarray:
        return up[self.inv]

    def to_permuted(self, u: np.ndarray) -> np.ndarray:
        return u[self.perm]

    def prepare(self, up: np.ndarray) -> np.ndarray:
        if hasattr(self.problem, "prepare"):
            return self.problem.prepare(up[self.inv])[self.perm]
        return up

    def residual_jacobian(self, up: np.ndarray, want_jac: bool = True):
        F, J = self.problem.residual_jacobian(up[self.inv], want_jac)
        if not want_jac:
            return F[self.perm], None
        return F[self.perm], J[self.perm][:, self.perm].tocsr()
