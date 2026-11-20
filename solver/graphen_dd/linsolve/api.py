"""Linear-solver service interface (TDD 7.7).  Backends implement :class:`LinearSolver`."""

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

    def setup(self, A, dofmap=None, opts: dict | None = None, reuse: ReusePolicy = ReusePolicy.PATTERN): ...

    def solve(self, b: np.ndarray, x0: np.ndarray | None = None) -> LinearSolveResult: ...

    def analyze(self, A) -> dict: ...
