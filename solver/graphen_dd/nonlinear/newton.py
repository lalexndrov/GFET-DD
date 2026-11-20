"""Damped Newton method with backtracking and bounded updates (TDD 5.6 item 3, 5.13).

Works on any problem object exposing ``residual_jacobian(u, want_jac) -> (F, J)`` in scaled units.
Convergence (TDD 5.6): ||du||_inf < tol_update  and  ||F|| <= max(tol_residual * ||F_0||, floor).  The absolute
floor is the round-off level of the residual (ASSUMPTION A-0303):

    floor = max(abs_floor, problem.residual_floor() [if provided], 16 eps || |J| |u| ||_2),

the last term being the residual resolution attainable with unknowns represented to machine precision.
Damping: every component of the update is bounded, |du_i| <= max_step (5 U_T; 'componentwise', default) or the
whole update is scaled down ('global'); then backtracking on ||F||_2 with alpha in {1, 1/2, 1/4, ...}
(Armijo-type sufficient decrease).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from graphen_dd.linsolve.api import ReusePolicy
from graphen_dd.linsolve.scipy_backend import SciPySuperLU


@dataclass
class NewtonPolicy:
    max_iter: int = 30
    tol_update: float = 1e-6          # scaled (U_T)
    tol_residual: float = 1e-10       # relative to the initial residual norm
    abs_floor: float = 1e-14          # absolute residual floor (scaled)
    max_step: float = 5.0             # bound on |du| per iteration (U_T)
    clamp: str = "componentwise"      # 'componentwise' or 'global' 
    min_alpha: float = 1.0 / 64.0
    armijo: float = 1e-4


@dataclass
class NewtonResult:
    u: np.ndarray
    converged: bool
    iterations: int
    history: list = field(default_factory=list)       # per iteration: dict(k, norm_F, norm_du, alpha, lin_res, time)
    reason: str = ""


def newton_solve(problem, u0: np.ndarray, policy: NewtonPolicy = NewtonPolicy(), solver=None,
                 callback=None) -> NewtonResult:
    """Solve problem.residual_jacobian(u) = 0 starting from u0."""
    solver = solver or SciPySuperLU()
    u = np.array(u0, dtype=float)
    if hasattr(problem, "prepare"):            # impose Dirichlet values (eliminated columns are then exact)
        u = problem.prepare(u)
    F, J = problem.residual_jacobian(u)
    nF0 = float(np.linalg.norm(F))

    def floor() -> float:
        f = getattr(problem, "residual_floor", None)
        Jabs = sp.csr_array((np.abs(J.data), J.indices, J.indptr), shape=J.shape)
        jf = 16.0 * np.finfo(float).eps * float(np.linalg.norm(Jabs @ np.abs(u)))
        return max(policy.abs_floor, f() if f is not None else 0.0, jf)

    target = max(policy.tol_residual * nF0, floor())
    hist = [{"k": 0, "norm_F": nF0, "norm_du": float("nan"), "alpha": float("nan"), "lin_res": float("nan"),
             "time": 0.0}]
    if nF0 <= policy.abs_floor:
        return NewtonResult(u, True, 0, hist, "initial residual below floor")
    nF = nF0
    for it in range(1, policy.max_iter + 1):
        t0 = time.perf_counter()
        res = solver.setup(J, reuse=ReusePolicy.PATTERN).solve(-F)
        du = res.x
        if policy.clamp == "componentwise":
            du = np.clip(du, -policy.max_step, policy.max_step)
        else:
            m = float(np.max(np.abs(du)))
            if m > policy.max_step:
                du = du * (policy.max_step / m)
        alpha = 1.0
        while True:
            u_try = u + alpha * du
            F_try, _ = problem.residual_jacobian(u_try, want_jac=False)
            nF_try = float(np.linalg.norm(F_try))
            if nF_try <= (1.0 - policy.armijo * alpha) * nF or alpha <= policy.min_alpha:
                break
            alpha *= 0.5
        u = u_try
        F, J = problem.residual_jacobian(u)
        nF = float(np.linalg.norm(F))
        ndu = float(np.max(np.abs(alpha * du)))
        hist.append({"k": it, "norm_F": nF, "norm_du": ndu, "alpha": alpha, "lin_res": res.residual,
                     "time": time.perf_counter() - t0})
        if callback is not None:
            callback(hist[-1], u)
        if ndu < policy.tol_update and nF <= max(target, floor()):
            return NewtonResult(u, True, it, hist, "converged")
        if not np.isfinite(nF):
            return NewtonResult(u, False, it, hist, "non-finite residual")
    return NewtonResult(u, False, policy.max_iter, hist, "max_iter reached")
