"""Damped Newton method with backtracking and bounded updates.

Works on any problem object exposing ``residual_jacobian(u, want_jac) -> (F, J)`` in scaled units.
Convergence: ||du||_inf < tol_update  and  ||F|| <= max(tol_residual * ||F_0||, floor).  The absolute
floor is the round-off level of the residual (ASSUMPTION A-0303):

    floor = max(abs_floor, problem.residual_floor() [if provided], 16 eps || |J| |u| ||_2),

the last term being the residual resolution attainable with unknowns represented to machine precision.
Damping (ASSUMPTION A-0503): every component of the Newton correction du is bounded, |du_i| <= max_step (5 U_T,
'componentwise') or the whole correction is scaled ('global').  The step length alpha in
{1, 1/2, ..., min_alpha} is then chosen by

* 'monotonicity' (default): natural monotonicity test (Deuflhard), ||J^-1 F(u + alpha du_b)|| <= (1 - lam/4) ||du||
  with lam = alpha ||du_b|| / ||du||, evaluated with the existing factorisation.  The test lives in the space of
  the unknowns, which are homogeneously scaled (all potentials in U_T), so it is insensitive to the very different
  magnitudes of the Poisson and continuity residual rows that defeat a residual-norm line search;
* 'residual': Armijo decrease of ||F||_2;   'none': full bounded step.

After ``max_stagnation`` consecutive failed tests the solve stops with a failure so that the bias continuation can
reduce its step.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from graphen_dd.diagnostics.hooks import NULL_BUS, HookBus
from graphen_dd.linsolve.scipy_backend import SciPySuperLU


@dataclass
class NewtonPolicy:
    max_iter: int = 30
    tol_update: float = 1e-6          # scaled (U_T)
    tol_residual: float = 1e-10       # relative to the initial residual norm
    abs_floor: float = 1e-14          # absolute residual floor (scaled)
    max_step: float = 5.0             # bound on |du| per iteration (U_T)
    clamp: str = "componentwise"      # 'componentwise' or 'global'
    damping: str = "monotonicity"     # 'monotonicity' (natural monotonicity test), 'residual' (Armijo), 'none'
    min_alpha: float = 1.0 / 64.0
    armijo: float = 1e-4
    max_stagnation: int = 5           # consecutive iterations without residual decrease -> failure


@dataclass
class NewtonResult:
    u: np.ndarray
    converged: bool
    iterations: int
    history: list = field(default_factory=list)       # per iteration: dict(k, norm_F, norm_du, alpha, lin_res, time)
    reason: str = ""


def _block_norms(problem, F: np.ndarray) -> dict:
    dm = getattr(problem, "dofmap", None)
    if dm is None:
        return {}
    return {f: float(np.linalg.norm(F[dm.slice(f)])) for f in dm.fields}


def _max_residual(problem, F: np.ndarray) -> dict:
    i = int(np.argmax(np.abs(F)))
    out = {"index": i, "value": float(F[i])}
    dm = getattr(problem, "dofmap", None)
    if dm is not None:
        for f in dm.fields:
            sl = dm.slice(f)
            if sl.start <= i < sl.stop:
                out.update({"field": f, "local": i - sl.start})
    return out


def _bounded(du: np.ndarray, policy) -> np.ndarray:
    if policy.clamp == "componentwise":
        return np.clip(du, -policy.max_step, policy.max_step)
    m = float(np.max(np.abs(du)))
    return du * (policy.max_step / m) if m > policy.max_step else du


class _Timed:
    """Wall time and call counts of the residual/Jacobian assembly and the linear solves of one Newton solve."""

    def __init__(self, problem, solver):
        self.problem, self.solver = problem, solver
        self.t_asm = self.t_lin = 0.0
        self.n_lin = 0

    def assemble(self, u, want_jac=True):
        t = time.perf_counter()
        out = self.problem.residual_jacobian(u, want_jac=want_jac)
        self.t_asm += time.perf_counter() - t
        return out

    def solve(self, b, J=None):
        t = time.perf_counter()
        res = (self.solver.setup(J) if J is not None else self.solver).solve(b)
        self.t_lin += time.perf_counter() - t
        self.n_lin += 1
        return res

    def snapshot(self) -> tuple[float, float, int]:
        return self.t_asm, self.t_lin, self.n_lin


def _damped_step(tm: _Timed, policy, u, F, nF, du):
    """One damped Newton update; returns (u_new, F_new, alpha, accepted_by_test)."""
    du_b = _bounded(du, policy)
    if policy.damping == "none":
        u_t = u + du_b
        return u_t, tm.assemble(u_t, want_jac=False)[0], 1.0, True
    n_full = float(np.linalg.norm(du))
    frac = float(np.linalg.norm(du_b)) / n_full if n_full > 0 else 1.0
    alpha = 1.0
    while True:
        u_t = u + alpha * du_b
        F_t, _ = tm.assemble(u_t, want_jac=False)
        if policy.damping == "monotonicity":
            # natural (restricted) monotonicity test with the simplified Newton correction (same factorisation)
            dbar = tm.solve(-F_t).x
            lam = alpha * frac
            ok = bool(np.all(np.isfinite(dbar))) and float(np.linalg.norm(dbar)) <= (1.0 - 0.25 * lam) * n_full
        else:                                                # 'residual': Armijo on ||F||_2
            ok = float(np.linalg.norm(F_t)) <= (1.0 - policy.armijo * alpha) * nF
        if ok or alpha <= policy.min_alpha:
            return u_t, F_t, alpha, ok
        alpha *= 0.5


def newton_solve(problem, u0: np.ndarray, policy: NewtonPolicy = NewtonPolicy(), solver=None,
                 callback=None, hooks: HookBus | None = None) -> NewtonResult:
    """Solve problem.residual_jacobian(u) = 0 starting from u0.

    hooks: optional HookBus; emits on_linear_solve_start/end, on_newton_iter (k = 0 is the initial state; with the
    wall time of assembly and linear solves since the previous event), on_converged / on_failed.
    """
    solver = solver or SciPySuperLU()
    bus = hooks or NULL_BUS
    tm = _Timed(problem, solver)
    u = np.array(u0, dtype=float)
    if hasattr(problem, "prepare"):            # impose Dirichlet values (eliminated columns are then exact)
        u = problem.prepare(u)
    F, J = tm.assemble(u)
    nF0 = float(np.linalg.norm(F))

    def floor() -> float:
        f = getattr(problem, "residual_floor", None)
        Jabs = sp.csr_array((np.abs(J.data), J.indices, J.indptr), shape=J.shape)
        jf = 16.0 * np.finfo(float).eps * float(np.linalg.norm(Jabs @ np.abs(u)))
        return max(policy.abs_floor, f() if f is not None else 0.0, jf)

    target = max(policy.tol_residual * nF0, floor())
    hist = [{"k": 0, "norm_F": nF0, "norm_du": float("nan"), "alpha": float("nan"), "lin_res": float("nan"),
             "time": 0.0}]
    last = (0.0, 0.0, 0)
    if bus.active("on_newton_iter"):
        bus.emit("on_newton_iter", k=0, norm_F=nF0, block_norms=_block_norms(problem, F), norm_du=float("nan"),
                 alpha=float("nan"), max_residual=_max_residual(problem, F), t_assemble=tm.t_asm, t_linear=0.0,
                 n_linear=0, linear=None)
        last = tm.snapshot()
    if nF0 <= policy.abs_floor:
        res = NewtonResult(u, True, 0, hist, "initial residual below floor")
        bus.emit("on_converged", result=res, reason=res.reason)
        return res
    nF = nF0
    stagnation = 0
    for it in range(1, policy.max_iter + 1):
        t0 = time.perf_counter()
        if bus.active("on_linear_solve_start"):
            bus.emit("on_linear_solve_start", A=J, b=-F, solver=solver)
        res = tm.solve(-F, J)                            # the backend applies its own ReusePolicy
        if bus.active("on_linear_solve_end"):
            bus.emit("on_linear_solve_end", A=J, b=-F, solver=solver, result=res)
        du = res.x
        u_try, F_try, alpha, ok = _damped_step(tm, policy, u, F, nF, du)
        stagnation = 0 if ok else stagnation + 1
        du_taken = u_try - u
        u = u_try
        F, J = tm.assemble(u)
        nF = float(np.linalg.norm(F))
        ndu = float(np.max(np.abs(du_taken)))
        hist.append({"k": it, "norm_F": nF, "norm_du": ndu, "alpha": alpha, "lin_res": res.residual,
                     "time": time.perf_counter() - t0})
        if callback is not None:
            callback(hist[-1], u)
        if bus.active("on_newton_iter"):
            now = tm.snapshot()
            bus.emit("on_newton_iter", k=it, norm_F=nF, block_norms=_block_norms(problem, F), norm_du=ndu,
                     alpha=alpha, max_residual=_max_residual(problem, F), t_assemble=now[0] - last[0],
                     t_linear=now[1] - last[1], n_linear=now[2] - last[2], linear=res)
            last = now
        if ndu < policy.tol_update and nF <= max(target, floor()):
            res = NewtonResult(u, True, it, hist, "converged")
            bus.emit("on_converged", result=res, reason=res.reason)
            return res
        if stagnation >= policy.max_stagnation:
            res = NewtonResult(u, False, it, hist, "damping stagnation")
            bus.emit("on_failed", result=res, reason=res.reason)
            return res
        if not np.isfinite(nF):
            res = NewtonResult(u, False, it, hist, "non-finite residual")
            bus.emit("on_failed", result=res, reason=res.reason)
            return res
    res = NewtonResult(u, False, policy.max_iter, hist, "max_iter reached")
    bus.emit("on_failed", result=res, reason=res.reason)
    return res
