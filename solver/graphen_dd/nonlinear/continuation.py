"""Bias continuation (TDD 5.6 item 2, 7.6).

``ramp`` moves the terminal voltages of a problem (``problem.V``, scaled by U_T) linearly from their current
values to a target with an adaptive step: the step (max terminal change) starts at dV_max, is multiplied by
``grow`` after a fast Newton convergence and by ``shrink`` after a failure (down to dV_min).  The predictor
is the secant extrapolation from the last two converged states.  Optionally a few Gummel sweeps are tried
after a Newton failure before the step is reduced.  ``sweep`` records converged states at a list of values
of one terminal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from graphen_dd.diagnostics.hooks import NULL_BUS, HookBus
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve


class ContinuationError(RuntimeError):
    pass


@dataclass
class ContinuationPolicy:
    dV_max: float = 0.1            # V, largest step of any terminal voltage
    dV_min: float = 1e-4           # V
    grow: float = 1.5
    shrink: float = 0.5
    fast_iters: int = 4            # Newton iterations regarded as 'fast'
    predictor: str = "secant"      # 'secant' or 'none'
    gummel_sweeps: int = 0         # Gummel fallback sweeps before shrinking (0 = off)


@dataclass
class RampResult:
    u: np.ndarray
    steps: list = field(default_factory=list)      # dicts: V (volts), dV, iterations, converged, predictor

    @property
    def newton_iterations(self) -> int:
        return int(sum(s["iterations"] for s in self.steps))


def ramp(problem, u0: np.ndarray, target: dict[str, float], policy: ContinuationPolicy = ContinuationPolicy(),
         newton_policy: NewtonPolicy = NewtonPolicy(), hooks: HookBus | None = None, solver=None,
         gummel=None) -> RampResult:
    """Ramp the terminals in ``target`` (volts) from their current values; returns the final converged state."""
    bus = hooks or NULL_BUS
    UT = problem.scaling.U_T
    names = list(target)
    start = np.array([problem.V[t] for t in names], dtype=float)           # scaled
    end = np.array([target[t] / UT for t in names], dtype=float)
    total = float(np.max(np.abs(end - start))) * UT                           # volts
    out = RampResult(u=np.array(u0, dtype=float))
    if total == 0.0:
        r = newton_solve(problem, out.u, newton_policy, solver, hooks=hooks)
        if not r.converged:
            raise ContinuationError(f"Newton failed at the initial bias: {r.reason}")
        out.u = r.u
        out.steps.append({"V": {t: problem.V[t] * UT for t in names}, "dV": 0.0, "iterations": r.iterations,
                          "converged": True, "predictor": "none"})
        return out
    dt_max = min(1.0, policy.dV_max / total)
    dt_min = policy.dV_min / total
    dt = dt_max
    t, t_prev, u_cur, u_prev = 0.0, None, out.u, None
    while t < 1.0 - 1e-15:
        t_new = min(1.0, t + dt)
        V_new = start + t_new * (end - start)
        for name, v in zip(names, V_new):
            problem.V[name] = float(v)
        if policy.predictor == "secant" and u_prev is not None:
            u_pred = u_cur + (u_cur - u_prev) * (t_new - t) / (t - t_prev)
            pred = "secant"
        else:
            u_pred, pred = u_cur, "none"
        Vd = {nm: float(v) * UT for nm, v in zip(names, V_new)}
        if bus.active("on_bias_step_start"):
            bus.emit("on_bias_step_start", V=Vd, step=(t_new - t) * total, predictor=pred)
        r = newton_solve(problem, u_pred, newton_policy, solver, hooks=hooks)
        its = r.iterations
        if not r.converged and gummel is not None and policy.gummel_sweeps > 0:
            ug = gummel(problem, u_pred, policy.gummel_sweeps)
            r = newton_solve(problem, ug, newton_policy, solver, hooks=hooks)
            its += r.iterations
            pred = pred + "+gummel"
        if bus.active("on_bias_step_end"):
            bus.emit("on_bias_step_end", V=Vd, step=(t_new - t) * total, predictor=pred, outcome=r.converged,
                     iterations=its)
        out.steps.append({"V": Vd, "dV": (t_new - t) * total, "iterations": its, "converged": r.converged,
                          "predictor": pred})
        if r.converged:
            t_prev, u_prev = t, u_cur
            t, u_cur = t_new, r.u
            if its <= policy.fast_iters:
                dt = min(dt * policy.grow, dt_max)
        else:
            dt *= policy.shrink
            if dt < dt_min:
                raise ContinuationError(f"step below dV_min at V = {Vd}: {r.reason}")
            for name, v in zip(names, start + t * (end - start)):
                problem.V[name] = float(v)
    out.u = u_cur
    if bus.active("on_state"):
        bus.emit("on_state", u=u_cur, V={nm: problem.V[nm] * UT for nm in problem.V})
    return out


def sweep(problem, u0: np.ndarray, terminal: str, values, policy: ContinuationPolicy = ContinuationPolicy(),
          newton_policy: NewtonPolicy = NewtonPolicy(), hooks: HookBus | None = None, solver=None, gummel=None,
          record=None) -> list:
    """Converged states at successive values (volts) of one terminal; ``record(value, u)`` may extract data."""
    out = []
    u = np.array(u0, dtype=float)
    for v in values:
        rr = ramp(problem, u, {terminal: float(v)}, policy, newton_policy, hooks, solver, gummel)
        u = rr.u
        out.append(record(v, u) if record is not None else (v, u.copy(), rr))
    return out
