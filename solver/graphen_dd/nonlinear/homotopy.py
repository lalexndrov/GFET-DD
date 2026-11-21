"""Parameter homotopies (TDD 5.6 item 5): solve a sequence of problems with a model parameter moved from an easy
value to the target, each solve starting from the previous solution (e.g. tau_r: large -> target)."""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve


class HomotopyError(RuntimeError):
    pass


def homotopy(problem, u0: np.ndarray, setter: Callable[[float], None], values: Iterable[float],
             newton_policy: NewtonPolicy = NewtonPolicy(), solver=None, hooks=None) -> tuple[np.ndarray, list]:
    """Apply setter(v) for each v in order and re-solve; returns the final state and per-stage records."""
    u = np.array(u0, dtype=float)
    log = []
    for v in values:
        setter(v)
        r = newton_solve(problem, u, newton_policy, solver, hooks=hooks)
        log.append({"value": v, "iterations": r.iterations, "converged": r.converged, "reason": r.reason})
        if not r.converged:
            raise HomotopyError(f"homotopy failed at parameter value {v}: {r.reason}")
        u = r.u
    return u, log


def geometric_schedule(start: float, target: float, factor: float = 10.0) -> list[float]:
    """start, start/f, start/f^2, ... (or * f when increasing) and finally target; consecutive ratios <= f."""
    import math

    if start == target:
        return [target]
    n = int(math.floor(math.log(max(start, target) / min(start, target)) / math.log(factor) + 1e-9))
    step = 1.0 / factor if start > target else factor
    vals = [start * step ** k for k in range(n)]
    return vals + [target]
