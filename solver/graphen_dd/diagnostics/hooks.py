"""Hook bus: typed instrumentation events.

Subscribers are plain callables ``fn(**payload)``; an event without subscribers costs one dictionary lookup
(``bus.active(event)``) so the emitters can skip building payloads.  Payloads are read-only views (no copies).

Events (emitter):
    on_mesh_loaded (M3)            mesh, quality
    on_assemble (M5)               F, J, dofmap, block_norms
    on_linear_solve_start / _end   A, b, solver, result
    on_newton_iter (M6)            k, norm_F, block_norms, norm_du, alpha, max_residual, t_assemble, t_linear,
                                   n_linear, linear (LinearSolveResult of the iteration or None)
    on_converged / on_failed (M6)  result, reason
    on_bias_step_start / _end      V, step, predictor, outcome, iterations, reason
    on_state (M6)                  u, V
    on_matrix_request (M8 -> M5)   request

Run-level events (M10 runner; rendered by diagnostics.progress):
    on_run_start                   device, title, T, dim, mode, backend, n_points
    on_stage                       name, hit, seconds, info
    on_sweep_start                 entry, fixed, swept, values, n, reused
    on_point_start / _end          entry, index, n, V, [currents, iterations, seconds, steps, cutbacks,
                                   conservation, reused]
    on_run_end                     ok, seconds, new, reused, cached, linear, error
    on_message                     level, kind, text
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

EVENTS = ("on_mesh_loaded", "on_assemble", "on_linear_solve_start", "on_linear_solve_end", "on_newton_iter",
          "on_converged", "on_failed", "on_bias_step_start", "on_bias_step_end", "on_state", "on_matrix_request",
          "on_run_start", "on_stage", "on_sweep_start", "on_point_start", "on_point_end", "on_run_end", "on_message")


class HookBus:
    def __init__(self):
        self._subs: dict[str, list[Callable]] = defaultdict(list)

    def subscribe(self, event: str, fn: Callable) -> Callable:
        if event not in EVENTS:
            raise ValueError(f"unknown event '{event}'")
        self._subs[event].append(fn)
        return fn

    def unsubscribe(self, event: str, fn: Callable) -> None:
        self._subs[event].remove(fn)

    def active(self, event: str) -> bool:
        return bool(self._subs.get(event))

    def emit(self, event: str, **payload) -> None:
        for fn in self._subs.get(event, ()):
            fn(**payload)


NULL_BUS = HookBus()
