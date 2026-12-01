"""Run progress: one renderer of the hook events (console and progress log) plus the run statistics.

Every progress line of a run comes from the events on its HookBus; the solver and the runner never print.  The
reporter writes each line at once (flushed), so the output appears while the run is going.

Verbosity levels:
    0 quiet    warnings, errors and the final line
    1 normal   stages, one line per bias sweep and per bias point, continuation cutbacks, end-of-run summary (default)
    2 verbose  + continuation steps, Newton iterations, points taken from the cache, all terminal currents
    3 debug    + linear solves (backend, time, residual, iterations), block residual norms, max-residual location,
                 assembly time per iteration

The level is resolved from (highest priority first) the caller (CLI -q / -v / -vv), the environment variable
GRAPHEN_DD_VERBOSITY and the deck (diagnostics.verbosity); the default is 1.  The progress log of a run directory
always receives level 2 with elapsed-time stamps, whatever the console level.
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from graphen_dd.diagnostics.hooks import HookBus

QUIET, NORMAL, VERBOSE, DEBUG = 0, 1, 2, 3
LEVEL_NAMES = {"quiet": QUIET, "normal": NORMAL, "verbose": VERBOSE, "debug": DEBUG}
ENV_VAR = "GRAPHEN_DD_VERBOSITY"
LOG_LEVEL = VERBOSE


def parse_level(value) -> int:
    """Verbosity from an int 0-3 or a level name ('quiet', 'normal', 'verbose', 'debug')."""
    if isinstance(value, bool):
        raise ValueError(f"verbosity must be 0-3 or one of {sorted(LEVEL_NAMES)}, not {value!r}")
    if isinstance(value, str):
        v = value.strip().lower()
        if v in LEVEL_NAMES:
            return LEVEL_NAMES[v]
        if not v.lstrip("-").isdigit():
            raise ValueError(f"verbosity must be 0-3 or one of {sorted(LEVEL_NAMES)}, not {value!r}")
        value = int(v)
    if isinstance(value, (int, np.integer)) and 0 <= int(value) <= 3:
        return int(value)
    raise ValueError(f"verbosity must be 0-3 or one of {sorted(LEVEL_NAMES)}, not {value!r}")


def resolve_verbosity(caller=None, deck_value=None, default: int = NORMAL) -> int:
    """Caller (CLI) > environment variable GRAPHEN_DD_VERBOSITY > deck diagnostics.verbosity > default."""
    for v in (caller, os.environ.get(ENV_VAR), deck_value):
        if v is not None and v != "":
            return parse_level(v)
    return default


def _stdout_line(text: str) -> None:
    sys.stdout.write(text + "\n")          # one write per line: lines of parallel ranks do not interleave
    sys.stdout.flush()


def _fmt_V(V: dict | None) -> str:
    return ", ".join(f"V_{t} = {v:.4g} V" for t, v in (V or {}).items())


def _plural(n: int, word: str, plural: str | None = None) -> str:
    return f"{n} {word if n == 1 else (plural or word + 's')}"


def _s(seconds: float) -> str:
    return f"{seconds:.2f} s" if seconds < 100 else f"{seconds:.0f} s"


class RunStatistics:
    """Time and convergence counters of one run, collected from the hook events."""

    def __init__(self, bus: HookBus | None = None):
        self.stages: dict[str, dict] = {}
        self.t_assemble = self.t_linear = 0.0
        self.n_linear = 0
        self.newton_iterations = 0          # all Newton solves (coupled and equilibrium Poisson)
        self.newton_failures = 0
        self.steps = self.cutbacks = 0
        self.points: list[dict] = []
        self.reused = 0
        self.solve_seconds = 0.0
        self.total_seconds = 0.0
        self.linear: dict = {}
        self._t0 = time.perf_counter()
        if bus is not None:
            self.attach(bus)

    def attach(self, bus: HookBus) -> "RunStatistics":
        bus.subscribe("on_stage", self._on_stage)
        bus.subscribe("on_newton_iter", self._on_iter)
        bus.subscribe("on_failed", self._on_failed)
        bus.subscribe("on_bias_step_end", self._on_step)
        bus.subscribe("on_point_end", self._on_point)
        bus.subscribe("on_run_end", self._on_run_end)
        return self

    def _on_stage(self, name, hit, seconds, info=None, **_):
        self.stages[name] = {"hit": hit, "seconds": seconds, "info": info or {}}

    def _on_iter(self, k, t_assemble=0.0, t_linear=0.0, n_linear=0, **_):
        self.t_assemble += t_assemble
        self.t_linear += t_linear
        self.n_linear += n_linear
        self.newton_iterations += int(k > 0)

    def _on_failed(self, **_):
        self.newton_failures += 1

    def _on_step(self, outcome, **_):
        self.steps += 1
        self.cutbacks += int(not outcome)

    def _on_point(self, reused=False, **p):
        if reused:
            self.reused += 1
        else:
            self.points.append(p)

    def _on_run_end(self, seconds=0.0, linear=None, **_):
        self.solve_seconds = float(seconds)
        self.total_seconds = time.perf_counter() - self._t0
        self.linear = dict(linear or {})

    # --- summary ------------------------------------------------------------------------------------------------------
    def summary_lines(self) -> list[str]:
        out = []
        parts = [(n, s["seconds"]) for n, s in self.stages.items() if not s["hit"] and s["seconds"] > 0]
        parts.append(("solve", self.solve_seconds))
        rest = self.total_seconds - sum(t for _, t in parts)
        if rest > 0.005:
            parts.append(("setup/IO", rest))
        out.append(f"time    : total {_s(self.total_seconds)} = " + " + ".join(f"{n} {_s(t)}" for n, t in parts))
        if not self.points:
            return out
        T = self.solve_seconds or 1e-300
        other = max(T - self.t_assemble - self.t_linear, 0.0)
        lin = self.linear
        ldet = [_plural(self.n_linear, "solve")]
        if lin.get("factorizations") is not None:
            ldet.append(_plural(lin["factorizations"], "factorization"))
        if lin.get("analyses") is not None:
            ldet.append(_plural(lin["analyses"], "analysis", "analyses"))
        out.append(f"solve   : assembly {_s(self.t_assemble)} ({100 * self.t_assemble / T:.0f} %), linear "
                   f"{_s(self.t_linear)} ({100 * self.t_linear / T:.0f} %; {lin.get('backend', '?')}, "
                   f"{', '.join(ldet)}), other {_s(other)} ({100 * other / T:.0f} %)")
        its = [p.get("iterations", 0) for p in self.points]
        worst = max(self.points, key=lambda p: p.get("iterations", 0))
        slow = max(self.points, key=lambda p: p.get("seconds", 0.0))
        cons = [p["conservation"] for p in self.points if p.get("conservation") is not None]
        out.append(f"Newton  : {sum(its)} it. on {_plural(len(its), 'new point')} (median {statistics.median(its):g}, "
                   f"max {worst.get('iterations', 0)} at {worst.get('entry')} #{worst.get('index', -1) + 1}); "
                   f"continuation {_plural(self.steps, 'step')}, {_plural(self.cutbacks, 'cutback')}")
        out.append(f"points  : slowest {_s(slow.get('seconds', 0.0))} ({slow.get('entry')} #{slow.get('index', -1) + 1}), mean "
                   f"{_s(float(np.mean([p.get('seconds', 0.0) for p in self.points])))}"
                   + (f"; worst conservation {max(cons):.1e}" if cons else ""))
        return out


class ProgressReporter:
    """Renders the hook events of one run as text lines.

    console: callable(line) for the console (default: stdout, flushed per line), shown up to ``level``;
    the progress log (``open_log``) receives everything up to level 2 with elapsed-time stamps; lines emitted
    before the log is opened are buffered and written when it opens.
    """

    def __init__(self, label: str = "", level: int = NORMAL, console: Callable[[str], None] | None = None,
                 stats: RunStatistics | None = None):
        self.label, self.level = label, level
        self.console = console or _stdout_line
        self.stats = stats
        self._t0 = time.perf_counter()
        self._log = None
        self._pending: list[str] = []
        self._swept, self._fixed = None, {}

    # --- sinks --------------------------------------------------------------------------------------------------------
    def open_log(self, path: str | Path) -> None:
        self._log = open(path, "a", encoding="utf-8", newline="\n")
        self._log.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')}  {self.label}\n")
        for line in self._pending:
            self._log.write(line + "\n")
        self._pending.clear()
        self._log.flush()

    def close(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None

    def out(self, level: int, text: str) -> None:
        if level <= self.level:
            self.console(f"[{self.label}] {text}" if self.label else text)
        if level <= LOG_LEVEL:
            line = f"{time.perf_counter() - self._t0:9.2f} s | {text}"
            if self._log is not None:
                self._log.write(line + "\n")
                self._log.flush()
            else:
                self._pending.append(line)

    # --- events -------------------------------------------------------------------------------------------------------
    def attach(self, bus: HookBus) -> "ProgressReporter":
        for ev in ("on_run_start", "on_stage", "on_sweep_start", "on_point_start", "on_point_end", "on_run_end",
                   "on_message", "on_bias_step_start", "on_bias_step_end", "on_newton_iter"):
            bus.subscribe(ev, getattr(self, "_" + ev))
        return self

    def _on_run_start(self, device="", title=None, T=300.0, dim=2, mode="dd", backend="", n_points=0, **_):
        self.out(NORMAL, f"{device}{' - ' + title if title else ''} | {dim}D, T = {T:g} K, mode {mode}, linear "
                         f"{backend} | {n_points} bias points")

    def _on_stage(self, name, hit, seconds=0.0, info=None, **_):
        info = info or {}
        if name == "results":
            if hit:
                self.out(NORMAL, f"results  : complete in cache ({info.get('points', '?')} points)")
            return
        txt = "cache" if hit else f"built in {_s(seconds)}"
        det = ", ".join(f"{v} {k}" for k, v in info.items())
        self.out(NORMAL, f"{name:<9}: {txt}{' (' + det + ')' if det else ''}")

    def _on_sweep_start(self, entry, fixed=None, swept=None, values=None, n=1, reused=0, **_):
        self._swept, self._fixed = swept, dict(fixed or {})
        rng = ""
        if swept:
            v = np.asarray(values, float)
            rng = f" | V_{swept} {v[0]:.4g} -> {v[-1]:.4g} V"
        self.out(NORMAL, f"{entry}: {_fmt_V(fixed)}{rng}, {_plural(n, 'point')}"
                         + (f" ({reused} in cache)" if reused else ""))

    def _on_point_start(self, entry, index, n, V=None, **_):
        self.out(VERBOSE, f"  [{index + 1}/{n}] {_fmt_V(V)}")

    def _on_point_end(self, entry, index, n, V=None, currents=None, iterations=0, seconds=0.0, steps=0, cutbacks=0,
                      conservation=None, reused=False, **_):
        head = f"  [{index + 1}/{n}] {_fmt_V(V)}"
        cur = currents or {}
        if reused:
            self.out(VERBOSE, f"{head}  in cache")
            return
        ID = cur.get("D")
        ramp = f", {steps} steps" if steps > 1 else ""
        ramp += f", {_plural(cutbacks, 'cutback')}" if cutbacks else ""
        self.out(NORMAL, f"{head:<24}" + (f"I_D = {ID:+.4e} A/m  " if ID is not None else "")
                         + f"Newton {iterations:3d}{ramp}  {_s(seconds)}")
        if cur:
            self.out(VERBOSE, "        " + ", ".join(f"I_{t} = {v:+.4e}" for t, v in cur.items()) + " A/m"
                              + (f", conservation {conservation:.1e}" if conservation is not None else ""))

    def _step_V(self, V: dict | None) -> str:
        """Voltages of a continuation step that differ from the fixed values of the current sweep."""
        V = V or {}
        keep = {t: v for t, v in V.items() if t == self._swept or abs(v - self._fixed.get(t, np.inf)) > 1e-12}
        return _fmt_V(keep or V)

    def _on_bias_step_start(self, V=None, step=0.0, predictor="", **_):
        self.out(VERBOSE, f"      step -> {self._step_V(V)}  (dV {step:.3g} V, predictor {predictor})")

    def _on_bias_step_end(self, V=None, step=0.0, outcome=True, iterations=0, reason="", **_):
        if not outcome:                          # a cutback is worth a line at the default level
            self.out(NORMAL, f"      cutback at {self._step_V(V)} (dV {step:.3g} V): {reason} after {iterations} it.")

    def _on_newton_iter(self, k, norm_F, norm_du=float("nan"), alpha=float("nan"), block_norms=None,
                        max_residual=None, t_assemble=0.0, t_linear=0.0, n_linear=0, linear=None, **_):
        if k == 0:
            self.out(VERBOSE, f"        it {k:2d}  |F| {norm_F:.2e}  (initial)")
        else:
            self.out(VERBOSE, f"        it {k:2d}  |F| {norm_F:.2e}  |du| {norm_du:.2e}  alpha {alpha:.3g}")
        if self.level >= DEBUG:
            parts = []
            if block_norms:
                parts.append("blocks " + "  ".join(f"{f} {v:.1e}" for f, v in block_norms.items()))
            mr = max_residual or {}
            if mr:
                loc = f"{mr['field']}[{mr['local']}]" if "field" in mr else f"dof {mr.get('index')}"
                parts.append(f"max residual {loc}")
            parts.append(f"assembly {_s(t_assemble)}")
            if linear is not None:
                reused = (linear.stats or {}).get("reused_factorization")
                parts.append(f"linear {_plural(n_linear, 'solve')} {_s(t_linear)}, res {linear.residual:.1e}, it "
                             f"{linear.iterations}" + ("" if reused is None else (", reused LU" if reused
                                                                                    else ", new LU")))
            self.out(DEBUG, "           " + " | ".join(parts))

    def _on_message(self, text, level=QUIET, kind="info", **_):
        self.out(level, text if kind == "info" or text.startswith(kind.upper()) else f"{kind.upper()}: {text}")

    def _on_run_end(self, ok=True, seconds=0.0, new=0, reused=0, cached=False, error=None, newton=0, **_):
        total = _s(time.perf_counter() - self._t0)
        if not ok:
            self.out(QUIET, f"FAILED after {total} ({_plural(new, 'new point')}): {error}")
        elif cached:
            self.out(QUIET, f"done in {total}: results complete in cache ({_plural(reused, 'point')})")
        else:
            self.out(QUIET, f"done in {total}: {_plural(new, 'new point')}, {reused} from cache, {newton} Newton "
                            f"iterations")
        if self.stats is not None and (new or not ok):
            for line in self.stats.summary_lines():
                self.out(NORMAL, "  " + line)
