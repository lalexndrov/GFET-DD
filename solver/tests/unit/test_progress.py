"""Run progress: verbosity resolution, Newton timing payloads, reporter levels, progress log, run statistics."""

from __future__ import annotations

import re

import pytest

from graphen_dd.devtools.cases import equilibrium_start, gated_sheet, graphene
from graphen_dd.diagnostics.hooks import HookBus
from graphen_dd.diagnostics.progress import (DEBUG, ENV_VAR, NORMAL, QUIET, VERBOSE, ProgressReporter, RunStatistics,
                                             parse_level, resolve_verbosity)
from graphen_dd.nonlinear.continuation import ramp

pytestmark = [pytest.mark.step05, pytest.mark.core]


def test_parse_and_resolve_verbosity(monkeypatch):
    assert [parse_level(v) for v in (0, 3, "2", "quiet", "Debug", " verbose ")] == [0, 3, 2, 0, 3, 2]
    for bad in (4, -1, "loud", 1.5, True):
        with pytest.raises(ValueError):
            parse_level(bad)
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert resolve_verbosity() == NORMAL
    assert resolve_verbosity(deck_value="verbose") == VERBOSE
    monkeypatch.setenv(ENV_VAR, "quiet")
    assert resolve_verbosity(deck_value=3) == QUIET                  # environment over deck
    assert resolve_verbosity(caller=DEBUG, deck_value=0) == DEBUG     # caller over environment


def _simulated_run(bus):
    """Run-level events around a real continuation ramp (Newton and continuation events from the solver)."""
    s = gated_sheet(graphene("S1p"), h_x=25.0)
    u0 = equilibrium_start(s)
    bus.emit("on_run_start", device="dev", title=None, T=300.0, dim=2, mode="dd", backend="superlu", n_points=1)
    bus.emit("on_message", level=0, kind="warning", text="WARNING: test warning")
    bus.emit("on_stage", name="mesh", hit=False, seconds=0.1, info={"vertices": 10})
    bus.emit("on_sweep_start", entry="t/00", fixed={"S": 0.0}, swept="D", values=[0.3], n=1, reused=0)
    bus.emit("on_point_start", entry="t/00", index=0, n=1, V={"D": 0.3})
    rr = ramp(s.asm, u0, {"D": 0.3}, hooks=bus)
    bus.emit("on_point_end", entry="t/00", index=0, n=1, V={"D": 0.3}, currents={"D": 1.0, "S": -1.0},
             iterations=rr.newton_iterations, seconds=0.5, steps=len(rr.steps), cutbacks=0, conservation=1e-12)
    bus.emit("on_run_end", ok=True, seconds=1.0, new=1, reused=0, cached=False,
             linear={"backend": "superlu", "factorizations": 3, "analyses": None}, error=None,
             newton=rr.newton_iterations)
    return rr


def test_newton_timing_payloads_and_statistics():
    bus = HookBus()
    rows = []
    bus.subscribe("on_newton_iter", lambda **p: rows.append(p))
    stats = RunStatistics(bus)
    rr = _simulated_run(bus)
    its = [r for r in rows if r["k"] > 0]
    assert len(its) == rr.newton_iterations == stats.newton_iterations
    assert all(r["t_assemble"] >= 0 and r["t_linear"] > 0 and r["n_linear"] >= 1 for r in its)
    assert all(r["linear"] is not None for r in its) and rows[0]["linear"] is None
    assert stats.n_linear == sum(r["n_linear"] for r in rows)
    assert stats.t_linear == pytest.approx(sum(r["t_linear"] for r in rows))
    assert stats.steps == len(rr.steps) and stats.cutbacks == 0
    summary = "\n".join(stats.summary_lines())
    assert "assembly" in summary and "linear" in summary and "3 factorizations" in summary
    assert f"{rr.newton_iterations} it. on 1 new point" in summary


@pytest.mark.parametrize("level", [QUIET, NORMAL, VERBOSE, DEBUG])
def test_reporter_levels(level, tmp_path):
    bus = HookBus()
    lines = []
    stats = RunStatistics(bus)
    rep = ProgressReporter("dev", level, lines.append, stats).attach(bus)
    rr = _simulated_run(bus)
    rep.open_log(tmp_path / "progress.log")          # buffered lines are written when the log opens
    rep.close()
    txt = "\n".join(lines)
    assert all(l.startswith("[dev] ") for l in lines)
    assert "WARNING: test warning" in txt and "done in" in txt                      # every level
    assert ("[1/1] V_D = 0.3 V" in txt and "I_D = +1.0000e+00 A/m" in txt and "time    :" in txt) == (level >= NORMAL)
    assert ("it  1  |F|" in txt and "step -> V_D = 0.3 V" in txt) == (level >= VERBOSE)
    debug = bool(re.search(r"assembly [0-9.]+ s \| linear \d+ solves? ", txt)) and "blocks psi" in txt
    assert debug == (level >= DEBUG)
    if level == QUIET:
        assert len(lines) == 2
    log = (tmp_path / "progress.log").read_text(encoding="utf-8")
    assert log.startswith("=== ") and "it  1  |F|" in log and "blocks psi" not in log     # log: level 2
    assert f"Newton {rr.newton_iterations:3d}" in log
