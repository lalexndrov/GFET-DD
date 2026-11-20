"""Step 05: hook bus, Newton telemetry, continuation, Newton damping modes."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from graphen_dd.devtools.cases import equilibrium_start, gated_sheet, graphene
from graphen_dd.diagnostics.hooks import EVENTS, NULL_BUS, HookBus
from graphen_dd.diagnostics.spy import bandwidth, rcm_permutation
from graphen_dd.diagnostics.telemetry import NewtonTelemetry, conservation_error
from graphen_dd.nonlinear.continuation import ContinuationError, ContinuationPolicy, ramp, sweep
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve

pytestmark = [pytest.mark.step05, pytest.mark.core]


@pytest.fixture
def dev():
    s = gated_sheet(graphene("S1p"), h_x=25.0)
    return s, equilibrium_start(s)


def test_hookbus_basics():
    bus = HookBus()
    seen = []
    assert not bus.active("on_state")
    f = bus.subscribe("on_state", lambda **p: seen.append(p))
    assert bus.active("on_state")
    bus.emit("on_state", u=1)
    bus.unsubscribe("on_state", f)
    bus.emit("on_state", u=2)
    assert seen == [{"u": 1}]
    with pytest.raises(ValueError):
        bus.subscribe("on_nonsense", f)
    assert "on_newton_iter" in EVENTS


def test_telemetry_and_events(dev):
    s, u0 = dev
    bus = HookBus()
    tel = NewtonTelemetry(bus)
    assembled = []
    bus.subscribe("on_assemble", lambda **p: assembled.append(p["block_norms"]))
    s.asm.hooks = bus
    rr = ramp(s.asm, u0, {"D": 0.3}, hooks=bus)
    s.asm.hooks = NULL_BUS
    assert len(tel.steps) == len(rr.steps) and all(st["outcome"] for st in tel.steps)
    cols = tel.columns()
    assert {"norm_F_psi", "norm_F_phin", "norm_F_phip", "maxres_field"} <= set(cols)
    assert len(assembled) > 0 and set(assembled[0]) == {"psi", "phin", "phip"}
    assert sum(r["k"] > 0 for r in tel.iterations) == rr.newton_iterations


def test_continuation_secant_and_sweep(dev):
    s, u0 = dev
    pol = ContinuationPolicy(dV_max=0.1)
    rr = ramp(s.asm, u0, {"G": 0.4}, pol)
    assert rr.steps[-1]["V"]["G"] == pytest.approx(0.4)
    assert any(st["predictor"] == "secant" for st in rr.steps)
    assert max(st["dV"] for st in rr.steps) <= 0.1 + 1e-12
    out = sweep(s.asm, rr.u, "D", [0.05, 0.1], pol, record=lambda v, u: (v, float(u[0])))
    assert [v for v, _ in out] == [0.05, 0.1]
    assert s.asm.V["D"] * s.asm.scaling.U_T == pytest.approx(0.1)


def test_continuation_error_when_newton_cannot_converge(dev):
    s, u0 = dev
    with pytest.raises(ContinuationError):
        ramp(s.asm, u0, {"D": 0.5}, ContinuationPolicy(dV_max=0.5, dV_min=0.4), NewtonPolicy(max_iter=1))


@pytest.mark.parametrize("damping", ["monotonicity", "residual", "none"])
def test_damping_modes_converge_small_step(dev, damping):
    s, u0 = dev
    s.asm.V["D"] = 0.05 / s.asm.scaling.U_T
    assert newton_solve(s.asm, u0, NewtonPolicy(damping=damping)).converged


def test_monotonicity_damping_on_bias_jump(dev):
    s, u0 = dev
    s.asm.V["G"] = 0.3 / s.asm.scaling.U_T
    u = newton_solve(s.asm, u0).u
    s.asm.V["D"] = 0.3 / s.asm.scaling.U_T
    assert newton_solve(s.asm, u, NewtonPolicy(damping="monotonicity")).converged


def test_spy_helpers_and_conservation():
    A = sp.random_array((50, 50), density=0.05, rng=1) + sp.eye_array(50)
    p = rcm_permutation(A)
    assert sorted(p.tolist()) == list(range(50))
    assert bandwidth(sp.eye_array(5)) == 0
    assert conservation_error({"S": -1.0, "D": 1.0 + 1e-12, "G": 0.0}) == pytest.approx(1e-12, rel=1e-3)
