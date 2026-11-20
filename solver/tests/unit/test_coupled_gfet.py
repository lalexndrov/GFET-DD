"""Step 05: coupled Poisson + sheet DD on planar GFETs (TDD 13.2 step 5 acceptance criteria)."""

from __future__ import annotations

import numpy as np
import pytest

from graphen_dd.constants import Q_E
from graphen_dd.devtools.cases import (equilibrium_start, gated_sheet, gradual_channel_current, graphene,
                                       long_channel_gfet)
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.gummel import gummel
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve
from graphen_dd.nonlinear.permuted import PermutedProblem
from graphen_dd.post.currents import terminal_quantities

pytestmark = [pytest.mark.step05, pytest.mark.core]


def test_T3_equilibrium_zero_flux():
    rng = np.random.default_rng(11)
    s = gated_sheet(graphene("S1p"), h_x=25.0, gate_wf=4.73 * Q_E, back_wf=4.31 * Q_E)
    s.asm.sigma_fixed = rng.uniform(-1.0, 1.0, s.sheet.graph.n_vertices)
    r = newton_solve(s.asm, equilibrium_start(s))
    assert r.converged
    s.asm.residual_jacobian(r.u, False)
    ev = s.asm.last["eval"]
    scale = np.max(s.sheet.graph.T) * float(np.max(ev.state.n + ev.state.p))
    assert np.max(np.abs(np.concatenate([ev.Fn_e, ev.Fp_e]))) < 1e-12 * scale


def test_long_channel_vs_gradual_channel():
    mat = graphene("S1")
    s = long_channel_gfet(mat, h_x=20.0)
    u = ramp(s.asm, equilibrium_start(s), {"D": 0.01}).u
    for vg in (-0.8, 0.0, 0.4, 1.0):
        u = ramp(s.asm, u, {"G": vg}).u
        I = terminal_quantities(s.asm, u)["current"]["D"]
        Ia = gradual_channel_current(mat, vg, 0.01) * 1e-6
        assert I == pytest.approx(Ia, rel=0.02)


def test_conservation_and_quadratic_tail_at_1V():
    s = gated_sheet(graphene("S1p"), h_x=10.0)
    u = ramp(s.asm, equilibrium_start(s), {"G": 0.5}).u
    rr = ramp(s.asm, u, {"D": 1.0})
    tq = terminal_quantities(s.asm, rr.u)
    assert abs(tq["current"]["S"] + tq["current"]["D"]) < 1e-8 * abs(tq["current"]["D"])
    assert tq["conservation"] < 1e-8
    # one more Newton solve from a perturbed state to observe the quadratic tail
    r = newton_solve(s.asm, rr.u + 0.1 * np.random.default_rng(0).normal(size=rr.u.size),
                     NewtonPolicy(tol_residual=1e-14))
    assert r.converged
    nF = np.array([h["norm_F"] for h in r.history])
    nF = nF[nF > 1e-11 * nF[0]]
    q = np.log(nF[-1] / nF[-2]) / np.log(nF[-2] / nF[-3])
    assert q == pytest.approx(2.0, abs=0.5)


def test_ordering_invariance_and_gummel():
    s = gated_sheet(graphene("S1p"), h_x=25.0)
    a = s.asm
    u0 = ramp(a, ramp(a, equilibrium_start(s), {"G": 0.3}).u, {"D": 0.1}).u
    a.V["D"] = 0.2 / a.scaling.U_T
    ref = newton_solve(a, u0)
    pp = PermutedProblem(a, a.dofmap.interleaved_permutation())
    rp = newton_solve(pp, pp.to_permuted(u0))
    assert ref.converged and rp.converged
    assert np.max(np.abs(pp.to_original(rp.u) - ref.u)) < 1e-10
    rg = newton_solve(a, gummel(a, u0, sweeps=3))
    assert rg.converged and np.max(np.abs(rg.u - ref.u)) < 1e-10


def test_terminal_charges_gauss_law_biased():
    s = gated_sheet(graphene("S1p"), h_x=25.0)
    u = ramp(s.asm, ramp(s.asm, equilibrium_start(s), {"G": 0.7}).u, {"D": 0.5}).u
    tq = terminal_quantities(s.asm, u)
    Q = tq["charge"]
    assert abs(Q["G"] + Q["B"] + tq["sheet_charge"]) < 1e-12 * abs(Q["G"])
