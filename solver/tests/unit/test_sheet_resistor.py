"""Step 03: sheet-only transport on a graphene resistor (TDD 13.2 step 3 acceptance criteria)."""

from __future__ import annotations

import numpy as np
import pytest

from graphen_dd.constants import PHI0_EV, Q_E
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.core.sheet_problem import SheetOnlyProblem
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve
from graphen_dd.physics.contacts import EdgeContact
from graphen_dd.physics.dos import DiracDOS
from graphen_dd.physics.mobility import ConstantMobility
from graphen_dd.physics.sheet_material import SheetMaterial
from graphen_dd.physics.statistics import SheetStatistics

pytestmark = [pytest.mark.step03, pytest.mark.core]
SC = Scaling()
L = 1000.0
MU = 1000e-4 / SC.mu0


@pytest.fixture(scope="module")
def graphene():
    return SheetMaterial("graphene", SheetStatistics(DiracDOS()), PHI0_EV * Q_E)


def resistor(mat, Nv, kind="ideal", RCW=0.0, mu=MU):
    g = SheetGraph.from_polyline(np.stack([np.linspace(0, L, Nv), np.zeros(Nv)], axis=1))
    return SheetDD(g, [mat], ConstantMobility(mu, mu),
                   [EdgeContact("S", (0,), kind, RCW), EdgeContact("D", (Nv - 1,), kind, RCW)], SC)


@pytest.mark.parametrize("kind,RCW", [("ideal", 0.0), ("lumped", 5e-4)])
def test_ohms_law_degenerate(graphene, kind, RCW):
    Nv = 101
    sh = resistor(graphene, Nv, kind, RCW)
    nh = graphene.stats.n.N_ref / SC.N0 * float(graphene.stats.n.F(5.0))
    ph = graphene.stats.p.N_ref / SC.N0 * float(graphene.stats.p.F(-5.0))
    V = 0.1 / SC.U_T
    RC = SC.g_line0 * RCW
    J = V / (L / (MU * (nh + ph)) + 2 * RC)
    phi = np.linspace(J * RC, V - J * RC, Nv)
    pr = SheetOnlyProblem(sh, phi + 5.0, {"S": 0.0, "D": V})
    u0 = pr.initial_guess() + 0.5 * np.random.default_rng(0).normal(size=2 * Nv)
    r = newton_solve(pr, u0)
    assert r.converged
    I = pr.terminal_currents(r.u)
    assert I["D"] == pytest.approx(J, rel=1e-8)
    assert abs(I["S"] + I["D"]) <= 1e-12 * abs(I["D"])
    # physical value: I = V / (L/(e (n mu_n + p mu_p) W) + 2 R_C)
    sig = Q_E * (nh + ph) * SC.N0 * MU * SC.mu0
    I_phys = 0.1 / ((L * 1e-9) / sig + 2 * RCW)          # per unit width [A/m]
    assert I["D"] * SC.J0 == pytest.approx(I_phys, rel=1e-8)


def test_second_order_convergence(graphene):
    def current(Nv):
        sh = resistor(graphene, Nv, mu=1.0)
        x = sh.graph.s
        pr = SheetOnlyProblem(sh, 1.0 + 6.0 * x / L + 2.0 * np.sin(np.pi * x / L), {"S": 0.0, "D": 3.0})
        r = newton_solve(pr, pr.initial_guess())
        assert r.converged
        return pr.terminal_currents(r.u)["D"]

    ref = current(10241)
    Ns = np.array([41, 81, 161, 321])
    err = np.array([abs(current(N) - ref) / ref for N in Ns])
    slope = np.polyfit(np.log(L / (Ns - 1)), np.log(err), 1)[0]
    assert slope == pytest.approx(2.0, abs=0.1)


@pytest.mark.parametrize("kind,RCW", [("ideal", 0.0), ("lumped", 5e-4)])
def test_jacobian_fd(graphene, kind, RCW):
    Nv = 15
    sh = resistor(graphene, Nv, kind, RCW)
    pr = SheetOnlyProblem(sh, 3.0 + 4.0 * np.sin(np.linspace(0, 3, Nv)), {"S": 0.3, "D": 2.0})
    rng = np.random.default_rng(5)
    for _ in range(3):
        u = rng.uniform(-3, 3, 2 * Nv)
        F, J = pr.residual_jacobian(u)
        Ja = J.toarray()
        Jfd = np.zeros_like(Ja)
        for j in range(u.size):
            e = np.zeros_like(u)
            e[j] = 1e-6
            Jfd[:, j] = (pr.residual_jacobian(u + e, False)[0] - pr.residual_jacobian(u - e, False)[0]) / 2e-6
        assert np.max(np.abs(Ja - Jfd)) <= 1e-7 * np.max(np.abs(Ja))


def test_pattern_tridiagonal(graphene):
    Nv = 21
    pr = SheetOnlyProblem(resistor(graphene, Nv), np.full(Nv, 5.0), {"S": 0.0, "D": 1.0})
    assert pr.pattern.nnz == 8 * Nv - 4
    A = pr.pattern.boolean().toarray()
    for blk in (A[:Nv, :Nv], A[Nv:, Nv:]):
        r, c = np.nonzero(blk)
        assert np.max(np.abs(r - c)) == 1
    np.testing.assert_array_equal(A[:Nv, Nv:], np.eye(Nv))


def test_bias_ramp_and_quadratic_tail(graphene):
    Nv = 201
    pr = SheetOnlyProblem(resistor(graphene, Nv), np.full(Nv, 5.0), {"S": 0.0, "D": 0.0})
    u = pr.initial_guess()
    for V in (0.1, 0.2, 0.3, 0.4, 0.5):
        pr.V["D"] = V / SC.U_T
        r = newton_solve(pr, u, NewtonPolicy(tol_residual=1e-13))
        assert r.converged and r.iterations <= 12
        u = r.u
    nF = np.array([h["norm_F"] for h in r.history])
    nF = nF[nF > 1e-11]
    q = np.log(nF[-1] / nF[-2]) / np.log(nF[-2] / nF[-3])
    assert q == pytest.approx(2.0, abs=0.5)
    # discrete current conservation along the sheet
    pr.residual_jacobian(u, False)
    Jt = pr.last_eval.Fn_e + pr.last_eval.Fp_e
    assert np.max(np.abs(Jt - Jt.mean())) <= 1e-10 * abs(Jt.mean())


def test_lumped_contact_rejects_zero_resistance():
    with pytest.raises(ValueError):
        EdgeContact("S", (0,), "lumped", 0.0)
