"""Step 04: P1 Poisson, tensor permittivity, MOS capacitor (T-1), tilted slab (T-13), Gauss law, Robin gap."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.constants import EPS0
from graphen_dd.core.assembler import EquilibriumPoisson
from graphen_dd.devtools.cases import analytic_moscap_cgg, gated_sheet, graphene, mos_capacitor
from graphen_dd.devtools.steps.step04_poisson_moscap import _patch_test, _tilted_slab
from graphen_dd.nonlinear.newton import newton_solve

pytestmark = [pytest.mark.step04, pytest.mark.core]


def test_patch_test():
    assert _patch_test(np.random.default_rng(0)) < 1e-12


@pytest.mark.parametrize("theta", [0.0, 27.0, 90.0])
def test_T13_tilted_slab(theta):
    cn, ca = _tilted_slab(theta)
    assert cn == pytest.approx(ca, rel=1e-3)


def _cgg(struct, V):
    eq = EquilibriumPoisson(struct.asm, 0.0)
    qs = struct.scaling.poisson_row_scale(2) / (100.0 * struct.scaling.L0)
    psi = np.zeros(struct.mesh.n_vertices)
    out = []
    for v in V:
        q = []
        for d in (1e-3, -1e-3):
            struct.asm.V["G"] = (v + d) / struct.scaling.U_T
            r = newton_solve(eq, psi)
            assert r.converged
            psi = r.u
            q.append(eq.electrode_charges(psi)["G"] * qs)
        out.append((q[0] - q[1]) / 2e-3)
    return np.array(out)


@pytest.mark.parametrize("model,gate", [("S1", "dirichlet"), ("S1p", "dirichlet"), ("S1", "robin")])
def test_T1_mos_capacitor(model, gate):
    V = np.array([-1.0, -0.2, 0.0, 0.1, 0.6])
    mat = graphene(model)
    num = _cgg(mos_capacitor(mat, gate=gate), V)
    ana = analytic_moscap_cgg(mat, V, C_gap=2.9e-2 if gate == "robin" else None)[:, 2]
    np.testing.assert_allclose(num, ana, rtol=5e-3)
    assert np.max(np.abs(num / ana - 1)) < 1e-4                  # actual agreement (FD-limited)


def test_cq_min_from_cgg():
    c = _cgg(mos_capacitor(graphene("S1")), np.array([0.0]))[0]
    Cox, Cb = 3.9 * EPS0 / 4.3e-9, 3.9 * EPS0 / 300e-9
    cq = 1.0 / (1.0 / c - 1.0 / Cox) - Cb
    assert cq * 100 == pytest.approx(0.844, rel=5e-3)


@pytest.mark.parametrize("which", ["mos", "gated"])
def test_gauss_law(which):
    s = mos_capacitor(graphene("S1p")) if which == "mos" else gated_sheet(graphene("S1p"), h_x=10.0)
    eq = EquilibriumPoisson(s.asm, 0.0)
    s.asm.V["G"] = 0.8 / s.scaling.U_T
    s.asm.V["B"] = -0.3 / s.scaling.U_T
    r = newton_solve(eq, np.zeros(s.mesh.n_vertices))
    assert r.converged
    q = s.asm.terminal_quantities(eq.full_state(r.u))
    assert abs(q["charge"]["G"] + q["charge"]["B"] + q["sheet_charge"]) < 1e-12 * abs(q["charge"]["G"])


def test_work_function_shifts_cnp():
    """A gate work function Phi_m = Phi0 + 0.2 eV moves the CNP to V_G = +0.2 V (minimum of C_gg)."""
    from graphen_dd.constants import Q_E
    from graphen_dd.core.poisson import Electrode
    s = mos_capacitor(graphene("S1"))
    gate = s.asm.electrodes[1]
    s.asm.electrodes[1] = Electrode("G", gate.vertices, gate.work_function + 0.2 * Q_E)
    s.asm._dir_psi[1] = (s.asm.electrodes[1], s.asm._dir_psi[1][1])
    V = np.linspace(0.1, 0.3, 21)
    c = _cgg(s, V)
    assert V[np.argmin(c)] == pytest.approx(0.2, abs=0.011)
