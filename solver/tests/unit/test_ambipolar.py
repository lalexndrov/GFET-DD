"""Step 06: recombination in the coupled problem, ambipolar regime (T-11), kink voltage, tau_r homotopy."""

from __future__ import annotations

import numpy as np
import pytest

from graphen_dd.core.scaling import Scaling
from graphen_dd.devtools.cases import (equilibrium_start, gated_sheet, gradual_channel_current, graphene,
                                       long_channel_gfet)
from graphen_dd.devtools.steps.step06_recombination import C_FACTOR, _kink, _zone
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.homotopy import geometric_schedule, homotopy
from graphen_dd.physics.recombination import FermiLevelRelaxation
from graphen_dd.post.currents import edge_currents, terminal_quantities

pytestmark = [pytest.mark.step06, pytest.mark.core]
SC = Scaling()


def _dev(tau, L=1000.0, h=10.0):
    return long_channel_gfet(graphene("S1"), L_g=L, h_x=h, recombination=FermiLevelRelaxation(tau / SC.t0))


def test_coupled_jacobian_fd_with_R1():
    s = gated_sheet(graphene("S1p"), h_x=50.0, recombination=FermiLevelRelaxation(1e-12 / SC.t0))
    a = s.asm
    rng = np.random.default_rng(3)
    Nw, Ng = s.mesh.n_vertices, s.sheet.graph.n_vertices
    u = a.prepare(np.concatenate([rng.uniform(-3, 3, Nw), rng.uniform(-2, 2, 2 * Ng)]))
    J = a.residual_jacobian(u, eliminate=False)[1].toarray()
    for j in range(Nw, Nw + 2 * Ng):                       # the phi columns (recombination couples n and p)
        e = np.zeros(u.size)
        e[j] = 1e-6
        fd = (a.residual_jacobian(u + e, False)[0] - a.residual_jacobian(u - e, False)[0]) / 2e-6
        assert np.max(np.abs(fd - J[:, j])) <= 1e-7 * np.max(np.abs(J))


def test_T11_single_fermi_level_limit():
    s = _dev(1e-15, L=3000.0, h=20.0)
    u = ramp(s.asm, equilibrium_start(s), {"G": 0.5}).u
    for vd in (0.4, 1.0):
        u = ramp(s.asm, u, {"D": vd}).u
        I = terminal_quantities(s.asm, u)["current"]["D"]
        Ia = gradual_channel_current(graphene("S1"), 0.5, vd, L_g_nm=3000.0) * 1e-6
        assert I == pytest.approx(Ia, rel=0.01)


def test_T11_continuity_and_zone_width():
    s = _dev(1e-12, h=5.0)
    u = ramp(s.asm, ramp(s.asm, equilibrium_start(s), {"G": 0.5}).u, {"D": 0.75}).u
    Je = edge_currents(s.asm, u)
    assert np.max(np.abs(Je["total"] - Je["total"].mean())) < 1e-6 * abs(Je["total"].mean())
    # current is carried by electrons at the source and by holes at the drain
    assert abs(Je["n"][0]) > 0.9 * abs(Je["total"][0]) and abs(Je["p"][-1]) > 0.9 * abs(Je["total"][-1])
    W, lam, Lr, E = _zone(s.asm, s, u, 1e-12)
    assert 0.5 <= W / (2 * lam) <= 2.0


def test_kink_voltage_single_fermi_level_limit():
    s = _dev(1e-15, h=20.0)
    a = s.asm
    VG = 0.6
    V = np.round(np.arange(0.02, 1.0, 0.02), 6)
    u = ramp(a, equilibrium_start(s), {"G": VG}).u
    I = []
    for vd in V:
        u = ramp(a, u, {"D": float(vd)}).u
        I.append(terminal_quantities(a, u)["current"]["D"])
    assert _kink(V, np.array(I)) == pytest.approx(VG * C_FACTOR, abs=0.05)


def test_tau_homotopy():
    s = _dev(1e-11, h=20.0)
    a = s.asm
    u = ramp(a, ramp(a, equilibrium_start(s), {"G": 0.6}).u, {"D": 1.0}).u
    rec = s.sheet.recombination[0]

    def set_tau(t):
        rec.tau = t / SC.t0
    u, log = homotopy(a, u, set_tau, geometric_schedule(1e-11, 1e-15, 10.0))
    assert all(r["converged"] for r in log)
