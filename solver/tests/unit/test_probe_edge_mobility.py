"""Step 08: normal-distance environment probe (T-14), split edge mobility in the coupled problem, D1-CAL (T-4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.core.assembler import CoupledAssembler
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.devtools import d1cal as D
from graphen_dd.devtools.cases import gated_sheet, graphene
from graphen_dd.devtools.steps.step08_probe_d1cal import d2_like_probe
from graphen_dd.meshmodel.builtin import Layer, layered_mesh_2d
from graphen_dd.meshmodel.probe import EnvironmentProbe, scattering_environment
from graphen_dd.physics.mobility import SplitEdgeMobility
from graphen_dd.physics.recombination import FermiLevelRelaxation
from graphen_dd.physics.split_mobility import SheetTransport

pytestmark = [pytest.mark.step08, pytest.mark.physics]
TOL = 0.05            # nm, T-14


def _d2_like():
    return d2_like_probe()


def test_T14_planar_d2_stack_under_gate():
    mesh, pr = _d2_like()
    r = pr.probe([200.0, 0.0], [0.0, 1.0])
    mats = [(l.material, l.entry, l.thickness) for l in r.above.layers]
    assert [m for m, _, _ in mats] == ["WSe2", "HfO2"]
    assert mats[0][1] == pytest.approx(0.0, abs=TOL) and mats[0][2] == pytest.approx(2.0, abs=TOL)
    assert mats[1][1] == pytest.approx(2.0, abs=TOL) and mats[1][2] == pytest.approx(9.22, abs=TOL)
    assert r.above.electrode[0] == "G" and r.above.electrode[1] == pytest.approx(11.22, abs=TOL)
    assert r.above.interfaces == []
    assert r.below.layers[0].material == "hBN" and r.below.electrode is None      # 20 nm hBN > d_max
    env = scattering_environment(r)
    from graphen_dd.physics.materials import dielectric
    kap = [math.sqrt(dielectric(m).eps_normal * dielectric(m).eps_inplane) for m in ("WSe2", "hBN")]
    assert env.kappa_env == pytest.approx(0.5 * sum(kap), rel=1e-12)
    assert sorted(np.round(env.imp_distance * 1e9, 2).tolist()) == [0.0, 2.0]       # hBN at 0, HfO2-on-WSe2 at 2


def test_T14_planar_d2_tos_over_access_only():
    mesh, pr = _d2_like()
    r = pr.probe([50.0, 0.0], [0.0, 1.0])
    assert [n for n, _ in r.above.interfaces] == ["gamma_TOS"]
    assert r.above.interfaces[0][1] == pytest.approx(2.0, abs=TOL)
    assert r.above.electrode is None
    env = scattering_environment(r)
    from graphen_dd.physics.materials import load_database
    tos = load_database()["impurity_planes"]["TOS"]["density_cm2"] * 1e4
    k = np.argmin(np.abs(env.imp_distance - 2e-9))
    assert env.imp_density[k] == pytest.approx(tos)


def test_T14_oblique_ray_distances():
    """A tilted normal (curved-Gamma proxy) sees each layer stretched by 1/cos(theta)."""
    mesh, pr = _d2_like()
    th = math.radians(30.0)
    r = pr.probe([200.0, 0.0], [math.sin(th), math.cos(th)])
    lay = r.above.layers
    assert lay[0].thickness == pytest.approx(2.0 / math.cos(th), abs=TOL)
    assert lay[1].entry == pytest.approx(2.0 / math.cos(th), abs=TOL)
    assert r.above.electrode[1] == pytest.approx(11.22 / math.cos(th), abs=TOL)


def test_T14_d3_alox_at_zero():
    x = np.linspace(0.0, 200.0, 41)
    layers = [Layer("sub", "SiO2", 30.0, 8, 3.0), Layer("alox", "Al2O3", 3.0, 4), Layer("air", "vacuum", 20.0, 4, 2.0)]
    mesh = layered_mesh_2d(x, layers, gamma_below=0)
    pr = EnvironmentProbe(mesh, {"B": mesh.vertices_of_boundary("bottom")}, d_max=10.0)
    r = pr.probe([100.0, 0.0], [0.0, 1.0])
    assert r.above.layers[0].material == "Al2O3" and r.above.layers[0].entry == pytest.approx(0.0, abs=TOL)
    assert r.above.layers[0].thickness == pytest.approx(3.0, abs=TOL)
    env = scattering_environment(r)
    from graphen_dd.physics.materials import load_database
    db = load_database()["impurity_planes"]
    got = sorted(zip(np.round(env.imp_distance * 1e9, 3), env.imp_density))
    assert (0.0, db["AlOx_defective"]["density_cm2"] * 1e4) in got
    assert (0.0, db["SiO2_graphene"]["density_cm2"] * 1e4) in got


def test_probe_edges_orientation():
    s = gated_sheet(graphene("S1p"), h_x=50.0)
    m, g = s.mesh, s.sheet.graph
    pr = EnvironmentProbe(m, {"G": m.vertices_of_regions("gate"), "B": m.vertices_of_boundary("bottom")}, 10.0)
    res = pr.probe_edges(g)
    assert len(res) == g.n_edges
    assert all(r.normal @ (g.normal[k] + g.normal[l]) > 0 for r, (k, l) in zip(res, g.edges))


def test_split_edge_mobility_coupled_jacobian_fd():
    s = gated_sheet(graphene("S1p"), h_x=50.0)
    g, m = s.sheet.graph, s.mesh
    pr = EnvironmentProbe(m, {"G": m.vertices_of_regions("gate"), "B": m.vertices_of_boundary("bottom")}, 10.0)
    envs = [scattering_environment(r) for r in pr.probe_edges(g)]
    mob = SplitEdgeMobility(g, [SheetTransport.from_database("graphene")], envs, s.scaling, ballistic=True)
    assert len(mob.groups) >= 1
    sh = SheetDD(g, [graphene("S1p")], mob, s.sheet.contacts, s.scaling,
                 recombination=FermiLevelRelaxation(1e-12 / s.scaling.t0))
    a = CoupledAssembler(s.asm.K, sh, s.asm.electrodes, s.asm.V, scaling=s.scaling)
    rng = np.random.default_rng(1)
    Nw, Ng = m.n_vertices, g.n_vertices
    u = a.prepare(np.concatenate([rng.uniform(-3, 3, Nw), rng.uniform(-2, 2, 2 * Ng)]))
    J = a.residual_jacobian(u, eliminate=False)[1].toarray()
    cols = list(range(Nw, Nw + 2 * Ng)) + list(g.verts)
    err = 0.0
    for j in cols[::3]:
        e = np.zeros(u.size)
        e[j] = 1e-6
        fd = (a.residual_jacobian(u + e, False)[0] - a.residual_jacobian(u - e, False)[0]) / 2e-6
        err = max(err, np.max(np.abs(fd - J[:, j])) / np.max(np.abs(J)))
    assert err < 1e-7


def test_vsat_free_edges_use_low_field_mobility():
    """Masked edges (A-2106): field-independent low-field mobility, unmasked edges unchanged, Jacobian consistent."""
    s = gated_sheet(graphene("S1p"), h_x=50.0)
    g, m = s.sheet.graph, s.mesh
    pr = EnvironmentProbe(m, {"G": m.vertices_of_regions("gate"), "B": m.vertices_of_boundary("bottom")}, 10.0)
    envs = [scattering_environment(r) for r in pr.probe_edges(g)]
    tr = [SheetTransport.from_database("graphene")]
    mask = np.zeros(g.n_edges, bool)
    mask[:3] = True
    ref = SplitEdgeMobility(g, tr, envs, s.scaling)
    mob = SplitEdgeMobility(g, tr, envs, s.scaling, vsat_free=mask)
    dens = np.full(g.n_vertices, 1e12 * 1e4 / s.scaling.N0)
    dd = np.ones(g.n_vertices)
    phi_hi = np.linspace(0.0, 400.0, g.n_vertices)                # strong field: saturated on unmasked edges
    mu_ref, _ = ref._carrier(dens, dd, phi_hi, g, 1.0)
    mu_hi, dmu = mob._carrier(dens, dd, phi_hi, g, 1.0)
    mu_lo, _ = mob._carrier(dens, dd, np.zeros(g.n_vertices), g, 1.0)
    assert np.allclose(mu_hi[~mask], mu_ref[~mask]) and np.all(mu_ref[mask] < 0.9 * mu_lo[mask])
    assert np.allclose(mu_hi[mask], mu_lo[mask])                  # no field dependence on masked edges
    # only the density term remains: d mu / d phi_k,l (columns 2, 3) = - d mu / d psi_k,l (columns 0, 1)
    assert np.allclose(dmu[mask, 2:4], -dmu[mask, 0:2], rtol=0, atol=1e-14 * np.max(np.abs(dmu)))
    with pytest.raises(ValueError):
        SplitEdgeMobility(g, tr, envs, s.scaling, vsat_free=mask[:-1])


def test_d1cal_electrostatics():
    p = dict(D.D1CAL)
    assert D.eps_ox_eff(p) == pytest.approx(12.91, abs=0.01)
    assert D.access_density(p) / 1e16 == pytest.approx(3.2, abs=0.1)        # p ~ 3.2e12 cm^-2 at V_bg = -40 V
    assert D.access_mobility(p) == pytest.approx(2000.0, rel=0.01)


def test_d1cal_closed_form_vectorised():
    p = dict(D.D1CAL)
    V = np.array([0.3, 1.2, 2.7])
    Iv = D.closed_form_curve(p, -1.5, V)
    Is = np.array([D.closed_form_current(p, -1.5, v) for v in V])
    np.testing.assert_allclose(Iv, Is, rtol=1e-9)


def test_fig4a_data_loaded():
    d = D.load_fig4a("data")
    assert tuple(d) == D.VGS_FIG4A
    assert d[-3.0][1][-1] == pytest.approx(1.071, abs=0.005)


@pytest.mark.slow
def test_T4_dd_channel_vs_closed_form():
    """Identical physics (lumped R_s, Caughey-Thomas, v_sat(n)): DD within 2 % of the closed form away from the
    drain-end Dirac crossing (V_gs-top = 0 curve beyond V_sd ~ 2 V is ambipolar; reported, not tested)."""
    p = dict(D.D1CAL)
    p.update(D.D1CAL_FIT, tau_r_s=1e-15)
    V = np.array([0.5, 1.0, 2.0])
    for vg in (0.0, -3.0):
        I = D.dd_output_curve(p, vg, V, "channel")
        Ic = D.closed_form_curve(p, vg, V)
        assert np.max(np.abs(I / Ic - 1.0)) < 0.02
