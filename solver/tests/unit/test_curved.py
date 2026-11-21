"""Step 11: curved Gamma (profiles, exact offsets, validity), rotated tensors, T-5, T-6, local C_ox, curved probe."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.devtools.steps import step11_curved as S
from graphen_dd.meshmodel.builtin import Layer, RegionOverride, layered_mesh_2d
from graphen_dd.meshmodel.curved import (ArcTrain, CurvatureError, Flat, ProfileSum, Sin2Bend, annulus_mesh,
                                         coaxial_cox_ratio, curved_layered_mesh_2d)
from graphen_dd.meshmodel.kernels2d import triangle_gradients
from graphen_dd.meshmodel.orientation import cell_permittivity
from graphen_dd.meshmodel.sheet import SheetGraph

pytestmark = [pytest.mark.step11, pytest.mark.core]

LAYERS = [Layer("substrate", "SiO2", 300.0, 24, 30.0), Layer("oxide", "HfO2", 17.6, 6),
          Layer("air", "vacuum", 120.0, 8, 4.0)]


@pytest.mark.parametrize("L, R_tab", sorted(S.TABLE_38.items()))
def test_rmin_table(L, R_tab):
    rep = Sin2Bend(40.0, L, 100.0).geometry_report(0.0, L + 200.0)
    assert rep["R_min"] == pytest.approx(L ** 2 / (2 * math.pi ** 2 * 40.0), rel=1e-9)   # z' = 0 at max |z''|
    assert abs(rep["R_min"] - R_tab) < 0.6


def test_profile_derivatives_fd():
    for p in (Sin2Bend(30.0, 200.0, 50.0), ArcTrain(60.0, math.radians(40.0), 2, 30.0),
              ProfileSum(Sin2Bend(20.0, 250.0, 0.0), Sin2Bend(-15.0, 250.0, 250.0))):
        bp = np.asarray(p.breakpoints)
        x = np.linspace(1.0, 480.0, 997)
        x = x[np.min(np.abs(x[:, None] - bp[None, :]), axis=1) > 1e-3] if bp.size else x
        h = 1e-5
        assert np.max(np.abs((p.z(x + h) - p.z(x - h)) / (2 * h) - p.dz(x))) < 1e-6
        assert np.max(np.abs((p.dz(x + h) - p.dz(x - h)) / (2 * h) - p.d2z(x))) < 1e-5


def test_arc_train_geometry():
    at = ArcTrain(50.0, math.radians(50.0), 2, 60.0)
    bp = np.asarray(at.breakpoints)
    assert np.max(np.abs(at.z(bp + 1e-9) - at.z(bp - 1e-9))) < 1e-6          # continuous
    assert np.max(np.abs(at.dz(bp[1:-1] + 1e-9) - at.dz(bp[1:-1] - 1e-9))) < 1e-6   # tangent-continuous
    x = np.linspace(at.x0 + 0.1, at.x1 - 0.1, 501)
    x = x[np.min(np.abs(x[:, None] - bp[None, :]), axis=1) > 1e-3]
    assert np.allclose(np.abs(at.curvature(x)), 1.0 / 50.0, rtol=1e-9)
    assert at.z(np.array([at.hills[0]]))[0] == pytest.approx(2 * 50.0 * (1 - math.cos(math.radians(50.0))), rel=1e-12)
    assert at.z(np.array([at.x1]))[0] == pytest.approx(0.0, abs=1e-12)
    a, b = at.arcs[1][0], at.arcs[1][1]                                          # one hill arc: length 2 R theta0
    assert at.arc_length(np.array([a, b]))[1] == pytest.approx(2 * 50.0 * math.radians(50.0), rel=1e-12)


def test_arc_length_inverse():
    p = Sin2Bend(40.0, 250.0, 100.0)
    s = np.linspace(0.0, 300.0, 31)
    x = p.x_of_arc_length(s, 50.0)
    assert np.max(np.abs(p.arc_length(np.concatenate([[50.0], x]), 50.0)[1:] - s)) < 1e-11


def test_flat_mapping_is_identity():
    x = np.linspace(0, 300, 61)
    ov = [RegionOverride("gate", "metal", (100, 200), (17.6, 60.0))]
    m0 = layered_mesh_2d(x, LAYERS, 0, overrides=ov)
    m1 = curved_layered_mesh_2d(x, LAYERS, 0, Flat(), overrides=ov)
    assert np.array_equal(m0.X, m1.X) and np.array_equal(m0.cell_region, m1.cell_region)
    assert np.allclose(m1.cell_normal, [0.0, 1.0])


def test_exact_offset_rows_and_normals():
    x = np.linspace(0, 500, 201)
    p = Sin2Bend(40.0, 250.0, 125.0)
    m = curved_layered_mesh_2d(x, LAYERS, 0, p)
    st = m.tags["structured"]
    nx, jg = st["nx"], st["j_gamma"]
    for j in range(jg, jg + 7):
        d = st["z"][j]
        assert np.max(np.abs(m.X[j * nx:(j + 1) * nx] - p.offset(x, np.full(nx, d)))) < 1e-10
    # shell cells: layer normal = analytic Gamma normal at the logical centroid; every triangle positive
    cen = m.X_ref[m.cells].mean(axis=1)
    sh = (cen[:, 1] > 0) & (cen[:, 1] < 17.6)
    assert np.max(np.abs(m.cell_normal[sh] - p.normal(cen[sh, 0]))) < 1e-14
    A, _ = triangle_gradients(m.X, m.cells)
    assert A.min() > 0
    # bottom and top rows stay flat, sides vertical
    assert np.allclose(m.X[m.vertices_of_boundary("bottom"), 1], -300.0)
    assert np.allclose(m.X[m.vertices_of_boundary("top"), 1], 137.6)
    assert np.allclose(m.X[m.vertices_of_boundary("left"), 0], 0.0)


def test_curvature_rejections():
    x = np.linspace(0, 400, 81)
    with pytest.raises(CurvatureError):
        curved_layered_mesh_2d(x, LAYERS, 0, Sin2Bend(40.0, 150.0, 100.0))       # R_min = 28 nm
    with pytest.raises(CurvatureError):                                          # slope 70 deg > 60 deg
        curved_layered_mesh_2d(x, LAYERS, 0, ArcTrain(60.0, math.radians(70.0), 1, 100.0))
    with pytest.raises(ValueError):                                              # not flat at the boundary
        curved_layered_mesh_2d(x, LAYERS, 0, Sin2Bend(10.0, 500.0, 200.0))


def test_orientation_uses_exported_normals():
    x = np.linspace(0, 500, 101)
    p = Sin2Bend(40.0, 250.0, 125.0)
    layers = [Layer("substrate", "SiO2", 300.0, 24, 30.0), Layer("oxide", "hBN", 17.6, 6)]
    m = curved_layered_mesh_2d(x, layers, 0, p)
    eps = cell_permittivity(m)
    sel = m.cell_materials() == "hBN"
    nrm = m.cell_normal[sel]
    assert np.allclose(np.einsum("mab,ma,mb->m", eps[sel], nrm, nrm), 3.76)
    tang = np.stack([nrm[:, 1], -nrm[:, 0]], 1)
    assert np.allclose(np.einsum("mab,ma,mb->m", eps[sel], tang, tang), 6.9)


def test_sheet_graph_per_vertex_up():
    th = np.linspace(math.pi, 0.0, 41)
    X = np.stack([np.cos(th), np.sin(th)], 1) * 10.0
    g = SheetGraph.from_polyline(X, up=X / 10.0)
    assert np.all(np.sum(g.normal * X, axis=1) > 0)                              # outward everywhere
    assert g.area.sum() == pytest.approx(g.h.sum())


def test_annulus_mesh_measures():
    r = np.linspace(20.0, 100.0, 9)
    m = annulus_mesh(r, 256)
    A, _ = triangle_gradients(m.X, m.cells)
    poly = 0.5 * 256 * math.sin(2 * math.pi / 256)
    assert A.sum() == pytest.approx(poly * (100.0 ** 2 - 20.0 ** 2), rel=1e-12)
    assert A.min() > 0
    assert np.allclose(np.linalg.norm(m.cell_normal, axis=1), 1.0)
    h = annulus_mesh(r, 64, (0.0, math.pi), interfaces=(("gamma", 60.0),))
    assert h.interface_polyline("gamma").size == 65


@pytest.mark.parametrize("kind", ["ripple", "arc"])
def test_t5_curved_resistor(kind):
    Ic, Is, Ia = S.t5_case(kind, 0.5, "lumped", 0.3)
    assert abs(Ic / Is - 1) < 1e-12
    assert abs(Ic / Ia - 1) < 5e-6                                               # O((h/R)^2) at h = 0.5 nm


def test_t6_charged_circle():
    r = [S.t6_case(n) for n in (4, 8)]
    assert all(x["converged"] for x in r)
    order = math.log(r[0]["err_inf"] / r[1]["err_inf"]) / math.log(r[0]["h"] / r[1]["h"])
    assert order > 1.9
    assert max(abs(r[1]["dQa"]), abs(r[1]["dQb"])) < 5e-3


def test_coaxial_anisotropic_capacitor():
    assert abs(S.coax_capacitance(32, 256)) < 1e-3
    assert abs(S.coax_capacitance(32, 256, "SiO2")) < 1e-3
    assert S.coax_capacitance(16, 128, "hBN", "fixed_x") > 0.3                   # wrong orientation is visible


def test_local_cox_hill_valley():
    at = S.arc_train()
    _, g, C = S.shell_cox(at, at.x1 + 60.0, h_x=1.0, n_ox=8)
    x = g.X[:, 0]
    hill = C[int(np.argmin(np.abs(x - at.hills[0])))]
    val = C[int(np.argmin(np.abs(x - at.valleys[0])))]
    assert hill == pytest.approx(coaxial_cox_ratio(50.0, 17.6, "hill"), rel=0.02)
    assert val == pytest.approx(coaxial_cox_ratio(50.0, 17.6, "valley"), rel=0.02)
    assert C[5] == pytest.approx(1.0, rel=1e-3)                                  # flat part: planar eps/t


def test_t14_curved_probe():
    dt, de, n, _ = S.probe_curved()
    assert n > 30
    assert dt < 0.05 and de < 0.05
