"""Step 13: 3D kernels, y-extrusion, triangulated sheets, surface Delaunay checks, T-8 MMS, T-7 equivalence,
3D probe / footprints / offset sheets, FGMRES in 3D."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.devtools.steps import step13_threeD as S
from graphen_dd.meshmodel.builtin import Layer, extrude_y, layered_mesh_2d
from graphen_dd.meshmodel.kernels3d import (assemble_stiffness, delaunay_flip, mixed_areas, tet_gradients,
                                            triangle_geometry)
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.meshmodel.surfaces import cylinder, icosphere, rectangle_grid

pytestmark = [pytest.mark.step13, pytest.mark.threeD]


def _cube_mesh():
    m2 = layered_mesh_2d(np.linspace(0, 1, 4), [Layer("a", "SiO2", 0.5, 3), Layer("b", "HfO2", 0.5, 3)], 0)
    return extrude_y(m2, np.linspace(0, 1, 4))


def test_tet_gradients_and_patch_test():
    m = _cube_mesh()
    V, G = tet_gradients(m.X, m.cells)
    assert V.min() > 0 and V.sum() == pytest.approx(1.0, rel=1e-13)
    assert np.allclose(G.sum(axis=1), 0.0, atol=1e-12)
    K = assemble_stiffness(m.X, m.cells, np.full(m.n_cells, 2.0))
    lin = 3.0 * m.X[:, 0] - 2.0 * m.X[:, 1] + m.X[:, 2]               # linear field: K u = 0 at interior vertices
    r = K @ lin
    bnd = np.unique(m.boundary_facets)
    inner = np.setdiff1d(np.arange(m.n_vertices), bnd)
    assert np.max(np.abs(r[inner])) < 1e-12
    assert abs((K @ np.ones(m.n_vertices)).max()) < 1e-12


def test_extrusion_conforming():
    m = _cube_mesh()
    F = np.sort(np.concatenate([m.cells[:, [0, 1, 2]], m.cells[:, [0, 1, 3]], m.cells[:, [0, 2, 3]],
                                m.cells[:, [1, 2, 3]]]), axis=1)
    u, cnt = np.unique(F, axis=0, return_counts=True)
    assert set(np.unique(cnt)) <= {1, 2}
    assert len(np.unique(np.sort(m.boundary_facets, axis=1), axis=0)) == int(np.sum(cnt == 1))
    gamma = {tuple(r) for r in np.sort(m.interface_facets, axis=1).tolist()}
    assert gamma <= {tuple(r) for r in u.tolist()}


def test_rectangle_measures():
    X, F = rectangle_grid(4.0, 2.0, 4, 2)
    g = SheetGraph.from_triangulation(X, F, renumber=False)
    assert g.area.sum() == pytest.approx(8.0)
    assert sorted(set(np.round(g.T, 12))) == [0.0, 0.5, 1.0]
    assert g.line_weights(g.boundary_line("min")).sum() == pytest.approx(2.0)
    assert g.bweight.sum() == pytest.approx(12.0)


def test_measure_checks():
    m = S.measures_check()
    assert max(m["rect_area_err"], m["rect_T_err"], m["equilateral_T_err"], m["equilateral_area_err"]) < 1e-12
    assert m["sphere_area_sum_err"] < 1e-13


def test_mixed_areas_obtuse():
    X = np.array([[0, 0, 0], [4, 0, 0], [2, 0.5, 0]], float)                 # obtuse at vertex 2
    a = mixed_areas(X, np.array([[0, 1, 2]]))
    A, _, _ = triangle_geometry(X, np.array([[0, 1, 2]]))
    assert a[2] == pytest.approx(0.5 * A[0]) and a[0] == pytest.approx(0.25 * A[0]) and a.sum() == pytest.approx(A[0])


def test_negative_T_and_flip():
    g0, g1, nflip = S.flip_case()
    assert len(g0.check()["negative_T_edges"]) > 0 and nflip > 0
    assert g1.check()["negative_T_edges"] == [] and g1.area.sum() == pytest.approx(100.0)
    X = g1.X
    _, n, _ = triangle_geometry(X, g1.tris)
    assert np.all(n[:, 2] > 0)                                              # orientation preserved


def test_sphere_normals_and_rcm():
    X, F = icosphere(3.0, 2)
    g = SheetGraph.from_triangulation(X, F, up=X / 3.0)
    assert np.all(np.sum(g.normal * g.X, axis=1) > 0)
    k, l = g.edges.T
    assert np.max(np.abs(k - l)) < g.n_vertices / 3                         # banded after RCM
    assert g.bverts.size == 0


def test_t8_orders():
    assert S.order(S.mms_sphere((1, 2, 3, 4))) > 1.9
    assert S.order(S.mms_cylinder((16, 32, 64))) > 1.9


def test_cylinder_resistor():
    I3, I2p, ok = S.cylinder_resistor(16, 20)
    assert ok and abs(I3 / I2p - 1) < 1e-10


def test_t7_equivalence_planar():
    r = S.t7_case(0.0, VG=(0.5,))
    assert abs(r["3d"][0] / r["2d"][0] - 1) < 0.01
    assert r["cons_3d"] < 1e-10 and r["y_variation_gamma_mV"] < 1.0


@pytest.mark.slow
def test_t7_equivalence_curved():
    r = S.t7_case(40.0, VG=(0.0, 1.0))
    assert np.max(np.abs(r["3d"] / r["2d"] - 1)) < 0.02


def test_probe_footprint_offset_3d():
    pc = S.probe3d_checks()
    assert max(abs(pc["wse2"]), abs(pc["hfo2"]), abs(pc["gate"]), abs(pc["tos"]), abs(pc["oblique_y"])) < 0.05
    assert pc["tos_under_gate"] == 0
    assert max(pc["curved_hfo2"], pc["curved_gate"]) < 0.05
    assert max(abs(pc["footprint_area"]), abs(pc["footprint_in_sheet"]), abs(pc["tos_area"])) < 1e-9


def test_fgmres_3d_small():
    r = S.fgmres_3d(1)
    assert r["rs_converged"] and r["rs"] <= 20


def test_cylinder_mesh_area():
    X, F = cylinder(2.0, 3.0, 64, 10)
    g = SheetGraph.from_triangulation(X, F)
    assert g.area.sum() == pytest.approx(64 * 2 * 2.0 * math.sin(math.pi / 64) * 3.0, rel=1e-12)
    ring = 64 * 2 * 2.0 * math.sin(math.pi / 64)
    assert g.line_weights(g.boundary_line("min", axis=1)).sum() == pytest.approx(ring, rel=1e-12)


def test_delaunay_flip_noop_on_delaunay_mesh():
    X, F = rectangle_grid(3.0, 3.0, 3, 3)
    F2, n = delaunay_flip(X, F)
    assert n == 0 and np.array_equal(F2, F)


def test_vertex_normals_mixed_winding():
    """Regression (step 21): triangles of an extruded polyline whose 2D vertex numbering is not monotone in x have
    alternating windings; the normals must be oriented per triangle before the area-weighted accumulation."""
    import numpy as np
    from graphen_dd.meshmodel import kernels3d as k3

    x = np.array([0.0, 2.0, 1.0, 3.0])                     # 2D ids not ordered along x -> mixed windings
    z = 0.1 * np.sin(x)
    order = np.argsort(x)
    edges = np.sort(np.stack([order[:-1], order[1:]], 1), axis=1)
    N2 = x.size
    X = np.concatenate([np.column_stack([x, np.full(N2, y), z]) for y in (0.0, 1.0)])
    tris = np.concatenate([np.stack([edges[:, 0], edges[:, 1], edges[:, 1] + N2], 1),
                           np.stack([edges[:, 0], edges[:, 1] + N2, edges[:, 0] + N2], 1)])
    n = k3.vertex_normals(X, tris, np.array([0.0, 0.0, 1.0]))
    t = np.cos(x)                                          # exact: normal of z = 0.1 sin x is (-0.1 cos x, 0, 1)
    exact = np.column_stack([-0.1 * t, np.zeros(N2), np.ones(N2)])
    exact /= np.linalg.norm(exact, axis=1)[:, None]
    assert np.all(np.linalg.norm(n, axis=1) > 0.999)
    assert np.max(np.abs(n[:N2] - exact)) < 0.03          # discrete (area-weighted) vs exact normal


def test_line_weights_interior_line():
    """Regression (step 21): an interior contact line of a 3D/2D sheet (top-contact footprint edge) has the dual
    length W along y, like a sheet-end line."""
    import numpy as np
    from graphen_dd.meshmodel.builtin import extrude_y
    from graphen_dd.meshmodel.sheet import SheetGraph
    from graphen_dd.devtools.cases import gated_sheet, graphene

    s2 = gated_sheet(graphene("S1"), h_x=10.0, n_ox=2)
    m3 = extrude_y(s2.mesh, np.linspace(0.0, 40.0, 5))
    g = SheetGraph.from_mesh_interface(m3)
    xs = np.unique(np.round(g.X[:, 0], 9))
    for xl in (xs[0], xs[len(xs) // 2], xs[-1]):
        v = np.nonzero(np.abs(g.X[:, 0] - xl) < 1e-9)[0]
        assert np.isclose(g.line_weights(v).sum(), 40.0)
