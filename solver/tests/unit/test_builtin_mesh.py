"""Step 04: built-in layered mesh, mesh model tags, orientation tensors, materials database."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.meshmodel.builtin import Layer, RegionOverride, layered_mesh_2d
from graphen_dd.meshmodel.kernels2d import lumped_vertex_areas, triangle_gradients
from graphen_dd.meshmodel.orientation import cell_permittivity, uniaxial_tensor
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.physics.materials import dielectric

pytestmark = [pytest.mark.step04, pytest.mark.core]


@pytest.fixture
def mesh():
    return layered_mesh_2d(np.linspace(0, 100, 11),
                           [Layer("sub", "SiO2", 300.0, 10, 20.0), Layer("ox", "HfO2", 17.64, 4),
                            Layer("air", "vacuum", 50.0, 5)], gamma_below=0,
                           overrides=[RegionOverride("gate", "metal", (30, 70), (17.64, 40.0))])


def test_rows_and_gamma(mesh):
    st = mesh.tags["structured"]
    z = np.asarray(st["z"])
    assert z[st["j_gamma"]] == 0.0
    assert z[0] == pytest.approx(-300.0) and z[-1] == pytest.approx(67.64)
    assert np.any(np.isclose(z, 17.64))                         # stack interface is a node row
    # grading: cells shrink towards Gamma below it
    dz = np.diff(z[: st["j_gamma"] + 1])
    assert np.all(np.diff(dz) < 0) and dz[0] / dz[-1] == pytest.approx(20.0)


def test_cells_positive_and_area(mesh):
    A, _ = triangle_gradients(mesh.X, mesh.cells)
    assert np.all(A > 0)
    assert A.sum() == pytest.approx(100.0 * (300.0 + 17.64 + 50.0))
    assert lumped_vertex_areas(mesh.X, mesh.cells).sum() == pytest.approx(A.sum())


def test_regions_tags_and_override(mesh):
    assert set(mesh.tags["cell_regions"].values()) == {"sub", "ox", "air", "gate"}
    assert mesh.material_of_region("gate") == "metal"
    v = mesh.vertices_of_regions("gate")
    assert np.all((mesh.X[v, 0] >= 30 - 1e-9) & (mesh.X[v, 0] <= 70 + 1e-9))
    assert mesh.vertices_of_boundary("bottom").size == 11


def test_gamma_polyline(mesh):
    g = SheetGraph.from_mesh_interface(mesh)
    assert g.n_vertices == 11 and g.n_global == mesh.n_vertices
    np.testing.assert_allclose(mesh.X[g.verts, 1], 0.0)
    assert np.all(np.diff(mesh.X[g.verts, 0]) > 0)


def test_partial_sheet():
    m = layered_mesh_2d(np.linspace(0, 100, 11), [Layer("a", "SiO2", 10, 2), Layer("b", "HfO2", 10, 2)], 0,
                        sheet_x_range=(20, 80))
    g = SheetGraph.from_mesh_interface(m)
    np.testing.assert_allclose(m.X[g.verts[[0, -1]], 0], [20, 80])


def test_uniaxial_tensor_and_tilt():
    th = math.radians(27)
    eps = uniaxial_tensor(3.76, 6.9, np.array([[math.sin(th), math.cos(th)]]))[0]
    assert eps[1, 1] == pytest.approx(3.76 * math.cos(th) ** 2 + 6.9 * math.sin(th) ** 2)
    assert eps[1, 1] == pytest.approx(4.41, abs=0.01)                    # TDD Appendix A value
    np.testing.assert_allclose(eps, eps.T)
    assert np.linalg.eigvalsh(eps) == pytest.approx([3.76, 6.9])


def test_cell_permittivity_materials(mesh):
    eps = cell_permittivity(mesh)
    mats = mesh.cell_materials()
    np.testing.assert_allclose(eps[mats == "HfO2"], 16.0 * np.eye(2)[None].repeat((mats == "HfO2").sum(), 0))
    np.testing.assert_allclose(eps[mats == "SiO2"][:, 0, 0], 3.9)


def test_materials_database():
    h = dielectric("hBN")
    assert (h.eps_normal, h.eps_inplane, h.orientation) == (3.76, 6.9, "follow_offset_surface")
    s = dielectric("SiC")
    assert s.eps_normal == 10.03 and s.orientation == "fixed"
    with pytest.raises(KeyError):
        dielectric("unobtainium")
