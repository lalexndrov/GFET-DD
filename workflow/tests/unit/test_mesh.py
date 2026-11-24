"""Step 15: mesh module M2 (gmsh driver, conformal shell, MR checks, C-3 I/O, re-runs on gmsh meshes, adaptivity)."""

from __future__ import annotations

import numpy as np
import pytest

from graphen_dd_workflow.devtools import mesh_reruns as R
from graphen_dd_workflow.geometry.template import preset, with_bend
from graphen_dd_workflow.meshing import quality as Q
from graphen_dd_workflow.meshing import structures as ST
from graphen_dd_workflow.meshing.gmsh_driver import extrude
from graphen_dd_workflow.meshing.io import read_mesh, write_mesh
from graphen_dd_workflow.meshing.sizing import MeshSpec, nodes_on

pytestmark = [pytest.mark.step15, pytest.mark.workflow]


@pytest.fixture(scope="module")
def d2c():
    return R.meshed(with_bend(preset("D2"), 20.0))


@pytest.fixture(scope="module")
def twin():
    return R.meshed(ST.builtin_twin_gfet())


def test_nodes_on_metric():
    xs = np.linspace(0, 10, 1001)
    n = nodes_on(xs, np.full(xs.size, 0.5), 2.0, 7.0)
    assert n[0] == 2.0 and n[-1] == 7.0 and np.allclose(np.diff(n), 0.5)
    assert MeshSpec().layer_count("WSe2", 2.0) == 2 and MeshSpec().layer_count("HfO2", 17.64) == 9


def test_mr_checks_curved_d2(d2c):
    q = Q.report(d2c)
    assert q["MR-1"]["untagged_exterior_facets"] == 0 and q["MR-1"]["non_manifold_facets"] == 0
    assert all(v["in_0_cells"] == 0 for v in q["MR-1"]["interfaces"].values())
    assert q["MR-4"]["WSe2"]["element_layers"] == 2 and q["MR-4"]["hBN"]["element_layers"] >= 3
    assert q["MR-10"]["straddling_cells"] == 0 and q["MR-10"]["normal_max_dev"] < 1e-12
    assert q["MR-3"]["h_max_near_features"] <= 1.0 + 1e-9
    assert np.max(np.abs(d2c.gamma["dist"])) < 1e-9


def test_c3_roundtrip(tmp_path, d2c):
    write_mesh(d2c, tmp_path)
    m = read_mesh(tmp_path)
    assert np.array_equal(m.cells, d2c.mesh.cells) and np.array_equal(m.interface_id, d2c.mesh.interface_id)
    assert np.allclose(m.X, d2c.mesh.X, atol=0) and m.tags["facet_interfaces"] == d2c.mesh.tags["facet_interfaces"]


def test_extruded_3d(d2c):
    r3 = extrude(d2c, W=40.0, h_y=20.0)
    q = Q.report(r3)
    assert q["MR-2"]["negative_T_edges"] == 0 and q["MR-10"]["normal_max_dev"] < 1e-12
    assert set(r3.mesh.tags["facet_boundaries"].values()) >= {"y_min", "y_max", "back", "gate"}


def test_rerun_sheet_problems(twin):
    assert R.ohm_on_gamma(twin)["rel"] < 1e-8
    assert R.tlm_footprints(R.meshed(preset("D1")))["rel"] < 0.01
    assert R.te_on_gamma(R.meshed(preset("D3")))["max_rel"] < 0.02


def test_rerun_coupled(twin):
    assert R.gauss_law(twin)["gauss"] < 1e-12
    assert R.t3_equilibrium(twin) < 1e-12
    assert R.jacobian_fd(twin, n_cols=30)["fd"] < 1e-7
    assert R.cgg_moscap("S1", V=np.linspace(-1, 1, 5))["max_rel"] < 5e-3


@pytest.mark.slow
def test_rerun_gfet_and_t7(twin):
    assert R.gfet_vs_builtin(twin, VG=(0.0, 0.5))["max_rel"] < 0.01
    assert R.t7_gmsh(twin, VG=(0.5,))["max_rel"] < 0.01


def test_local_cox_and_probe(d2c):
    cx = R.local_cox("HfO2")
    assert abs(cx["hill"] / cx["hill_exp"] - 1) < 0.02 and abs(cx["valley"] / cx["valley_exp"] - 1) < 0.02
    pd = R.probe_d2(d2c)
    assert max(pd["wse2"], pd["hfo2"], pd["hbn"], pd["gate"], pd["tos"]) < 0.05 and pd["tos_under_gate"] == 0
