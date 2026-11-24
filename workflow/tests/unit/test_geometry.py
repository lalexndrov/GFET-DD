"""Step 14: geometry module M1 (templates, stacks, curvature validity, gmsh-OCC builder, C-2 export, 2D <-> 3D)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.meshmodel.curved import CurvatureError, Sin2Bend

from graphen_dd_workflow.devtools.geometry_cases import GOLDEN, build_and_check, golden_diffs, golden_path
from graphen_dd_workflow.geometry.curvature import (StepBend, TableProfile, offset_polyline,
                                                    polyline_self_intersections)
from graphen_dd_workflow.geometry.occ import BOUNDARY_IDS, GAMMA_ID, GeometryBuilder
from graphen_dd_workflow.geometry.stacks import StackError, resolve_gate_stack
from graphen_dd_workflow.geometry.template import Layer, preset, with_bend

pytestmark = [pytest.mark.step14, pytest.mark.workflow]


def test_eot_derived_thicknesses():
    st, rep = resolve_gate_stack(preset("D1").gate_stack, 4.3)
    assert st[0].thickness == pytest.approx(4.3 * 16 / 3.9, rel=1e-14) and st[0].derived
    st, rep = resolve_gate_stack(preset("D2").gate_stack, 4.3)
    assert st[1].thickness == pytest.approx(9.22, abs=1e-3) and rep["EOT_obtained"] == pytest.approx(4.3)
    _, rep = resolve_gate_stack(preset("D1-CAL").gate_stack, None)
    assert rep["EOT_obtained"] == pytest.approx(4.53, abs=0.005)


def test_eot_inconsistency_and_bad_stacks():
    with pytest.raises(StackError, match="EOT inconsistency"):
        resolve_gate_stack((Layer("WSe2", "WSe2", 2.0, "sheet"), Layer("HfO2", "HfO2", 7.5, "gate")), 4.3)
    with pytest.raises(StackError):
        resolve_gate_stack((Layer("a", "HfO2"), Layer("b", "HfO2")), 4.3)
    with pytest.raises(StackError):                                   # gate layer below a sheet layer: overhang
        GeometryBuilder(preset("D2", gate_stack=(Layer("HfO2", "HfO2", None, "gate"),
                                                 Layer("WSe2", "WSe2", 2.0, "sheet"))), 2)


def test_features():
    f = preset("D1").features
    assert (f["contact_S_start"], f["contact_S_end"], f["gate_start"], f["gate_end"], f["contact_D_end"]) == \
        (0.0, 200.0, 450.0, 700.0, 1150.0)
    assert preset("D1").sheet_range == (0.0, 1150.0) and preset("D2").sheet_range == (200.0, 950.0)


def test_rmin_and_invalid_bend():
    b = GeometryBuilder(with_bend(preset("D1"), 20.0), 2)
    assert b.curv_report["R_min"] == pytest.approx(250 ** 2 / (2 * math.pi ** 2 * 20), rel=1e-9)
    with pytest.raises(CurvatureError):
        GeometryBuilder(with_bend(preset("D1"), 40.0, L_bend=100.0), 2)
    with pytest.raises(CurvatureError, match="slope"):               # slope 1.88 > tan 60 deg, R_min 33.8 nm
        GeometryBuilder(with_bend(preset("D1", R_allowed=1.0), 240.0, L_bend=400.0), 2)


def test_self_intersection_sweep():
    p = Sin2Bend(-20.0, 60.0, 0.0)
    assert len(polyline_self_intersections(offset_polyline(p, -50, 110, 15.0))) > 0
    assert polyline_self_intersections(offset_polyline(p, -50, 110, 5.0)) == []
    zig = np.array([[0, 0], [2, 0], [1, 1], [1, -1]], float)
    assert polyline_self_intersections(zig) == [(0, 2)]


@pytest.mark.parametrize("prof", [StepBend(15.0, 60.0, 10.0), StepBend(-10.0, 40.0, 0.0),
                                  TableProfile([0, 20, 40, 60, 80], [0, 4, 9, 4, 0], 5.0)])
def test_template_profiles_derivatives(prof):
    x = np.linspace(-5, 130, 2001)
    h = 1e-5
    assert np.max(np.abs((prof.z(x + h) - prof.z(x - h)) / (2 * h) - prof.dz(x))) < 1e-6
    xi = x[(np.abs(x[:, None] - np.array(prof.breakpoints)[None, :]) > 1e-3).all(axis=1)]
    assert np.max(np.abs((prof.dz(xi + h) - prof.dz(xi - h)) / (2 * h) - prof.d2z(xi))) < 1e-4
    if isinstance(prof, StepBend):
        assert float(prof.z(np.array([200.0]))[0]) == pytest.approx(prof.h)
        assert np.max(np.abs(prof.curvature(x))) == pytest.approx(1 / prof.R, rel=1e-6)


def test_build_d1_2d(tmp_path):
    r = build_and_check("D1", 2, tmp_path)
    rec = r["record"]
    assert max(r["areas"]["rel"].values()) < 1e-12 and r["conformity"]["violations"] == []
    assert {b["name"]: b["id"] for b in rec["boundaries"]} == {k: v for k, v in BOUNDARY_IDS.items()
                                                                if k in ("gate", "back", "S_walls", "D_walls",
                                                                         "top", "lateral")}
    gam = rec["interfaces"][0]
    assert gam["id"] == GAMMA_ID and [s["name"] for s in gam["segments"]] == ["access_S", "channel", "access_D"]
    assert [fp["x"] for fp in gam["footprints"]] == [[0.0, 200.0], [950.0, 1150.0]]
    assert r["roundtrip"]["matched"] == r["roundtrip"]["entities"]
    assert (tmp_path / "geometry.brep").exists() and (tmp_path / "gamma_samples.csv").exists()


def test_curved_exact_offsets_and_areas(tmp_path):
    r = build_and_check("D1_A40", 2, tmp_path)
    assert max(r["repr"].values()) < 1e-6
    assert max(r["areas"]["rel"].values()) < 1e-9 and r["segments"]["max_rel"] < 1e-9
    assert r["record"]["curve"]["R_min"] == pytest.approx(250 ** 2 / (2 * math.pi ** 2 * 40), rel=1e-9)


def test_d2_tos_edge_contacts_orientation(tmp_path):
    r = build_and_check("D2", 2, tmp_path)
    m, rec = r["model"], r["record"]
    tos = [c for c in m.curve2d.values() if c["kind"] == "charge"]
    assert sum(c["length"] for c in tos) == pytest.approx(500.0, rel=1e-12)
    assert all(c["xi"][1] <= 450 + 1e-9 or c["xi"][0] >= 700 - 1e-9 for c in tos)
    assert rec["interfaces"][0]["footprints"] == [] and rec["interfaces"][0]["x"] == [200.0, 950.0]
    o = {g["name"]: g["orientation"]["spec"] for g in rec["regions"]}
    assert o["hBN"] == o["WSe2"] == o["HfO2"] == "follow_offset_surface" and o["SiO2"] == "isotropic"


def test_facet_mode_inclination(tmp_path):
    r10 = build_and_check("D3_A10", 2, tmp_path / "a")
    r20 = build_and_check("D3_A20_facet", 2, tmp_path / "b")
    assert r10["record"]["curvature_mode"]["inclined_ranges"] == []
    assert len(r20["record"]["curvature_mode"]["inclined_ranges"]) == 2
    sic = [g for g in r20["record"]["regions"] if g["name"] == "SiC"][0]["orientation"]
    assert sic == {"spec": "fixed", "axis": [0.0, 1.0]}


@pytest.mark.threeD
def test_3d_extrusion_cross_section(tmp_path):
    r = build_and_check("D2_A20", 3, tmp_path)
    assert r["volumes"]["max_rel"] < 1e-5 and r["sections"]["max_rel"] < 1e-6
    assert max(r["face_repr"].values()) < 1e-6 and r["conformity"]["violations"] == []
    assert all(len(c["line_entities"]) == 1 for c in r["record"]["interfaces"][0]["contacts"])


@pytest.mark.parametrize("name,dim", GOLDEN)
def test_golden_geometry_json(tmp_path, name, dim):
    if not golden_path(name, dim).exists():
        pytest.skip("golden file missing (python -m graphen_dd_workflow.devtools.geometry_cases --update-golden)")
    r = build_and_check(name, dim, tmp_path)
    assert golden_diffs(r["record"], name, dim) == []
