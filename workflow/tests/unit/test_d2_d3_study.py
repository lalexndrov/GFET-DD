"""Step 20: runner physics for D2 / D3 (TOS offset sheet, amphoteric D_it, polarization calibration, midgap gate
work function, S1 fallback) and the study decks."""

from __future__ import annotations

import pytest

from graphen_dd.physics.sheets import ChargeSheet

from graphen_dd_workflow.build import build_structure, calibrate_fixed_sheet, sheet_material
from graphen_dd_workflow.deck import Deck, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT
from graphen_dd_workflow.devtools.steps.step20_d2_d3 import variants_d2, variants_d3
from graphen_dd_workflow.runner import Runner

pytestmark = [pytest.mark.step20, pytest.mark.workflow,
              pytest.mark.skipif(not (WORKFLOW_ROOT.parent / "studies").is_dir(),
                                 reason="needs the benchmark decks in studies/ (not part of the repository)")]
ST = WORKFLOW_ROOT.parent / "studies"


def test_study_decks_and_variants():
    r2 = load_yaml(ST / "D2_tos_wse2_gfet" / "decks" / "D2_template.yaml")
    r3 = load_yaml(ST / "D3_seg_fet" / "decks" / "D3_template.yaml")
    for d in list(variants_d2(r2).values()) + list(variants_d3(r3).values()):
        Deck.model_validate(d)
    d3 = Deck.model_validate(r3)
    assert d3.gate_work_function_eV() == pytest.approx(4.6)


def test_polarization_calibration_vs_step9():
    from graphen_dd.devtools.steps.step09_contacts_sheets import qfsg_polarization

    raw = load_yaml(ST / "D3_seg_fet" / "decks" / "D3_template.yaml")
    raw["sheet"]["environments"]["QFSG"]["n0"] = "5e11 cm^-2"
    d = Deck.model_validate(raw)
    env = d.sheet.environments["QFSG"]
    sig, _ = calibrate_fixed_sheet(d, d.charge_sheets[1], sheet_material(env), env)
    assert sig == pytest.approx(qfsg_polarization(5e12, 300.0)[0], rel=1e-9)


def test_s1_fallback_below_thermal_density():
    d = Deck.model_validate(load_yaml(ST / "D2_tos_wse2_gfet" / "decks" / "D2_template.yaml"))
    assert sheet_material(d.sheet.environments["hBN_TOS"]).name == "graphene-S1"


def test_d2_structure_has_tos_sheet(tmp_path):
    raw = load_yaml(ST / "D2_tos_wse2_gfet" / "decks" / "D2_template.yaml")
    raw["mesh"] = {"h_gamma": "5 nm", "h_gamma_fine": "2.5 nm"}
    d = Deck.model_validate(raw)
    r = Runner(tmp_path)
    gs, ms = r.mesh_stage(d)
    from graphen_dd_workflow.meshing.io import load_mesh

    st = build_structure(d, load_mesh(ms.path, gs.path / "geometry.json"))
    names = [c.name for c in st.asm.charges]
    assert "TOS" in names and all(isinstance(c, ChargeSheet) for c in st.asm.charges)
