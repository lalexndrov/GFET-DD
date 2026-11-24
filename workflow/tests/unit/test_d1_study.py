"""Step 19: runner physics added for the D1 benchmark (split edge mobility with Dorgan v_sat, effective layer
permittivity) and the D1 study decks."""

from __future__ import annotations

import numpy as np
import pytest

from graphen_dd.physics.mobility import SplitEdgeMobility

from graphen_dd_workflow.build import build_structure, sheet_transport, uses_split
from graphen_dd_workflow.deck import Deck, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT
from graphen_dd_workflow.runner import Runner

pytestmark = [pytest.mark.step19, pytest.mark.workflow,
              pytest.mark.skipif(not (WORKFLOW_ROOT.parent / "studies").is_dir(),
                                 reason="needs the benchmark decks in studies/ (not part of the repository)")]
STUDY = WORKFLOW_ROOT.parent / "studies" / "D1_meric_gfet" / "decks"


@pytest.mark.parametrize("name", ["D1_cal", "D1_template", "D1_template_split"])
def test_study_decks_validate(name):
    d = Deck.model_validate(load_yaml(STUDY / f"{name}.yaml"))
    assert uses_split(d)


def test_d1cal_effective_eps_and_wf():
    d = Deck.model_validate(load_yaml(STUDY / "D1_cal.yaml"))
    der = d.derived()
    assert der["EOT_nm"] == pytest.approx(4.5317, abs=1e-3) and der["gate_work_function_eV"] == pytest.approx(6.1029,
                                                                                                             abs=1e-3)


def test_sheet_transport_mapping():
    d = Deck.model_validate(load_yaml(STUDY / "D1_template.yaml"))
    env = d.sheet.environments["SiO2_HfO2"]
    t = sheet_transport(env, env.statistics)
    assert t.vsat_prefactor == pytest.approx(0.2634) and t.rho_LA is None and t.mu_int == pytest.approx(0.12)


def test_split_structure_builds(tmp_path):
    raw = load_yaml(WORKFLOW_ROOT / "decks" / "demo_gfet.yaml")
    for e in raw["sheet"]["environments"].values():
        e["vsat"] = {"model": "dorgan", "prefactor": 0.2634}
    raw["bias_plan"] = [{"name": "t", "V_D": 0.5, "V_G": 1.5}]
    d = Deck.model_validate(raw)
    r = Runner(tmp_path)
    gs, ms = r.mesh_stage(d)
    from graphen_dd_workflow.meshing.io import load_mesh

    st = build_structure(d, load_mesh(ms.path, gs.path / "geometry.json"))
    assert isinstance(st.sheet.mobility, SplitEdgeMobility)
    o = r.run(d)
    assert o.new_points == 1
