"""Step 16: deck schema (C-1), runner caching / restart, provenance, CLI."""

from __future__ import annotations

import copy
import subprocess
import sys

import numpy as np
import pytest
from pydantic import ValidationError

from graphen_dd_workflow.build import NotSupported
from graphen_dd_workflow.deck import Deck, expand_variants, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT
from graphen_dd_workflow.runner import Interrupted, Runner, read_iv

pytestmark = [pytest.mark.step16, pytest.mark.workflow]
DECKS = WORKFLOW_ROOT / "decks"


def _mini():
    d = load_yaml(DECKS / "demo_gfet.yaml")
    d["bias_plan"] = [{"name": "transfer", "V_D": 0.05, "V_G": {"sweep": [0.0, 1.0, 0.25]}}]
    return d


@pytest.mark.parametrize("name", ["D1_template", "D1_cal_meric", "D2_template", "D3_template", "curvature_sweep",
                                  "demo_gfet"])
def test_decks_validate(name):
    vs = expand_variants(load_yaml(DECKS / f"{name}.yaml"))
    assert len(vs) == (8 if name == "curvature_sweep" else 1)


def test_derived_and_units():
    d = Deck.model_validate(load_yaml(DECKS / "D2_template.yaml"))
    assert d.derived()["gate_stack"][1]["thickness_nm"] == pytest.approx(9.22, abs=1e-3)
    raw = _mini()
    raw["template"]["L_g"] = "0.2 um"
    raw["contacts"]["S"]["R_C_W"] = "5e-4 ohm*m"
    d = Deck.model_validate(raw)
    assert d.template.L_g == 200.0 and d.contacts.S.R_C_W == pytest.approx(500.0)


@pytest.mark.parametrize("path,value", [("temperature", "350 K"), ("template.L_g", "5 kg"), ("template.L_gate", 1.0),
                                        ("bias_plan", [])])
def test_rejections(path, value):
    raw = _mini()
    keys = path.split(".")
    cur = raw
    for k in keys[:-1]:
        cur = cur[k]
    cur[keys[-1]] = value
    with pytest.raises((ValidationError, ValueError)):
        Deck.model_validate(raw)


def test_eot_inconsistency():
    raw = load_yaml(DECKS / "D2_template.yaml")
    raw["template"]["gate_stack"][1] = {"material": "HfO2", "thickness": "7.5 nm"}
    with pytest.raises(ValidationError, match="EOT inconsistency"):
        Deck.model_validate(raw)


def test_bias_plan_expansion():
    d = Deck.model_validate(load_yaml(DECKS / "D1_template.yaml"))
    plans = d.bias_plan[2].plan()
    assert len(plans) == 4 and plans[1][0]["G"] == 0.5 and plans[0][1] == "D" and len(plans[0][2]) == 51
    assert d.n_bias_points() == 121 + 121 + 4 * 51


def test_runner_cache_and_restart(tmp_path):
    deck = Deck.model_validate(_mini())
    r = Runner(tmp_path / "a")
    o1 = r.run(deck)
    assert [s.hit for s in o1.stages] == [False, False, False] and o1.new_points == 5
    o2 = r.run(deck)
    assert all(s.hit for s in o2.stages) and o2.new_points == 0
    raw = _mini()
    raw["mesh"]["h_gamma"] = "4 nm"
    o3 = r.run(Deck.model_validate(raw))
    assert [s.hit for s in o3.stages] == [True, False, False]
    rr = Runner(tmp_path / "b")
    with pytest.raises(Interrupted):
        rr.run(deck, stop_after=2)
    o4 = rr.run(deck)
    assert o4.reused_points == 2 and o4.new_points == 3
    a, b = read_iv(o1.results)["transfer/00"][1], read_iv(o4.results)["transfer/00"][1]
    assert np.max(np.abs(a[:, 5] - b[:, 5])) <= 1e-6 * np.max(np.abs(a[:, 5]))


def test_not_supported_physics(tmp_path):
    """Unsupported physics fails in build_structure (TOS sheets, the original example of step 16, are wired since
    step 19; S3 tabulated statistics are still not)."""
    raw = load_yaml(DECKS / "D2_template.yaml")
    raw["sheet"]["environments"]["hBN_TOS"]["statistics"] = "S3"
    with pytest.raises(NotSupported, match="S3"):
        Runner(tmp_path).run(Deck.model_validate(raw))


def test_cli_validate():
    c = subprocess.run([sys.executable, "-m", "graphen_dd_workflow.cli", "validate", str(DECKS / "D3_template.yaml")],
                       capture_output=True, text=True)
    assert c.returncode == 0 and "9.9231 nm (derived from EOT)" in c.stdout
