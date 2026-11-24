"""Step 17: metrics on synthetic I-V tables with known answers, solution-based extraction, VTU / XDMF export."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd_workflow.deck import Deck, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT
from graphen_dd_workflow.devtools.steps.step17_metrics import (synthetic_deembed, synthetic_dirac, synthetic_ss)
from graphen_dd_workflow.post import metrics as M
from graphen_dd_workflow.runner import Runner

pytestmark = [pytest.mark.step17, pytest.mark.workflow]


def test_ss_and_window():
    V, I = synthetic_ss(S=85.0)
    assert M.ss(V, I, (-0.6, 0.2))["SS_n_mV_dec"] == pytest.approx(85.0, abs=0.1)
    o = M.onoff(V, I, 1.0)
    assert o["switch"] == "n" and o["V_on"] - o["V_off"] == pytest.approx(1.0, abs=1e-9)


def test_dirac_table():
    V, I = synthetic_dirac(V0=0.2, Vc=0.3, Imin=5.0)
    o = M.onoff(V, I, 1.0)
    assert o["V_min"] == pytest.approx(0.3, abs=1e-3) and o["I_min"] == pytest.approx(5.0, rel=1e-4)
    assert o["ratio_anchored_minus"] == pytest.approx(math.sqrt(1 + 25.0), rel=1e-4)
    assert M.ss(V, I)["SS_min_mV_dec"] == pytest.approx(2 * math.log(10) * 200.0, rel=1e-3)


def test_gm_deembed_cgg_richardson():
    V = np.arange(-1, 1 + 1e-12, 0.02)
    assert M.gm(V, 2.0 * (1 + np.tanh(V / 0.25)))["gm_max"] == pytest.approx(8.0, rel=1e-3)
    gi, ge = synthetic_deembed(Rs=100e-6, Rd=100e-6)
    assert gi == pytest.approx(ge, rel=1e-6)
    _, C = M.cgg(V, 3e-3 * V, 1.5)
    assert np.allclose(C, 2e-3)
    r = M.richardson([1 + 0.5 * h ** 2 for h in (4.0, 2.0, 1.0)])
    assert r["order"] == pytest.approx(2.0, abs=1e-9) and r["extrapolated"] == pytest.approx(1.0, abs=1e-12)


@pytest.fixture(scope="module")
def mini_run(tmp_path_factory):
    raw = load_yaml(WORKFLOW_ROOT / "decks" / "metrics_demo.yaml")
    raw["bias_plan"] = [{"name": "transfer_lin", "V_D": 0.05, "V_G": {"sweep": [0.0, 1.0, 0.25]}}]
    return Runner(tmp_path_factory.mktemp("m17")).run(Deck.model_validate(raw))


def test_solution_metrics_and_export(mini_run, tmp_path):
    import meshio

    from graphen_dd_workflow.post.export import export_point
    from graphen_dd_workflow.post.solution import RunView
    from graphen_dd_workflow.post.summary import metrics_from_results

    m = metrics_from_results(mini_run.results)
    assert m["transfer_lin"]["onoff"]["V_min"] == pytest.approx(0.5, abs=0.1)
    v = RunView(mini_run.results)
    u, V = v.state("transfer_lin", 0, 2)
    assert v.contact_resistance(u, V, "S") == pytest.approx(500.0, rel=1e-3)
    ra = v.access_resistance(u, "access_S")
    assert ra["drop_ohm_um"] == pytest.approx(ra["local_ohm_um"], rel=0.01)
    f = export_point(v, u, tmp_path, "t")
    g = meshio.read(str(f["gamma_vtu"]))
    assert np.array_equal(g.point_data["psi"], v.gamma_profile(u)["psi"])
