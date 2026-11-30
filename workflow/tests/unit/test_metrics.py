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


def test_band_diagram_export(mini_run, tmp_path):
    """Band diagram on Gamma: E_Fn = -phi_n, E_Fp = -phi_p, E_Fn - E_c = EF_minus_Eref; gapless sheet: E_c = E_v = E_D
    = -psi; the quasi-Fermi levels stay between the terminal Fermi levels; all five fields are exported."""
    import meshio

    from graphen_dd_workflow.post.export import export_point
    from graphen_dd_workflow.post.solution import RunView

    v = RunView(mini_run.results)
    u, V = v.state("transfer_lin", 0, 2)
    pr = v.gamma_profile(u)
    assert np.allclose(pr["E_Fn_eV"], -pr["phi_n"], atol=1e-12)
    assert np.allclose(pr["E_Fp_eV"], -pr["phi_p"], atol=1e-12)
    assert np.allclose(pr["E_Fn_eV"] - pr["E_c_eV"], pr["EF_minus_Eref_eV"], atol=1e-12)
    assert np.allclose(pr["E_c_eV"], pr["E_v_eV"], atol=1e-12)
    assert np.allclose(pr["E_D_eV"], -pr["psi"], atol=1e-12)
    lo, hi = sorted((-V["S"], -V["D"]))
    for k in ("E_Fn_eV", "E_Fp_eV"):
        assert pr[k].min() >= lo - 1e-9 and pr[k].max() <= hi + 1e-9
    g = meshio.read(str(export_point(v, u, tmp_path, "b")["gamma_vtu"]))
    for k in ("E_c_eV", "E_v_eV", "E_D_eV", "E_Fn_eV", "E_Fp_eV"):
        assert np.array_equal(g.point_data[k], pr[k])


def test_run_export_series_and_cli(tmp_path):
    """outputs.vtk: the run exports every bias point plus a .pvd series (time = swept voltage); export by deck."""
    import subprocess
    import sys
    import xml.etree.ElementTree as ET

    import meshio
    import yaml

    raw = load_yaml(WORKFLOW_ROOT / "decks" / "demo_gfet.yaml")
    raw["sheet"]["environments"] = {"empty": {"statistics": "none"}}
    for s in raw["sheet"]["segments"]:
        s["env"] = "empty"
    raw["contacts"]["G"] = {"metal": {"work_function": "Phi0"}}
    raw.update(solver={"mode": "poisson"}, outputs={"vtk": True},
               bias_plan=[{"name": "tr", "V_G": {"sweep": [0.0, 1.0, 0.5]}}])
    deck = tmp_path / "deck.yaml"
    deck.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cli = [sys.executable, "-m", "graphen_dd_workflow.cli"]
    c = subprocess.run(cli + ["export", str(deck), "--workdir", str(tmp_path / "w")], capture_output=True, text=True)
    assert c.returncode == 1 and "run it first" in c.stdout
    c = subprocess.run(cli + ["run", str(deck), "--workdir", str(tmp_path / "w")], capture_output=True, text=True)
    assert c.returncode == 0, c.stdout + c.stderr
    fd = tmp_path / "w" / "fields"
    ds = ET.parse(fd / "tr_00_bulk.pvd").getroot().findall(".//DataSet")
    assert [float(d.get("timestep")) for d in ds] == [0.0, 0.5, 1.0]
    m = meshio.read(str(fd / ds[-1].get("file")))
    assert m.point_data["psi_V"].max() == pytest.approx(1.0, abs=1e-9)
    assert (fd / "tr_00_gamma.pvd").exists() and (fd / "tr_00_views.py").exists()
    c = subprocess.run(cli + ["export", str(deck), "--workdir", str(tmp_path / "w"), "--out", str(tmp_path / "o"),
                              "--entry", "tr", "--bias", "1"], capture_output=True, text=True)
    assert c.returncode == 0 and (tmp_path / "o" / "tr_00_p0001_bulk.xdmf").exists()
