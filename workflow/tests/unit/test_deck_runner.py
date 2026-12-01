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


@pytest.mark.parametrize("path,value", [("temperature", "1000 K"), ("template.L_g", "5 kg"), ("template.L_gate", 1.0),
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


def test_temperature_range_and_warning():
    """Deck temperature: 300 K when absent, accepted in 150-500 K, mobility warning outside 250-400 K (A-1601,
    A-1605)."""
    raw = _mini()
    raw.pop("temperature", None)
    d = Deck.model_validate(raw)
    assert d.temperature == 300.0 and d.temperature_warning() is None
    for T, warn in (("250 K", False), ("400 K", False), ("350 K", False), ("150 K", True), ("500 K", True)):
        raw["temperature"] = T
        d = Deck.model_validate(raw)
        assert (d.temperature_warning() is not None) == warn, T
    for T in ("149 K", "501 K"):
        raw["temperature"] = T
        with pytest.raises((ValidationError, ValueError)):
            Deck.model_validate(raw)


def test_temperature_reaches_materials():
    """Statistics and transport follow the deck temperature; the S1p puddle width stays the 300 K value (A-0106)."""
    from graphen_dd_workflow.build import sheet_material, sheet_transport

    n_puddle = 0
    for name in ("D3_template", "demo_gfet"):
        d = Deck.model_validate(load_yaml(DECKS / f"{name}.yaml"))
        for env in d.sheet.environments.values():
            m300, m350 = sheet_material(env), sheet_material(env, 350.0)
            assert m300.stats.T == 300.0 and m350.stats.T == 350.0
            if hasattr(m300.stats.dos, "sigma"):          # S1p (an S1b/S1p environment may fall back to S1)
                assert m350.stats.dos.sigma == m300.stats.dos.sigma
                n_puddle += 1
            assert sheet_transport(env, env.statistics, 350.0).T == 350.0
            assert sheet_transport(env, env.statistics).T == 300.0
    assert n_puddle > 0


def test_runner_temperature(tmp_path):
    """An explicit 300 K deck is the default deck (same run key and result); another T is a new run with its scaling."""
    raw = _mini()
    raw.pop("temperature", None)
    r = Runner(tmp_path)
    o_def = r.run(Deck.model_validate(raw))
    raw["temperature"] = "300 K"
    o_300 = r.run(Deck.model_validate(raw))
    assert o_300.run_dir == o_def.run_dir and o_300.new_points == 0
    raw["temperature"] = "200 K"
    o_200 = r.run(Deck.model_validate(raw))
    assert o_200.run_dir != o_def.run_dir
    log = (o_200.run_dir / "run_log.md").read_text(encoding="utf-8")
    assert "T = 200 K" in log and "WARNING: T = 200 K" in log
    a, b = read_iv(o_def.results)["transfer/00"][1], read_iv(o_200.results)["transfer/00"][1]
    assert np.all(np.abs(b[:, 5]) < np.abs(a[:, 5]))       # fewer thermal carriers, same (300 K) mobility


def test_runner_progress(tmp_path):
    """Progress output of a run: stages, one line per point and a summary at the default level, the full Newton
    history in progress.log, the summary in run_log.md; a cached rerun at level 0 prints only its final line."""
    lines = []
    r = Runner(tmp_path, echo=lines.append, verbosity=None)
    o = r.run(Deck.model_validate(_mini()), label="mini")
    txt = "\n".join(lines)
    assert all(l.startswith("[mini] ") for l in lines)
    for key in ("geometry : built", "mesh     : built", "build    : built", "transfer/00: V_D = 0.05 V",
                "done in", "time    : total", "solve   : assembly", "Newton  :", "points  : slowest"):
        assert key in txt, key
    assert sum("I_D = " in l for l in lines) == 5 and "|F|" not in txt
    log = (o.run_dir / "progress.log").read_text(encoding="utf-8")
    assert "equilibrium start" in log and "it  1  |F|" in log and "step -> V_G" in log
    assert "## Performance" in (o.run_dir / "run_log.md").read_text(encoding="utf-8")
    lines.clear()
    r.run(Deck.model_validate(_mini()), label="mini", verbosity="quiet")
    assert len(lines) == 1 and "results complete in cache (5 points)" in lines[0]


def test_deck_verbosity():
    raw = _mini()
    raw["diagnostics"] = {"verbosity": "debug"}
    assert Deck.model_validate(raw).diagnostics["verbosity"] == "debug"
    raw["diagnostics"] = {"verbosity": 7}
    with pytest.raises((ValidationError, ValueError)):
        Deck.model_validate(raw)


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


def _empty_sheet(raw):
    raw["sheet"]["environments"] = {"empty": {"statistics": "none"}}
    for s in raw["sheet"]["segments"]:
        s["env"] = "empty"
    raw["solver"] = {"mode": "poisson"}
    return raw


def test_poisson_mode_rules():
    """statistics 'none' needs the electrostatics mode; that mode with carriers needs V_S = V_D at every point."""
    raw = _mini()
    raw["sheet"]["environments"]["channel"]["statistics"] = "none"
    with pytest.raises(ValidationError, match="use solver.mode: poisson"):
        Deck.model_validate(raw)
    raw = _mini()
    raw["solver"] = {"mode": "poisson"}
    with pytest.raises(ValidationError, match="needs V_S = V_D"):
        Deck.model_validate(raw)
    raw["bias_plan"] = [{"name": "eq", "V_D": 0.2, "V_S": 0.2, "V_G": {"sweep": [0.0, 1.0, 0.5]}}]
    assert Deck.model_validate(raw).solver.mode == "poisson"
    raw = _empty_sheet(_mini())
    assert Deck.model_validate(raw).sheet_is_empty()          # any V_S, V_D with an empty sheet
    raw["outputs"] = {"vtk": "yes"}
    with pytest.raises(ValidationError, match="outputs.vtk"):
        Deck.model_validate(raw)


def test_poisson_mode_matches_dd_equilibrium(tmp_path):
    """At V_S = V_D the drift-diffusion solution is the equilibrium one: the electrostatics mode reproduces psi."""
    import h5py

    raw = _mini()
    raw["bias_plan"] = [{"name": "eq", "V_D": 0.0, "V_G": {"sweep": [-0.5, 1.0, 0.75]}}]
    r = Runner(tmp_path)
    o_dd = r.run(Deck.model_validate(raw))
    raw["solver"] = {"mode": "poisson"}
    o_eq = r.run(Deck.model_validate(raw))
    assert [s.hit for s in o_eq.stages] == [True, True, False]
    with h5py.File(o_dd.results) as a, h5py.File(o_eq.results) as b:
        assert b.attrs["mode"] == "poisson"
        for k in range(3):
            ua, ub = a[f"eq/00/p{k:04d}/u"][...], b[f"eq/00/p{k:04d}/u"][...]
            assert np.max(np.abs(ua - ub)) < 1e-6                            # U_T units (all of psi, phi_n, phi_p)


def test_empty_sheet_capacitor(tmp_path):
    """Empty sheet + electrostatics mode: Laplace problem; maximum principle, no sheet carriers, charge balance."""
    import h5py
    import json

    raw = _empty_sheet(_mini())
    raw["contacts"]["S"] = raw["contacts"]["D"] = {"model": "ideal", "geometry": "line"}
    raw["contacts"]["G"] = {"metal": {"work_function": "Phi0"}}
    raw["bias_plan"] = [{"name": "cold", "V_G": 1.0, "V_D": 0.3}]
    o = Runner(tmp_path).run(Deck.model_validate(raw))
    with h5py.File(o.results) as f:
        g = f["cold/00/p0000"]
        u = g["u"][...]
        q = json.loads(g.attrs["charges"])
        assert g.attrs["newton_iterations"] <= 2
        n = f.attrs["n_dof"]
    from graphen_dd_workflow.post.solution import RunView

    v = RunView(o.results)
    U = v.sc.U_T
    psi = u[v.st.asm.dofmap.slice("psi")] * U
    assert psi.min() >= -1e-9 and psi.max() <= 1.0 + 1e-9 and u.size == n
    pr = v.gamma_profile(u)
    assert pr["n_cm2"].max() < 1e-21 and pr["p_cm2"].max() < 1e-21 and np.all(np.isfinite(pr["phi_F"]))
    assert abs(sum(q.values())) < 1e-9 * abs(q["G"]) and q["G"] > 0
