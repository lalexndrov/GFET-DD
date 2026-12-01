"""Step 16: deck schema (C-1, pydantic), runner with content-hash caching and restart, provenance, CLI."""

from __future__ import annotations

import copy
import glob
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml
from pydantic import ValidationError

from graphen_dd_workflow.build import NotSupported
from graphen_dd_workflow.deck import Deck, expand_variants, json_schema, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT, workflow_report
from graphen_dd_workflow.runner import Interrupted, Runner, read_iv

DECKS = WORKFLOW_ROOT / "decks"
PY = sys.executable


def _mini(raw: dict) -> dict:
    d = copy.deepcopy(raw)
    d["bias_plan"] = [{"name": "transfer", "V_D": 0.05, "V_G": {"sweep": [0.0, 1.0, 0.25]}}]
    return d


def _invalid(raw: dict, path: str, value, drop: bool = False) -> str:
    d = copy.deepcopy(raw)
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur[int(k)] if isinstance(cur, list) else cur[k]
    if drop:
        cur.pop(keys[-1])
    elif isinstance(cur, list):
        cur[int(keys[-1])] = value
    else:
        cur[keys[-1]] = value
    try:
        Deck.model_validate(d)
        return ""
    except (ValidationError, ValueError) as e:
        return str(e).splitlines()[0] + " | " + " ".join(str(e).split())[:160]


def _file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run():
    from graphen_dd.parallel.mpi import is_root

    if not is_root():                     # serial step: under mpiexec only rank 0 runs (shared results.h5 files)
        return None
    rep = workflow_report(16, "runner", "Deck schema, runner, caching, provenance, CLI (M10)",
                          "Device decks (contract C-1) as strict pydantic v2 models with unit parsing, defaults, "
                          "derived quantities (EOT-derived thicknesses, gate work function) and consistency checks; "
                          "a runner executing geometry -> mesh -> bias plan with content-hash caching of every stage, "
                          "restart from the last converged bias point, results.h5 (C-7) with provenance; the "
                          "graphen-dd command line.")
    rep.add_input("decks", ", ".join(sorted(Path(p).name for p in glob.glob(str(DECKS / "*.yaml")))))
    rep.add_input("schema", "graphen_dd.deck/1 (pydantic 2, extra keys forbidden on every level)")
    rep.add_input("runner demo", "decks/demo_gfet.yaml: 2D GFET, line contacts, h_Gamma 5 nm, 19 bias points")
    raw_demo = load_yaml(DECKS / "demo_gfet.yaml")
    raw_d2 = load_yaml(DECKS / "D2_template.yaml")

    # --- 1. decks: validation and derived quantities ---------------------------------------------------------------
    rows, n_ok, derived = [], 0, {}
    for p in sorted(DECKS.glob("*.yaml")):
        try:
            vs = expand_variants(load_yaml(p))
            n_ok += 1
            der = vs[0][1].derived()
            derived[p.stem] = der
            rows.append((p.name, len(vs), der))
        except (ValidationError, ValueError) as e:
            rows.append((p.name, 0, str(e)))
    rep.check("all decks in workflow/decks validate (incl. the 8 variants of curvature_sweep.yaml)", len(rows), n_ok,
              tol=0, mode="abs")
    gs = {k: [l["thickness_nm"] for l in v["gate_stack"]] for k, v in derived.items()}
    rep.check("D1 template: HfO2 derived from EOT 4.3 nm", 17.641, gs["D1_template"][0], tol=1e-3, unit="nm",
              mode="abs")
    rep.check("D2 template: HfO2 derived from EOT 4.3 nm with 2 nm WSe2 (9.22 nm)", 9.22, gs["D2_template"][1],
              tol=1e-3, unit="nm", mode="abs")
    rep.check("D3 template: Al2O3 derived from EOT 4.3 nm (9.92 nm)", 9.923, gs["D3_template"][0], tol=1e-3,
              unit="nm", mode="abs")
    rep.check("D1-CAL: EOT of 15 nm HfO2 with C_e = 762 nF/cm^2 (4.53 nm)", 4.53,
              derived["D1_cal_meric"]["EOT_nm"], tol=0.005, unit="nm", mode="abs")
    rep.check("auto_center_CNP gate work function = Phi0 + centre of the V_G window (D1: [-1, 2] V -> 5.0 eV)", 5.0,
              derived["D1_template"]["gate_work_function_eV"], tol=1e-12, unit="eV", mode="abs")

    # --- 2. rejections ------------------------------------------------------------------------------------------------
    bad = {
        "EOT inconsistency (D2 with a nominal 7.5 nm HfO2)": _invalid(
            raw_d2, "template.gate_stack.1", {"material": "HfO2", "thickness": "7.5 nm"}),
        "length with mass unit ('5 kg')": _invalid(raw_demo, "template.L_g", "5 kg"),
        "unknown key (template.L_gate)": _invalid(raw_demo, "template.L_gate", "250 nm"),
        "temperature 1000 K (outside 150-500 K)": _invalid(raw_demo, "temperature", "1000 K"),
        "missing required section (contacts)": _invalid(raw_demo, "contacts", None, drop=True),
        "two swept terminals in one bias entry": _invalid(raw_demo, "bias_plan.0.V_D", {"sweep": [0, 1, 0.1]}),
        "lumped_line contact without R_C_W": _invalid(raw_demo, "contacts.S", {"model": "lumped_line"}),
        "segment with an unknown feature": _invalid(raw_demo, "sheet.segments.0.range", ["contact_S_end", "gate_mid"]),
        "sweep step pointing away from the stop value": _invalid(raw_demo, "bias_plan.0.V_G", {"sweep": [0, 1, -0.1]}),
        "segment referring to an undefined environment": _invalid(raw_demo, "sheet.segments.1.env", "nowhere"),
    }
    rep.check("invalid decks rejected with a message (10 cases)", 10, sum(1 for m in bad.values() if m), tol=0,
              mode="abs", note="; ".join(k for k, m in bad.items() if not m) or "all rejected")
    rep.check("EOT inconsistency message names the EOT mismatch", True,
              "EOT inconsistency" in bad["EOT inconsistency (D2 with a nominal 7.5 nm HfO2)"], mode="bool")

    # --- 3. unit parsing ----------------------------------------------------------------------------------------------
    from pydantic import BaseModel

    from graphen_dd_workflow import deck as Dk

    class U(BaseModel):
        L: Dk.Length | None = None
        V: Dk.Voltage | None = None
        E: Dk.Energy | None = None
        n: Dk.Density | None = None
        mu: Dk.Mobility | None = None
        t: Dk.Time | None = None
        rc: Dk.RCW | None = None
        rho: Dk.RhoC | None = None
        C: Dk.Cap | None = None
    cases = [("L", "1.0 um", 1000.0), ("L", 250, 250.0), ("L", "0.25 um", 250.0), ("V", "50 mV", 0.05),
             ("E", "82 meV", 0.082), ("E", "-5.6 eV", -5.6), ("n", "5e13 cm^-2", 5e13), ("n", "5e17 m^-2", 5e13),
             ("mu", "0.12 m^2/(V*s)", 1200.0), ("t", "1 ps", 1e-12), ("t", "1 ns", 1e-9), ("rc", "0.5 kohm*um", 500.0),
             ("rc", "5e-4 ohm*m", 500.0), ("rho", "5e-11 ohm*m^2", 5e-7), ("C", "7.62e-3 F/m^2", 762.0)]
    worst, unit_rows = 0.0, []
    for f, v, exp in cases:
        got = getattr(U(**{f: v}), f)
        worst = max(worst, abs(got / exp - 1))
        unit_rows.append((f, str(v), exp, got))
    rep.check("unit parsing: 15 inputs (bare numbers in the field unit, SI and engineering units) -> field units, max "
              "rel. error", 0.0, worst, tol=1e-12, mode="max")
    try:
        U(L="3 V")
        wrong_dim = False
    except ValidationError:
        wrong_dim = True
    rep.check("unit parsing: dimension mismatch rejected ('3 V' for a length)", True, wrong_dim, mode="bool")
    sch = json_schema()
    rep.save_json("deck_schema.json", sch, description="JSON schema of the deck (pydantic model_json_schema)")
    rep.check("JSON schema exported with the top-level sections of C-1", True,
              all(k in sch["properties"] for k in ("schema", "device", "template", "sheet", "contacts", "bias_plan",
                                                   "mesh", "solver")), mode="bool")

    # --- 4. runner: demo run, cache, restart --------------------------------------------------------------------------
    tmp = Path(tempfile.mkdtemp(prefix="gdd16_"))
    try:
        r = Runner(tmp / "demo")
        demo = Deck.model_validate(raw_demo)
        o1 = r.run(demo)
        iv = read_iv(o1.results)
        tr = iv["transfer_lin/00"][1]
        vg_min = tr[int(np.argmin(tr[:, 5])), 0]
        rep.check("demo run: transfer-curve minimum (CNP) at the auto_center_CNP window centre 0.5 V", 0.5, vg_min,
                  tol=0.125 + 1e-9, unit="V", mode="abs", note="V_G step 0.25 V")
        cons = max(float(np.max(a[np.abs(a[:, 5]) > 1e-3, 8])) for _, a in iv.values())
        rep.check("demo run: current conservation at every bias point with |I_D| > 1e-3 A/m", 0.0, cons, tol=1e-8,
                  mode="max")
        with h5py.File(o1.results, "r") as f:
            prov = json.loads(f.attrs["provenance"])
            n_pts = sum(1 for e in f for c in f[e] for k in f[e][c] if k.startswith("p"))
            has_u = all("u" in f[e][c][k] for e in f for c in f[e] for k in f[e][c] if k.startswith("p"))
            complete = bool(f.attrs["complete"])
        rep.check("results.h5 (C-7): complete, one stored state per bias point, I-V tables", True,
                  complete and has_u and n_pts == demo.n_bias_points() and len(iv) == 3, mode="bool",
                  note=f"{n_pts} points")
        need = ("solver_git", "code_hashes", "packages", "host", "platform", "timestamp_utc", "keys")
        pk = prov["packages"]
        rep.check("provenance in results.h5: solver git SHA, code hashes, versions (gmsh, meshio, h5py, pydantic), "
                  "host, "
                  "time, stage keys", True, all(k in prov for k in need)
                  and all(pk.get(k, "not installed") != "not installed"
                          for k in ("gmsh", "meshio", "h5py", "pydantic")),
                  mode="bool")
        h1 = _file_hash(o1.results)
        o2 = r.run(demo)
        rep.check("second run of the same deck: all three stages cache hits, no Newton solve, results.h5 unchanged",
                  True,
                  all(s.hit for s in o2.stages) and o2.new_points == 0 and _file_hash(o2.results) == h1, mode="bool")
        shutil.copy(o1.run_dir / "run_log.md", rep.dir / "run_log_example.md")
        rep.files.append(("run_log_example.md", "run log of the demo deck (stages, cache, per-entry summary, "
                                                "provenance)"))
        # cache keys: which stages are invalidated by which change
        mini = _mini(raw_demo)
        rc = Runner(tmp / "cache")
        base = rc.run(Deck.model_validate(mini))
        changes = {"bias plan (V_D 0.05 -> 0.1 V)": ("bias_plan.0.V_D", 0.1, [True, True, False]),
                   "contact R_C W (500 -> 300 ohm um)": ("contacts.S.R_C_W", "300 ohm*um", [True, True, False]),
                   "mesh h_Gamma (5 -> 4 nm)": ("mesh.h_gamma", "4 nm", [True, False, False]),
                   "gate length (250 -> 200 nm)": ("template.L_g", "200 nm", [False, False, False])}
        ok_keys, tab = True, []
        for lab, (path, val, exp) in changes.items():
            d = copy.deepcopy(mini)
            keys = path.split(".")
            cur = d
            for k in keys[:-1]:
                cur = cur[int(k)] if isinstance(cur, list) else cur[k]
            cur[keys[-1]] = val
            oc = rc.run(Deck.model_validate(d))
            hits = [s.hit for s in oc.stages]
            ok_keys &= hits == exp
            tab.append((lab, hits, exp))
        rep.check("cache invalidation: bias / contact change -> results only; mesh change -> mesh + results; geometry "
                  "change -> all stages", True, ok_keys, mode="bool",
                  note="; ".join(f"{l}: hits {h}" for l, h, _ in tab))
        # restart
        rr = Runner(tmp / "restart")
        dm = Deck.model_validate(raw_demo)
        try:
            rr.run(dm, stop_after=7)
            interrupted = False
        except Interrupted:
            interrupted = True
        o3 = rr.run(dm)
        iv3 = read_iv(o3.results)
        diff = max(float(np.max(np.abs(iv3[k][1][:, 4:8] - iv[k][1][:, 4:8])) / np.max(np.abs(iv[k][1][:, 4:8])))
                   for k in iv)
        vdiff = max(float(np.max(np.abs(iv3[k][1][:, :4] - iv[k][1][:, :4]))) for k in iv)
        rep.check("restart: run interrupted after 7 bias points, rerun reuses them and continues (7 reused, 12 new)",
                  True, interrupted and o3.reused_points == 7 and o3.new_points == 12, mode="bool")
        rep.check("restart: terminal voltages identical, currents equal to the uninterrupted run within the Newton "
                  "tolerance (max rel. difference)", 0.0, max(diff, vdiff), tol=1e-6, mode="max",
                  note="round-off level; bitwise equality is not guaranteed (factorisation-reuse history differs "
                       "after a restart)")
        # demo figure
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        ax[0].plot(tr[:, 0], tr[:, 5] * 1e-6 * 1e6, "o-")
        ax[0].set_xlabel("V_G [V]")
        ax[0].set_ylabel("I_D [uA/um]")
        ax[0].set_title("demo deck: transfer, V_D = 50 mV")
        for k in ("output/00", "output/01"):
            a = iv[k][1]
            ax[1].plot(a[:, 1], a[:, 5] * 1e-6 * 1e6, "s-", label=f"V_G = {a[0, 0]:g} V")
        ax[1].set_xlabel("V_D [V]")
        ax[1].set_ylabel("I_D [uA/um]")
        ax[1].legend()
        ax[1].set_title("demo deck: output")
        fig.tight_layout()
        rep.save_figure(fig, "demo_iv.png", caption="I-V of decks/demo_gfet.yaml read back from results.h5")
        plt.close(fig)
        # CLI
        cli = [PY, "-m", "graphen_dd_workflow.cli"]
        c1 = subprocess.run(cli + ["validate", str(DECKS / "D1_template.yaml")], capture_output=True, text=True)
        badp = tmp / "bad.yaml"
        bd = copy.deepcopy(raw_d2)
        bd["template"]["gate_stack"][1] = {"material": "HfO2", "thickness": "7.5 nm"}
        badp.write_text(yaml.safe_dump(bd), encoding="utf-8")
        c2 = subprocess.run(cli + ["validate", str(badp)], capture_output=True, text=True)
        minip = tmp / "mini.yaml"
        minip.write_text(yaml.safe_dump(mini), encoding="utf-8")
        c3 = subprocess.run(cli + ["run", str(minip), "--workdir", str(tmp / "cli")], capture_output=True, text=True)
        res_cli = next((tmp / "cli" / "runs").glob("*/results.h5"))
        c4 = subprocess.run(cli + ["inspect-matrix", str(res_cli), "--entry", "transfer", "--bias", "2"],
                            capture_output=True, text=True)
        c5 = subprocess.run(cli + ["run", str(DECKS / "D2_template.yaml"), "--workdir", str(tmp / "cli")],
                            capture_output=True, text=True)
        codes = [c1.returncode, c2.returncode, c3.returncode, c4.returncode, c5.returncode]
        rep.check("CLI exit codes: validate (0), invalid deck (1), run (0), inspect-matrix (0), unsupported physics "
                  "reported (1)", True, codes == [0, 1, 0, 0, 1], mode="bool", note=f"obtained {codes}")
        rep.check("CLI inspect-matrix prints the MatrixReport of a stored bias point (psi block symmetric, Gamma "
                  "Z-matrices)", True, "phin" in c4.stdout and "|F|" in c4.stdout, mode="bool")
        # parallel variants under MPI
        vd = copy.deepcopy(mini)
        vd["variants"] = {"template.curvature": [None, {"profile": "sin2", "A": "20 nm", "L_bend": "250 nm"}]}
        varp = tmp / "variants.yaml"
        varp.write_text(yaml.safe_dump(vd), encoding="utf-8")
        mpiexec = Path(PY).parent.parent / "Library" / "bin" / "mpiexec.exe"
        if mpiexec.exists():
            c6 = subprocess.run([str(mpiexec), "-n", "2", PY, "-m", "graphen_dd_workflow.cli", "run", str(varp),
                                 "--workdir", str(tmp / "mpi")], capture_output=True, text=True, timeout=1800)
            runs = sorted((tmp / "mpi" / "runs").glob("*/results.h5"))
            ivs = [read_iv(p)["transfer/00"][1][:, 5] for p in runs]
            ok = c6.returncode == 0 and len(runs) == 2 and float(np.max(np.abs(ivs[0] - ivs[1]))) > 0
            rep.check("parallel sweep: 2 variants (flat / A = 20 nm) on 2 MPI ranks, two independent cached runs", True,
                      ok, mode="bool", note=c6.stdout.strip().replace("\n", " | ")[:300])
        rep.save_text("cli_session.md", "\n".join([
            "# graphen-dd command line (step 16)", "",
            "```", "$ graphen-dd validate decks/D1_template.yaml", c1.stdout.strip(), "```", "",
            "```", "$ graphen-dd validate bad.yaml   # D2 with 7.5 nm HfO2 and EOT 4.3 nm", c2.stdout.strip()[:900],
            "```", "", "```", "$ graphen-dd run mini.yaml --workdir cli", c3.stdout.strip(), "```", "",
            "```", "$ graphen-dd inspect-matrix cli/runs/<run>/results.h5 --entry transfer --bias 2",
            c4.stdout.strip()[:3000], "```", "",
            "```", "$ graphen-dd run decks/D2_template.yaml", c5.stdout.strip(), "```", ""]) + "\n",
            description="CLI transcript")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # --- deck examples ------------------------------------------------------------------------------------------------
    md = ["# Deck examples (workflow/decks)", "", "| deck | variants | gate stack (derived) | EOT [nm] | t_sub [nm] | "
          "gate WF [eV] | bias points |", "|---|---|---|---|---|---|---|"]
    for name, nv, der in rows:
        if isinstance(der, str):
            md.append(f"| {name} | invalid | {der[:80]} | | | | |")
            continue
        st = ", ".join(f"{l['material']} {l['thickness_nm']:.3f}" + ("*" if l["derived"] else "")
                       for l in der["gate_stack"])
        md.append(f"| {name} | {nv} | {st} | {der['EOT_nm']:.3f} | {der['t_sub_nm']:g} | "
                  f"{der['gate_work_function_eV']:.3f} | {der['bias_points']} |")
    md += ["", "`*` derived from the EOT.", "", "## Rejected decks (first line of the validation error)", ""]
    md += [f"- **{k}**: `{m[:200]}`" for k, m in bad.items()]
    md += ["", "## Unit parsing", "", "| field unit | input | expected | parsed |", "|---|---|---|---|"]
    units = {"L": "nm", "V": "V", "E": "eV", "n": "cm^-2", "mu": "cm^2/(V s)", "t": "s", "rc": "ohm um",
             "rho": "ohm cm^2", "C": "nF/cm^2"}
    md += [f"| {units[f]} | `{v}` | {e:g} | {g:g} |" for f, v, e, g in unit_rows]
    md += ["", "## demo_gfet.yaml", "", "```yaml", (DECKS / "demo_gfet.yaml").read_text(encoding="utf-8").strip(),
           "```", ""]
    rep.save_text("deck_examples.md", "\n".join(md) + "\n", description="decks, derived quantities, rejections, units")

    rep.assumptions += [
        "A-1601: one global deck temperature in 150-500 K (default 300 K); outside 250-400 K a mobility warning "
        "is issued.",
        "A-1602: gate work function 'auto_center_CNP' = Phi0 + e V_c, V_c the centre of the first V_G sweep (flat band "
        "of the graphene gate stack; back gate and fixed charges ignored).",
        "A-1603 (owner decision): metal walls and pad tops are Dirichlet psi electrodes except their vertices on "
        "Gamma; "
        "the sheet couples to contacts only through the contact model (lumped line at the inner pad edge or "
        "footprint).",
        "A-1604: S1b decks map to the puddle model S1p with the residual density n0 (A-0105); per-edge constant "
        "mobility between environments is the harmonic mean; junction treatment (deck junctions.default) applies to "
        "edges between segments of different sheet material.",
    ]
    rep.limitations += [
        "Physics wired in the runner (steps 16 / 19): S1 / S1b(S1p) / S2 statistics, constant mobility, split 2D/3D "
        "mobility and Dorgan v_sat with probe environments, R1 / R2, SG / TE / TFE junctions, fixed sheets on Gamma, "
        "effective layer permittivities, lumped / ideal / footprint contacts.  TOS and D_it sheets, polarization "
        "calibration, S3 and Schottky contacts raise NotSupported (step 20): the D2 / D3 template decks validate but "
        "do not run yet.",
        "Mesh adaptivity (deck mesh.adapt) is not yet driven by the runner (the loop exists in meshing/adapt.py).",
        "Linear backend 'auto' maps to PARDISO (the SolverAdvisor is not consulted yet).",
        "Restart resumes inside a bias entry from the last stored state; a changed deck gives a new run key (no "
        "partial "
        "reuse across decks).",
    ]
    rep.notes += [
        "Stage keys: geometry = template + sheet segments + charge-sheet geometry + orientation + geometry code + gmsh "
        "version; mesh = geometry key + mesh spec + dimension + W + meshing code; results = mesh key + physics + bias "
        "plan + solver settings + solver sources + workflow run code (build, runner, deck, mesh I/O).",
        "Cache directories and stage outputs are published by rename, so concurrent MPI ranks never see partial "
        "stages.",
    ]
    rep.tests += ["tests/unit/test_deck_runner.py"]
    rep.finalize(command="cd workflow && python -m graphen_dd_workflow.devtools.make_report step16")
    return rep
