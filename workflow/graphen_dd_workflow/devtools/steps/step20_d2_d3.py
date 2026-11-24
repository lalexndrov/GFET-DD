"""Step 20: D2 and D3 templates with a reduced sensitivity matrix: parasitics (R_C), TOS
gate overlap, gated mobility, tau_r, TOS level; D3 SS(n_tr, shape) map, TE / TFE / SG junctions, ballistic correction,
back boundary.  Runs are distributed over MPI ranks (python -m ... under mpiexec).  Reports in studies/D2_*, D3_*."""

from __future__ import annotations

import copy
import json
import math

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.parallel.mpi import is_root, parallel_map

from graphen_dd_workflow.deck import Deck, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT, workflow_report
from graphen_dd_workflow.post import metrics as M
from graphen_dd_workflow.post.solution import RunView
from graphen_dd_workflow.runner import Runner, read_iv

STUDIES = WORKFLOW_ROOT.parent / "studies"
D2DIR, D3DIR = STUDIES / "D2_tos_wse2_gfet", STUDIES / "D3_seg_fet"


def _set(d: dict, path: str, value):
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur[int(k)] if isinstance(cur, list) else cur[k]
    if isinstance(cur, list):
        cur[int(keys[-1])] = value
    else:
        cur[keys[-1]] = value


def reduced(raw: dict, step: float, lin: bool = True, sat: bool = True, lo=-1.0, hi=None) -> dict:
    d = copy.deepcopy(raw)
    hi = hi if hi is not None else d["bias_plan"][0]["V_G"]["sweep"][1]
    bp = []
    if lin:
        bp.append({"name": "transfer_lin", "V_D": 0.05, "V_G": {"sweep": [lo, hi, step]}})
    if sat:
        bp.append({"name": "transfer_sat", "V_D": 1.0, "V_G": {"sweep": [lo, hi, step]}})
    d["bias_plan"] = bp
    return d


def variants_d2(base: dict) -> dict[str, dict]:
    red = reduced(base, 0.1)
    out = {"base_full": base, "base": red}
    for lab, path, val in (("R_C W = 50 ohm um", "contacts", None), ("R_C W = 500 ohm um", "contacts", None),
                           ("TOS overlap -20 nm", "template.tos_gate_overlap", "-20 nm"),
                           ("TOS overlap +20 nm", "template.tos_gate_overlap", "20 nm"),
                           ("mu_gated = 2000", "sheet.environments.hBN_WSe2_HfO2.mobility", None),
                           ("mu_gated = 17000", "sheet.environments.hBN_WSe2_HfO2.mobility", None),
                           ("tau_r = 0.1 ps", "tau", "0.1 ps"), ("tau_r = 10 ps", "tau", "10 ps"),
                           ("E_TOS = 5.6 eV (nominal)", "charge_sheets.0.E", "-5.6 eV")):
        d = copy.deepcopy(red)
        if path == "contacts":
            rcw = lab.split("=")[1].split()[0]
            for t in ("S", "D"):
                d["contacts"][t]["R_C_W"] = f"{rcw} ohm*um"
        elif path.endswith(".mobility"):
            mu = float(lab.split("=")[1])
            _set(d, path, {"model": "constant", "mu_n": mu, "mu_p": mu})
        elif path == "tau":
            for e in d["sheet"]["environments"].values():
                e["recombination"]["tau_r"] = val
        else:
            _set(d, path, val)
        out[lab] = d
    return out


def variants_d3(base: dict) -> dict[str, dict]:
    red = reduced(base, 0.05)
    out = {"ideal_full": base, "ideal": red}
    for n_tr in ("1e12", "3e12", "1e13"):
        for shape in ("uniform", "gaussian_midgap"):
            d = reduced(base, 0.02, sat=False)
            d["charge_sheets"][0].update({"n_tr": f"{n_tr} cm^-2", "shape": shape, "width": "0.1 eV"})
            out[f"Dit {n_tr} {shape}"] = d
    for j in ("tfe", "sg"):
        d = copy.deepcopy(red)
        d["junctions"]["default"] = j
        out[f"junction {j}"] = d
    d = copy.deepcopy(red)
    d["sheet"]["environments"]["SEG"]["mobility"]["ballistic"] = True
    out["ballistic on"] = d
    d = copy.deepcopy(red)
    d["template"]["back_boundary"] = {"type": "neumann"}
    out["back Neumann"] = d
    d = copy.deepcopy(base)                  # p-switch convention: holes injected from the grounded source
    d["bias_plan"] = [{"name": "transfer_sat", "V_D": -1.0, "V_G": {"sweep": [-1.0, 1.0, 0.02]}}]
    out["ideal V_D = -1 V"] = d
    return out


def _metrics(res_path: str, V_DD: float = 1.0) -> dict:
    iv = read_iv(res_path)
    out = {}
    for k, name in (("transfer_lin/00", "lin"), ("transfer_sat/00", "sat")):
        if k in iv:
            a = iv[k][1]
            out[name] = M.transfer_metrics(a[:, 0], np.abs(a[:, 5]), {"V_DD": V_DD, "switch": "auto", "step": 1e-3,
                                                                     "zero_gap_SS_mV_dec": 1000.0})
            out[name]["I_max"] = float(np.max(np.abs(a[:, 5])))
            out[name]["cons"] = float(np.max(a[np.abs(a[:, 5]) > 1e-3 * np.max(np.abs(a[:, 5])), 8]))
            out[name]["V_G"] = a[:, 0].tolist()
            out[name]["I_D"] = a[:, 5].tolist()
    return out


def run():
    raw2 = load_yaml(D2DIR / "decks" / "D2_template.yaml")
    raw3 = load_yaml(D3DIR / "decks" / "D3_template.yaml")
    jobs = [("D2", k, d) for k, d in variants_d2(raw2).items()] + [("D3", k, d) for k, d in variants_d3(raw3).items()]
    # longest first (better balance over ranks)
    jobs.sort(key=lambda j: -Deck.model_validate(j[2]).n_bias_points())

    def one(job):
        dev, lab, d = job
        r = Runner((D2DIR if dev == "D2" else D3DIR) / "work")
        try:
            o = r.run(Deck.model_validate(d))
            return dev, lab, str(o.results), ""
        except Exception as e:                                   # report instead of aborting the campaign
            return dev, lab, "", f"{type(e).__name__}: {e}"
    results = parallel_map(one, jobs)
    if not is_root():
        return None
    runs = {(dev, lab): (p, err) for dev, lab, p, err in results}
    met = {k: _metrics(p) for k, (p, err) in runs.items() if p}
    failed = {f"{k[0]} {k[1]}": err for k, (p, err) in runs.items() if not p}

    # ===================================== D2 =====================================================================
    rep = workflow_report(20, "d2_d3", "D2 and D3 templates with the sensitivity matrix",
                          "D2 (TOS/WSe2 modulation-doped GFET) and D3 (SEG-FET with QFSG access) through the workflow: "
                          "baseline transfer / output curves and the reduced sensitivity matrix (D2: R_C, "
                          "TOS gate overlap, gated mobility, tau_r, TOS level; D3: SS(n_tr, shape) map, TE / TFE / SG "
                          "junctions, ballistic correction, back boundary), metrics and the comparison with the "
                          "target expectations.", reports_dir=STUDIES / "reports")
    rep.add_input("D2 deck", "studies/D2_tos_wse2_gfet/decks/D2_template.yaml")
    rep.add_input("D3 deck", "studies/D3_seg_fet/decks/D3_template.yaml")
    rep.add_input("runs", f"{len(jobs)} runs ({sum(1 for j in jobs if j[0] == 'D2')} D2, "
                  f"{sum(1 for j in jobs if j[0] == 'D3')} D3), sensitivity runs with V_G steps of 0.1 V (D2) / "
                  "0.05 V (D3), SS map 20 mV")
    rep.check("all runs of the campaign converged (every bias point)", 0, len(failed), tol=0, mode="max",
              note="; ".join(f"{k}: {v[:120]}" for k, v in failed.items()) or "none failed")
    rep.check("current conservation at every point with |I_D| > 1e-3 max (all runs)", 0.0,
              max(v[s]["cons"] for v in met.values() for s in v), tol=1e-8, mode="max")
    b2 = met.get(("D2", "base_full"))
    rows2 = []
    if b2:
        s2 = b2["sat"]["onoff"]
        v2 = RunView(runs[("D2", "base_full")][0])
        _, lin = v2.iv("transfer_lin")
        k = int(np.argmin(np.abs(lin[:, 0] + 1.0)))
        u, V = v2.state("transfer_lin", 0, k)
        pr = v2.gamma_profile(u)
        sa, sb = v2.segment_s("access_S")
        mid = (pr["s"] > sa + 50) & (pr["s"] < sb - 50)
        p_acc = float(np.mean(pr["p_cm2"][mid]))
        from graphen_dd.devtools.steps.step09_contacts_sheets import tos_stack

        p9 = tos_stack(2.0, 5e13, 5.3854)["p_cm2"]
        rep.check("D2: hole density in the TOS-doped access region (V_G = -1 V, V_D = 50 mV) vs the 1D TOS stack of "
                  "the step-9 calibration at t = 2.0 nm", p9, p_acc, tol=0.05, unit="cm^-2", mode="rel",
                  note="first-order estimate 1e13; the Choi-calibrated TOS level (DEV-006) gives 8.0e12 at 2.0 nm")
        racc = v2.access_resistance(u, "access_S")["drop_ohm_um"]
        vp = v2.virtual_probe(u, "access_S")
        # Caughey-Thomas (beta = 1) with the Dorgan v_sat of the hBN SO mode (100 meV) and prefactor 0.2634: the
        # access field at V_D = 50 mV (~8 kV/m) already lowers the 17 000 cm^2/Vs mobility by ~20 %
        e0, hb, kT, vF, W_so = 1.602176634e-19, 1.054571817e-34, 0.025852, 1e6, 0.100
        n_m2 = p_acc * 1e4
        Om = W_so * e0 / hb
        vsat = (0.2634 * (2 / math.pi) * Om / math.sqrt(math.pi * n_m2)
                * math.sqrt(1 - Om ** 2 / (4 * math.pi * n_m2 * vF ** 2)) / (1 + 1 / math.expm1(W_so / kT)))
        J = abs(v2.drain_current(u))
        F = J * vp["R_sh_4pt"]
        mu0 = 17000e-4
        mu_ct = mu0 / (1 + mu0 * F / vsat)
        rsh_exp = 1.0 / (e0 * n_m2 * mu_ct)
        rep.check("D2: access sheet resistance (virtual 4-point probe, mid access) vs 1/(e p mu_CT(F)), mu_0 = 17 000, "
                  "Dorgan v_sat (hBN 100 meV, prefactor 0.2634)", rsh_exp, vp["R_sh_4pt"], tol=0.02, unit="ohm/sq",
                  mode="rel", note=f"F = {F / 1e3:.2f} kV/m, v_sat = {vsat * 100:.3g} cm/s, mu_eff = {mu_ct * 1e4:.0f} "
                                   f"cm^2/Vs (low-field 1/(e p mu_0) = {1 / (e0 * n_m2 * mu0):.1f}); "
                                   f"R_acc W per side {racc:.1f} ohm um (first-order estimate ~9 at p = 1e13, low field)")
        rows2.append(("I_on/I_off (V_D = 1 V, 1 V window)", "5-15", "3-10",
                      f"{s2['ratio']:.3g} (tau_r 0.1 / 10 ps: see sensitivity)"))
        rows2.append(("R_acc per side", "-", "~9 ohm um", f"{racc:.1f} ohm um"))
        rows2.append(("I_on (V_D = 1 V)", "-", "~1 mA/um (v_sat-limited)", f"{b2['sat']['I_max'] * 1e-3:.3f} mA/um"))
        rows2.append(("g_m,max (V_D = 1 V)", "large", "-", f"{abs(b2['sat']['gm']['gm_max']) * 1e-3:.3g} mS/um"))
        # junction-limited n branch: n density in the access next to the gate (off state)
        rep.notes.append(
            f"D2 baseline: I_on/I_off = {s2['ratio']:.3g} ({s2['switch']}-branch window [{s2['V_on']:.2f}, "
            f"{s2['V_off']:.2f}] V), I_min = {s2['I_min'] * 1e-3:.4f} mA/um at {s2['V_min']:.2f} V.  The n-branch is "
            "blocked at the p+ (TOS) access / n channel junctions: the electron current must convert into hole current "
            "through R1 interband relaxation (tau_r), and the minority electron density in the p+ access is tiny "
            "(n ~ n_i^2/p); DD with R1 has no Klein (interband) tunnelling, which makes real graphene p-n junctions "
            "transparent.  The tau_r sensitivity quantifies this.")
    sens = []
    base = met.get(("D2", "base"))
    for (dev, lab), m in met.items():
        if dev != "D2" or lab in ("base", "base_full") or base is None:
            continue
        sens.append((lab, m["sat"]["I_max"] / base["sat"]["I_max"] - 1, m["sat"]["onoff"]["ratio"],
                     m["sat"]["onoff"]["I_min"] / base["sat"]["onoff"]["I_min"] - 1))
    if base:
        tf = {lab: met[("D2", lab)]["sat"]["onoff"]["ratio"] for lab in ("tau_r = 0.1 ps", "tau_r = 10 ps")
              if ("D2", lab) in met}
        rep.check("D2: shorter tau_r makes the n-branch less blocked (I_on/I_off decreases 10 -> 1 -> 0.1 ps)", True,
                  len(tf) == 2 and tf["tau_r = 10 ps"] >= base["sat"]["onoff"]["ratio"] >= tf["tau_r = 0.1 ps"],
                  mode="bool", note=f"ratios {tf.get('tau_r = 10 ps', math.nan):.3g} / "
                                    f"{base['sat']['onoff']['ratio']:.3g} / {tf.get('tau_r = 0.1 ps', math.nan):.3g}")
        rc = {lab: met[("D2", lab)]["sat"]["I_max"] for lab in ("R_C W = 50 ohm um", "R_C W = 500 ohm um")
              if ("D2", lab) in met}
        rep.check("D2: I_on decreases monotonically with R_C W (50 / 150 / 500 ohm um)", True,
                  len(rc) == 2 and rc["R_C W = 50 ohm um"] > base["sat"]["I_max"] > rc["R_C W = 500 ohm um"],
                  mode="bool")
    # ===================================== D3 =====================================================================
    b3 = met.get(("D3", "ideal_full"))
    rows3 = []
    if b3:
        s3 = b3["sat"]["onoff"]
        sp = met.get(("D3", "ideal V_D = -1 V"), {}).get("sat", {}).get("onoff", {})
        rep.check("D3 ideal p-switch (V_D = -1 V, holes from the grounded source): I_on/I_off in the 1 V window "
                  ">= 1e4 (target 1e4-1e6)", 1e4, sp.get("ratio", math.nan), tol=1e4, mode="min",
                  note=f"window [{sp.get('V_on', math.nan):.2f}, {sp.get('V_off', math.nan):.2f}] V; with V_D = +1 V "
                       f"the drain is the hole source and the ratio is {s3['ratio']:.3g}")
        rep.notes.append(
            "D3 ideal at |V_D| = 1 V: the off current is the ambipolar (electron) branch. qV_D = 1 eV exceeds the SEG"
            " gap (0.6 eV), so with the gate in the window the channel conduction band passes below the drain-side "
            "electron quasi-Fermi level and electrons leak over the 0.2 eV QFSG/SEG conduction-band offset; I_min is "
            "set by this branch, not by the hole barrier.  The 1 V window therefore gives I_on/I_off ~ 9e2 for both "
            "signs of V_D, while the linear regime (V_D = 50 mV) reaches ~4e4.  The target range 1e4-1e6 is "
            "consistent with the low-V_D value; no parameter was tuned to reach it.")
        ssl = b3["lin"]["ss"]["SS_min_mV_dec"]
        rep.check("D3 ideal: SS (V_D = 50 mV) in 60 ... 75 mV/dec (first-order estimate 62-70)", 67.5, ssl, tol=7.5,
                  unit="mV/dec", mode="abs")
        v3 = RunView(runs[("D3", "ideal_full")][0])
        _, lin3 = v3.iv("transfer_lin")
        k = int(np.argmin(np.abs(lin3[:, 0])))
        u3, _ = v3.state("transfer_lin", 0, k)
        pr3 = v3.gamma_profile(u3)
        sa, sb = v3.segment_s("access_S")
        mid = (pr3["s"] > sa + 60) & (pr3["s"] < sb - 60)
        rep.check("D3: QFSG hole density in the access region (V_G = 0, V_D = 50 mV) vs the polarization calibration "
                  "5e12 cm^-2", 5e12, float(np.mean(pr3["p_cm2"][mid])), tol=0.1, unit="cm^-2", mode="rel",
                  note="gate fringe and back plane act in the device, the calibration is 1D ungated")
        rows3.append(("I_on/I_off (1 V window), V_D = -1 V (p-switch)", "1e4-1e6", "1e4-1e7 (ideal)",
                      f"{sp.get('ratio', math.nan):.3g}"))
        rows3.append(("I_on/I_off (1 V window), V_D = +1 V", "-", "-", f"{s3['ratio']:.3g}"))
        rows3.append(("SS ideal (V_D = 50 mV)", "65-155", "62-70", f"{ssl:.1f} mV/dec"))
        rows3.append(("I_on (V_D = 1 V)", "-", "-", f"{b3['sat']['I_max'] * 1e-3:.4f} mA/um"))
    ssmap = {}
    for n_tr in ("1e12", "3e12", "1e13"):
        for shape in ("uniform", "gaussian_midgap"):
            m = met.get(("D3", f"Dit {n_tr} {shape}"))
            if m:
                ssmap[(n_tr, shape)] = m["lin"]["ss"]["SS_min_mV_dec"]
    if len(ssmap) == 6:
        mono = all(ssmap[("1e12", s)] < ssmap[("3e12", s)] < ssmap[("1e13", s)] for s in ("uniform", "gaussian_midgap"))
        rep.check("D3 SS(n_tr, shape) map: SS increases with n_tr for both shapes", True, mono, mode="bool",
                  note=", ".join(f"{n} {s[:5]}: {v:.0f}" for (n, s), v in ssmap.items()))
        rows3.append(("SS defective (n_tr 1e12-1e13)", "65-155", "80-260",
                      f"{min(ssmap.values()):.0f}-{max(ssmap.values()):.0f} mV/dec"))
    jn = {j: met[("D3", f"junction {j}")]["sat"]["I_max"] for j in ("tfe", "sg") if ("D3", f"junction {j}") in met}
    if ("D3", "ideal") in met and len(jn) == 2:
        Ite = met[("D3", "ideal")]["sat"]["I_max"]
        tfe_ge_te = jn["tfe"] >= Ite * (1 - 1e-6)
        rep.check("D3: TFE (thermionic-field emission) on current >= TE on current", True, tfe_ge_te, mode="bool",
                  note=f"I_on TE / TFE / SG = {Ite * 1e-3:.4g} / {jn['tfe'] * 1e-3:.4g} / "
                                    f"{jn['sg'] * 1e-3:.4g} mA/um")
    if ("D3", "ballistic on") in met and ("D3", "ideal") in met:
        Ib, I0 = met[("D3", "ballistic on")]["sat"]["I_max"], met[("D3", "ideal")]["sat"]["I_max"]
        rep.check("D3: ballistic correction lowers the on current (1/mu_eff = 1/mu + 1/mu_ball)", True, Ib < I0,
                  mode="bool", note=f"change {Ib / I0 - 1:+.1%}")
    # --- tables and figures -------------------------------------------------------------------------------------------
    md = ["# Target expectations vs this work", "", "## D2", "",
          "| quantity | target | first-order estimate | this work |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows2]
    md += ["", "## D3", "", "| quantity | target | first-order estimate | this work |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows3]
    md += ["", "## D2 sensitivity (reduced sweeps, V_D = 1 V)", "",
           "| variant | dI_on / I_on | I_on/I_off | dI_min / I_min |", "|---|---|---|---|"]
    md += [f"| {a} | {b:+.1%} | {c:.3g} | {d:+.1%} |" for a, b, c, d in sorted(sens)]
    md += ["", "## D3 variants (reduced sweeps)", "", "| variant | I_on [mA/um] | I_on/I_off | SS lin [mV/dec] |",
           "|---|---|---|---|"]
    for (dev, lab), m in sorted(met.items()):
        if dev == "D3":
            s = m.get("sat") or m["lin"]
            ss_lin = m["lin"]["ss"]["SS_min_mV_dec"] if "lin" in m else math.nan
            md.append(f"| {lab} | {s['I_max'] * 1e-3:.4g} | {s['onoff'].get('ratio', math.nan):.3g} | "
                      f"{ss_lin:.1f} |")
    rep.save_text("expectations_and_sensitivity.md", "\n".join(md) + "\n",
                  description="target comparison, D2 sensitivity table, D3 variant table")
    rep.save_json("campaign_metrics.json", {f"{d} {l}": m for (d, l), m in met.items()},
                  description="metrics of every run (incl. the I-V tables)")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    if b2:
        for (dev, lab), m in met.items():
            if dev == "D2" and lab in ("base", "tau_r = 0.1 ps", "tau_r = 10 ps", "TOS overlap +20 nm"):
                ax[0].semilogy(m["sat"]["V_G"], np.abs(m["sat"]["I_D"]) * 1e-3, label=lab)
        ax[0].set_xlabel("V_G [V]")
        ax[0].set_ylabel("|I_D| [mA/um]")
        ax[0].set_title("D2 transfer, V_D = 1 V")
        ax[0].legend(fontsize=7)
    if b3:
        for lab in ("ideal_full", "Dit 1e12 uniform", "Dit 1e13 uniform", "Dit 1e13 gaussian_midgap"):
            if ("D3", lab) in met:
                m = met[("D3", lab)]["lin"]
                ax[1].semilogy(m["V_G"], np.abs(m["I_D"]) * 1e-3, label=lab.replace("_full", ""))
        ax[1].set_xlabel("V_G [V]")
        ax[1].set_ylabel("|I_D| [mA/um]")
        ax[1].set_title("D3 transfer, V_D = 50 mV")
        ax[1].legend(fontsize=7)
    if len(ssmap) == 6:
        arr = np.array([[ssmap[(n, s)] for n in ("1e12", "3e12", "1e13")] for s in ("uniform", "gaussian_midgap")])
        im = ax[2].imshow(arr, cmap="viridis", aspect="auto")
        for i in range(2):
            for j in range(3):
                ax[2].text(j, i, f"{arr[i, j]:.0f}", ha="center", va="center", color="w")
        ax[2].set_xticks(range(3), ["1e12", "3e12", "1e13"])
        ax[2].set_yticks(range(2), ["uniform", "midgap Gauss."])
        ax[2].set_xlabel("n_tr [cm^-2]")
        ax[2].set_title("D3 SS(n_tr, shape) [mV/dec]")
        fig.colorbar(im, ax=ax[2])
    fig.tight_layout()
    rep.save_figure(fig, "d2_d3_overview.png", caption="D2 transfer with tau_r / TOS-overlap variants, D3 transfer "
                    "ideal vs defective interfaces, D3 SS map")
    plt.close(fig)
    if b2:
        v2 = RunView(runs[("D2", "base_full")][0])
        _, sat = v2.iv("transfer_sat")
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
        for vg in (-1.0, 1.0):
            k = int(np.argmin(np.abs(sat[:, 0] - vg)))
            u, _ = v2.state("transfer_sat", 0, k)
            pr = v2.gamma_profile(u)
            ax[0 if vg < 0 else 1].semilogy(pr["s"], pr["n_cm2"], label="n")
            ax[0 if vg < 0 else 1].semilogy(pr["s"], pr["p_cm2"], label="p")
            ax[0 if vg < 0 else 1].set_title(f"D2, V_G = {vg:g} V, V_D = 1 V")
            ax[0 if vg < 0 else 1].set_xlabel("s [nm]")
            ax[0 if vg < 0 else 1].legend()
        ax[0].set_ylabel("density [cm^-2]")
        fig.tight_layout()
        rep.save_figure(fig, "d2_densities.png", caption="carrier densities along Gamma of D2: p+ access / p channel "
                        "(on) and p+ / n / p+ junctions (n branch)")
        plt.close(fig)
    rep.assumptions += [
        "A-2001: D3 gate work function 'auto_center_midgap' = chi + E_g/2 + e V_c of the channel (midgap at the window "
        "centre; V_T,p and V_T,n must lie inside [-1, 1] V).",
        "A-2002: polarization doping calibrated in the 1D ungated stack (back plane through the substrate, open "
        "above); "
        "identical to the step-9 mesh calibration (1e-12).",
        "A-2003: D2 uses the D1-CAL v_sat prefactor 0.2634 (DEV-005) and the step-9 TOS level E_TOS = 5.385 eV (fit to "
        "Choi Fig. 4a, N_TOS = 5e13, w = 0.2 eV); the nominal 5.6 eV is a sensitivity variant.",
        "A-2004: graphene with n0 below the thermal density 2 n_i (hBN, QFSG: sigma_p = 25 meV) uses the clean "
        "Dirac cone S1.",
        "A-2005: the density floor of the Dorgan v_sat is the database value 5e11 cm^-2 (above the formula's validity "
        "threshold), not the puddle n0.",
    ]
    rep.limitations += [
        "Reduced sensitivity matrix: no curvature, gate-length, contact-model, T-band and 3D studies here (curvature "
        "and "
        "3D: step 21); sensitivity runs use coarser V_G steps.",
        "S3 (digitised SEG DOS, Zhao Fig. 3c) is not available: the PDF figure cannot be rendered in this environment "
        "(no poppler / PyMuPDF); D3 uses the parabolic S2 model.",
        "DD with R1 has no interband (Klein) tunnelling at graphene p-n junctions: the D2 n-branch is junction-limited "
        "and its current depends on tau_r.",
        "Distributed / Schottky contacts and the strain hook are not part of the campaign.",
    ]
    rep.tests += ["tests/unit/test_d2_d3_study.py"]
    rep.finalize(command="mpiexec -n 4 python -m graphen_dd_workflow.devtools.make_report step20")
    return rep
