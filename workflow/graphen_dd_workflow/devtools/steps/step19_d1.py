"""Step 19: D1-CAL validation against Meric et al. 2008 through the full workflow, D1 template baseline
(constant- and split-mobility variants), mesh-convergence tables.  Report and runs in studies/D1_meric_gfet."""

from __future__ import annotations

import copy
import json
import math

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.constants import EPS0, PHI0_EV, Q_E
from graphen_dd.devtools.cases import graphene
from graphen_dd.devtools.d1cal import (D1CAL, D1CAL_FIT, VGS_FIG4A, access_density, access_mobility,
                                       closed_form_curve, eps_ox_eff, gate_environment, gate_offset, load_fig4a,
                                       sigma_fixed, transport)
from graphen_dd.physics.split_mobility import saturation_velocity

from graphen_dd_workflow.deck import Deck, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT, workflow_report
from graphen_dd_workflow.post import metrics as M
from graphen_dd_workflow.post.solution import RunView
from graphen_dd_workflow.post.summary import write_metrics
from graphen_dd_workflow.runner import Runner, read_iv

STUDY = WORKFLOW_ROOT.parent / "studies" / "D1_meric_gfet"
DECKS = STUDY / "decks"


def _curve_dev(Vd, Id, Vref, Iref):
    """max |I - I_ref| / max I_ref on the common V range."""
    m = (Vref >= Vd.min() - 1e-9) & (Vref <= Vd.max() + 1e-9)
    return float(np.max(np.abs(np.interp(Vref[m], Vd, Id) - Iref[m])) / np.max(np.abs(Iref)))


def run():
    from graphen_dd.parallel.mpi import is_root

    if not is_root():                     # serial step: under mpiexec only rank 0 runs (shared results.h5 files)
        return None
    rep = workflow_report(19, "d1", "D1-CAL validation (Meric 2008), D1 template baseline, mesh convergence",
                          "Benchmark D1 through the complete workflow (deck -> gmsh geometry and mesh -> runner -> "
                          "metrics): (1) D1-CAL - the calibrated parameter set of step 8 on a gmsh mesh against the "
                          "digitised output curves of Meric et al., Fig. 4a, and the closed-form charge-sheet model; "
                          "(2) the D1 template with constant mobility (default) and the split 2D/3D model "
                          "(variant): transfer and output curves, I_on/I_off, SS, R_acc, R_C, C_q, kink; (3) mesh "
                          "convergence of the terminal current (Richardson, GCI).", reports_dir=STUDY / "reports")
    p = dict(D1CAL)
    p.update(D1CAL_FIT)
    r = Runner(STUDY / "work")

    # --- 1. D1-CAL ---------------------------------------------------------------------------------------------------
    dcal = Deck.model_validate(load_yaml(DECKS / "D1_cal.yaml"))
    oc = r.run(dcal)
    iv = read_iv(oc.results)
    data, model = load_fig4a("data"), load_fig4a("model")
    rows, dev_d, dev_m, dev_cf = [], [], [], []
    curves = {}
    for ci, vg in enumerate(VGS_FIG4A):
        a = iv[f"output/{ci:02d}"][1]
        Vsd, Id = -a[:, 1], -a[:, 5] * p["W_m"] * 1e3                      # mA, drain at -V_sd
        curves[vg] = (Vsd, Id)
        vd, idd = data[vg]
        dev_d.append(_curve_dev(Vsd, Id, vd, idd))
        vm, im = model[vg]
        dev_m.append(_curve_dev(vm, im, vd, idd))
        cf = closed_form_curve(p, vg, Vsd)
        dev_cf.append(float(np.max(np.abs(Id - cf)) / np.max(np.abs(cf))))
        rows.append((vg, dev_d[-1], dev_m[-1], dev_cf[-1]))
    rep.check("D1-CAL (gmsh mesh, runner) vs closed-form charge-sheet model, V_gs <= -1.5 V", 0.0, max(dev_cf[1:]),
              tol=0.02, mode="max", note=f"V_gs = 0: {dev_cf[0]:.3f} (drain-end ambipolar region, step 8)")
    rep.check("D1-CAL vs digitised Fig. 4a, V_gs <= -1.5 V: max |dI| / I_max per curve", 0.0, max(dev_d[1:]),
              tol=0.15, mode="max", note="target: Fig. 4a quantitatively within 15 %")
    rep.check("D1-CAL vs Fig. 4a, V_gs = 0: not worse than Meric's own model", dev_m[0], dev_d[0], tol=dev_m[0],
              mode="max", note=f"Meric model {dev_m[0]:.3f}")
    # series resistance at V_bg = -40 V from the solution (calibration consistency)
    v = RunView(oc.results)
    _, a3 = v.iv("output", 3)
    k = int(np.argmin(np.abs(a3[:, 1] + 0.1)))
    u, Vb = v.state("output", 3, k)
    racc = v.access_resistance(u, "access_S")["drop_ohm_um"]
    rc = v.contact_resistance(u, Vb, "S")
    Rs = (racc + rc) * 1e-6 / p["W_m"]
    rep.check("D1-CAL: R_s = R_C + R_acc from the solution (V_gs = -3 V, V_sd = 0.1 V) vs the calibrated 780.4 ohm",
              p["R_s_ohm"], Rs, tol=0.03, unit="ohm", mode="rel",
              note=f"R_C W = {rc:.1f} ohm um, R_acc W = {racc:.0f} ohm um "
                   f"(access p = {access_density(p) / 1e16:.3g}e12 cm^-2)")
    tr, env = transport(p, p["mu_ch_cm2"]), gate_environment()
    vs13 = float(saturation_velocity(np.array([1e17]), tr, env)[0][0]) * 100
    calib = [("mu_channel", f"{p['mu_ch_cm2']:g} cm^2/Vs", "Meric 2008 (low-field fit)"),
             ("v_sat prefactor", f"{p['vsat_prefactor']:.4f}", "fit to Fig. 4a (DEV-005); v_sat(1e13 cm^-2) = "
                                                                f"{vs13:.3g} cm/s"),
             ("R_s (= R_acc + R_C) at V_bg = -40 V", f"{p['R_s_ohm']:.1f} ohm", "fit (paper: 700 ohm)"),
             ("R_C W", f"{p['R_CW_ohm_um']:g} ohm um", "nominal"),
             ("access mobility (from R_s)", f"{access_mobility(p):.1f} cm^2/Vs", "derived"),
             ("dV0 (top-gate Dirac point shift)", f"{p['dV0']:.4f} V", "fit (V0_top = 1.45 V + dV0)"),
             ("gate work function", f"{PHI0_EV - gate_offset(p):.4f} eV", "derived"),
             ("fixed sheet charge", f"{sigma_fixed(p) / Q_E / 1e4:.4e} cm^-2", "-C_back V0_back (V0_back = 2.7 V)"),
             ("HfO2 eps_eff", f"{eps_ox_eff(p):.4f}", "C_e = 762 nF/cm^2, t = 15 nm"),
             ("n0", "5e11 cm^-2", "Meric 2008"), ("tau_r (R1)", "1 ps", "nominal")]
    rep.save_text("calibrated_parameters.md", "\n".join(
        ["# D1-CAL calibrated parameter set", "", "| parameter | value | source |", "|---|---|---|"]
        + [f"| {a} | {b} | {c} |" for a, b, c in calib]
        + ["", "| V_gs [V] | DD vs data | Meric model vs data | DD vs closed form |", "|---|---|---|---|"]
        + [f"| {vg:g} | {d:.3f} | {m_:.3f} | {c:.3f} |" for vg, d, m_, c in rows]) + "\n",
        description="calibrated parameters and per-curve deviations")
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, vg in enumerate(VGS_FIG4A):
        vd, idd = data[vg]
        ax.plot(vd, idd, "o", ms=3, color=cols[i], alpha=0.6)
        ax.plot(*curves[vg], "-", color=cols[i], lw=1.6, label=f"V_gs = {vg:g} V")
        ax.plot(*model[vg], ":", color=cols[i], lw=1.0)
    ax.set_xlabel("V_sd [V]")
    ax.set_ylabel("I_d [mA]")
    ax.set_title("D1-CAL: Meric Fig. 4a data (o), Meric model (:), this work on a gmsh mesh (-)")
    ax.legend(fontsize=8)
    rep.save_figure(fig, "d1cal_validation.png", caption="output curves at V_bg = -40 V (W = 2.1 um, L_g = 1 um)",
                    data={"V_sd": curves[VGS_FIG4A[0]][0], **{f"I_d_mA_Vgs{vg:g}": curves[vg][1]
                                                              for vg in VGS_FIG4A}})
    plt.close(fig)

    # --- 2. D1 template baseline --------------------------------------------------------------------------------------
    d1 = Deck.model_validate(load_yaml(DECKS / "D1_template.yaml"))
    o1 = r.run(d1)
    mf = write_metrics(o1.results, rep.dir / "D1_template")
    m1 = json.loads(mf["json"].read_text(encoding="utf-8"))
    rep.files.append(("D1_template/metrics.json", "metrics of the D1 template (constant mobility)"))
    sat = m1["transfer_sat"]["onoff"]
    rep.check("D1 template: I_on/I_off (1 V window, V_D = 1 V) < 10 (first-order estimate 2-7)", 10.0,
              sat["ratio"], tol=10.0, mode="max", note=f"{sat['switch']}-branch, window [{sat['V_on']:.2f}, "
                                                       f"{sat['V_off']:.2f}] V")
    rr = m1["resistances"]
    v1 = RunView(o1.results)
    _, lin = v1.iv("transfer_lin")
    km = int(np.argmin(np.abs(lin[:, 0] - m1["transfer_lin"]["onoff"]["V_min"])))
    u0, V0 = v1.state("transfer_lin", 0, km)
    racc0 = v1.access_resistance(u0, "access_S")
    rep.check("D1 template: R_acc W per side at the CNP vs the first-order estimate (2.6 kohm um)", 2600.0,
              racc0["drop_ohm_um"], tol=0.1, unit="ohm um", mode="rel",
              note=f"at the on point (V_G = {rr['V_G']:.2f} V): {rr['R_acc_access_S']['drop_ohm_um']:.0f} ohm um")
    _, sativ = v1.iv("transfer_sat")
    Ion = float(np.max(np.abs(sativ[:, 5]))) * 1e-3                                     # mA/um
    rep.check("D1 template: I_on <= V_DD / (2 R_acc + 2 R_C) bound (first-order estimate: <= 0.19 mA/um)", 0.19, Ion,
              tol=0.19 * 1.05, unit="mA/um", mode="max")
    cq = m1["capacitance"]["C_q_CNP_F_m2"]
    rep.check("D1 template: C_q at the CNP vs S1p C_q,min (n0 = 5e11)",
              float(graphene("S1p").stats.quantum_capacitance(0.0)) * 100, cq * 100, tol=0.03, unit="uF/cm^2",
              mode="rel")
    rep.check("D1 template: SS reported with the zero-gap caveat", True, m1["transfer_sat"]["ss"]["zero_gap_caveat"],
              mode="bool", note=f"SS_min = {m1['transfer_sat']['ss']['SS_min_mV_dec']:.0f} mV/dec")
    # kink in the output curves: g_ds = dI/dV_D has an interior minimum followed by a rise
    kinks = []
    outc = {}
    for ci in range(4):
        _, a = v1.iv("output", ci)
        g = np.gradient(a[:, 5], a[:, 1])
        outc[a[0, 0]] = (a[:, 1], a[:, 5])
        i = int(np.argmin(g[2:-2])) + 2
        kinks.append(bool(g[i] < g[i - 2] and g[-1] > g[i] * 1.2))
    rep.check("D1 template: kink (g_ds minimum followed by a rise) in an output curve near the CNP", True,
              any(kinks), mode="bool", note=f"per V_G (0, 0.5, 1, 1.5 V): {kinks}")
    # split-mobility variant
    d1s = Deck.model_validate(load_yaml(DECKS / "D1_template_split.yaml"))
    o1s = r.run(d1s)
    vs = RunView(o1s.results)
    _, lins = vs.iv("transfer_lin")
    kms = int(np.argmin(np.abs(lins[:, 0] - lins[int(np.argmin(lins[:, 5])), 0])))
    us, _ = vs.state("transfer_lin", 0, kms)
    rs = vs.access_resistance(us, "access_S")
    prs = vs.gamma_profile(us)
    sa, sb = vs.segment_s("access_S")
    mid = (prs["s"] > sa + 50) & (prs["s"] < sb - 50)
    nn = (prs["n_cm2"] + prs["p_cm2"])[mid]
    mu_acc = 1.0 / (Q_E * np.mean(nn) * 1e4 * rs["drop_ohm_um"] * 1e-6 / (rs["length_nm"] * 1e-9))
    rep.check("D1 split-mobility variant: R_acc W per side at the CNP vs the first-order estimate (0.6 kohm um, mu_access ~5e3)",
              600.0, rs["drop_ohm_um"], tol=0.35, unit="ohm um", mode="rel",
              note=f"effective access mobility {mu_acc * 1e4:.0f} cm^2/Vs")
    ms = write_metrics(o1s.results, rep.dir / "D1_template_split")
    m1s = json.loads(ms["json"].read_text(encoding="utf-8"))
    rep.files.append(("D1_template_split/metrics.json", "metrics of the split-mobility variant"))
    # figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    _, sats = vs.iv("transfer_sat")
    for arr, lab, st in ((lin, "const. mu, V_D = 0.05 V", "-"), (sativ, "const. mu, V_D = 1 V", "-"),
                         (lins, "split mu, V_D = 0.05 V", "--"), (sats, "split mu, V_D = 1 V", "--")):
        ax[0].plot(arr[:, 0], arr[:, 5] * 1e-3, st, label=lab)
    ax[0].set_xlabel("V_G [V]")
    ax[0].set_ylabel("I_D [mA/um]")
    ax[0].legend(fontsize=7)
    ax[0].set_title("D1 template: transfer")
    for vg, (vd, idd) in outc.items():
        ax[1].plot(vd, idd * 1e-3, label=f"V_G = {vg:g} V")
    ax[1].set_xlabel("V_D [V]")
    ax[1].set_ylabel("I_D [mA/um]")
    ax[1].legend(fontsize=7)
    ax[1].set_title("output (kink near V_D = V_G - V_CNP)")
    kon = int(np.argmax(np.abs(sativ[:, 5])))
    uo, _ = v1.state("transfer_sat", 0, kon)
    po = v1.gamma_profile(uo)
    ax[2].semilogy(po["s"], po["n_cm2"], label="n")
    ax[2].semilogy(po["s"], po["p_cm2"], label="p")
    for sgm in ("access_S", "channel", "access_D"):
        ax[2].axvline(v1.segment_s(sgm)[1], color="#999", ls=":")
    ax[2].set_xlabel("s [nm] (footprints included)")
    ax[2].set_ylabel("density [cm^-2]")
    ax[2].legend(fontsize=8)
    ax[2].set_title(f"on state V_G = {sativ[kon, 0]:g} V, V_D = 1 V")
    fig.tight_layout()
    rep.save_figure(fig, "d1_template.png", caption="D1 template: transfer (constant / split mobility), output "
                    "curves, carrier densities along Gamma in the on state")
    plt.close(fig)

    # --- 3. mesh convergence ------------------------------------------------------------------------------------------
    raw = load_yaml(DECKS / "D1_template.yaml")
    raw["bias_plan"] = [{"name": "cnp", "V_D": 0.05, "V_G": 0.5}, {"name": "on_n", "V_D": 1.0, "V_G": 2.0},
                        {"name": "on_p", "V_D": 1.0, "V_G": -1.0}]
    conv = {}
    for h in (4.0, 2.0, 1.0):
        d = copy.deepcopy(raw)
        d["mesh"] = {"h_gamma": f"{h} nm", "h_gamma_fine": f"{h / 2} nm"}
        o = r.run(Deck.model_validate(d))
        ivh = read_iv(o.results)
        conv[h] = {k: ivh[f"{k}/00"][1][0, 5] for k in ("cnp", "on_n", "on_p")}
        conv[h]["n"] = int(json.loads((o.run_dir / "provenance.json").read_text())["keys"]["mesh"] != "")
    md = ["# D1 template: mesh convergence of I_D (Richardson, ratio 2)", "",
          "| bias | I_D h = 4 / 2 / 1 nm [A/m] | observed order | extrapolated [A/m] | GCI (fine) |",
          "|---|---|---|---|---|"]
    worst, worst_na, na = 0.0, 0.0, []
    for k in ("cnp", "on_n", "on_p"):
        q = [conv[h][k] for h in (4.0, 2.0, 1.0)]
        rc_ = M.richardson(q)
        if rc_["converging"]:
            worst = max(worst, rc_["gci_fine"])
        else:                                   # pre-asymptotic: change between the two finest meshes
            worst_na = max(worst_na, abs(q[2] / q[1] - 1))
            na.append(k)
        md.append(f"| {k} | {q[0]:.6g} / {q[1]:.6g} / {q[2]:.6g} | {rc_['order']:.2f} | {rc_['extrapolated']:.6g} | "
                  f"{rc_['gci_fine']:.2e} |" + ("" if rc_["converging"] else " not converging |"))
    rep.save_text("mesh_convergence.md", "\n".join(md) + "\n", description="Richardson tables of I_D")
    rep.check("mesh convergence: GCI of I_D on the 1 nm mesh <= 1 % where the sequence is asymptotic", 0.01, worst,
              tol=0.01, mode="max", note=f"asymptotic: {[k for k in ('cnp', 'on_n', 'on_p') if k not in na]}; "
              "before DEV-010 the CNP current diverged (5.804 / 5.793 / 5.766 A/m)")
    rep.check("mesh convergence: non-asymptotic points change by <= 0.1 % between h_Gamma = 2 and 1 nm", 1e-3,
              worst_na, tol=1e-3, mode="max", note=f"non-asymptotic: {na} (V_D = 1 V; singular field at the drain-side "
              "gate corner with velocity saturation)")

    rep.assumptions += [
        "A-1901: D1-CAL is run with the step-8 'full' configuration (sheet over contacts-to-contacts, line contacts "
        "at the sheet ends, no pads), the parameter set of D1CAL_FIT and the access mobility that reproduces "
        "R_s = 780.4 ohm; the gmsh mesh replaces the built-in mesh.",
        "A-1902: the D1 template uses the D1-CAL v_sat prefactor 0.2634 (DEV-005) with the environment SO modes of "
        "each "
        "Gamma edge (SiO2 / vacuum in the access regions, SiO2 / HfO2 under the gate).",
    ]
    rep.notes += [
        "DEV-010 (proposed): the mesh-convergence study exposed that a driving-force floor F_min = 1e-3 U_T/h "
        "saturates the velocity artificially on fine meshes; with the mesh-independent floor the current converges.",
        "With Dorgan v_sat the D1 template current at V_D = 50 mV is ~4 % below the constant-mobility value: the "
        "minority "
        "quasi-Fermi potentials change steeply at the gate edges (|grad phi| up to 1.5e5 V/m), where the carriers "
        "convert (R1, 1 ps), and the minority velocity saturates there.",
    ]
    rep.notes += [
        "Finding: the D1 template on current (V_D = 1 V) is ~0.06 mA/um, three times below the first-order bound "
        "V_DD / (2 R_acc + 2 R_C) = 0.19 mA/um, and I_on/I_off is ~1.1 instead of the first-order 2-7: the uncapped "
        "access regions stay near the CNP (n + p ~ 5e11 cm^-2) and, with the Dorgan v_sat of the deck ("
        "environment SiO2_uncapped), their current saturates at ~e (n + p) v_sat; the first-order estimate assumes "
        "linear (ohmic) access regions.  D1-CAL keeps the access regions linear (A-0803, Meric's R_s).",
    ]
    rep.limitations += [
        "Fig. 4a digitisation uncertainty (~2 % of full scale) is not propagated.",
        "The D1 template top-contact pads are electrodes without contact to Gamma (A-1603); current enters through the "
        "lumped line at the inner pad edge.",
        "Only the constant-mobility default and the split variant are run; the sensitivity matrix (tau_r, "
        "rho_c, curvature) follows in steps 20-21.",
    ]
    rep.notes += [
        "Per-curve deviations from Fig. 4a and the calibrated parameter table: calibrated_parameters.md.",
        f"D1 template metrics: I_on/I_off (V_D = 1 V) {sat['ratio']:.2f}, I_min {sat['I_min'] * 1e-3:.4f} mA/um at "
        f"{sat['V_min']:.2f} V (CNP-anchored ratios {sat.get('ratio_anchored_minus', float('nan')):.2f} / "
        f"{sat.get('ratio_anchored_plus', float('nan')):.2f}); split variant: I_on/I_off "
        f"{m1s['transfer_sat']['onoff']['ratio']:.2f}.",
    ]
    rep.tests += ["tests/unit/test_d1_study.py"]
    rep.finalize(command="cd workflow && python -m graphen_dd_workflow.devtools.make_report step19")
    return rep
