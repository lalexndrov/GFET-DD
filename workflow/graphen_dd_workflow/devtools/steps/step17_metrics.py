"""Step 17: post-processing and metrics (M9) - windows, SS, g_m (de-embedded), R_acc / R_C (local,
quasi-Fermi drop, virtual probe), C_gg / C_q, Richardson estimates, VTU / XDMF export."""

from __future__ import annotations

import copy
import json
import math
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.devtools.cases import graphene

from graphen_dd_workflow.deck import Deck, expand_variants, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT, workflow_report
from graphen_dd_workflow.post import metrics as M
from graphen_dd_workflow.post.export import export_point
from graphen_dd_workflow.post.solution import RunView
from graphen_dd_workflow.post.summary import write_metrics
from graphen_dd_workflow.runner import Runner, read_iv

DECKS = WORKFLOW_ROOT / "decks"


# --- synthetic tables with known answers ------------------------------------------------------------------------------
def synthetic_ss(S=70.0, VT=0.4, I0=1e-3, dv=0.025):
    V = np.arange(-0.6, 1.0 + 1e-12, dv)
    x = (V - VT) * math.log(10) / (S * 1e-3)
    I = I0 * np.log1p(np.exp(x))                          # softplus: I0 10^((V - VT)/S) below threshold
    return V, I


def synthetic_dirac(V0=0.3, Vc=0.45, Imin=2.0, dv=0.025):
    V = np.arange(-1.0, 2.0 + 1e-12, dv)
    return V, Imin * np.sqrt(1.0 + ((V - Vc) / V0) ** 2)


def dense_window_ratio(f, a, b, W, n=2_000_001):
    v = np.linspace(a, b - W, n)
    r = np.maximum(f(v + W) / f(v), f(v) / f(v + W))
    return float(r.max())


def synthetic_deembed(Rs=200e-6, Rd=300e-6, k=2e3, lam=0.05, VT=0.2):
    """Intrinsic I = k (Vgs - VT) Vds (1 + lam Vds) [A/m]; extrinsic bias solved with R_s, R_d [ohm m]."""
    from scipy.optimize import brentq

    def I_int(vgs, vds):
        return k * (vgs - VT) * vds * (1 + lam * vds)

    def I_ext(VG, VD):
        return brentq(lambda I: I - I_int(VG - I * Rs, VD - I * (Rs + Rd)), 0.0, VD / (Rs + Rd), xtol=1e-16,
                      rtol=1e-15)
    VG, VD, h = 1.0, 0.5, 1e-5
    I = I_ext(VG, VD)
    gm = (I_ext(VG + h, VD) - I_ext(VG - h, VD)) / (2 * h)
    gds = (I_ext(VG, VD + h) - I_ext(VG, VD - h)) / (2 * h)
    vgs, vds = VG - I * Rs, VD - I * (Rs + Rd)
    gm_int_exact = k * vds * (1 + lam * vds)
    return M.de_embed(gm, gds, Rs, Rd), gm_int_exact


def run():
    from graphen_dd.parallel.mpi import is_root

    if not is_root():                     # serial step: under mpiexec only rank 0 runs (shared results.h5 files)
        return None
    rep = workflow_report(17, "metrics", "Post-processing and metrics (M9)",
                          "Device metrics computed from stored results without re-simulation and with "
                          "definitions in a machine-readable configuration: constant-window I_on/I_off and the "
                          "CNP-anchored ratios, SS with the zero-gap caveat, g_m (extrinsic and de-embedded), "
                          "R_acc (local integral and quasi-Fermi drop), R_C, virtual 4-point probe, C_gg from the gate "
                          "charge and C_q at the CNP, Richardson mesh-convergence estimates; VTU / XDMF export of the "
                          "bulk and Gamma fields.  Verified on synthetic I-V tables with known answers and on a "
                          "simulated GFET.")
    cfg = M.load_config()
    rep.add_input("metric configuration", "graphen_dd_workflow/post/metrics_config.yaml: " + json.dumps(
        {k: cfg[k] for k in ("V_DD", "switch", "step", "zero_gap_SS_mV_dec", "deembed_min_denominator")}))
    rep.add_input("simulated device", "decks/metrics_demo.yaml (GFET, L_g = L_acc = 250 nm, n0 = 5e11, mu = 1200, "
                  "R_C W = 500 ohm um, transfer at V_D = 0.05 / 1.0 / 0.95 V, 25 mV ... 50 mV steps)")

    # --- 1. synthetic -------------------------------------------------------------------------------------------------
    V, I = synthetic_ss()
    s = M.ss(V, I, (-0.6, 0.2))
    rep.check("SS of an exponential subthreshold table (S = 70 mV/dec, 25 mV samples)", 70.0, s["SS_n_mV_dec"],
              tol=0.1, unit="mV/dec", mode="abs")
    sp = M.ss(V[::-1] * -1, I[::-1], (-0.2, 0.6))
    rep.check("SS of the mirrored (p-switch) table", 70.0, sp["SS_p_mV_dec"], tol=0.1, unit="mV/dec", mode="abs")
    f = lambda v: 1e-3 * np.log1p(np.exp((v - 0.4) * math.log(10) / 0.07))           # noqa: E731
    ref = dense_window_ratio(f, -0.6, 1.0, 1.0)
    oo = M.onoff(V, I, 1.0)
    rep.check("constant-window I_on/I_off (window 1 V) vs dense evaluation of the analytic table", ref, oo["ratio"],
              tol=1e-3, mode="rel", note=f"switch {oo['switch']}, V_off {oo['V_off']:.3f} V")
    V, I = synthetic_dirac()
    od = M.onoff(V, I, 1.0)
    sd = M.ss(V, I, (od["V_off"], od["V_on"]))
    rep.check("Dirac-like table: CNP position", 0.45, od["V_min"], tol=1e-3, unit="V", mode="abs")
    rep.check("Dirac-like table: I_min", 2.0, od["I_min"], tol=1e-4, mode="rel")
    rep.check("Dirac-like table: CNP-anchored ratio sqrt(1 + (V_DD/V0)^2)", math.sqrt(1 + (1 / 0.3) ** 2),
              od["ratio_anchored_plus"], tol=1e-4, mode="rel")
    rep.check("Dirac-like table: SS_min = 2 ln(10) V0 (steepest point of log10 sqrt(1 + x^2) at x = 1)",
              2 * math.log(10) * 300.0, sd["SS_min_mV_dec"], tol=1e-3, unit="mV/dec", mode="rel")
    rep.check("Dirac-like table: zero-gap caveat raised (SS > 1 V/dec)", True, sd["zero_gap_caveat"], mode="bool")
    Vt = np.arange(-1, 1 + 1e-12, 0.025)
    gmr = M.gm(Vt, 3.0 * (1 + np.tanh((Vt - 0.1) / 0.2)))
    rep.check("g_m,max of I = I0 (1 + tanh((V - V1)/a)): I0 / a at V1", 15.0, gmr["gm_max"], tol=1e-3, mode="rel",
              note=f"at {gmr['V_gm_max']:.3f} V (exact 0.1 V)")
    gi, ge = synthetic_deembed()
    rep.check("de-embedding: g_m / (1 - g_m R_s - g_ds (R_s + R_d)) recovers the intrinsic g_m of a series-R FET",
              ge, gi, tol=1e-6, mode="rel")
    Vq = np.arange(-1, 1 + 1e-12, 0.025)
    Vg, C = M.cgg(Vq, 1e-3 * (0.5 * Vq + 0.1 * np.tanh(Vq / 0.2)), 2.0)
    Cex = 1e-3 * (0.5 + 0.1 / 0.2 / np.cosh(Vq / 0.2) ** 2) / 2.0
    rep.check("C_gg = dQ_G/dV_G / area of a synthetic gate charge", 0.0, float(np.max(np.abs(C / Cex - 1))),
              tol=1e-4, mode="max")
    hs = np.array([4.0, 2.0, 1.0])
    rr = M.richardson(1.0 + 0.3 * hs ** 2 + 0.02 * hs ** 3)
    rep.check("Richardson on q(h) = 1 + 0.3 h^2 + 0.02 h^3, h = 4 / 2 / 1: observed order", 2.0, rr["order"],
              tol=0.3, mode="abs")
    rep.check("Richardson: extrapolated error < 1/5 of the finest-mesh error", True,
              abs(rr["extrapolated"] - 1) < 0.2 * abs(1.0 + 0.3 + 0.02 - 1), mode="bool",
              note=f"q_ext - 1 = {rr['extrapolated'] - 1:.2e}, GCI {rr['gci_fine']:.2e}")

    # --- 2. simulated device ------------------------------------------------------------------------------------------
    tmp = Path(tempfile.mkdtemp(prefix="gdd17_"))
    try:
        r = Runner(tmp)
        o = r.run(Deck.model_validate(load_yaml(DECKS / "metrics_demo.yaml")))
        files = write_metrics(o.results, rep.dir, cfg)
        m = json.loads(files["json"].read_text(encoding="utf-8"))
        rep.files.append(("metrics.json", "metrics of decks/metrics_demo.yaml (same as metrics_example.json)"))
        shutil.copy(files["json"], rep.dir / "metrics_example.json")
        rep.files.append(("metrics_example.json", "copy under the name used by the tests"))
        rep.files.append(("metrics_cgg.csv", "C_gg(V_G) at V_D = 0.05 V"))
        lin = m["transfer_lin"]
        rep.check("simulated GFET: CNP near the auto_center_CNP window centre (0.5 V; A-1602 ignores the back gate "
                  "and the gate fringe)", 0.5, lin["onoff"]["V_min"], tol=0.1, unit="V", mode="abs")
        rep.check("simulated GFET: zero-gap caveat on SS", True, lin["ss"]["zero_gap_caveat"], mode="bool",
                  note=f"SS_min = {lin['ss']['SS_min_mV_dec']:.0f} mV/dec, I_on/I_off = {lin['onoff']['ratio']:.3f}")
        v = RunView(o.results)
        _, liv = v.iv("transfer_lin")
        km = int(np.argmin(np.abs(liv[:, 0] - lin["onoff"]["V_min"])))
        u, Vb = v.state("transfer_lin", 0, km)
        ra = v.access_resistance(u, "access_S")
        rep.check("R_acc W (access_S, at the CNP): quasi-Fermi drop / J vs local int ds / (e (n mu_n + p mu_p))",
                  ra["local_ohm_um"], ra["drop_ohm_um"], tol=0.01, unit="ohm um", mode="rel")
        rep.check("R_acc W vs the first-order estimate for n0 = 5e11, mu = 1200, 250 nm (2.6 kohm um per side)", 2600.0,
                  ra["drop_ohm_um"], tol=0.05, unit="ohm um", mode="rel")
        rc = [v.contact_resistance(u, Vb, t) for t in ("S", "D")]
        rep.check("R_C W from the solution = deck lumped-line value 500 ohm um (S, D)", 500.0, max(rc, key=lambda x:
                  abs(x - 500)), tol=1e-3, unit="ohm um", mode="rel")
        vp = v.virtual_probe(u, "access_S")
        rep.check("virtual 4-point probe in access_S: R_sh vs local 1/sigma", vp["R_sh_local"], vp["R_sh_4pt"],
                  tol=0.01, unit="ohm/sq", mode="rel", note="first-order estimate: 10.4 kohm/sq")
        cq_ref = float(graphene("S1p").stats.quantum_capacitance(0.0))
        cq = m["capacitance"]["C_q_CNP_F_m2"]
        rep.check("C_q at the CNP (channel centre, from dsigma/dE_F) vs step-1 C_q,min of S1p (n0 = 5e11)",
                  cq_ref * 100, cq * 100, tol=0.02, unit="uF/cm^2", mode="rel")
        cox = 3.9 * 8.8541878128e-12 / 4.3e-9
        ratio = m["capacitance"]["C_gg_CNP_F_m2"] * (1 / cox + 1 / cq)
        rep.check("C_gg at the CNP vs series (C_ox^-1 + C_q^-1)^-1: ratio in [1, 1.25] (gate fringing adds charge)",
                  1.1, ratio, tol=0.15, mode="abs")
        de = m["gm_de_embedded"]
        rep.check("de-embedding flags the access-limited GFET as ill-conditioned (|1 - g_m R_s - g_ds (R_s + R_d)| < "
                  "0.1)", True, de["ill_conditioned"], mode="bool",
                  note=f"denominator {de['denominator']:.3f}, R_s {de['R_s_ohm_um']:.0f} / R_d {de['R_d_ohm_um']:.0f} "
                       "ohm um")
        # config change without re-simulation
        cfg2 = dict(cfg, V_DD=0.5)
        f2 = write_metrics(o.results, tmp / "m2", cfg2)
        m2 = json.loads(f2["json"].read_text(encoding="utf-8"))
        direct = M.onoff(liv[:, 0], liv[:, 5], 0.5)["ratio"]
        rep.check("changed metric definition (V_DD = 0.5 V) applied to the stored results (no Newton solve)", direct,
                  m2["transfer_lin"]["onoff"]["ratio"], tol=1e-12, mode="rel")
        # export
        ex = export_point(v, u, rep.dir / "fields", "cnp")
        import meshio

        mb = meshio.read(str(ex["bulk_vtu"]))
        mg = meshio.read(str(ex["gamma_vtu"]))
        mx = meshio.read(str(ex["bulk_xdmf"]))
        pr = v.gamma_profile(u)
        psi = u[v.st.asm.dofmap.slice("psi")] * v.sc.U_T
        ok = (np.array_equal(mb.point_data["psi_V"], psi) and np.array_equal(mx.point_data["psi_V"], psi)
              and np.array_equal(mg.point_data["n_cm2"], pr["n_cm2"])
              and np.array_equal(mg.cell_data["J"][0], pr["J"]))
        L = float(np.sum(np.linalg.norm(np.diff(mg.points[mg.cells_dict["line"]], axis=1)[:, 0], axis=1)))
        rep.check("export: VTU and XDMF of bulk and Gamma load in meshio with identical arrays; Gamma polyline length "
                  "= sheet arc length", True, ok and abs(L - pr["s"][-1]) < 1e-9, mode="bool")
        rep.files.append(("fields/", "cnp_bulk.vtu/.xdmf, cnp_gamma.vtu/.xdmf and cnp_views.py (pvpython)"))
        # Richardson on the simulated device: I_D at one bias point for h_Gamma = 8 / 4 / 2 nm
        raw = load_yaml(DECKS / "metrics_demo.yaml")
        raw["bias_plan"] = [{"name": "point", "V_D": 0.05, "V_G": 1.5}]
        raw["variants"] = {"mesh.h_gamma": ["8 nm", "4 nm", "2 nm"], "mesh.h_gamma_fine": ["8 nm", "4 nm", "2 nm"]}
        Ih = {}
        for name, d in expand_variants(raw):
            if d.mesh.h_gamma != d.mesh.h_gamma_fine:
                continue
            oh = r.run(d)
            Ih[d.mesh.h_gamma] = read_iv(oh.results)["point/00"][1][0, 5]
        q = [Ih[8.0], Ih[4.0], Ih[2.0]]
        rr2 = M.richardson(q)
        rep.check("Richardson on the simulated I_D (h_Gamma = 8 / 4 / 2 nm, V_G = 1.5 V, V_D = 50 mV): monotone, "
                  "observed order in [0.5, 3], GCI_fine <= 1 %", True,
                  bool(rr2["monotone"] and 0.5 <= rr2["order"] <= 3 and rr2["gci_fine"] <= 0.01), mode="bool",
                  note=f"order {rr2['order']:.2f}; I_D = {q[0]:.6g} / {q[1]:.6g} / {q[2]:.6g} A/m; "
                  f"extrapolated {rr2['extrapolated']:.6g}, GCI {rr2['gci_fine']:.1e}")
        # figures
        _, sat = v.iv("transfer_sat")
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        ax[0].semilogy(liv[:, 0], liv[:, 5], "o-", ms=3, label="V_D = 0.05 V")
        ax[0].semilogy(sat[:, 0], sat[:, 5], "s-", ms=3, label="V_D = 1 V")
        ax[0].axvline(lin["onoff"]["V_min"], color="#999", ls=":")
        ax[0].axvspan(lin["onoff"]["V_on"], lin["onoff"]["V_off"], color="#ddd", alpha=0.5, label="1 V window")
        ax[0].set_xlabel("V_G [V]")
        ax[0].set_ylabel("I_D [A/m]")
        ax[0].legend(fontsize=8)
        ax[0].set_title("transfer, CNP and window")
        ax[1].plot(m["capacitance"]["V_G"], np.array(m["capacitance"]["C_gg_F_m2"]) * 100, "o-", ms=3)
        ax[1].axhline(cox * 100, color="#999", ls="--", label="C_ox")
        ax[1].set_xlabel("V_G [V]")
        ax[1].set_ylabel("C_gg [uF/cm^2]")
        ax[1].legend(fontsize=8)
        ax[1].set_title("C_gg from the gate charge (per gate area)")
        ax[2].plot(pr["s"], pr["phi_F"] * 1e3, label="phi_F")
        ax[2].plot(pr["s"], pr["psi"] * 1e3, label="psi")
        for sgm in ("access_S", "channel", "access_D"):
            ax[2].axvline(v.segment_s(sgm)[1], color="#999", ls=":")
        ax[2].set_xlabel("s [nm]")
        ax[2].set_ylabel("potential [mV]")
        ax[2].legend(fontsize=8)
        ax[2].set_title(f"Gamma cut at the CNP: R_acc W = {ra['drop_ohm_um']:.0f} ohm um / side")
        fig.tight_layout()
        rep.save_figure(fig, "metrics_overview.png", caption="metrics of the simulated GFET: transfer curves with the "
                        "constant window, C_gg(V_G), quasi-Fermi and electrostatic potential along Gamma")
        plt.close(fig)
        # rendering of the exported files (read back with meshio)
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
        P = mb.points[:, :2]
        T = mb.cells_dict["triangle"]
        tc = ax[0].tripcolor(P[:, 0], P[:, 1], T, mb.point_data["psi_V"], shading="gouraud", cmap="viridis")
        ax[0].plot(mg.points[:, 0], mg.points[:, 1], "w-", lw=1)
        ax[0].set_ylim(-100, 60)
        ax[0].set_aspect("equal")
        fig.colorbar(tc, ax=ax[0], label="psi [V]", shrink=0.7)
        ax[0].set_title("bulk.vtu: psi")
        Eabs = mb.cell_data["E_abs_V_m"][0]
        tc = ax[1].tripcolor(P[:, 0], P[:, 1], T, facecolors=np.log10(Eabs + 1), cmap="magma")
        ax[1].set_xlim(440, 560)
        ax[1].set_ylim(-20, 50)
        ax[1].set_aspect("equal")
        fig.colorbar(tc, ax=ax[1], label="log10 |E| [V/m]", shrink=0.7)
        ax[1].set_title("bulk.vtu: |E| at the drain-side gate edge")
        ax[2].semilogy(mg.point_data["s"], mg.point_data["n_cm2"], label="n")
        ax[2].semilogy(mg.point_data["s"], mg.point_data["p_cm2"], label="p")
        ax[2].set_xlabel("s [nm]")
        ax[2].set_ylabel("density [cm^-2]")
        ax[2].legend()
        ax[2].set_title("gamma.vtu: carrier densities")
        fig.tight_layout()
        rep.save_figure(fig, "paraview_views.png", caption="standard views rendered from the exported VTU files read "
                        "back with meshio (ParaView is not installed; cnp_views.py reproduces them in pvpython)")
        plt.close(fig)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rep.assumptions += [
        "A-1701: resampling of I-V tables by monotone cubic (PCHIP) interpolation, of log10|I| for ratios and SS and "
        "of I for g_m, on a 1 mV grid; the window search uses the interpolated tables.",
        "A-1702: phi_F = conductivity-weighted mean of phi_n and phi_p (edge conductivities with the logarithmic mean "
        "of the vertex densities); R_acc from its drop, R_C = (V_contact - phi_F at the contact line) / J.",
        "A-1703: g_m de-embedding uses |g_m|, g_ds = dI/dV_D from the transfer pair at V_D and V_D - 0.05 V and "
        "R_s / R_d = R_C + R_acc from the solution at the same bias; reported as ill-conditioned when the denominator "
        "is below 0.1 in magnitude.",
    ]
    rep.limitations += [
        "ParaView is not installed: the views are rendered from the exported files with matplotlib; the pvpython "
        "script is provided but untested.",
        "3D field export (tetrahedra, Gamma as a surface) is not implemented (step 21).",
        "R_acc from the phi_F drop and the local integral agree only where the access current is unipolar or "
        "electron-hole conversion is negligible (at the CNP 0.15 %, at the on point on the drain side ~20 %); both "
        "are reported.",
        "The quantum capacitance is evaluated at a single Gamma vertex (channel centre) from the local statistics.",
    ]
    rep.notes += [
        "Richardson on the simulated GFET gives an observed order near 1: h_Gamma, the shell rows and the near-Gamma "
        "bulk size are refined together, but the far-field bulk grading (h = h_gamma + 0.3 d up to the MR-5 caps) is "
        "not, and the field singularities at the metal corners limit the local accuracy; the GCI is the reported "
        "uncertainty.",
        "The D1-like GFET is access-limited: g_ds (R_s + R_d) ~ 0.9 at the g_m maximum, so the de-embedded g_m is not "
        "meaningful and is reported as ill-conditioned rather than as a number.",
    ]
    rep.tests += ["tests/unit/test_metrics.py"]
    rep.finalize(command="cd workflow && python -m graphen_dd_workflow.devtools.make_report step17")
    return rep
