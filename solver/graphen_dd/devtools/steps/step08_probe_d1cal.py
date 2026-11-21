"""Step 08 - environment probe, edge-integrated split mobility, D1-CAL (TDD 13.2 step 8, T-4, T-14).

Verification content: normal-distance probe on planar and oblique rays (T-14: D2 stack, TOS over the access region
only, D3 AlOx at d = 0); split mobility integrated per Gamma edge with the coupled Jacobian checked by finite
differences; D1-CAL reproduction of Meric 2008 Fig. 4a: closed-form charge-sheet model calibrated within the paper
ranges, drift-diffusion with identical physics (channel with lumped R_s; full device with 1 um access regions), and
the comparison with the digitised data (T-4).  The DD output curves run in parallel over V_gs-top under MPI.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from graphen_dd.core.assembler import CoupledAssembler
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.devtools import d1cal as D
from graphen_dd.devtools.cases import gated_sheet, graphene
from graphen_dd.devtools.report import StepReport
from graphen_dd.meshmodel.builtin import Layer, RegionOverride, layered_mesh_2d
from graphen_dd.meshmodel.probe import EnvironmentProbe, scattering_environment
from graphen_dd.parallel.mpi import is_root, parallel_map
from graphen_dd.physics.materials import load_database
from graphen_dd.physics.mobility import SplitEdgeMobility
from graphen_dd.physics.recombination import FermiLevelRelaxation
from graphen_dd.physics.split_mobility import SheetTransport, low_field_mobility, saturation_velocity

TOL_NM = 0.05


def d2_like_probe():
    """hBN / Gr / WSe2 2.0 nm / HfO2 9.22 nm / gate on x in [100, 300] nm; TOS sheet on the WSe2 top outside the gate."""
    x = np.linspace(0.0, 400.0, 81)
    layers = [Layer("hbn", "hBN", 20.0, 8, 3.0), Layer("wse2", "WSe2", 2.0, 4), Layer("hfo2", "HfO2", 9.22, 6),
              Layer("air", "vacuum", 20.0, 4, 2.0)]
    mesh = layered_mesh_2d(x, layers, gamma_below=0,
                           overrides=[RegionOverride("gate", "metal", (100.0, 300.0), (11.22, 21.22)),
                                      RegionOverride("spacer", "vacuum", (0.0, 100.0), (2.0, 11.22)),
                                      RegionOverride("spacer2", "vacuum", (300.0, 400.0), (2.0, 11.22))],
                           extra_interfaces=[("gamma_TOS", 2.0, [(0.0, 100.0), (300.0, 400.0)])])
    el = {"G": mesh.vertices_of_regions("gate"), "B": mesh.vertices_of_boundary("bottom")}
    return mesh, EnvironmentProbe(mesh, el, d_max=15.0, interfaces=("gamma_TOS",))


def _dd_task(args):
    p, vg, V, conf = args
    return D.dd_output_curve(p, vg, V, conf)


def _cf_fit(rule):
    data = D.load_fig4a("data")
    pts = {vg: (V[2::3], I[2::3]) for vg, (V, I) in data.items()}

    def resid(x):
        p = dict(D.D1CAL)
        p.update(mu_ch_cm2=550.0, vsat_prefactor=x[0], R_s_ohm=x[1], dV0=x[2], omega_rule=rule)
        return np.concatenate([(D.closed_form_curve(p, vg, V) - I) / I.max() for vg, (V, I) in pts.items()])
    sol = least_squares(resid, [0.3, 800.0, 0.2], bounds=([0.1, 700.0, -0.5], [4.0, 1200.0, 0.5]),
                        x_scale=[0.1, 100.0, 0.1], diff_step=1e-3)
    return sol.x, np.abs(resid(sol.x)).reshape(4, -1).max(axis=1)


def run() -> StepReport | None:
    rep = StepReport(
        8, "probe_d1cal", title="Environment probe, edge-integrated mobility, D1-CAL (Meric 2008)",
        purpose=("Normal-distance probe of the bulk mesh along +-n from every Gamma edge midpoint (layer stacks, "
                 "electrode and charge-sheet crossings) feeding the split 2D/3D mobility per edge; the per-edge "
                 "mobility mu(n_bar, F) with its chain rule in the coupled Jacobian; calibration and reproduction of "
                 "the Meric 2008 output characteristics (D1-CAL, T-4)."))
    p0 = dict(D.D1CAL)
    for k in ("L_g_nm", "L_acc_nm", "W_m", "t_ox_nm", "C_e_nF_cm2", "V_back", "V0_top", "V0_back", "R_CW_ohm_um",
              "n0_cm2", "tau_r_s", "access_saturation"):
        rep.add_input(f"D1-CAL {k}", p0[k])
    rep.add_input("Fig. 4a", "vector-digitised from the publisher PDF (tests/data/meric2008), +-0.005 V / +-0.002 mA")

    # --- 1. T-14 probe ------------------------------------------------------------------------------------------
    mesh, pr = d2_like_probe()
    r = pr.probe([200.0, 0.0], [0.0, 1.0])
    lay = r.above.layers
    rep.check("T-14 D2 gate: WSe2 thickness above Gamma", 2.0, lay[0].thickness, tol=TOL_NM, unit="nm", mode="abs")
    rep.check("T-14 D2 gate: HfO2 entry / thickness", 2.0, lay[1].entry, tol=TOL_NM, unit="nm", mode="abs",
              note=f"thickness {lay[1].thickness:.4f} nm (9.22)")
    rep.check("T-14 D2 gate: gate electrode distance", 11.22, r.above.electrode[1], tol=TOL_NM, unit="nm", mode="abs")
    ra = pr.probe([50.0, 0.0], [0.0, 1.0])
    rep.check("T-14 D2 access: TOS sheet crossed at 2.0 nm (and only outside the gate)", 2.0,
              ra.above.interfaces[0][1] if ra.above.interfaces else float("nan"), tol=TOL_NM, unit="nm", mode="abs",
              note=f"under gate: {len(r.above.interfaces)} crossings")
    th = math.radians(30.0)
    ro = pr.probe([200.0, 0.0], [math.sin(th), math.cos(th)])
    rep.check("T-14 oblique ray (30 deg): electrode distance 11.22/cos(theta)", 11.22 / math.cos(th),
              ro.above.electrode[1], tol=TOL_NM, unit="nm", mode="abs", note="curved-Gamma proxy")
    m3 = layered_mesh_2d(np.linspace(0, 200, 41), [Layer("sub", "SiO2", 30.0, 8, 3.0), Layer("alox", "Al2O3", 3.0, 4),
                                                   Layer("air", "vacuum", 20.0, 4, 2.0)], gamma_below=0)
    r3 = EnvironmentProbe(m3, {"B": m3.vertices_of_boundary("bottom")}).probe([100.0, 0.0], [0.0, 1.0])
    env3 = scattering_environment(r3)
    db = load_database()["impurity_planes"]
    rep.check("T-14 D3: AlOx impurity plane at d = 0", 0.0,
              float(env3.imp_distance[np.isclose(env3.imp_density, db["AlOx_defective"]["density_cm2"] * 1e4)][0]),
              tol=1e-12, unit="m", mode="abs")
    _fig_probe_strip(rep, mesh, pr)

    # --- 2. split edge mobility in the coupled problem ------------------------------------------------------------
    s = gated_sheet(graphene("S1p"), h_x=50.0)
    g, m = s.sheet.graph, s.mesh
    pg = EnvironmentProbe(m, {"G": m.vertices_of_regions("gate"), "B": m.vertices_of_boundary("bottom")}, 10.0)
    envs = [scattering_environment(x) for x in pg.probe_edges(g)]
    mob = SplitEdgeMobility(g, [SheetTransport.from_database("graphene")], envs, s.scaling, ballistic=True)
    sh = SheetDD(g, [graphene("S1p")], mob, s.sheet.contacts, s.scaling,
                 recombination=FermiLevelRelaxation(1e-12 / s.scaling.t0))
    a = CoupledAssembler(s.asm.K, sh, s.asm.electrodes, s.asm.V, scaling=s.scaling)
    rng = np.random.default_rng(1)
    Nw, Ng = m.n_vertices, g.n_vertices
    u = a.prepare(np.concatenate([rng.uniform(-3, 3, Nw), rng.uniform(-2, 2, 2 * Ng)]))
    J = a.residual_jacobian(u, eliminate=False)[1].toarray()
    err = 0.0
    for j in list(range(Nw, Nw + 2 * Ng)) + list(g.verts):
        e = np.zeros(u.size)
        e[j] = 1e-6
        fd = (a.residual_jacobian(u + e, False)[0] - a.residual_jacobian(u - e, False)[0]) / 2e-6
        err = max(err, np.max(np.abs(fd - J[:, j])) / np.max(np.abs(J)))
    rep.check("coupled Jacobian with split edge mobility (n_bar, F chain rule) vs central FD", 0.0, err, tol=1e-7,
              mode="max", note=f"max |dJ|/max|J|, {len(mob.groups)} environment groups, ballistic on")

    # --- 3. D1-CAL: closed-form calibration (both Omega_eff rules, DEV-005) ------------------------------------------
    fits = parallel_map(_cf_fit, ["weighted", "min_energy"])
    for rule, (x, dev) in zip(("weighted", "min_energy"), fits):
        rep.notes.append(f"closed-form fit ({rule}): v_sat prefactor {x[0]:.4f}, R_s {x[1]:.1f} ohm, dV0 {x[2]:+.4f} V; "
                         f"per-curve max deviation {np.round(dev, 3).tolist()} (V_gs = {list(D.VGS_FIG4A)})")
    env = D.gate_environment()
    vs = {}
    for rule, (x, _) in zip(("weighted", "min_energy"), fits):
        q = dict(p0, omega_rule=rule, vsat_prefactor=x[0])
        vs[rule] = saturation_velocity(np.array([1e13 * 1e4]), D.transport(q, 550.0), env)[0][0]
    rep.check("DEV-005: calibrated v_sat(1e13 cm^-2) independent of the Omega_eff rule", vs["weighted"],
              vs["min_energy"], tol=0.02, mode="rel", unit="m/s",
              note="single-mode SO stack: the rule only rescales v_sat; not identifiable from D1")
    p = dict(p0, **D.D1CAL_FIT)
    data, paper = D.load_fig4a("data"), D.load_fig4a("model")

    # --- 4. DD with identical physics -----------------------------------------------------------------------------
    Vd = np.round(np.arange(0.25, 3.001, 0.25), 3)
    jobs = [(dict(p, tau_r_s=1e-15), vg, Vd, "channel") for vg in D.VGS_FIG4A]
    jobs += [(p, vg, data[vg][0][2::3], "full") for vg in D.VGS_FIG4A]
    res = parallel_map(_dd_task, jobs)
    ch, full = res[:4], res[4:]
    cf_ch = [D.closed_form_curve(p, vg, Vd) for vg in D.VGS_FIG4A]
    dev_ch = [np.abs(I / Ic - 1.0) for I, Ic in zip(ch, cf_ch)]
    safe = Vd <= 2.0
    rep.check("T-4 DD (channel, lumped R_s, tau_r = 1 fs) vs closed form, all curves, V_sd <= 2 V", 0.0,
              max(float(d[safe].max()) for d in dev_ch), tol=0.02, mode="max", note="max rel.")
    rep.check("T-4 DD (channel) vs closed form, V_gs <= -1.5 V, full range", 0.0,
              max(float(d.max()) for d in dev_ch[1:]), tol=0.02, mode="max", note="max rel.")
    rep.notes.append(f"V_gs = 0 curve, V_sd > 2 V: DD vs closed form up to {dev_ch[0].max():.3f} - the drain end "
                     "crosses the Dirac point (ambipolar, 2D electrostatics and two quasi-Fermi levels beyond the "
                     "gradual-channel single-Fermi-level model).")
    dev_full_cf, dev_data, dev_paper = [], [], []
    for vg, I in zip(D.VGS_FIG4A, full):
        V, Id = data[vg][0][2::3], data[vg][1][2::3]
        dev_full_cf.append(float(np.max(np.abs(I - D.closed_form_curve(p, vg, V))) / Id.max()))
        dev_data.append(float(np.max(np.abs(I - Id)) / Id.max()))
        dev_paper.append(float(np.max(np.abs(np.interp(V, *paper[vg]) - Id)) / Id.max()))
    rep.check("T-4 DD (full device, 1 um access, lumped R_C) vs closed form, V_gs <= -1.5 V", 0.0,
              max(dev_full_cf[1:]), tol=0.02, mode="max", note=f"V_gs = 0: {dev_full_cf[0]:.3f}")
    rep.check("T-4 DD (full device) vs digitised Fig. 4a, V_gs <= -1.5 V", 0.0, max(dev_data[1:]), tol=0.15,
              mode="max", note="max |dI| / I_max per curve")
    rep.check("T-4 DD (full device) vs Fig. 4a, V_gs = 0 (not worse than Meric's own model)", dev_paper[0],
              dev_data[0], tol=dev_paper[0], mode="max", note=f"Meric model: {dev_paper[0]:.3f}")
    rep.notes.append("per-curve max deviation from the data: DD " + str(np.round(dev_data, 3).tolist())
                     + ", Meric's model " + str(np.round(dev_paper, 3).tolist()))
    _fig_d1cal(rep, p, data, paper, full)
    _fig_edge_mobility(rep, p)
    rep.save_text("d1cal_params.md", _params_md(p, fits), "D1-CAL parameter set (calibrated)")

    rep.assumptions += [
        "A-0801: the split mobility is evaluated per Gamma edge with the environment probed at the edge midpoint "
        "along the edge normal (oriented to the gate side); n_bar = (n_k + n_l)/2 per carrier, F = sqrt((dphi/h)^2 + "
        "F_min^2), F_min = 1e-3 U_T / 1 um (DEV-010); edges are grouped by (material, environment, ballistic segment length).",
        "A-0802: contact conductance shares use a vertex mobility equal to the low-field edge mobility at 1e12 cm^-2, "
        "averaged over the adjacent edges (constant in the Newton iteration).",
        "A-0803: D1-CAL access regions are linear resistors (v_sat -> inf), matching Meric's lumped linear R_s; with the "
        "uncalibrated Dorgan v_sat in the access regions the full-device current drops by up to 13 % at 3 V.",
        "A-0804: D1-CAL electrostatics: eps_eff(HfO2) = C_e t_ox / eps0 = 12.9; ungated Dirac point at V_bg = 2.7 V by "
        "a uniform fixed sheet charge; the top-gate Dirac point is V0_top + dV0 at V_bg = 0 (gate work function); "
        "constant mu0 (Meric fit 550 cm^2/Vs) with Caughey-Thomas beta = 1 and v_sat(n) of the Dorgan form scaled by "
        "a calibrated prefactor.",
        "A-0805: the Laplace start with the sheet pinned to its Dirac point (EquilibriumPoisson.initial_guess) replaces "
        "psi = 0 as the equilibrium start (electrode potentials of tens of volts).",
    ]
    rep.limitations += [
        "Probe is 2D only (3D ray casting in step 13); curved Gamma is represented here by oblique rays.",
        "Fig. 4a V_gs-top labels are assigned bottom-to-top by current (caption order), see the CSV headers.",
        "Meric's quoted v_sat (TDD 2.1, 6.3e6 cm/s at 1e13) is about twice the calibrated value of this model class; "
        "his density includes a different residual-carrier treatment (n0 floor here: S1p puddles).",
        "The ambipolar kink of the V_gs-top = 0 curve (drain end beyond the Dirac point, V_sd > 2.3 V) is not reproduced: "
        "DD and closed form saturate while the data rise; Meric's own model overshoots it (max deviations 15 % vs 21 %).",
        "On the three unipolar curves Meric's model fits the data within 2 %, this model class within 2-6 % (one shared "
        "prefactor for v_sat(n), R_s, dV0 at mu = 550); a DD-level refit was not needed (DD within 1 % of the closed form).",
    ]
    rep.tests += ["tests/unit/test_probe_edge_mobility.py"]
    if is_root():
        rep.finalize()
    return rep


# ----------------------------------------------------------------------------------------------------------------
def _fig_probe_strip(rep, mesh, pr):
    xs = np.arange(1.0, 400.0, 2.0)                  # off the region boundaries at x = 100, 300
    rows = {"x_nm": xs, "wse2_top_nm": [], "hfo2_top_nm": [], "gate_nm": [], "tos_nm": []}
    for x in xs:
        r = pr.probe([x, 0.0], [0.0, 1.0])
        L = {l.material: l for l in r.above.layers}
        rows["wse2_top_nm"].append(L["WSe2"].entry + L["WSe2"].thickness if "WSe2" in L else np.nan)
        rows["hfo2_top_nm"].append(L["HfO2"].entry + L["HfO2"].thickness if "HfO2" in L else np.nan)
        rows["gate_nm"].append(r.above.electrode[1] if r.above.electrode else np.nan)
        rows["tos_nm"].append(r.above.interfaces[0][1] if r.above.interfaces else np.nan)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(xs, rows["wse2_top_nm"], label="WSe2 top")
    ax.plot(xs, rows["hfo2_top_nm"], label="HfO2 top")
    ax.plot(xs, rows["gate_nm"], "k--", label="gate electrode")
    ax.plot(xs, rows["tos_nm"], "o", ms=2, label="TOS sheet crossing")
    ax.set_xlabel("x along Gamma [nm]")
    ax.set_ylabel("distance along +n [nm]")
    ax.set_ylim(0, 15)
    ax.legend(fontsize=8, ncol=2)
    rep.save_figure(fig, "probe_strip.png", "Probe along a D2-like Gamma: layer boundaries, gate and TOS crossings "
                    "found along +n (d_max = 15 nm).", rows)
    plt.close(fig)


def _fig_d1cal(rep, p, data, paper, full):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    cols = {}
    for i, (vg, I) in enumerate(zip(D.VGS_FIG4A, full)):
        c = f"C{i}"
        V, Id = data[vg]
        ax.plot(V, Id, "o", ms=2.5, color=c, label=f"data V_gs = {vg:+.1f} V")
        ax.plot(*paper[vg], ":", color=c, lw=1)
        Vf = data[vg][0][2::3]
        ax.plot(Vf, I, "-", color=c, lw=1.6)
        ax.plot(Vf, D.closed_form_curve(p, vg, Vf), "--", color=c, lw=1)
        cols[f"V_sd_{i}"], cols[f"I_dd_mA_{i}"] = Vf, I
    ax.plot([], [], "k-", label="DD (full device)")
    ax.plot([], [], "k--", label="closed form")
    ax.plot([], [], "k:", label="Meric model (digitised)")
    ax.set_xlabel("V_sd [V]")
    ax.set_ylabel("I_d [mA]")
    ax.legend(fontsize=7)
    rep.save_figure(fig, "d1cal_output.png", "D1-CAL: Meric 2008 Fig. 4a data, Meric's model, the calibrated closed "
                    "form and the drift-diffusion solution of the full device (V_bg = -40 V).", cols)
    plt.close(fig)


def _fig_edge_mobility(rep, p):
    """mu_p per edge along s for the full D1-CAL device at V_gs = -1.5 V, V_sd = 1, 3 V."""
    from graphen_dd.core.assembler import EquilibriumPoisson
    from graphen_dd.nonlinear.continuation import ramp
    from graphen_dd.nonlinear.newton import newton_solve
    s = D.build(p)
    a, g = s.asm, s.sheet.graph
    eq = EquilibriumPoisson(a, 0.0)
    u = ramp(a, eq.full_state(newton_solve(eq, eq.initial_guess()).u), {"G": -1.5}).u
    fig, ax = plt.subplots(figsize=(7, 3.4))
    xm = 0.5 * (g.X[g.edges[:, 0], 0] + g.X[g.edges[:, 1], 0])
    cols = {"x_nm": xm}
    for V in (0.0, 1.0, 3.0):
        if V > 0:
            u = ramp(a, u, {"D": -V}).u
        dm = a.dofmap
        psi = u[dm.slice("psi")][g.verts]
        ev = s.sheet.evaluate(psi, u[dm.slice("phin")], u[dm.slice("phip")], a.V)
        mu_p = s.sheet.mobility.edge(ev.state, g, u[dm.slice("phin")], u[dm.slice("phip")])[2] * a.scaling.mu0 * 1e4
        ax.semilogy(xm, mu_p, label=f"V_sd = {V:.0f} V")
        cols[f"mu_p_cm2_Vsd{V:.0f}"] = mu_p
    ax.set_xlabel("x along Gamma [nm]")
    ax.set_ylabel("hole edge mobility [cm^2/Vs]")
    ax.legend(fontsize=8)
    rep.save_figure(fig, "edge_mobility_along_s.png", "Hole edge mobility mu(n_bar, F) along the D1-CAL sheet at "
                    "V_gs-top = -1.5 V (access: 2000 cm^2/Vs linear; channel: 550 cm^2/Vs with velocity saturation).",
                    cols)
    plt.close(fig)


def _params_md(p, fits):
    lines = ["# D1-CAL parameter set", "", "| Parameter | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in p.items()]
    lines += ["", f"| derived access hole density [cm^-2] | {D.access_density(p) / 1e4:.4e} |",
              f"| derived access mobility [cm^2/Vs] | {D.access_mobility(p):.1f} |",
              f"| gate offset (Phi0 - Phi_m)/e [V] | {D.gate_offset(p):.4f} |", "",
              "Closed-form fits (mu fixed at 550):", ""]
    for rule, (x, dev) in zip(("weighted", "min_energy"), fits):
        lines.append(f"- {rule}: prefactor {x[0]:.4f}, R_s {x[1]:.1f} ohm, dV0 {x[2]:+.4f} V, "
                     f"max dev {np.round(dev, 3).tolist()}")
    return "\n".join(lines) + "\n"
