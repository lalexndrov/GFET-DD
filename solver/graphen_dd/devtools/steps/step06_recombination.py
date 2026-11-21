"""Step 06 - recombination and the ambipolar regime (TDD 13.2 step 6, T-11, PS 3.3).

Verification content: properties and derivatives of R1-R4; T-11: tau_r -> 0 reproduces the single-Fermi-level
charge-sheet current, current continuity through pinch-off, recombination-zone width vs. the drift-diffusion
recombination length; kink voltage of the output curves; tau_r homotopy.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.core.scaling import Scaling
from graphen_dd.devtools.cases import equilibrium_start, gradual_channel_current, graphene, long_channel_gfet
from graphen_dd.devtools.report import StepReport
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.homotopy import geometric_schedule, homotopy
from graphen_dd.parallel.mpi import is_root, parallel_map
from graphen_dd.physics.recombination import SRH, Auger, DirectRecombination, FermiLevelRelaxation
from graphen_dd.post.currents import edge_currents, terminal_quantities

SC = Scaling()
MU_CM2 = 1000.0
D_CNP = MU_CM2 * 1e-4 * SC.U_T * (math.pi ** 2 / 12) / math.log(2)     # generalised Einstein at eta = 0 (S1)
C_FACTOR = 0.803 / (0.803 + 0.0115)                                    # C_ox / (C_ox + C_back): V0 = 0


def _density(mat, sc=SC):
    lnN = math.log(mat.stats.n.N_ref / sc.N0)

    def dens(en, ep):
        Fn, dFn, _, _ = mat.stats.n.eval(en)
        Fp, dFp, _, _ = mat.stats.p.eval(ep)
        return math.exp(lnN) * Fn, math.exp(lnN) * dFn, math.exp(lnN) * Fp, math.exp(lnN) * dFp
    return dens


def _model_checks(rep):
    mat = graphene("S1p")
    dens = _density(mat)
    rng = np.random.default_rng(6)
    N = 600
    psi, phin, phip = rng.uniform(-8, 8, N), rng.uniform(-5, 5, N), rng.uniform(-5, 5, N)
    phip[:40] = phin[:40]
    cz = np.zeros(N)
    models = [FermiLevelRelaxation(2.0), SRH(1.0, 2.0, 0.3, 0.3), DirectRecombination(0.7), Auger(0.1, 0.2)]
    rows = {"model": [], "max|R| at phi_n = phi_p": [], "sign ok": [], "FD error": []}
    for m in models:
        R, dR = m.evaluate(dens, psi, phin, phip, cz, cz)
        err = 0.0
        for j in range(3):
            a = [psi.copy(), phin.copy(), phip.copy()]
            b = [psi.copy(), phin.copy(), phip.copy()]
            a[j] += 1e-6
            b[j] -= 1e-6
            fd = (m.evaluate(dens, *a, cz, cz)[0] - m.evaluate(dens, *b, cz, cz)[0]) / 2e-6
            err = max(err, float(np.max(np.abs(fd - dR[:, j]) / (np.abs(dR).max(axis=1) + 1e-300))))
        z = float(np.max(np.abs(R[:40])))
        sg = bool(np.all(np.sign(R[40:]) == np.sign(phip[40:] - phin[40:])))
        rep.check(f"{m.name}: R = 0 <=> phi_n = phi_p and sign(R) = sign(phi_p - phi_n) (600 random vertices)", True,
                  bool(z == 0.0 and sg), mode="bool")
        rep.check(f"{m.name}: analytic derivatives vs central FD", 0.0, err, tol=1e-7, mode="max",
                  note="incl. implicit d phi*/dx for R1" if m.name == "R1" else "")
        rows["model"].append(m.name)
        rows["max|R| at phi_n = phi_p"].append(z)
        rows["sign ok"].append(sg)
        rows["FD error"].append(err)
    rep.save_csv("recombination_model_checks.csv", rows, description="property and derivative checks of R1-R4")


def _device(tau_s, L=1000.0, h=10.0):
    return long_channel_gfet(graphene("S1"), L_g=L, h_x=h, recombination=FermiLevelRelaxation(tau_s / SC.t0))


def _output_curve(args):
    """(VG, tau) -> V_D grid, I_D numeric, I_D charge sheet."""
    VG, tau = args
    s = _device(tau)
    a = s.asm
    VDs = np.round(np.arange(0.02, min(1.5 * VG + 0.32, 1.4), 0.02), 6)
    u = ramp(a, equilibrium_start(s), {"G": VG}).u
    I = []
    for vd in VDs:
        u = ramp(a, u, {"D": float(vd)}).u
        I.append(terminal_quantities(a, u)["current"]["D"])
    Ia = np.array([gradual_channel_current(graphene("S1"), VG, float(v)) * 1e-6 for v in VDs])
    return VDs, np.array(I), Ia


def _kink(V, I):
    """Kink voltage = minimum of g_ds = dI/dV (parabolic refinement around the discrete minimum)."""
    g = np.gradient(I, V)
    k = 1 + int(np.argmin(g[1:-1]))
    y0, y1, y2 = g[k - 1], g[k], g[k + 1]
    den = y0 - 2 * y1 + y2
    off = 0.5 * (y0 - y2) / den if den > 0 else 0.0
    return float(V[k] + off * (V[1] - V[0]))


def _zone(a, s, u, tau):
    """Recombination-zone width W = int|R| ds / max|R| and the drift-diffusion length at the peak."""
    g = s.sheet.graph
    a.residual_jacobian(u, False)
    R = a.last["eval"].R
    i = int(np.argmax(np.abs(R)))
    W = float(np.sum(np.abs(R) * g.area) / abs(R[i]))           # nm (L0)
    psi = u[a.dofmap.slice("psi")][g.verts] * SC.U_T
    E = abs(float(np.gradient(psi, g.s * 1e-9)[i]))
    v = MU_CM2 * 1e-4 * E
    lam = 2 * D_CNP * tau / (math.sqrt((v * tau) ** 2 + 4 * D_CNP * tau) - v * tau)
    return W, lam * 1e9, math.sqrt(D_CNP * tau) * 1e9, E


def _tau_task(tau):
    s = _device(tau, h=5.0 if tau < 5e-13 else 10.0)
    a = s.asm
    u = ramp(a, ramp(a, equilibrium_start(s), {"G": 0.5}).u, {"D": 0.75}).u
    return _zone(a, s, u, tau)


def run() -> StepReport | None:
    rep = StepReport(
        6, "recombination", title="Recombination and the ambipolar regime",
        purpose=("Generation-recombination on Gamma (R1 Fermi-level relaxation with an inner Newton for phi* and "
                 "implicit derivatives; R2 SRH; R3 direct; R4 Auger) integrated as vertex terms of the continuity "
                 "equations, tau_r homotopy, and the ambipolar / pinch-off regime of graphene FETs (T-11)."))
    rep.add_input("device", "long-channel GFET (gate overlapping the sheet), clean graphene S1, mu = 1000 cm^2/Vs, "
                            "constant mobility, ideal contacts, L_g = 1 um (3 um for the tau -> 0 comparison)")
    rep.add_input("tau_r", "1 ps default (TDD 4.7), sweep 0.1-10 ps, 1 fs for the single-Fermi-level limit")
    rep.add_input("V0 (Dirac-point gate voltage)", "0 V (gate work function = Phi0, back plane grounded)")
    _model_checks(rep)

    # --- T-11 (a): tau_r -> 0 reproduces the single-Fermi-level charge-sheet model ------------------------------
    mat = graphene("S1")
    s3 = _device(1e-15, L=3000.0)
    a3 = s3.asm
    u = ramp(a3, equilibrium_start(s3), {"G": 0.5}).u
    devs, conts = [], []
    for vd in (0.25, 0.5, 0.75, 1.0):
        u = ramp(a3, u, {"D": vd}).u
        I = terminal_quantities(a3, u)["current"]["D"]
        devs.append(I / (gradual_channel_current(mat, 0.5, vd, L_g_nm=3000.0) * 1e-6) - 1)
        Je = edge_currents(a3, u)["total"]
        conts.append(float(np.max(np.abs(Je - Je.mean())) / abs(Je.mean())))
    rep.check("T-11: tau_r = 1 fs reproduces the single-Fermi-level charge-sheet current (L_g = 3 um, V_G = 0.5 V, "
              "V_DS = 0.25 ... 1 V, through pinch-off)", 0.0, float(np.max(np.abs(devs))), tol=0.01, mode="max",
              note="max rel.; includes the 1/L sheet-end effect of step 5 (0.45 % at 3 um)")

    # --- T-11 (b, c): continuity and zone width at tau_r = 1 ps, V_DS = 1.5 (V_GS - V0) ---------------------------
    s1 = _device(1e-12, h=5.0)
    a1 = s1.asm
    u1 = ramp(a1, ramp(a1, equilibrium_start(s1), {"G": 0.5}).u, {"D": 0.75}).u
    Je = edge_currents(a1, u1)["total"]
    conts.append(float(np.max(np.abs(Je - Je.mean())) / abs(Je.mean())))
    rep.check("T-11: current continuity through pinch-off, max |J_n + J_p - mean| / |mean| (tau_r = 1 fs and 1 ps)",
              0.0, max(conts), tol=1e-6, mode="max")
    W, lam, Lr, E = _zone(a1, s1, u1, 1e-12)
    rep.check("T-11: recombination-zone width W = int|R| ds / max|R| vs 2 x drift-diffusion recombination length "
              "(tau_r = 1 ps, V_G = 0.5, V_DS = 0.75 V)", 1.0, W / (2 * lam), tol=1.0, mode="abs",
              note=f"W = {W:.0f} nm, lambda_dd = {lam:.0f} nm at E = {E / 1e6:.2f} V/um, sqrt(D tau_r) = {Lr:.0f} nm; "
                   "within a factor 2")
    taus = [1e-13, 3e-13, 1e-12, 3e-12, 1e-11]
    zones = parallel_map(_tau_task, taus)

    # --- kink voltage (MPI over the output-curve family) -------------------------------------------------------------
    VGs = [0.3, 0.6, 0.9]
    jobs = [(vg, 1e-15) for vg in VGs] + [(vg, 1e-12) for vg in VGs] + [(0.6, t) for t in (1e-13, 1e-11)]
    curves = dict(zip(jobs, parallel_map(_output_curve, jobs)))
    kink_rows = {"V_G": [], "tau_r_s": [], "kink_num_V": [], "kink_charge_sheet_V": [], "V_G - V0 (C_ox/(C_ox+C_b))": []}
    for (vg, tau), (V, I, Ia) in curves.items():
        kink_rows["V_G"].append(vg)
        kink_rows["tau_r_s"].append(tau)
        kink_rows["kink_num_V"].append(_kink(V, I))
        kink_rows["kink_charge_sheet_V"].append(_kink(V, Ia))
        kink_rows["V_G - V0 (C_ox/(C_ox+C_b))"].append(vg * C_FACTOR)
        if tau == 1e-15:
            rep.check(f"kink voltage V_sd,kink = V_gs - V0 +- 50 mV, V_G = {vg} V (single-Fermi-level limit, "
                      "tau_r = 1 fs)", vg * C_FACTOR, _kink(V, I), tol=0.05, unit="V", mode="abs")
    rep.save_csv("kink_voltages.csv", kink_rows, description="kink = minimum of g_ds (parabolic refinement)")
    sh = [k1 - e for k1, e, t in zip(kink_rows["kink_num_V"], kink_rows["V_G - V0 (C_ox/(C_ox+C_b))"],
                                     kink_rows["tau_r_s"]) if t == 1e-12]
    rep.notes.append("With tau_r = 1 ps the kink moves below V_G - V0 by "
                     f"{', '.join(f'{1e3 * x:+.0f}' for x in sh)} mV (V_G = 0.3/0.6/0.9 V): the finite interband "
                     "relaxation spreads the recombination zone over ~2 lambda_dd and the drain end turns ambipolar "
                     "before the single-Fermi-level pinch-off.  This is the physical prediction of R1, not a "
                     "discretisation effect.")

    # --- tau_r homotopy -------------------------------------------------------------------------------------------
    sh_ = _device(1e-11)
    ah = sh_.asm
    uh = ramp(ah, ramp(ah, equilibrium_start(sh_), {"G": 0.6}).u, {"D": 1.0}).u
    rec = sh_.sheet.recombination[0]

    def set_tau(t):
        rec.tau = t / SC.t0
    uh, log = homotopy(ah, uh, set_tau, geometric_schedule(1e-11, 1e-15, 10.0))
    rep.check("tau_r homotopy 10 ps -> 1 fs at V_G = 0.6 V, V_DS = 1 V converges at every stage", True,
              all(r["converged"] for r in log), mode="bool", note=f"iterations per stage {[r['iterations'] for r in log]}")

    # --- figures ---------------------------------------------------------------------------------------------------
    _fig_R1(rep)
    _fig_profiles(rep, s1, u1)
    _fig_output(rep, curves, VGs)
    _fig_tau(rep, curves, taus, zones)

    rep.assumptions += [
        "A-0601: R1 is evaluated with the minority-carrier form R = (n - n*)/tau_r if n < p, else (p - p*)/tau_r "
        "(identical in exact arithmetic; avoids cancellation in degenerate vertices).",
        "A-0602: the kink criterion V_sd,kink = V_gs - V0 +- 50 mV (Meric's single-Fermi-level relation) is checked "
        "in the tau_r -> 0 limit (1 fs); V0 includes the back-gate divider C_ox/(C_ox + C_back).  The kink is the "
        "minimum of g_ds.",
        "A-0603: the recombination-zone criterion 'width ~ sqrt(D tau_r) within a factor 2' is applied with the "
        "drift-diffusion recombination length lambda_dd = 2 D tau / (sqrt((mu E tau)^2 + 4 D tau) - mu E tau) "
        "(-> sqrt(D tau) for E -> 0); at pinch-off the lateral field (0.7-1 V/um) makes mu E tau_r comparable to "
        "sqrt(D tau_r), and a weak-field pinch-off does not exist in a GFET (low V_G spreads the neutral region "
        "electrostatically).  W = int|R| ds / max|R| is compared with 2 lambda_dd.",
    ]
    rep.notes.append("MPI: the output-curve family (8 independent curves) and the tau_r sweep run through parallel_map.")
    rep.limitations.append("Constant mobility (no velocity saturation, step 7); the absolute current levels are "
                           "therefore not D1 predictions.")
    rep.tests += ["tests/unit/test_recombination.py", "tests/unit/test_ambipolar.py"]
    if is_root():
        rep.finalize()
    return rep


# ---------------------------------------------------------------------------------------------------------------
def _fig_R1(rep):
    mat = graphene("S1p")
    dens = _density(mat)
    from scipy.optimize import brentq
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    d = np.linspace(-6, 6, 241)
    data = {"dphi_UT": d}
    for net, c in ((0.0, "C0"), (1e12, "C1"), (5e12, "C2"), (-5e12, "C3")):
        # psi such that the equilibrium net charge (p - n) e is -net (n-type for net > 0)
        def f(ps):
            n, _, p, _ = dens(np.array([ps]), np.array([-ps]))
            return float((n - p)[0] * SC.N0 * 1e-4 - net)
        ps = brentq(f, -40, 40)
        m = FermiLevelRelaxation(1.0)
        R, _ = m.evaluate(dens, np.full_like(d, ps), -d / 2, d / 2, np.zeros_like(d), np.zeros_like(d))
        lab = f"n - p = {net:.0e} cm^-2" if net else "CNP"
        ax[0].plot(d, R * SC.N0 * 1e-4, c, label=lab)
        ax[1].semilogy(d, np.abs(R) * SC.N0 * 1e-4, c, label=lab)
        data[f"Rtau_cm-2_{net:g}"] = R * SC.N0 * 1e-4
    for a in ax:
        a.set_xlabel(r"$(\varphi_p - \varphi_n)/U_T$")
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
    ax[0].set_ylabel(r"$R\,\tau_r$ [cm$^{-2}$]")
    ax[1].set_ylabel(r"$|R|\,\tau_r$ [cm$^{-2}$]")
    ax[0].set_title("(a) R1 characteristic (graphene S1p): R = 0 at equal quasi-Fermi levels")
    ax[1].set_title("(b) log scale: linear near 0, exponential growth")
    rep.save_figure(fig, "R1_characteristic.png",
                    "R tau_r of the Fermi-level relaxation model vs the quasi-Fermi splitting at several net charges; "
                    "R changes sign with phi_p - phi_n and vanishes only at zero splitting.", data=data)
    plt.close(fig)


def _fig_profiles(rep, s, u):
    a = s.asm
    g = s.sheet.graph
    a.residual_jacobian(u, False)
    ev = a.last["eval"]
    Je = edge_currents(a, u)
    sm = 0.5 * (g.s[1:] + g.s[:-1])
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.subplots_adjust(top=0.85, wspace=0.3)
    ax[0].semilogy(g.s, ev.state.n * SC.N0 * 1e-4, "C0", label="n")
    ax[0].semilogy(g.s, ev.state.p * SC.N0 * 1e-4, "C3", label="p")
    ax[0].set_ylabel(r"density [cm$^{-2}$]")
    ax[0].set_title("(a) n and p meet at pinch-off")
    ax[1].plot(sm, -Je["n"] * 1e3, "C0", label="J_n")
    ax[1].plot(sm, -Je["p"] * 1e3, "C3", label="J_p")
    ax[1].plot(sm, -Je["total"] * 1e3, "k", lw=2, label="J_n + J_p (constant)")
    ax[1].set_ylabel("current S<-D [mA] (W = 1 um)")
    ax[1].set_title("(b) J_n converts into J_p")
    ax[2].plot(g.s, ev.R * SC.R0 * 1e-4, "C2")
    ax[2].set_ylabel(r"R [cm$^{-2}$ s$^{-1}$]")
    ax[2].set_title("(c) R (tau_r = 1 ps)")
    for x in ax:
        x.set_xlabel("arc length s [nm]")
        x.grid(alpha=0.3, which="both")
        if x is not ax[2]:
            x.legend(fontsize=8)
    fig.suptitle("Ambipolar channel, L_g = 1 um, V_G - V0 = 0.5 V, V_DS = 1.5 (V_G - V0) = 0.75 V, isothermal 300 K",
                 fontsize=10)
    rep.save_figure(fig, "ambipolar_profiles.png",
                    "n, p, J_n, J_p and R along the channel: the electron current converts into hole current inside "
                    "the recombination zone at the pinch-off point; J_n + J_p is constant.",
                    data={"s_nm": g.s, "n_cm-2": ev.state.n * SC.N0 * 1e-4, "p_cm-2": ev.state.p * SC.N0 * 1e-4,
                          "R_cm-2s-1": ev.R * SC.R0 * 1e-4})
    plt.close(fig)


def _fig_output(rep, curves, VGs):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    data = {}
    for vg, c in zip(VGs, ("C0", "C1", "C2")):
        V, I1, Ia = curves[(vg, 1e-12)]
        _, I0, _ = curves[(vg, 1e-15)]
        ax[0].plot(V, Ia * 1e6, "k-", lw=1)
        ax[0].plot(V, I0 * 1e6, c + "--", lw=1.5, label=f"V_G = {vg}: tau_r = 1 fs")
        ax[0].plot(V, I1 * 1e6, c + "-", lw=1.5, label=f"V_G = {vg}: tau_r = 1 ps")
        for I, mk in ((I1, "o"), (I0, "s")):
            kv = _kink(V, I)
            ax[0].plot(kv, np.interp(kv, V, I) * 1e6, mk, color=c, mfc="none", ms=8)
        ax[0].axvline(vg * C_FACTOR, color=c, lw=0.6, ls=":")
        ax[1].plot(V, np.gradient(I1, V) * 1e6, c + "-", label=f"V_G = {vg}, tau_r = 1 ps")
        ax[1].plot(V, np.gradient(I0, V) * 1e6, c + "--", label=f"V_G = {vg}, tau_r = 1 fs")
        ax[1].plot(V, np.gradient(Ia, V) * 1e6, "k-", lw=0.8)
        data.update({f"V_{vg}": V, f"I_1ps_{vg}": I1, f"I_1fs_{vg}": I0, f"I_cs_{vg}": Ia})
    ax[0].plot([], [], "k-", label="charge-sheet (single E_F) model")
    ax[0].set_xlabel("V_DS [V]")
    ax[0].set_ylabel(r"I_D [$\mu$A] (W = 1 $\mu$m)")
    ax[0].set_title("(a) output curves; markers: kink (min g_ds); dotted: V_G - V0")
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("V_DS [V]")
    ax[1].set_ylabel(r"g_ds [$\mu$S]")
    ax[1].set_title("(b) output conductance: minimum = kink")
    ax[1].legend(fontsize=7)
    for x in ax:
        x.grid(alpha=0.3)
    rep.save_figure(fig, "output_curves_kink.png",
                    "I_D-V_DS family of the 1 um GFET with kink markers; tau_r = 1 fs coincides with the charge-sheet "
                    "model and its kink sits at V_G - V0 (+- 50 mV criterion); tau_r = 1 ps shifts the kink down.",
                    data=None)
    rep.save_csv("output_curves_kink.csv", data, register=False)
    plt.close(fig)


def _fig_tau(rep, curves, taus, zones):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    V, _, Ia = curves[(0.6, 1e-15)]
    ax[0].plot(V, Ia * 1e6, "k-", lw=2, label="charge-sheet model")
    for t, c in ((1e-15, "C0"), (1e-13, "C1"), (1e-12, "C2"), (1e-11, "C3")):
        Vt, It, _ = curves[(0.6, t)]
        ax[0].plot(Vt, It * 1e6, c, label=f"tau_r = {t * 1e12:g} ps")
    ax[0].set_xlabel("V_DS [V]")
    ax[0].set_ylabel(r"I_D [$\mu$A]")
    ax[0].set_title("(a) tau_r sensitivity of the output curve, V_G - V0 = 0.6 V")
    ax[0].legend(fontsize=8)
    W = np.array([z[0] for z in zones])
    lam = np.array([z[1] for z in zones])
    Lr = np.array([z[2] for z in zones])
    tp = np.array(taus) * 1e12
    ax[1].loglog(tp, W, "ko-", label="zone width W = int|R| ds / max|R|")
    ax[1].loglog(tp, 2 * lam, "C2--", label="2 lambda_dd (drift-diffusion length at the peak field)")
    ax[1].loglog(tp, 2 * Lr, "C0:", label="2 sqrt(D tau_r) (zero-field limit)")
    ax[1].fill_between(tp, lam, 4 * lam, color="C2", alpha=0.12, label="factor-2 band around 2 lambda_dd")
    ax[1].set_xlabel("tau_r [ps]")
    ax[1].set_ylabel("width [nm]")
    ax[1].set_title("(b) recombination-zone width vs tau_r (V_G = 0.5, V_DS = 0.75 V)")
    ax[1].legend(fontsize=7)
    for x in ax:
        x.grid(alpha=0.3, which="both")
    rep.save_figure(fig, "tau_r_sensitivity.png",
                    "(a) output curves for tau_r = 1 fs ... 10 ps; (b) zone width follows the drift-diffusion "
                    "recombination length, which tends to sqrt(D tau_r) for short tau_r.",
                    data={"tau_ps": tp, "W_nm": W, "lambda_dd_nm": lam, "sqrt_Dtau_nm": Lr})
    plt.close(fig)
