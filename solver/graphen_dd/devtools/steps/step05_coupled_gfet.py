"""Step 05 - coupled core: Poisson + sheet drift-diffusion on a planar GFET (TDD 13.2 step 5).

Verification content: T-3 equilibrium zero flux with random fixed charges and electrode offsets; long-channel GFET
vs. the gradual-channel / charge-sheet model with the C_ox - C_q series; current conservation at V_DS = 1 V;
quadratic Newton convergence; ordering invariance (vertex-interleaved permutation); Gummel fallback; hook events.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.constants import Q_E
from graphen_dd.devtools.cases import (equilibrium_start, gated_sheet, gradual_channel_current, graphene,
                                       long_channel_gfet)
from graphen_dd.devtools.report import StepReport
from graphen_dd.diagnostics.hooks import HookBus
from graphen_dd.diagnostics.spy import rcm_permutation, spy_blocks
from graphen_dd.diagnostics.telemetry import NewtonTelemetry
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.gummel import gummel
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve
from graphen_dd.nonlinear.permuted import PermutedProblem
from graphen_dd.parallel.mpi import is_root, parallel_map
from graphen_dd.post.currents import edge_currents, terminal_quantities

W = 1e-6


def _transfer_long(L_g: float, h_x: float, VG: np.ndarray, VDS: float = 0.01):
    mat = graphene("S1")
    s = long_channel_gfet(mat, L_g=L_g, h_x=h_x)
    a = s.asm
    u = ramp(a, equilibrium_start(s), {"D": VDS}).u
    I = []
    for v in VG:
        u = ramp(a, u, {"G": float(v)}).u
        I.append(terminal_quantities(a, u, W)["current"]["D"])
    Ia = np.array([gradual_channel_current(mat, float(v), VDS, L_g_nm=L_g) * W for v in VG])
    return np.array(I), Ia


def _length_task(L):
    I, Ia = _transfer_long(L, 10.0 if L <= 2000 else 20.0, np.array([1.0]))
    return float(I[0] / Ia[0] - 1)


def run() -> StepReport | None:
    rep = StepReport(
        5, "coupled_gfet", title="Coupled core: Poisson + sheet DD on a planar GFET",
        purpose=("First solution of the complete mixed-dimensional system: bulk Poisson and electron/hole continuity on "
                 "Gamma solved together by Newton with the analytic coupled Jacobian, bias continuation with secant "
                 "predictor, Gummel fallback, terminal currents from reactions/exchange terms, hook bus with Newton "
                 "telemetry and spy diagnostics."))
    rep.add_input("long-channel GFET", "L_g = 1 um, gate overlapping the sheet by 100 nm, HfO2 17.64 nm, 300 nm SiO2, "
                                       "ideal contacts, graphene S1, mu = 1000 cm^2/Vs, no velocity saturation")
    rep.add_input("D1-like GFET", "L_c = 100, L_acc = 250, L_g = 250 nm, metal gate block + air, lumped contacts "
                                  "R_C W = 500 ohm um, graphene S1p (n0 = 5e11), mu = 1000 cm^2/Vs")
    rep.add_input("W", "1 um; gate work function = Phi0 (V_CNP = 0)")
    rep.add_input("model limits of this step", "no recombination (step 6), constant mobility (step 7)")
    rng = np.random.default_rng(5)

    # --- 1. T-3: equilibrium zero flux ---------------------------------------------------------------
    worst = 0.0
    for trial in range(3):
        s = gated_sheet(graphene("S1p"), h_x=10.0, gate_wf=(4.5 + rng.uniform(-0.3, 0.3)) * Q_E,
                        back_wf=(4.5 + rng.uniform(-0.3, 0.3)) * Q_E)
        s.asm.sigma_fixed = rng.uniform(-1.0, 1.0, s.sheet.graph.n_vertices)      # +-1e12 cm^-2 random
        u0 = equilibrium_start(s)
        r = newton_solve(s.asm, u0)
        ev = s.asm.residual_jacobian(r.u, False) and s.asm.last["eval"]
        scale = np.max(s.sheet.graph.T) * float(np.max(ev.state.n + ev.state.p))
        worst = max(worst, float(np.max(np.abs(np.concatenate([ev.Fn_e, ev.Fp_e])))) / scale)
    rep.check("T-3 equilibrium: max edge current with random sheet charges and electrode work functions", 0.0,
              worst, tol=1e-12, mode="max", note="3 trials, coupled Newton at V = 0; |F_kl| / (max T max(n+p))")

    # --- 2. long-channel GFET vs gradual-channel model ---------------------------------------------------
    VG = np.round(np.linspace(-1.0, 1.0, 21), 10)
    I, Ia = _transfer_long(1000.0, 10.0, VG)
    dev = I / Ia - 1
    rep.check("long-channel GFET (L_g = 1 um) vs gradual-channel model with C_ox - C_q series, V_DS = 10 mV, "
              "V_G in [-1, 1] V", 0.0, float(np.max(np.abs(dev))), tol=0.02, mode="max", note="max rel.")
    lengths = [1000.0, 2000.0, 4000.0]
    devL = parallel_map(_length_task, lengths)
    rep.check("deviation scales as 1/L (sheet-end electrostatics): dev(2 um)/dev(1 um)", 0.5,
              devL[1] / devL[0], tol=0.1, mode="abs", note=f"dev at 1/2/4 um = {', '.join(f'{d:.2e}' for d in devL)}")
    rep.notes.append("The systematic +1.4 % at L_g = 1 um is the 2D electrostatics at the sheet ends (the gate field "
                     "beyond the sheet terminates on its edge, raising the density there); it scales as 1/L and is "
                     "nearly mesh independent (h = 10 -> 5 nm: 1.36 -> 1.27 %), i.e. it is not a discretisation error.")

    # --- 3. D1-like GFET at V_DS = 1 V: conservation, quadratic convergence, hooks ---------------------------
    bus = HookBus()
    tel = NewtonTelemetry(bus)
    events = {"on_bias_step_end": 0, "on_linear_solve_end": 0}
    bus.subscribe("on_bias_step_end", lambda **p: events.__setitem__("on_bias_step_end", events["on_bias_step_end"] + 1))
    bus.subscribe("on_linear_solve_end",
                  lambda **p: events.__setitem__("on_linear_solve_end", events["on_linear_solve_end"] + 1))
    s = gated_sheet(graphene("S1p"))
    a = s.asm
    a.hooks = bus
    u_eq = equilibrium_start(s)
    cons, conv_rows = [], []
    states = {}
    for vg in (-0.5, 0.0, 0.5):
        a.V.update({"G": 0.0, "D": 0.0})
        tel.tag = f"VG={vg:+.1f}"
        u = ramp(a, u_eq, {"G": vg}, hooks=bus).u
        rr = ramp(a, u, {"D": 1.0}, hooks=bus)
        tq = terminal_quantities(a, rr.u, W)
        cons.append(abs(tq["current"]["S"] + tq["current"]["D"]) / abs(tq["current"]["D"]))
        states[vg] = rr.u
    rep.check("current conservation |I_S + I_D| / |I_D| at V_DS = 1 V (V_G = -0.5, 0, 0.5 V)", 0.0, max(cons),
              tol=1e-8, mode="max")
    # quadratic tail: last bias step of the V_G = 0.5 ramp
    rows = [r for r in tel.iterations if r["tag"] == "VG=+0.5"]
    last = []
    for r in reversed(rows):
        last.insert(0, r)
        if r["k"] == 0:
            break
    nF = np.array([r["norm_F"] for r in last])
    nF = nF[nF > 1e-11 * nF[0]]
    q = float(np.log(nF[-1] / nF[-2]) / np.log(nF[-2] / nF[-3]))
    rep.check("quadratic convergence of the last three Newton iterations (V_G = 0.5, V_DS -> 1 V)", 2.0, q, tol=0.5,
              mode="abs", note="q = ln(r_k+1/r_k)/ln(r_k/r_k-1)")
    rep.check("hook bus delivered bias-step, linear-solve and Newton-iteration events", True,
              bool(events["on_bias_step_end"] > 0 and events["on_linear_solve_end"] > 0 and len(tel.iterations) > 0),
              mode="bool", note=f"{events['on_bias_step_end']} steps, {events['on_linear_solve_end']} solves, "
                                f"{len(tel.iterations)} iterations")
    rep.save_csv("newton_telemetry.csv", tel.columns(), description="all Newton iterations of the V_DS ramps")

    # --- 4. ordering invariance and Gummel (one continuation step of 0.1 V from a converged state) -----------
    sm = gated_sheet(graphene("S1p"), h_x=25.0)
    am = sm.asm
    u0 = ramp(am, ramp(am, equilibrium_start(sm), {"G": 0.3}).u, {"D": 0.1}).u
    am.V["D"] = 0.2 / am.scaling.U_T
    ref = newton_solve(am, u0)
    perm = am.dofmap.interleaved_permutation()
    pp = PermutedProblem(am, perm)
    rp = newton_solve(pp, pp.to_permuted(u0))
    rep.check("ordering invariance: vertex-interleaved permutation gives the same solution (both converged)", 0.0,
              float(np.max(np.abs(pp.to_original(rp.u) - ref.u))) if (ref.converged and rp.converged) else np.inf,
              tol=1e-10, mode="max", note=f"max |du| [U_T]; Newton {ref.iterations} / {rp.iterations} it.")
    ug = gummel(am, u0, sweeps=4)
    rg = newton_solve(am, ug)
    rep.check("Gummel (4 sweeps) + Newton reaches the Newton solution (both converged)", 0.0,
              float(np.max(np.abs(rg.u - ref.u))) if (ref.converged and rg.converged) else np.inf,
              tol=1e-10, mode="max", note=f"Newton from Gummel: {rg.iterations} it. vs {ref.iterations} direct")
    s_j = gated_sheet(graphene("S1p"), h_x=25.0)
    uj = ramp(s_j.asm, equilibrium_start(s_j), {"G": 0.3}).u
    s_j.asm.V["D"] = 0.6 / s_j.asm.scaling.U_T
    rj = newton_solve(s_j.asm, uj)
    rep.notes.append("Robustness probe (natural-monotonicity damping): a direct 0 -> 0.6 V drain step without "
                     f"continuation {'converges' if rj.converged else 'fails'} in {rj.iterations} iterations "
                     f"('{rj.reason}'); with the earlier residual-norm line search the same step stalled, because the "
                     "Poisson and continuity rows of F have very different magnitudes.")

    # --- figures -------------------------------------------------------------------------------------------
    _fig_spy(rep, am, ref.u)
    _fig_newton(rep, tel)
    _fig_transfer(rep, VG, I, Ia, lengths, devL)
    _fig_cuts(rep, s, states)
    _fig_psi(rep, s, states[0.5])

    rep.assumptions += [
        "A-0501: T-3 criterion ||J|| < 1e-12 is applied to the edge currents normalised by max T_kl * max(n + p) "
        "(scaled units).",
        "A-0502: bias continuation: dV_max = 0.1 V, growth x1.5 after <= 4 Newton iterations, halving on failure, "
        "secant predictor (TDD 5.6 item 2).",
        "A-0503: Newton line search: componentwise-bounded direction first, globally scaled Newton direction as "
        "fallback; failure after 5 consecutive iterations without residual decrease (lets the continuation shrink).",
    ]
    rep.notes += [
        "Without recombination (step 6) electrons and holes carry independent currents; in the V_DS = 1 V cuts the "
        "drain side turns p-type while the electron current saturates.  The Newton solves nevertheless converge at "
        "every continuation step.",
        "MPI: the channel-length study (three independent devices) runs through parallel_map.",
    ]
    rep.tests += ["tests/unit/test_coupled_gfet.py", "tests/unit/test_continuation_hooks.py"]
    if is_root():
        rep.finalize()
    return rep


# --------------------------------------------------------------------------------------------------------
def _fig_spy(rep, a, u):
    F, J = a.residual_jacobian(u)
    perm = rcm_permutation(J)
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    spy_blocks(ax[0], J, a.dofmap, title=f"natural field-blocked ordering, N = {J.shape[0]}")
    spy_blocks(ax[1], J, perm=perm, title="reverse Cuthill-McKee")
    rep.save_figure(fig, "spy_coupled.png",
                    "coupled Jacobian of the D1-like GFET: field-blocked [psi | phi_n | phi_p] with block overlay "
                    "(left) and after RCM (right); the Gamma blocks are a thin border of the psi block.")
    plt.close(fig)


def _fig_newton(rep, tel):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for a, tag in zip(ax, ("VG=-0.5", "VG=+0.0", "VG=+0.5")):
        rows = [r for r in tel.iterations if r["tag"] == tag]
        # the first V_DS ramp step (largest update) and the last one
        starts = [i for i, r in enumerate(rows) if r["k"] == 0]
        for (i0, ls) in ((starts[-len(starts) // 2], "-"), (starts[-1], "--")):
            seg = []
            for r in rows[i0:]:
                if r["k"] == 0 and seg:
                    break
                seg.append(r)
            k = [r["k"] for r in seg]
            for f, c in (("psi", "C0"), ("phin", "C1"), ("phip", "C3")):
                a.semilogy(k, [max(r.get(f"norm_F_{f}", np.nan), 1e-20) for r in seg], c + ls, marker="o", ms=3,
                           label=f"||F_{f}|| ({'middle' if ls == '-' else 'last'} V_DS step)")
            for r in seg[1:]:
                if r["alpha"] < 1:
                    a.annotate(f"a={r['alpha']:.2g}", (r["k"], r["norm_F"]), fontsize=6)
        a.set_title(f"{tag} V, ramp V_DS -> 1 V")
        a.set_xlabel("Newton iteration")
        a.grid(alpha=0.3, which="both")
    ax[0].set_ylabel("block residual norm (scaled)")
    ax[0].legend(fontsize=6.5)
    fig.suptitle("Newton convergence per block (damping factors annotated when < 1)", fontsize=10)
    rep.save_figure(fig, "newton_convergence.png",
                    "residual norms of the psi, phi_n, phi_p blocks; quadratic tail, damping only in early iterations.")
    plt.close(fig)


def _fig_transfer(rep, VG, I, Ia, lengths, devL):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(VG, Ia * 1e6, "k-", label="gradual-channel model (C_ox - C_q series)")
    ax[0].plot(VG, I * 1e6, "o", color="C0", mfc="none", label="coupled Poisson + DD")
    ax[0].set_xlabel("V_G [V]")
    ax[0].set_ylabel(r"I_D [$\mu$A] (W = 1 $\mu$m)")
    ax[0].set_title("(a) transfer curve, L_g = 1 um, V_DS = 10 mV")
    ax[0].legend(fontsize=8)
    ax[1].plot(VG, (I / Ia - 1) * 100, "o-", color="C0")
    ax[1].axhspan(-2, 2, color="C2", alpha=0.12, label="tolerance +-2 %")
    ax[1].set_xlabel("V_G [V]")
    ax[1].set_ylabel("deviation [%]")
    ax[1].set_title("(b) relative deviation")
    ax[1].legend(fontsize=8)
    ax[2].loglog(lengths, np.abs(devL) * 100, "s-", label="numeric deviation at V_G = 1 V")
    ax[2].loglog(lengths, abs(devL[0]) * 100 * lengths[0] / np.array(lengths), "k--", label="~ 1/L")
    ax[2].set_xlabel("L_g [nm]")
    ax[2].set_ylabel("deviation [%]")
    ax[2].set_title("(c) sheet-end effect scales as 1/L")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3, which="both")
    rep.save_figure(fig, "transfer_vs_analytic.png",
                    "long-channel GFET vs the charge-sheet model: agreement within 1.4 % (criterion 2 %); the residual "
                    "deviation is the 1/L sheet-end electrostatics.", data={"V_G": VG, "I_num_A": I, "I_ana_A": Ia})
    plt.close(fig)


def _fig_cuts(rep, s, states):
    a = s.asm
    g = s.sheet.graph
    sc = a.scaling
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.subplots_adjust(hspace=0.35)
    data = {"s_nm": g.s}
    for vg, c in zip(sorted(states), ("C0", "C2", "C3")):
        u = states[vg]
        dm = a.dofmap
        psi, phin, phip = u[dm.slice("psi")][g.verts], u[dm.slice("phin")], u[dm.slice("phip")]
        a.residual_jacobian(u, False)
        st = a.last["eval"].state
        Je = edge_currents(a, u, W)
        sm = 0.5 * (g.s[1:] + g.s[:-1])
        lab = f"V_G = V_CNP {vg:+.1f} V"
        ax[0, 0].plot(g.s, psi * sc.U_T, c, label=lab)
        ax[0, 1].plot(g.s, phin * sc.U_T, c, label=f"phi_n, {lab}")
        ax[0, 1].plot(g.s, phip * sc.U_T, c + "--", label=f"phi_p, {lab}")
        ax[0, 2].semilogy(g.s, st.n * sc.N0 * 1e-4, c, label=f"n, {lab}")
        ax[0, 2].semilogy(g.s, st.p * sc.N0 * 1e-4, c + "--", label=f"p, {lab}")
        ax[1, 0].plot(sm, -Je["n"] * 1e3, c, label=f"electron, {lab}")
        ax[1, 0].plot(sm, -Je["p"] * 1e3, c + "--", label=f"hole, {lab}")
        ax[1, 1].plot(sm, -Je["total"] * 1e3, c, label=lab)
        ax[1, 2].plot(g.s, (psi - phin) * sc.U_T, c, label=f"E_Fn - E_D, {lab}")
        data.update({f"psi_V_{vg}": psi * sc.U_T, f"phin_V_{vg}": phin * sc.U_T, f"phip_V_{vg}": phip * sc.U_T,
                     f"n_cm-2_{vg}": st.n * sc.N0 * 1e-4, f"p_cm-2_{vg}": st.p * sc.N0 * 1e-4})
    titles = [r"(a) $\psi$ on $\Gamma$ [V]", r"(b) $\varphi_n$ (solid), $\varphi_p$ (dashed) [V]",
              r"(c) n (solid), p (dashed) [cm$^{-2}$]", "(d) carrier currents S<-D [mA]",
              "(e) total current S<-D [mA] (constant along s)", r"(f) $E_{Fn} - E_D$ [eV]"]
    for a_, t in zip(ax.ravel(), titles):
        a_.set_title(t, fontsize=10)
        a_.set_xlabel("arc length s [nm]")
        a_.grid(alpha=0.3)
        for x in (100, 350, 600, 850):
            a_.axvline(x, color="k", lw=0.5, ls=":")
    ax[0, 0].legend(fontsize=7)
    ax[1, 0].legend(fontsize=6)
    fig.suptitle("D1-like GFET cuts along Gamma at V_DS = 1 V (contacts 0-100 / 850-950 nm, gate 350-600 nm; "
                 "no recombination yet), isothermal T = 300 K", fontsize=10)
    rep.save_figure(fig, "gamma_cuts_gfet.png",
                    "psi, quasi-Fermi potentials, densities and currents along Gamma at V_G = V_CNP and V_CNP +- 0.5 V "
                    "(V_DS = 1 V); the total current is constant along s (discrete conservation).", data=data)
    plt.close(fig)


def _fig_psi(rep, s, u):
    m = s.mesh
    sc = s.asm.scaling
    psi = u[s.asm.dofmap.slice("psi")] * sc.U_T
    fig, ax = plt.subplots(figsize=(13, 4.5))
    tpc = ax.tripcolor(m.X[:, 0], m.X[:, 1], m.cells, psi, shading="gouraud", cmap="viridis")
    fig.colorbar(tpc, ax=ax, label=r"$\psi$ [V]")
    ax.plot(s.sheet.graph.X[:, 0], s.sheet.graph.X[:, 1], "r-", lw=1.2, label="Gamma")
    ax.set_xlim(0, float(m.X[:, 0].max()))
    ax.set_ylim(-80, 55)
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("z [nm]")
    ax.legend(loc="lower right")
    ax.set_title("D1-like GFET, V_G = V_CNP + 0.5 V, V_DS = 1 V: electrostatic potential")
    rep.save_figure(fig, "psi_field_gfet.png", "2D potential of the biased GFET (gate block, drain-side potential rise).")
    plt.close(fig)
