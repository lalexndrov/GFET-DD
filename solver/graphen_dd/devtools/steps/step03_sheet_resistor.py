"""Step 03 - 1D sheet graph and sheet-only transport: the graphene resistor (TDD 13.2 step 3).

Verification content: Ohm's law on a degenerate sheet (ideal and lumped contacts), current conservation,
second-order mesh convergence for a non-linear potential, analytic Jacobian vs. finite differences, sparsity
pattern (tridiagonal Gamma blocks, analytic nnz), scatter-map assembly vs. a COO reference, Newton convergence.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

from graphen_dd.constants import PHI0_EV, Q_E
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.core.sheet_problem import SheetOnlyProblem
from graphen_dd.devtools.report import StepReport
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve
from graphen_dd.parallel.mpi import is_root, parallel_map
from graphen_dd.physics.contacts import EdgeContact
from graphen_dd.physics.dos import DiracDOS
from graphen_dd.physics.mobility import ConstantMobility
from graphen_dd.physics.sheet_material import SheetMaterial
from graphen_dd.physics.statistics import SheetStatistics

SC = Scaling()
L_NM = 1000.0                 # sheet length [nm] = [L0]
W = 1e-6                      # width [m]
MU = 1000e-4 / SC.mu0         # 1000 cm^2/Vs, scaled
GRAPHENE = None


def graphene():
    global GRAPHENE
    if GRAPHENE is None:
        GRAPHENE = SheetMaterial("graphene", SheetStatistics(DiracDOS()), PHI0_EV * Q_E)
    return GRAPHENE


def resistor(Nv, kind="ideal", RCW=0.0, mu=MU):
    X = np.stack([np.linspace(0.0, L_NM, Nv), np.zeros(Nv)], axis=1)
    g = SheetGraph.from_polyline(X)
    contacts = [EdgeContact("S", (0,), kind, RCW), EdgeContact("D", (Nv - 1,), kind, RCW)]
    return SheetDD(g, [graphene()], ConstantMobility(mu, mu), contacts, SC)


def _order_case(Nv):
    """Terminal current of the ramp case (degenerate graphene, non-linear psi, ideal contacts)."""
    sh = resistor(Nv, mu=1.0)
    x = sh.graph.s
    psi = 1.0 + 6.0 * x / L_NM + 2.0 * np.sin(np.pi * x / L_NM)
    pr = SheetOnlyProblem(sh, psi, {"S": 0.0, "D": 3.0})
    r = newton_solve(pr, pr.initial_guess())
    return pr.terminal_currents(r.u)["D"], r.converged


def _fd_jacobian(pr, u, h=1e-6):
    F0, J = pr.residual_jacobian(u)
    Ja = J.toarray().copy()
    Jfd = np.zeros_like(Ja)
    for j in range(u.size):
        e = np.zeros_like(u)
        e[j] = h
        Jfd[:, j] = (pr.residual_jacobian(u + e, False)[0] - pr.residual_jacobian(u - e, False)[0]) / (2 * h)
    return Ja, Jfd


def run() -> StepReport | None:
    rep = StepReport(
        3, "sheet_resistor", title="Sheet graph and sheet-only transport (graphene resistor)",
        purpose=("First use of the transport half of the core on a 1D sheet graph: polyline SheetGraph, field-blocked "
                 "DoF map, fixed CSR pattern with scatter maps, SheetDD contributions (degenerate SG edges, ideal and "
                 "lumped line contacts), damped Newton and the SciPy SuperLU backend.  psi on Gamma is prescribed."))
    rep.add_input("sheet", f"graphene S1 (clean Dirac), L = {L_NM:g} nm, W = 1 um, mu_n = mu_p = 1000 cm^2/Vs")
    rep.add_input("contacts", "ideal (Dirichlet phi) and lumped line contact R_C W = 500 ohm um")
    rep.add_input("scaling", "L0 = 1 nm, N0 = 1e12 cm^-2, mu0 = 1000 cm^2/Vs, U_T = 25.85 mV")
    rng = np.random.default_rng(3)
    mat = graphene()
    nh = mat.stats.n.N_ref / SC.N0 * float(mat.stats.n.F(5.0))
    ph = mat.stats.p.N_ref / SC.N0 * float(mat.stats.p.F(-5.0))

    # --- 1. Ohm's law, eta = 5, exact discrete solution ------------------------------------
    for kind, RCW in (("ideal", 0.0), ("lumped", 5e-4)):
        Nv = 101
        sh = resistor(Nv, kind, RCW)
        V = 0.1 / SC.U_T
        sig = MU * (nh + ph)
        RC = 0.0 if kind == "ideal" else SC.g_line0 * RCW
        J = V / (L_NM / sig + 2 * RC)
        phi = np.linspace(J * RC, V - J * RC, Nv)
        pr = SheetOnlyProblem(sh, phi + 5.0, {"S": 0.0, "D": V})
        u0 = pr.initial_guess() + 0.5 * rng.normal(size=2 * Nv)        # perturbed start
        r = newton_solve(pr, u0)
        I = pr.terminal_currents(r.u)
        I_phys = I["D"] * SC.J0 * W
        I_ana = Q_E * (nh + ph) * SC.N0 * MU * SC.mu0 * 0.1 * W / (L_NM * 1e-9) if kind == "ideal" else \
            0.1 / ((L_NM * 1e-9) / (Q_E * (nh + ph) * SC.N0 * MU * SC.mu0) / W + 2 * RCW / W)
        label = "I = e(n mu_n + p mu_p) V W / L" if kind == "ideal" else "I = V / (R_sheet + 2 R_C)"
        rep.check(f"Ohm's law, degenerate sheet (eta_n = 5), {kind} contacts: {label}", I_ana, I_phys, tol=1e-8,
                  unit="A", mode="rel", note=f"V = 0.1 V, Newton {r.iterations} it. from a perturbed start")
        rep.check(f"current conservation |I_S + I_D| / |I_D|, {kind} contacts", 0.0,
                  abs(I["S"] + I["D"]) / abs(I["D"]), tol=1e-12, mode="max")
        # internal current constancy along the sheet (no recombination)
        ev = pr.last_eval
        Jt = ev.Fn_e + ev.Fp_e
        rep.check(f"edge current constant along the sheet, {kind} contacts", 0.0,
                  float(np.max(np.abs(Jt - Jt.mean())) / abs(Jt.mean())), tol=1e-10, mode="max")

    # --- 2. mesh convergence (MPI-parallel over the mesh ladder) -----------------------------
    Ns = [11, 21, 41, 81, 161, 321, 641]
    results = parallel_map(_order_case, Ns + [40961])
    ref = results[-1][0]
    errs = np.array([abs(I - ref) / abs(ref) for I, _ in results[:-1]])
    hs = L_NM / (np.array(Ns) - 1)
    slope = np.polyfit(np.log(hs[2:]), np.log(errs[2:]), 1)[0]
    rep.check("observed order of the terminal current (non-linear psi, degenerate statistics)", 2.0, float(slope),
              tol=0.1, mode="abs", note="fit over h = 25 ... 1.56 nm vs. reference N = 40961")
    rep.check("all mesh-ladder Newton solves converged", True, all(c for _, c in results), mode="bool")

    # --- 3. Jacobian vs FD, pattern, assembly maps -------------------------------------------------
    worst = 0.0
    for kind, RCW in (("ideal", 0.0), ("lumped", 5e-4)):
        sh = resistor(21, kind, RCW)
        psi = 3.0 + 4.0 * np.sin(np.linspace(0, 3, 21))
        pr = SheetOnlyProblem(sh, psi, {"S": 0.3, "D": 2.0})
        for _ in range(3):
            u = rng.uniform(-3, 3, 42)
            Ja, Jfd = _fd_jacobian(pr, u)
            worst = max(worst, float(np.max(np.abs(Ja - Jfd)) / np.max(np.abs(Ja))))
    rep.check("analytic Jacobian vs central FD (both contact kinds, random states)", 0.0, worst, tol=1e-7, mode="max",
              note="max abs. difference / max |J|")
    Nv = 21
    sh = resistor(Nv)
    pr = SheetOnlyProblem(sh, np.full(Nv, 5.0), {"S": 0.0, "D": 4.0})
    P = pr.pattern
    A = P.boolean()
    nn = sp.csr_array(A[:Nv, :Nv])
    rep.check("nnz of the pattern = 2(3N - 2) + 2N (two tridiagonal blocks + n-p diagonals)", 8 * Nv - 4, P.nnz,
              tol=0, mode="abs")
    bw_nn = int(np.max(np.abs(nn.nonzero()[0] - nn.nonzero()[1])))
    rep.check("bandwidth of the phi_n block (arc-length numbering)", 1, bw_nn, tol=0, mode="abs")
    rep.check("pattern structurally symmetric", True, bool((A != A.T).nnz == 0), mode="bool")
    # COO reference assembly from the same local contributions
    u = rng.uniform(-2, 4, 2 * Nv)
    F, J = pr.residual_jacobian(u)
    ev = pr.last_eval
    k, l = sh.graph.edges[:, 0], sh.graph.edges[:, 1]
    rows, cols, vals = [], [], []
    for off, dF, other in ((0, ev.dFn_e, Nv), (Nv, ev.dFp_e, -Nv)):
        for col_j, cidx in ((2, k), (3, l)):
            for sgn, ridx in ((1.0, k), (-1.0, l)):
                rows.append(off + ridx)
                cols.append(off + cidx)
                vals.append(sgn * dF[:, col_j])
    Jref = sp.coo_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * Nv, 2 * Nv)).toarray()
    dv = np.concatenate([[0, Nv - 1], [Nv, 2 * Nv - 1]])
    Jref[dv, :] = 0.0
    Jref[dv, dv] = 1.0
    rep.check("scatter-map assembly vs COO reference assembly", 0.0,
              float(np.max(np.abs(J.toarray() - Jref)) / np.max(np.abs(Jref))), tol=1e-14, mode="max")
    rep.check("Jacobian object persistent across evaluations (same data buffer)", True,
              bool(pr.residual_jacobian(u + 0.1)[1].data is J.data), mode="bool")

    # --- 4. Newton convergence at V = 0.5 V (bias ramp in 0.1 V steps) ---------------------------
    Nv = 201
    sh = resistor(Nv)
    pr = SheetOnlyProblem(sh, np.full(Nv, 5.0), {"S": 0.0, "D": 0.0})
    u = pr.initial_guess()
    ramp_ok, ramp_its = True, []
    for V in (0.1, 0.2, 0.3, 0.4, 0.5):
        pr.V["D"] = V / SC.U_T
        r = newton_solve(pr, u, NewtonPolicy(tol_residual=1e-13))
        ramp_ok &= r.converged
        ramp_its.append(r.iterations)
        u = r.u
    h = r.history
    rep.save_csv("newton_history.csv", {k_: [row[k_] for row in h] for k_ in h[0]},
                 description="Newton history of the last ramp step (0.4 -> 0.5 V), uniform psi (eta_n,S = 5), N = 201")
    rep.check("Newton converged at every ramp step 0.1 -> 0.5 V", True, bool(ramp_ok), mode="bool",
              note=f"iterations per step {ramp_its}")
    nF = np.array([row["norm_F"] for row in h])
    nF = nF[nF > 1e-11]                         # exclude the round-off plateau
    rate = float(np.log(nF[-1] / nF[-2]) / np.log(nF[-2] / nF[-3])) if nF.size >= 3 else float("nan")
    rep.check("quadratic convergence: q = ln(r_k+1/r_k)/ln(r_k/r_k-1) of the last reductions above round-off",
              2.0, rate, tol=0.5, mode="abs")
    direct = newton_solve(SheetOnlyProblem(resistor(Nv), np.full(Nv, 5.0), {"S": 0.0, "D": 0.5 / SC.U_T}),
                          SheetOnlyProblem(resistor(Nv), np.full(Nv, 5.0), {"S": 0.0, "D": 0.5 / SC.U_T}).initial_guess(),
                          NewtonPolicy(max_iter=100))
    outcome = (f"converges in {direct.iterations} iterations" if direct.converged
               else f"stops after {direct.iterations} iterations ('{direct.reason}')")
    rep.notes.append(f"Without the bias ramp, a direct Newton solve at V = 0.5 V from the linear initial guess {outcome}: "
                     "the quasi-Fermi formulation is exponentially sensitive in the depleted drain region "
                     "(n ~ e^-14 N_g).  Bias continuation (nonlinear/continuation.py, step 5) is the remedy; here the "
                     "ramp is a plain loop.")

    # --- figures ----------------------------------------------------------------------------
    _fig_spy(rep, pr_small=SheetOnlyProblem(resistor(21), np.full(21, 5.0), {"S": 0.0, "D": 1.0}))
    _fig_profiles(rep)
    _fig_order(rep, hs, errs, slope)

    rep.assumptions += [
        "A-0301: vertex mobility for the conductance split of lumped contacts = mean of the incident edge mobilities.",
        "A-0303: Newton residual floor = max(1e-14, 64 eps ||sum |contributions| ||, 16 eps || |J| |u| ||): the "
        "residual cannot drop below the resolution of the unknowns (observed at N = 40961, h = 0.024 nm); "
        "updates are bounded componentwise, |du_i| <= 5 U_T (TDD 5.6 item 3).",
        "A-0302: SheetGraph stores scaled lengths (L0); the polyline normal is the tangent rotated by +90 deg and "
        "flipped towards the 'up' direction (gate side, default +z).",
    ]
    rep.notes += [
        "The resistor has no recombination yet (step 6): electrons and holes carry independent, separately "
        "conserved currents; at V = 0.5 V the drain end of the uniform-psi sheet becomes hole dominated.",
        "MPI: the mesh-convergence ladder is evaluated with parallel_map (independent solves).",
        "SciPy SuperLU cannot reuse a symbolic factorisation; ReusePolicy.PATTERN reuses the CSR->CSC data "
        "permutation only (full pattern reuse with the step-12 backends).",
    ]
    rep.tests += ["tests/unit/test_sheet_graph.py", "tests/unit/test_pattern.py", "tests/unit/test_sheet_resistor.py"]
    if is_root():
        rep.finalize()
    return rep


def _fig_spy(rep, pr_small):
    P = pr_small.pattern
    A = P.boolean().toarray()
    N = pr_small.sheet.graph.n_vertices
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.spy(A, markersize=4.5, color="k")
    for x in (N - 0.5,):
        ax.axhline(x, color="C3", lw=1.2)
        ax.axvline(x, color="C3", lw=1.2)
    blocks = {"A_nn": (slice(0, N), slice(0, N)), "A_np": (slice(0, N), slice(N, 2 * N)),
              "A_pn": (slice(N, 2 * N), slice(0, N)), "A_pp": (slice(N, 2 * N), slice(N, 2 * N))}
    for name, (r, c) in blocks.items():
        cnt = int(A[r, c].sum())
        off = (0.0, 0.35) if name in ("A_nn", "A_pp") else (0.27, -0.27)
        ax.text(c.start + N * (0.5 + off[0]), r.start + N * (0.5 + off[1]), f"{name}\nnnz = {cnt}",
                ha="center", va="center", fontsize=9, color="C0",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"))
    ax.set_title(f"Sheet-only Jacobian pattern, N_Gamma = {N} (total nnz = {P.nnz} = 8N - 4)\n"
                 "ordering [phi_n | phi_p], arc-length numbering", fontsize=9)
    rep.save_figure(fig, "spy_sheet_only.png",
                    "two tridiagonal SG blocks (bandwidth 1) and the diagonal n-p coupling blocks (structural, used by "
                    "recombination and the contact conductance split); nnz annotated per block.",
                    data={"row": P.row_of, "col": P.indices})
    plt.close(fig)


def _fig_profiles(rep):
    Nv = 401
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    data = {}
    sh = resistor(Nv)
    pr = SheetOnlyProblem(sh, np.full(Nv, 5.0), {"S": 0.0, "D": 0.0})
    u = pr.initial_guess()
    sols = {}
    for V in (0.1, 0.2, 0.3, 0.4, 0.5):
        pr.V["D"] = V / SC.U_T
        u = newton_solve(pr, u).u
        sols[V] = u.copy()
    for V, ls in ((0.1, "-"), (0.5, "--")):
        pr.V["D"] = V / SC.U_T
        u_sol = sols[V]
        s = sh.graph.s
        phin, phip = u_sol[:Nv] * SC.U_T, u_sol[Nv:] * SC.U_T
        pr.residual_jacobian(u_sol, False)
        st = pr.last_eval.state
        n_cm, p_cm = st.n * SC.N0 * 1e-4, st.p * SC.N0 * 1e-4
        sm = 0.5 * (s[1:] + s[:-1])
        Jn = pr.last_eval.Fn_e * SC.J0 * 1e3 * 1e-6           # mA/um; outward from k = current in +s direction
        Jp = pr.last_eval.Fp_e * SC.J0 * 1e3 * 1e-6
        ax[0].plot(s, phin, "C0" + ls, label=rf"$\varphi_n$, V = {V} V")
        ax[0].plot(s, phip, "C3" + ls, label=rf"$\varphi_p$, V = {V} V")
        ax[1].semilogy(s, n_cm, "C0" + ls, label=f"n, V = {V} V")
        ax[1].semilogy(s, p_cm, "C3" + ls, label=f"p, V = {V} V")
        ax[2].plot(sm, -Jn, "C0" + ls, label=f"electron, V = {V} V")
        ax[2].plot(sm, -Jp, "C3" + ls, label=f"hole, V = {V} V")
        ax[2].plot(sm, -(Jn + Jp), "k" + ls, label=f"total, V = {V} V")
        data.update({f"s_nm": s, f"phin_V_{V}": phin, f"phip_V_{V}": phip, f"n_cm-2_{V}": n_cm, f"p_cm-2_{V}": p_cm})
    ax[0].set_ylabel("quasi-Fermi potential [V]")
    ax[1].set_ylabel(r"sheet density [cm$^{-2}$]")
    ax[2].set_ylabel(r"sheet current S$\leftarrow$D (= $-J_s$) [mA/$\mu$m]")
    ax[0].set_title(r"(a) $\varphi_n$, $\varphi_p$ (ideal contacts)")
    ax[1].set_title(r"(b) densities, $\psi$ = 5 $U_T$ uniform")
    ax[2].set_title("(c) currents per unit width (constant along s)")
    for a in ax:
        a.set_xlabel("arc length s [nm]")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.suptitle("Graphene resistor (sheet only, prescribed psi, no recombination), isothermal T = 300 K", fontsize=10)
    rep.save_figure(fig, "resistor_profiles.png",
                    "phi, n, p and currents along s at V_D = 0.1 and 0.5 V; currents are constant along s to round-off "
                    "(discrete conservation); at 0.5 V the drain side turns p-type.", data=data)
    plt.close(fig)


def _fig_order(rep, hs, errs, slope):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.loglog(hs, errs, "o-", label=f"|I_h - I_ref| / I_ref (slope {slope:.3f})")
    ax.loglog(hs, errs[2] * (hs / hs[2]) ** 2, "k--", label="slope 2")
    ax.set_xlabel("h [nm]")
    ax.set_ylabel("relative error of the terminal current")
    ax.set_title("Mesh convergence: degenerate graphene, non-linear psi(s)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    rep.save_figure(fig, "convergence_order.png",
                    "second-order convergence of the terminal current of the SG scheme with degenerate statistics "
                    "(reference N = 40961).", data={"h_nm": hs, "rel_err": errs})
    plt.close(fig)
