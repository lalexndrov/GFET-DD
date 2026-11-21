"""Step 09 - contacts and charge sheets (TDD 13.2 step 9, T-2; PS 3.3).

Verification content: distributed ohmic contact (TLM, R_C = sqrt(rho_c R_sh) coth(L_c/L_T)/W) and lumped line
contact on a sheet with prescribed potential; Schottky 2D thermionic contacts (ideal-diode law, footprint and edge);
subthreshold swing vs. uniform amphoteric D_it on a long-channel S2 (SEG) sheet; TOS charge-transfer sheet
calibrated to Choi 2021 Fig. 4a (zero-bias p vs. TOS-graphene distance); SiC polarization charge for p_QFSG =
5e12 cm^-2; potential cut through the TOS / WSe2 / graphene stack; coupled Jacobian with all new terms vs. FD.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, least_squares

from graphen_dd.constants import EPS0, K_B, PHI0_EV, Q_E
from graphen_dd.core.assembler import CoupledAssembler, EquilibriumPoisson
from graphen_dd.core.poisson import Electrode, stiffness
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.core.sheet_problem import SheetOnlyProblem
from graphen_dd.devtools.cases import T_HFO2_D1, graphene, long_channel_gfet, seg
from graphen_dd.devtools.report import StepReport
from graphen_dd.meshmodel.builtin import Layer, RegionOverride, layered_mesh_2d
from graphen_dd.meshmodel.orientation import cell_permittivity
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve
from graphen_dd.parallel.mpi import is_root, parallel_map
from graphen_dd.physics.contacts import EdgeContact, FootprintContact, robin_gap
from graphen_dd.physics.materials import dielectric
from graphen_dd.physics.mobility import ConstantMobility
from graphen_dd.physics.recombination import FermiLevelRelaxation
from graphen_dd.physics.sheets import LevelDistribution, fixed_on_gamma, offset_interface, states_on_gamma

SC = Scaling()
EV = Q_E
DATA = Path(__file__).resolve().parents[3] / "tests" / "data" / "choi2021"
TOS_WIDTH = 0.2 * EV                       # TDD 4.5 default w_TOS
LN10_UT_MV = 1e3 * K_B * 300.0 / Q_E * math.log(10.0)


# --- 1. contacts on a sheet with prescribed potential ----------------------------------------------------------------
def _uniform_sheet(L_nm: float, h_nm: float, contacts, mu_cm2=1000.0, psi_hat=10.0):
    N = int(round(L_nm / h_nm)) + 1
    X = np.stack([np.linspace(0.0, L_nm, N), np.zeros(N)], axis=1)
    g = SheetGraph.from_polyline(X)
    sh = SheetDD(g, [graphene("S1")], ConstantMobility(mu_cm2 * 1e-4 / SC.mu0, mu_cm2 * 1e-4 / SC.mu0),
                 contacts(N), SC)
    return sh, np.full(N, psi_hat)


def _sheet_resistance(sh, psi_hat, mu_cm2):
    st = sh.state(psi_hat[:1], np.zeros(1), np.zeros(1))
    return 1.0 / (Q_E * (st.n[0] + st.p[0]) * SC.N0 * mu_cm2 * 1e-4)


def _solve_sheet(sh, psi, V):
    prob = SheetOnlyProblem(sh, psi, {k: v / SC.U_T for k, v in V.items()})
    r = newton_solve(prob, prob.initial_guess(), NewtonPolicy(max_iter=60, tol_residual=1e-8))
    if not r.converged:
        raise RuntimeError(r.reason)
    return prob, r.u


def tlm(Lc_over_LT: float, L_T_nm: float = 200.0, L_ch_nm: float = 1000.0, h_nm: float = 2.0, V: float = 1e-3,
        mu_cm2: float = 1000.0):
    """Two ohmic footprints of length L_c on a uniform sheet; returns (R_C W obtained, expected) [ohm m], profiles."""
    Lc = Lc_over_LT * L_T_nm
    nc = int(round(Lc / h_nm))
    sh0, psi = _uniform_sheet(2 * Lc + L_ch_nm, h_nm, lambda N: [], mu_cm2)
    Rsh = _sheet_resistance(sh0, psi, mu_cm2)
    rho_c = Rsh * (L_T_nm * 1e-9) ** 2
    mk = lambda N: [FootprintContact("S", tuple(range(nc + 1)), "ohmic", rho_c=rho_c, C_gap=None),
                    FootprintContact("D", tuple(range(N - nc - 1, N)), "ohmic", rho_c=rho_c, C_gap=None)]
    sh, psi = _uniform_sheet(2 * Lc + L_ch_nm, h_nm, mk, mu_cm2)
    # symmetric bias: the first-order change of n(phi) at fixed psi cancels in the total resistance
    prob, u = _solve_sheet(sh, psi, {"S": 0.5 * V, "D": -0.5 * V})
    J = prob.terminal_currents(u)["S"] * SC.J0              # A/m
    RW = V / J
    RCW = 0.5 * (RW - Rsh * L_ch_nm * 1e-9)
    LT = L_T_nm * 1e-9
    exp = math.sqrt(rho_c * Rsh) / math.tanh(Lc_over_LT)
    ev = prob.last_eval
    w = np.zeros(sh.graph.n_vertices)
    for _, v, ww, _ in sh.lumped:
        w[v] += ww
    jc = np.where(w > 0, ev.contact_flux / np.maximum(w, 1e-300), 0.0) * SC.J0 / SC.L0      # A/m^2
    prof = {"x_nm": sh.graph.X[:, 0], "phi_n_V": u[:sh.graph.n_vertices] * SC.U_T, "j_c_A_m2": jc}
    return RCW, exp, Rsh, rho_c, prof


def lumped_check(R_CW: float = 5e-4, L_nm: float = 1000.0, V: float = 1e-3, mu_cm2: float = 1000.0):
    sh, psi = _uniform_sheet(L_nm, 5.0, lambda N: [EdgeContact("S", (0,), "lumped", R_CW),
                                                   EdgeContact("D", (N - 1,), "lumped", R_CW)], mu_cm2)
    Rsh = _sheet_resistance(sh, psi, mu_cm2)
    prob, u = _solve_sheet(sh, psi, {"S": 0.5 * V, "D": -0.5 * V})
    J = prob.terminal_currents(u)["S"] * SC.J0
    return V / J, 2 * R_CW + Rsh * L_nm * 1e-9


def schottky_iv(V, kind: str = "footprint", J0: float = 1e4, Lc_nm: float = 200.0, L_nm: float = 1000.0):
    """Graphene n-type sheet with a Schottky contact at S (electron branch only) and an ideal contact at D.
    Returns I_S/I_sat with I_sat = J0 L_c (footprint, J0 [A/m^2]) or J0 (edge, J0 [A/m])."""
    nc = int(round(Lc_nm / 2.0))
    if kind == "footprint":
        mk = lambda N: [FootprintContact("S", tuple(range(nc + 1)), "schottky", J0n=J0, C_gap=None),
                        EdgeContact("D", (N - 1,), "ideal")]
        Isat = J0 * Lc_nm * 1e-9
    else:
        mk = lambda N: [EdgeContact("S", (0,), "schottky", J0n=J0), EdgeContact("D", (N - 1,), "ideal")]
        Isat = J0
    sh, psi = _uniform_sheet(L_nm, 2.0, mk)
    out = []
    for v in np.atleast_1d(V):
        prob, u = _solve_sheet(sh, psi, {"S": float(v), "D": 0.0})
        out.append(prob.terminal_currents(u)["S"] * SC.J0 / Isat)
    return np.array(out)


# --- 2. subthreshold swing vs D_it -------------------------------------------------------------------------------------
def ss_vs_dit(D_it_cm2: float, dE: float = 0.24 * EV, transport_check: bool = False):
    """SS of a long-channel S2 sheet with uniform amphoteric D_it at E_c - E_F = dE (mid-channel, equilibrium);
    returns (SS [mV/dec], expected full, expected TDD form, info)."""
    mat = seg()
    s = long_channel_gfet(mat, L_g=1000.0, h_x=20.0)            # no R1: graphene-specific (SRH in step 10)
    sh = s.sheet
    charges = []
    if D_it_cm2 > 0:
        charges.append(states_on_gamma(sh, LevelDistribution.amphoteric_dit(mat.E_g, "uniform", D_it=D_it_cm2)))
    a = CoupledAssembler(s.asm.K, sh, s.asm.electrodes, dict(s.asm.V), scaling=SC, charges=charges)
    g = sh.graph
    mid = g.n_vertices // 2
    eq = EquilibriumPoisson(a, 0.0)

    def solve(VG):
        a.V["G"] = VG / SC.U_T
        r = newton_solve(eq, eq.initial_guess(), NewtonPolicy(max_iter=80))
        if not r.converged:
            raise RuntimeError(r.reason)
        st = sh.state(r.u[g.verts], np.zeros(g.n_vertices), np.zeros(g.n_vertices))
        return r.u, st

    # find V_G with E_c - E_F = dE at mid-channel: eta_n = -dE/kT
    f = lambda VG: solve(VG)[1].eta_n[mid] + dE / SC.kT
    VG0 = brentq(f, -1.5, 0.5, xtol=1e-6)
    dV = 0.01
    lo, hi = solve(VG0 - dV)[1], solve(VG0 + dV)[1]
    SS = 2 * dV / (math.log10(hi.n[mid]) - math.log10(lo.n[mid])) * 1e3
    SS_np = 2 * dV / (math.log10(hi.n[mid] + hi.p[mid]) - math.log10(lo.n[mid] + lo.p[mid])) * 1e3
    eps_ox = dielectric("HfO2").eps_normal
    Cox = eps_ox * EPS0 / (T_HFO2_D1 * 1e-9)
    Cb = 3.9 * EPS0 / 300e-9
    Cit = Q_E * D_it_cm2 * 1e4                                  # e^2 D_it with D_it per eV -> F/m^2
    _, st0 = solve(VG0)
    Cq = Q_E * SC.N0 * (st0.dn[mid] + st0.dp[mid]) / SC.U_T
    full = LN10_UT_MV * (1 + (Cit + Cb + Cq) / Cox)
    tdd = 59.5 * (1 + Cit / Cox)
    info = {"V_G": VG0, "n_cm2": st0.n[mid] * SC.N0 / 1e4, "Cq_over_Cox": Cq / Cox, "Cb_over_Cox": Cb / Cox,
            "SS_n_plus_p": SS_np}
    if transport_check:
        from graphen_dd.nonlinear.continuation import ramp
        from graphen_dd.post.currents import terminal_quantities
        I = []
        for VG in (VG0 - dV, VG0 + dV):
            u0, _ = solve(VG)
            u = ramp(a, eq.full_state(u0), {"D": 0.01}).u
            I.append(terminal_quantities(a, u, 1.0)["current"]["D"])
        info["SS_transport"] = 2 * dV / (math.log10(abs(I[1])) - math.log10(abs(I[0]))) * 1e3
    return SS, full, tdd, info


# --- 3. TOS charge transfer (Choi 2021) --------------------------------------------------------------------------------
def load_choi(kind: str = "data"):
    rows = []
    with open(DATA / f"fig4a_{kind}.csv", encoding="utf-8") as fh:
        for r in csv.reader(line for line in fh if not line.startswith("#")):
            if r[0] in ("layers", "t_nm"):
                continue
            rows.append([float(x) for x in r])
    return np.array(rows)


def tos_stack(t_nm: float, N_tos_cm2: float = 5e13, E_tos_eV: float = 5.6, width: float = TOS_WIDTH,
              t_sub: float = 285.0, t_hbn: float = 20.0):
    """1D TOS / WSe2(t) / graphene / hBN / SiO2 / back gate (grounded, Phi0) stack at zero bias (Choi Fig. 4a);
    clean Dirac graphene (S1): on hBN the thermal density dominates the disorder floor (TDD 3.6 item 4)."""
    x = np.array([0.0, 5.0, 10.0])
    nsp = max(2, int(round(t_nm / 0.1)))
    layers = [Layer("sio2", "SiO2", t_sub, 24, 30.0), Layer("hbn", "hBN", t_hbn, 10, 5.0),
              Layer("wse2", "WSe2", t_nm, nsp), Layer("air", "vacuum", 20.0, 8, 4.0)]
    mesh = layered_mesh_2d(x, layers, gamma_below=1, extra_interfaces=[("gamma_TOS", t_nm, [(0.0, 10.0)])])
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    g = SheetGraph.from_mesh_interface(mesh)
    sh = SheetDD(g, [graphene("S1")], ConstantMobility(1.0, 1.0), [EdgeContact("S", (0,), "ideal")], SC)
    tos = offset_interface(mesh, "gamma_TOS", sh, LevelDistribution.gaussian(N_tos_cm2, 0.0, width),
                           depth=E_tos_eV * EV, name="TOS")
    charges = [tos]
    a = CoupledAssembler(K, sh, [Electrode("B", tuple(mesh.vertices_of_boundary("bottom")))], {"B": 0.0, "S": 0.0},
                         scaling=SC, charges=charges)
    eq = EquilibriumPoisson(a, 0.0)
    r = newton_solve(eq, eq.initial_guess(), NewtonPolicy(max_iter=100))
    if not r.converged:
        raise RuntimeError(f"TOS stack t = {t_nm}: {r.reason}")
    st = sh.state(r.u[g.verts], np.zeros(g.n_vertices), np.zeros(g.n_vertices))
    return {"p_cm2": float(st.p[1] * SC.N0 / 1e4), "n_cm2": float(st.n[1] * SC.N0 / 1e4), "psi": r.u, "mesh": mesh,
            "asm": a, "graph": g}


def tos_fit(N_tos_cm2: float | None = 5e13):
    """Least-squares (log p) fit to Choi Fig. 4a at w_TOS = 0.2 eV: E_TOS at fixed N_TOS (TDD default 5e13), or
    (N_TOS, E_TOS) jointly for N_tos_cm2 = None (N_TOS bounded by 1e15 cm^-2).  Returns (N, E [eV], deviations)."""
    d = load_choi()
    t, p = d[:, 1], d[:, 2] * 1e12

    def res(N, E):
        return np.array([math.log(tos_stack(tt, N, E)["p_cm2"] / pp) for tt, pp in zip(t, p)])
    if N_tos_cm2 is None:
        sol = least_squares(lambda x: res(10 ** x[0], x[1]), [13.7, 5.4], bounds=([12.5, 4.8], [15.0, 6.5]),
                            x_scale=[0.1, 0.05], diff_step=1e-4)
        N, E = 10 ** sol.x[0], sol.x[1]
    else:
        from scipy.optimize import minimize_scalar
        N = N_tos_cm2
        E = minimize_scalar(lambda E: float(np.sum(res(N, E) ** 2)), bounds=(4.8, 6.5), method="bounded",
                            options={"xatol": 1e-6}).x
    return N, float(E), np.exp(res(N, E)) - 1.0


def qfsg_polarization(p_target_cm2: float = 5e12, t_sub: float = 300.0):
    """Fixed sheet charge on Gamma (SiC spontaneous polarization) giving p_QFSG = p_target at V = 0 (TDD 3.7)."""
    x = np.array([0.0, 5.0, 10.0])
    mesh = layered_mesh_2d(x, [Layer("sic", "SiC", t_sub, 24, 30.0), Layer("air", "vacuum", 50.0, 10, 5.0)],
                           gamma_below=0)
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    g = SheetGraph.from_mesh_interface(mesh)
    sh = SheetDD(g, [graphene("S1p")], ConstantMobility(1.0, 1.0), [EdgeContact("S", (0,), "ideal")], SC)

    def p_of(sig):
        a = CoupledAssembler(K, sh, [Electrode("B", tuple(mesh.vertices_of_boundary("bottom")))],
                             {"B": 0.0, "S": 0.0}, scaling=SC, charges=[fixed_on_gamma(sh, sig, "sigma_pol")])
        eq = EquilibriumPoisson(a, 0.0)
        r = newton_solve(eq, eq.initial_guess(), NewtonPolicy(max_iter=80))
        st = sh.state(r.u[g.verts], np.zeros(g.n_vertices), np.zeros(g.n_vertices))
        return float(st.p[1] * SC.N0 / 1e4)
    sig = brentq(lambda s: p_of(s) / p_target_cm2 - 1.0, -0.05, 0.0, xtol=1e-12)
    return sig, p_of(sig)


# ----------------------------------------------------------------------------------------------------------------------
def run() -> StepReport | None:
    rep = StepReport(
        9, "contacts_sheets", title="Contacts and charge sheets",
        purpose=("Distributed ohmic footprints (rho_c with the n mu_n / p mu_p conductance split and the thin-gap Robin "
                 "coupling), lumped line contacts, 2D thermionic (Schottky) contacts, and charge sheets on Gamma or on "
                 "offset interfaces: fixed / polarization charge, discrete traps, amphoteric D_it with shapes, the TOS "
                 "Gaussian acceptor band with occupancy from the projected graphene hole quasi-Fermi level; all with "
                 "exact Jacobian entries in the coupled problem."))
    rep.add_input("TLM sheet", "graphene S1, psi^ = 10 (n ~ 4.6e12 cm^-2), mu 1000 cm^2/Vs, L_T = 200 nm, h = 2 nm, L_ch 1 um")
    rep.add_input("TOS", "Gaussian acceptor band, w_TOS = 0.2 eV (TDD 4.5); fit (N_TOS, E_TOS) to Choi Fig. 4a")
    rep.add_input("SEG (S2)", "m* 0.25/0.25, E_g 0.6 eV, chi 4.3 eV; long channel 1 um, EOT 4.3 nm HfO2, 300 nm SiO2")

    # --- T-2 TLM ------------------------------------------------------------------------------------------------
    res = parallel_map(lambda r: tlm(r), [0.5, 1.0, 3.0])
    rows = {"Lc_over_LT": [], "RCW_ohm_um": [], "expected_ohm_um": []}
    for r, (RCW, exp, Rsh, rho, prof) in zip((0.5, 1.0, 3.0), res):
        rep.check(f"T-2 TLM R_C W vs sqrt(rho_c R_sh) coth(L_c/L_T), L_c/L_T = {r}", exp * 1e6, RCW * 1e6, tol=0.01,
                  unit="ohm um", mode="rel")
        rows["Lc_over_LT"].append(r)
        rows["RCW_ohm_um"].append(RCW * 1e6)
        rows["expected_ohm_um"].append(exp * 1e6)
    rep.notes.append(f"TLM: R_sh = {res[0][2]:.1f} ohm/sq, rho_c = {res[0][3] * 1e4:.3e} ohm cm^2.")
    _fig_tlm(rep, rows)
    _fig_contact_profiles(rep, res[2][4])
    Robt, Rexp = lumped_check()
    rep.check("lumped line contact: R_tot W = 2 R_C W + R_sh L", Rexp * 1e6, Robt * 1e6, tol=1e-3, unit="ohm um",
              mode="rel")

    # --- Schottky -------------------------------------------------------------------------------------------------
    Vs = np.array([-0.2, -0.1, 0.05, 0.1])
    for kind, J0 in (("footprint", 1e4), ("edge", 2e-3)):
        y = schottky_iv(Vs, kind, J0)
        ideal = np.exp(Vs / SC.U_T) - 1.0
        rep.check(f"Schottky {kind}: I/I_sat vs exp(V/U_T) - 1 (V = -0.2..0.1 V)", 0.0,
                  float(np.max(np.abs(y / ideal - 1.0))), tol=0.01, mode="max", note="max rel.")
        nid = (Vs[3] - Vs[2]) / SC.U_T / math.log((y[3] + 1.0) / (y[2] + 1.0))      # I/I_sat + 1 = exp(V/(n U_T))
        rep.check(f"Schottky {kind}: ideality factor (0.05-0.1 V)", 1.0, nid, tol=0.01, mode="rel")

    # --- SS vs D_it -------------------------------------------------------------------------------------------------
    dits = [0.0, 1e12, 1e13]
    ss = parallel_map(lambda d: ss_vs_dit(d, transport_check=(d == 1e12)), dits)
    for d, (S, full, tdd, info) in zip(dits, ss):
        rep.check(f"SS vs 59.5 (1 + e^2 D_it / C_ox), D_it = {d:.0e} eV^-1 cm^-2", tdd, S, tol=0.02, unit="mV/dec",
                  mode="rel", note=f"with C_b + C_q: {full:.2f}")
        rep.notes.append(f"D_it = {d:.0e}: SS = {S:.2f} mV/dec at V_G = {info['V_G']:+.3f} V, n = {info['n_cm2']:.2e} "
                         f"cm^-2, C_b/C_ox = {info['Cb_over_Cox']:.4f}, C_q/C_ox = {info['Cq_over_Cox']:.4f}"
                         + (f", transport (V_DS = 10 mV) SS = {info['SS_transport']:.2f}" if "SS_transport" in info else ""))
    sst = ss[1][3].get("SS_transport", float("nan"))
    rep.check("SS from the drain current (long channel, V_DS = 10 mV) vs equilibrium (n + p)(V_G), D_it = 1e12",
              ss[1][3]["SS_n_plus_p"], sst, tol=0.01, unit="mV/dec", mode="rel",
              note="holes carry 1-6 % of the current at E_c - E_F = 0.24 eV (n_i = 2.5e7 cm^-2)")
    _fig_ss(rep, dits, ss)

    # --- TOS (Choi) ----------------------------------------------------------------------------------------------
    (N_tos, E_tos, dev), (Nf, Ef, devf) = parallel_map(tos_fit, [5e13, None])
    d = load_choi()
    model = load_choi("model")
    pm = np.interp(d[:, 1], model[:, 0], model[:, 1]) / d[:, 2] - 1.0
    for (L, t, p), e, ec in zip(d, dev, pm):
        if int(L) in (1, 3):
            rep.check(f"TOS: zero-bias p at {int(L)} L (t = {t:.2f} nm) vs Choi Fig. 4a (D2 spacer range)", p,
                      p * (1 + e), tol=0.15, unit="1e12 cm^-2", mode="rel", note=f"Choi model: {ec:+.3f}")
    rms = lambda e: float(np.sqrt(np.mean(np.log1p(e) ** 2)))
    rep.notes.append(f"TOS fit (N_TOS fixed at the TDD default 5e13): E_TOS = {E_tos:.4f} eV below vacuum, w = 0.2 eV; "
                     f"deviations 0/1/3/4 L {np.round(dev, 3).tolist()} (rms log {rms(dev):.3f}). Joint fit: N_TOS -> "
                     f"{Nf:.2e} (bound; infinite-DOS limit = Choi Eq. 2), E_TOS = {Ef:.4f} eV, deviations "
                     f"{np.round(devf, 3).tolist()} (rms log {rms(devf):.3f}). Choi's own model: "
                     f"{np.round(pm, 3).tolist()} (rms log {rms(pm):.3f}). The TDD 15 % criterion at 0 L and 4 L is not "
                     "reachable by this model class (DEV-006).")
    _fig_tos(rep, N_tos, E_tos, d, model)
    _fig_band_cut(rep, N_tos, E_tos)
    rep.save_json("tos_calibration.json", {"N_TOS_cm2": N_tos, "E_TOS_eV": E_tos, "w_TOS_eV": 0.2,
                                           "layers": d[:, 0].tolist(), "t_nm": d[:, 1].tolist(),
                                           "deviation": dev.tolist(), "joint_fit": {"N_TOS_cm2": Nf, "E_TOS_eV": Ef,
                                                                                    "deviation": devf.tolist()},
                                           "choi_model_deviation": pm.tolist()}, "TOS calibration to Choi Fig. 4a")

    # --- QFSG polarization -----------------------------------------------------------------------------------------
    sig, p = qfsg_polarization()
    rep.check("QFSG: p at V = 0 from the calibrated sigma_pol", 5e12, p, tol=1e-3, unit="cm^-2", mode="rel",
              note=f"sigma_pol = {sig:.5f} C/m^2 = {sig / Q_E / 1e4:.4e} e cm^-2")

    # --- Jacobian ---------------------------------------------------------------------------------------------------
    rep.check("coupled Jacobian (footprint + Robin, Schottky edge, D_it, TOS offset sheet, fixed charge) vs FD", 0.0,
              fd_check(), tol=1e-7, mode="max", note="max |dJ| / max |J|")

    rep.assumptions += [
        "A-0901: footprint exchange is integrated over the footprint edges only (dual half-lengths inside the pad); "
        "the Robin gap uses the same measures.",
        "A-0902: lateral Schottky (edge) contacts use the half-Maxwellian 2D flux J0 = g_v e sqrt(m*) (kT)^(3/2) / "
        "(sqrt(2 pi) pi hbar^2) exp(-phi_B/kT) (T^(3/2) law of Ang et al. 2018); footprints take J0 per area "
        "(Richardson A* T^2 exp(-phi_B/kT) by default).",
        "A-0903: occupancy-dependent sheets use one reference quasi-Fermi level (E_Fp default, E_Fn optional) of the "
        "nearest Gamma vertex (normal projection of a polyline); charge sheets do not carry current.",
        "A-0904: TOS calibration uses Choi's own distances t = 0.3 + 0.7 L nm (Fig. 4a) and eps(WSe2) = 3.8 for the "
        "whole TOS-graphene gap; the TOS band width stays at the TDD default 0.2 eV.",
        "A-0905: SS is evaluated at E_c - E_F = 0.24 eV at mid-channel (deep subthreshold, C_q/C_ox < 0.5 %).",
    ]
    rep.limitations += [
        "Footprint profiles and the TLM use a prescribed uniform potential (sheet-only problem); the coupled problem "
        "adds the Robin gap (verified through the Jacobian check).",
        "The TDD's quoted Choi values (3.2, 2.0, 1.4, 1.0, 0.4 x 1e13 for 0-4 L) differ from the digitised Fig. 3a/4a "
        "(3.20, 1.16, -, 0.76, 0.39 for 0, 1, 3, 4 L; no 2 L sample) - see DEV-006.",
    ]
    rep.tests += ["tests/unit/test_contacts_sheets.py"]
    if is_root():
        rep.finalize()
    return rep


def fd_check() -> float:
    """Max relative FD error of the coupled Jacobian with all step-9 terms on a small D2-like mesh."""
    x = np.linspace(0, 300, 31)
    mesh = layered_mesh_2d(x, [Layer("sub", "hBN", 20.0, 6, 3.0), Layer("wse2", "WSe2", 2.0, 3),
                               Layer("air", "vacuum", 20.0, 4, 2.0)], gamma_below=0,
                           overrides=[RegionOverride("gate", "metal", (100, 200), (2.0, 12.0))],
                           extra_interfaces=[("gamma_TOS", 2.0, [(0, 100), (200, 300)])])
    K = stiffness(mesh, cell_permittivity(mesh))
    g = SheetGraph.from_mesh_interface(mesh)
    N = g.n_vertices
    fp = FootprintContact("S", tuple(range(0, 6)), "ohmic", rho_c=5e-11)
    sk = EdgeContact("D", (N - 1,), "schottky", J0n=50.0, J0p=20.0)
    sh = SheetDD(g, [graphene("S1p")], ConstantMobility(1.0, 0.8), [fp, sk], SC,
                 recombination=FermiLevelRelaxation(1e-12 / SC.t0))
    tos = offset_interface(mesh, "gamma_TOS", sh, LevelDistribution.gaussian(5e13, 0.0, TOS_WIDTH), depth=5.6 * EV)
    dit = states_on_gamma(sh, LevelDistribution.amphoteric_dit(0.3 * EV, "gaussian_midgap", n_tr_cm2=3e12), fermi="n")
    el = [Electrode("B", tuple(mesh.vertices_of_boundary("bottom"))),
          Electrode("G", tuple(mesh.vertices_of_regions("gate")))]
    a = CoupledAssembler(K, sh, el, {"G": 0.3, "B": 0.0, "S": 0.1, "D": -0.2}, robin=[robin_gap(fp, g, SC)],
                         scaling=SC, charges=[tos, dit, fixed_on_gamma(sh, -0.01)])
    rng = np.random.default_rng(3)
    Nw = mesh.n_vertices
    u = a.prepare(np.concatenate([rng.uniform(-3, 3, Nw), rng.uniform(-2, 2, 2 * N)]))
    J = a.residual_jacobian(u, eliminate=False)[1].toarray()
    err = 0.0
    for j in range(u.size):
        e = np.zeros(u.size)
        e[j] = 1e-6
        fd = (a.residual_jacobian(u + e, False)[0] - a.residual_jacobian(u - e, False)[0]) / 2e-6
        err = max(err, float(np.max(np.abs(fd - J[:, j])) / np.max(np.abs(J))))
    return err


# --- figures -------------------------------------------------------------------------------------------------------------
def _fig_tlm(rep, rows):
    r = np.linspace(0.2, 4.0, 200)
    k = rows["expected_ohm_um"][1] * math.tanh(1.0)            # sqrt(rho_c R_sh) in ohm um
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(r, k / np.tanh(r), "-", label="sqrt(rho_c R_sh) coth(L_c/L_T)")
    ax.plot(rows["Lc_over_LT"], rows["RCW_ohm_um"], "o", label="FV solution")
    ax.set_xlabel("L_c / L_T")
    ax.set_ylabel("R_C W [ohm um]")
    ax.legend(fontsize=8)
    rep.save_figure(fig, "tlm_check.png", "Distributed ohmic contact: contact resistance vs. footprint length (T-2).",
                    rows)
    plt.close(fig)


def _fig_contact_profiles(rep, prof):
    fig, ax = plt.subplots(2, 1, figsize=(6, 4.6), sharex=True)
    x = prof["x_nm"]
    m = x <= 800
    ax[0].plot(x[m], prof["phi_n_V"][m] * 1e3)
    ax[0].set_ylabel("phi_n [mV]")
    ax[1].plot(x[m], prof["j_c_A_m2"][m])
    ax[1].set_ylabel("j_c leaving Gamma [A/m^2]")
    ax[1].set_xlabel("x along Gamma [nm] (source footprint 0-600 nm)")
    rep.save_figure(fig, "contact_profiles.png", "Quasi-Fermi potential and exchange current density along the source "
                    "footprint (L_c = 3 L_T, V = 1 mV): current crowding at the inner pad edge.", prof)
    plt.close(fig)


def _fig_ss(rep, dits, ss):
    D = np.logspace(10.5, 13.3, 100)
    Cox = dielectric("HfO2").eps_normal * EPS0 / (T_HFO2_D1 * 1e-9)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.semilogx(D, 59.5 * (1 + Q_E * D * 1e4 / Cox), "-", label="59.5 (1 + e^2 D_it / C_ox)")
    ax.semilogx([max(d, 3e10) for d in dits], [s[0] for s in ss], "o", label="FV (D_it = 0 plotted at 3e10)")
    ax.set_xlabel("D_it [eV^-1 cm^-2]")
    ax.set_ylabel("SS [mV/dec]")
    ax.legend(fontsize=8)
    rep.save_figure(fig, "ss_vs_dit.png", "Subthreshold swing of a long-channel S2 sheet vs. uniform amphoteric D_it.",
                    {"D_it": dits, "SS_mV": [s[0] for s in ss], "SS_full_formula": [s[1] for s in ss]})
    plt.close(fig)


def _fig_tos(rep, N, E, d, model):
    t = np.linspace(0.3, 3.5, 17)
    p = [tos_stack(tt, N, E)["p_cm2"] / 1e12 for tt in t]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(d[:, 1], d[:, 2], "s", label="Choi Fig. 4a data")
    ax.plot(model[:, 0], model[:, 1], ":", color="0.5", label="Choi model (Eq. 2)")
    ax.plot(t, p, "-", label=f"FV, N_TOS = {N:.2e}, E_TOS = {E:.3f} eV")
    for L, tt, pp in d:
        ax.annotate(f"{int(L)} L", (tt, pp), textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("TOS-graphene distance t [nm]")
    ax.set_ylabel("p [1e12 cm^-2]")
    ax.legend(fontsize=8)
    rep.save_figure(fig, "tos_doping_vs_t.png", "Zero-bias hole density vs. TOS-graphene distance: calibrated TOS "
                    "Gaussian band vs. Choi 2021 Fig. 4a.", {"t_nm": t, "p_1e12": p})
    plt.close(fig)


def _fig_band_cut(rep, N, E):
    r = tos_stack(2.0, N, E)
    mesh, psi = r["mesh"], r["psi"] * SC.U_T
    col = np.isclose(mesh.X[:, 0], 5.0)
    z = mesh.X[col, 1]
    o = np.argsort(z)
    z, ps = z[o], psi[col][o]
    m = (z > -8) & (z < 6)
    p = r["p_cm2"]
    drop_exp = Q_E * p * 1e4 * 2.0e-9 / (3.8 * EPS0)
    drop = float(np.interp(0.0, z, ps) - np.interp(2.0, z, ps))
    rep.check("TOS stack (t = 2.0 nm): potential drop across WSe2 vs e p t / eps", drop_exp, drop, tol=0.02, unit="V",
              mode="rel", note=f"p = {p:.3e} cm^-2 (TDD: 0.95 V at 1e13)")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(z[m], ps[m], "-")
    for zz, lab in ((0.0, "graphene"), (2.0, "TOS")):
        ax.axvline(zz, color="0.6", lw=0.8)
        ax.text(zz + 0.15, 0.5 * (ps[m].min() + ps[m].max()), lab, fontsize=7, rotation=90, va="center")
    ax.set_xlabel("z [nm]")
    ax.set_ylabel("psi [V]")
    ax.set_title(f"drop {drop:.3f} V at p = {p:.2e} cm^-2", fontsize=9)
    rep.save_figure(fig, "sheet_band_cut.png", "Electrostatic potential along z through hBN / graphene / 3L WSe2 "
                    "(2.0 nm) / TOS at zero bias with the calibrated TOS band.", {"z_nm": z[m], "psi_V": ps[m]})
    plt.close(fig)
