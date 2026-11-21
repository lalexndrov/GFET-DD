"""Step 10 - gapped statistics and heterojunctions (SEG / QFSG) (TDD 13.2 step 10, T-10, T-12; PS 3.3).

Verification content: TE/TFE junction kernel (zero flux at equal quasi-Fermi potentials, Jacobian vs. FD, TE limit
vs. the analytic two-junction series current for dE_V = 0.2 and 0.4 eV, extracted barrier = dE_V - |E_F,QFSG|);
mesh dependence of the junction current in a coupled QFSG / SEG / QFSG switch (SG vs. TE vs. TFE); continuation in the
band offsets; long-channel ideal SEG n-FET (T-10: SS, V_T, I_on/I_off); comparison of the S2 sheet resistivity with
Zhao 2024 Fig. 4a (model-to-model).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.constants import EPS0, K_B, PHI0_EV, Q_E
from graphen_dd.core.assembler import CoupledAssembler, EquilibriumPoisson
from graphen_dd.core.poisson import Electrode, stiffness
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.core.sheet_problem import SheetOnlyProblem
from graphen_dd.devtools.cases import T_HFO2_D1, Structure, equilibrium_start, graphene, qfsg_seg_fet, seg
from graphen_dd.devtools.report import StepReport
from graphen_dd.meshmodel.builtin import Layer, RegionOverride, layered_mesh_2d
from graphen_dd.meshmodel.orientation import cell_permittivity
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.homotopy import homotopy
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve
from graphen_dd.parallel.mpi import is_root, parallel_map
from graphen_dd.physics.contacts import EdgeContact
from graphen_dd.physics.materials import dielectric
from graphen_dd.physics.mobility import ConstantMobility
from graphen_dd.physics.recombination import srh_for_material
from graphen_dd.physics.sheets import fixed_on_gamma
from graphen_dd.post.currents import terminal_quantities

SC = Scaling()
EV = Q_E
UT = SC.U_T
DATA = Path(__file__).resolve().parents[3] / "tests" / "data" / "zhao2024"


# --- 1. TE kernel on a sheet with prescribed potential --------------------------------------------------------------
def te_chain(dEV_eV: float, p_qfsg_cm2: float, L_q: float = 100.0, L_s: float = 20.0, h: float = 1.0,
             junction: str = "te"):
    """QFSG | SEG | QFSG polyline at uniform psi (QFSG hole density p_qfsg), very high mobilities, ideal contacts.
    Returns (sheet, psi^, chain) with chain = dict of analytic helpers."""
    L = 2 * L_q + L_s
    N = int(round(L / h)) + 1
    X = np.stack([np.linspace(0.0, L, N), np.zeros(N)], axis=1)
    mat_v = np.where((X[:, 0] > L_q - 1e-9) & (X[:, 0] < L_q + L_s + 1e-9), 1, 0)
    g = SheetGraph.from_polyline(X, mat_v=mat_v)
    segm = seg(chi_eV=4.5 + dEV_eV - 0.6)                    # dE_V = chi + E_g - 4.5 eV
    mats = [graphene("S1p"), segm]
    sh = SheetDD(g, mats, ConstantMobility(1e3, 1e3), [EdgeContact("S", (0,), "ideal"), EdgeContact("D", (N - 1,), "ideal")],
                 SC, junctions={(0, 1): junction})
    # psi^ with p_QFSG at phi = 0: eta_p = c_p,gr - psi
    from scipy.optimize import brentq
    st = mats[0].stats.p
    f = lambda eta: st.N_ref * float(st.eval(np.array([eta]))[0][0]) / 1e4 - p_qfsg_cm2
    eta_q = brentq(f, -20.0, 40.0, xtol=1e-12)
    psi0 = float(sh.c_p[0] - eta_q)
    return sh, np.full(N, psi0), {"eta_q": eta_q, "seg": segm}


def te_chain_current(sh, psi, VS: float, VD: float = 0.0) -> float:
    prob = SheetOnlyProblem(sh, psi, {"S": VS / UT, "D": VD / UT})
    r = newton_solve(prob, prob.initial_guess(), NewtonPolicy(max_iter=80, tol_residual=1e-8))
    if not r.converged:
        raise RuntimeError(r.reason)
    return prob.terminal_currents(r.u)["S"]


def te_chain_analytic(sh, psi, VS: float, VD: float = 0.0) -> float:
    """Series of two TE junctions with no other resistance: J = A (G(eta_S) - G(eta_D)) / 2 per carrier."""
    hj = sh.hj
    out = 0.0
    for car in ("p", "n"):
        sd = hj.side[car]
        b = sd["b"][0]
        st = sh.materials[int(sh.graph.mat_v[b])].stats
        st = st.p if car == "p" else st.n
        A = sd["v"][0] * sd["N"][0]
        if car == "p":
            eta = lambda phi: sh.c_p[b] - psi[b] + phi / UT
            G = lambda phi: float(st.eval(np.array([eta(phi)]))[0][0])
            out += A * (G(VS) - G(VD)) / 2.0
        else:
            eta = lambda phi: psi[b] - phi / UT + sh.c_n[b]
            G = lambda phi: float(st.eval(np.array([eta(phi)]))[0][0])
            out += -A * (G(VS) - G(VD)) / 2.0
    return out


def te_kernel_fd(kind: str = "tfe") -> float:
    """Max relative FD error of the junction flux columns (psi_k, psi_l, phi_k, phi_l, psi_m) at a random state."""
    s = qfsg_seg_fet(L_g=60, L_acc=60, h_x=2.5, junction=kind)
    sh = s.sheet
    g = sh.graph
    rng = np.random.default_rng(7)
    psi = rng.uniform(-14, -10, g.n_vertices)
    psi[sh.graph.mat_v == 1] -= 3.0
    worst = 0.0
    for car in ("n", "p"):
        phi = rng.uniform(-1.0, 1.0, g.n_vertices)
        F, dF, dm, m = sh.hj.flux(car, sh, psi, phi, SC)
        k, l = sh.hj.k, sh.hj.l
        for col, idx, arr in ((0, k, psi), (1, l, psi), (2, k, phi), (3, l, phi)):
            for j in range(k.size):
                h = 1e-6
                a1, a2 = arr.copy(), arr.copy()
                a1[idx[j]] += h
                a2[idx[j]] -= h
                p1 = (a1, phi) if arr is psi else (psi, a1)
                p2 = (a2, phi) if arr is psi else (psi, a2)
                fd = (sh.hj.flux(car, sh, p1[0], p1[1], SC)[0][j] - sh.hj.flux(car, sh, p2[0], p2[1], SC)[0][j]) / (2 * h)
                worst = max(worst, abs(fd - dF[j, col]) / max(abs(F[j]), abs(dF[j, col]), 1e-30))
        for j in range(k.size):
            if m[j] < 0:
                continue
            a1, a2 = psi.copy(), psi.copy()
            a1[m[j]] += 1e-6
            a2[m[j]] -= 1e-6
            fd = (sh.hj.flux(car, sh, a1, phi, SC)[0][j] - sh.hj.flux(car, sh, a2, phi, SC)[0][j]) / 2e-6
            worst = max(worst, abs(fd - dm[j]) / max(abs(F[j]), abs(dm[j]), 1e-30))
    return worst


# --- 2. junction mesh dependence in the coupled switch -------------------------------------------------------------
def junction_current(kind: str, h_j: float, V_G: float = -0.6, V_D: float = -0.3) -> float:
    s = qfsg_seg_fet(h_x=5.0, h_junction=h_j, junction=kind)
    u = equilibrium_start(s)
    u = ramp(s.asm, u, {"G": V_G}).u
    u = ramp(s.asm, u, {"D": V_D}).u
    return float(terminal_quantities(s.asm, u, 1.0)["current"]["D"])


def offset_continuation() -> float:
    """max |psi_direct - psi_homotopy| of the QFSG/SEG/QFSG equilibrium, homotopy in the band offsets 0 -> 1."""
    s = qfsg_seg_fet(h_x=5.0, junction="te")
    eq = EquilibriumPoisson(s.asm, 0.0)
    direct = newton_solve(eq, eq.initial_guess(), NewtonPolicy(max_iter=80)).u
    s.sheet.set_band_scale(0.0)
    u0 = newton_solve(eq, eq.initial_guess(), NewtonPolicy(max_iter=80)).u
    u, _ = homotopy(eq, u0, s.sheet.set_band_scale, [0.25, 0.5, 0.75, 1.0], NewtonPolicy(max_iter=80))
    return float(np.max(np.abs(u - direct)))


# --- 3. ideal long-channel SEG n-FET (T-10) --------------------------------------------------------------------------
def seg_nfet(L_g: float = 1000.0, L_acc: float = 250.0, h_x: float = 10.0, N_d_cm2: float = 1e13,
             t_ox: float = T_HFO2_D1, t_sub: float = 300.0, t_air: float = 40.0, mu_cm2: float = 4000.0,
             tau_srh: float = 1e-9, back_plane: bool = False) -> Structure:
    """SEG sheet with donor-doped (fixed +e N_d) access regions, gate over the channel, ideal contacts; the SiC
    substrate bottom is Neumann (floating, ideal T-10 device) unless back_plane = True (grounded)."""
    Ltot = 2 * L_acc + L_g
    x = np.linspace(0.0, Ltot, int(round(Ltot / h_x)) + 1)
    layers = [Layer("substrate", "SiC", t_sub, 24, 30.0), Layer("oxide", "HfO2", t_ox, 4),
              Layer("air", "vacuum", t_air, 6, 4.0)]
    gate = RegionOverride("gate", "metal", (L_acc - 1e-9, L_acc + L_g + 1e-9), (t_ox, t_ox + 0.5 * t_air))
    mesh = layered_mesh_2d(x, layers, gamma_below=0, overrides=[gate])
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    g = SheetGraph.from_mesh_interface(mesh)
    N = g.n_vertices
    mat = seg()
    mu = mu_cm2 * 1e-4 / SC.mu0
    sh = SheetDD(g, [mat], ConstantMobility(mu, mu), [EdgeContact("S", (0,), "ideal"), EdgeContact("D", (N - 1,), "ideal")],
                 SC, recombination=srh_for_material(mat, SC, tau_srh))
    acc = (g.X[:, 0] < L_acc - 1e-6) | (g.X[:, 0] > L_acc + L_g + 1e-6)
    charges = [fixed_on_gamma(sh, Q_E * N_d_cm2 * 1e4, "donors", mask=acc)]
    el = [Electrode("G", tuple(mesh.vertices_of_regions("gate")))]
    if back_plane:
        el.append(Electrode("B", tuple(mesh.vertices_of_boundary("bottom"))))
    asm = CoupledAssembler(K, sh, el, {"G": 0.0, "B": 0.0, "S": 0.0, "D": 0.0}, scaling=SC, charges=charges)
    return Structure(mesh, sh, asm, eps, SC)


def vt_analytic(phin_mid: float, t_ox: float = T_HFO2_D1, t_sub: float | None = None) -> float:
    """Gate voltage with E_c = E_Fn at mid-channel: C_ox (V_G - psi) - C_b psi = e n(eta_n = 0), psi = phi_n - c_n U_T."""
    mat = seg()
    Cox = dielectric("HfO2").eps_normal * EPS0 / (t_ox * 1e-9)
    Cb = dielectric("SiC").eps_normal * EPS0 / (t_sub * 1e-9) if t_sub else 0.0
    c_n = (mat.chi - PHI0_EV * Q_E) / SC.kT
    psi = phin_mid - c_n * UT
    n0 = mat.stats.n.N_ref * math.log(2.0)
    return psi + (Q_E * n0 + Cb * psi) / Cox


def seg_transfer(V_DS: float = 0.05, dV: float = 0.025):
    """Transfer sweep of the ideal SEG n-FET around V_T; returns arrays and states for band diagrams."""
    s = seg_nfet()
    a, g = s.asm, s.sheet.graph
    dm = a.dofmap
    mid = g.n_vertices // 2
    u = equilibrium_start(s)
    u = ramp(a, u, {"D": V_DS}).u
    VT0 = vt_analytic(0.5 * V_DS)
    VG = np.round(np.arange(VT0 - 1.2, VT0 + 0.4 + 1e-9, dV), 6)
    u = ramp(a, u, {"G": float(VG[0])}).u
    I, eta_mid, phin_mid, states = [], [], [], {}
    for v in VG:
        u = ramp(a, u, {"G": float(v)}).u
        I.append(terminal_quantities(a, u, 1.0)["current"]["D"])
        psi = u[dm.slice("psi")][g.verts]
        phin, phip = u[dm.slice("phin")], u[dm.slice("phip")]
        st = s.sheet.state(psi, phin, phip)
        eta_mid.append(st.eta_n[mid])
        phin_mid.append(phin[mid] * UT)
        states[float(v)] = (psi.copy(), phin.copy(), phip.copy())
    return {"V_G": VG, "I": np.array(I), "eta_mid": np.array(eta_mid), "phin_mid": np.array(phin_mid),
            "states": states, "x": g.X[:, 0], "c_n": s.sheet.c_n, "c_p": s.sheet.c_p, "VT0": VT0}


# --- 4. Zhao Fig. 4a ------------------------------------------------------------------------------------------------
def load_zhao():
    rows = {}
    with open(DATA / "fig4a_resistivity.csv", encoding="utf-8") as fh:
        for r in csv.reader(line for line in fh if not line.startswith("#")):
            if r[0] == "T_K":
                continue
            rows.setdefault(int(r[0]), []).append((float(r[1]), float(r[2])))
    return {T: np.array(v) for T, v in rows.items()}


def s2_resistivity(EF_rel_midgap_eV, mu_cm2: float = 4000.0):
    mat = seg()
    kT = SC.kT
    E = np.asarray(EF_rel_midgap_eV, float) * EV
    eta_n = (E - 0.5 * mat.E_g) / kT
    eta_p = (-0.5 * mat.E_g - E) / kT
    n = mat.stats.n.N_ref * mat.stats.n.eval(eta_n)[0]
    p = mat.stats.p.N_ref * mat.stats.p.eval(eta_p)[0]
    return 1.0 / (Q_E * mu_cm2 * 1e-4 * (n + p))


# ---------------------------------------------------------------------------------------------------------------------
def run() -> StepReport | None:
    rep = StepReport(
        10, "hetero", title="Gapped statistics and heterojunctions (SEG / QFSG)",
        purpose=("Vertex-wise sheet materials with automatic heterojunction-edge detection; thermionic (TE) and "
                 "thermionic-field-emission (TFE) junction kernel with exact derivatives as the production treatment of "
                 "abrupt QFSG/SEG offsets (the effective-potential SG flux remains available); continuation in the band "
                 "offsets; statistics-consistent SRH defaults for SEG; verification on an ideal long-channel SEG FET."))
    rep.add_input("SEG (S2)", "m* 0.25, E_g 0.6 eV, chi 4.3 eV (dE_C = 0.2, dE_V = 0.4 eV vs. QFSG); SRH tau 1 ns, midgap")
    rep.add_input("QFSG", "graphene S1p, sigma_pol = -8.08e-3 C/m^2 (p = 5e12 at V = 0, step 9), mu 3000 cm^2/Vs")
    rep.add_input("TFE", "WKB triangular barrier, m_t = m* of the barrier side, field over l_F = 5 nm")

    # --- kernel: zero flux, FD, TE limit, barrier -----------------------------------------------------------------
    sh, psi, info = te_chain(0.4, 5e12)
    phi = np.full(sh.graph.n_vertices, 0.37)
    rng = np.random.default_rng(3)
    psr = psi + rng.uniform(-3, 3, psi.size)
    zf = max(float(np.max(np.abs(sh.hj.flux(c, sh, psr, phi, SC)[0]))) for c in ("n", "p"))
    rep.check("TE/TFE junction flux at equal quasi-Fermi potentials (random psi)", 0.0, zf, tol=1e-15, mode="max")
    rep.check("TFE junction kernel derivatives (psi_k, psi_l, phi_k, phi_l, psi_m) vs FD", 0.0, te_kernel_fd(),
              tol=1e-6, mode="max", note="max relative")
    for dEV, pq in ((0.4, 5e12), (0.2, 1e12)):
        sh, psi, info = te_chain(dEV, pq)
        V = np.array([-0.1, -0.03, 0.03, 0.1])
        num = np.array([te_chain_current(sh, psi, v) for v in V])
        ana = np.array([te_chain_analytic(sh, psi, v) for v in V])
        rep.check(f"TE limit: QFSG/SEG/QFSG current vs analytic two-junction series, dE_V = {dEV} eV", 0.0,
                  float(np.max(np.abs(num / ana - 1))), tol=0.02, mode="max", note="max rel., V = +-0.03, +-0.1 V")
        d = 0.2 * UT
        G0 = (te_chain_current(sh, psi, d) - te_chain_current(sh, psi, -d)) / (2 * d / UT)
        sd = sh.hj.side["p"]
        A = sd["v"][0] * sd["N"][0]
        phiB = -UT * math.log(2 * G0 / A)
        exp = dEV - UT * info["eta_q"]
        rep.check(f"extracted barrier = dE_V - |E_F,QFSG| (dE_V = {dEV} eV, p_QFSG = {pq:.0e})", exp * 1e3, phiB * 1e3,
                  tol=2.0, unit="meV", mode="abs")

    # --- T-12 mesh dependence ---------------------------------------------------------------------------------------
    hs = [5.0, 2.5, 1.25, 0.625]
    jobs = [(k, h) for k in ("sg", "te", "tfe") for h in hs]
    cur = parallel_map(lambda kh: junction_current(*kh), jobs)
    I = {k: np.array([c for (kk, _), c in zip(jobs, cur) if kk == k]) for k in ("sg", "te", "tfe")}
    for k in ("te", "tfe"):
        rep.check(f"T-12 {k.upper()} junction current change for h_j = 1.25 -> 0.625 nm", 0.0,
                  float(abs(I[k][3] / I[k][2] - 1)), tol=0.02, mode="max",
                  note=f"5 -> 2.5: {abs(I[k][1] / I[k][0] - 1):.3f}, 2.5 -> 1.25: {abs(I[k][2] / I[k][1] - 1):.3f}")
    rep.notes.append("Junction current |I_D| [A/m] at V_G = -0.6 V, V_D = -0.3 V for h_j = 5, 2.5, 1.25, 0.625 nm: "
                     + "; ".join(f"{k.upper()} {np.round(np.abs(I[k]), 3).tolist()}" for k in I)
                     + ". The SG flux is mesh-insensitive here because it makes the junction transparent (effective "
                       "velocity mu dE/(e h) >> v_2D); it overestimates the TE current by a factor "
                       f"{abs(I['sg'][3] / I['te'][3]):.1f}.")
    _fig_mesh(rep, hs, I)
    rep.check("continuation in the band offsets (0 -> 1) reaches the direct equilibrium", 0.0, offset_continuation(),
              tol=1e-8, unit="U_T", mode="max", note="max |dpsi|")

    # --- T-10 ideal SEG FET --------------------------------------------------------------------------------------------
    tr = seg_transfer()
    VG, Id = tr["V_G"], np.abs(tr["I"])
    VT = float(np.interp(0.0, tr["eta_mid"], VG))
    VTa = vt_analytic(float(np.interp(VT, VG, tr["phin_mid"])))
    rep.check("T-10 V_T (E_c = E_Fn at mid-channel) vs analytic charge balance", VTa * 1e3, VT * 1e3, tol=10.0, unit="mV",
              mode="abs")
    sub = tr["eta_mid"] < -6.0                        # weak inversion: C_q / C_ox < 1 %
    ss = np.diff(VG[sub]) / np.diff(np.log10(Id[sub])) * 1e3
    SS = float(np.min(ss))
    rep.check("T-10 subthreshold swing (E_c - E_Fn > 6 kT at mid-channel)", 60.0, SS, tol=1.0, unit="mV/dec", mode="abs",
              note=f"kT ln10/e = {1e3 * UT * math.log(10):.2f}; floating substrate (C_b = 0)")
    lo = VG[VG + 1.0 <= VG[-1] + 1e-9]
    ratio = np.array([np.interp(v + 1.0, VG, Id) / np.interp(v, VG, Id) for v in lo])
    best = int(np.argmax(ratio))
    rep.check("T-10 I_on/I_off in a 1 V window", 1e6, float(ratio[best]), tol=1e6, mode="min",
              note=f"window [{lo[best]:+.3f}, {lo[best] + 1:+.3f}] V; [V_T - 0.5, V_T + 0.5]: "
                   f"{np.interp(VT + 0.5, VG, Id) / np.interp(VT - 0.5, VG, Id):.1e} (V_T at E_c = E_Fn is in strong "
                   "inversion, n = N_c ln 2 = 1.9e12 cm^-2)")
    _fig_transfer(rep, tr, VT, SS)
    _fig_band(rep, tr, VT)

    # --- Zhao Fig. 4a --------------------------------------------------------------------------------------------------
    z = load_zhao()[300]
    _fig_zhao(rep, z)

    rep.assumptions += [
        "A-1001: both emission terms of the TE kernel use the barrier-side statistics N_b G_b and emission velocity "
        "sqrt(kT/(2 pi m*)) (2 v_F/pi for a Dirac barrier side), so the flux vanishes exactly at equal quasi-Fermi "
        "potentials for dissimilar DOS (the TDD form with per-side DOS does not).",
        "A-1002: TFE is energy-resolved with Fermi occupancy below the barrier top, WKB triangular-barrier transmission "
        "and a tunnelling window equal to the band-edge step between the two sides (m_t = barrier-side carrier mass).",
        "A-1003: the barrier is evaluated at the material interface, i.e. the junction-edge midpoint (psi_b = "
        "(psi_k + psi_l)/2), consistent with vertex-centred dual cells; the vertex value converges only to first order "
        "(T-12 study: 60 -> 22 A/m for h_j = 5 -> 0.31 nm).",
        "A-1004: F_loc for TFE is the mean field over l_F = 5 nm on the barrier side (one-edge fields sample the "
        "near-singular junction field: TFE current then grows without bound under refinement).",
        "A-1005: SRH default for SEG: tau_n = tau_p = 1 ns, midgap trap, n1/p1 from the material statistics.",
    ]
    rep.limitations += [
        "Zhao Fig. 4a: the S2 parabolic DOS (m* = 0.25, 1e14 eV^-1 cm^-2) gives a 34x lower peak and ~3x lower band "
        "resistivity than Zhao's calculated DOS at 300 K (their T dependence implies an effective gap of ~0.69 eV); "
        "the abscissa of Fig. 4a is the gate voltage with an unspecified ideal-dielectric capacitance, so E_F = e V_g is "
        "an approximation. The D3 benchmark will use the tabulated DOS (S3) for the model-to-model comparison.",
        "TFE image-force barrier lowering is not implemented (off by default per TDD).",
    ]
    rep.tests += ["tests/unit/test_hetero.py"]
    if is_root():
        rep.finalize()
    return rep


# --- figures -------------------------------------------------------------------------------------------------------------
def _fig_mesh(rep, hs, I):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for k, mk in (("sg", "o-"), ("te", "s-"), ("tfe", "^-")):
        ax.semilogx(hs, np.abs(I[k]), mk, label=k.upper())
    ax.set_xlabel("junction mesh spacing h_j [nm]")
    ax.set_ylabel("|I_D| [A/m]")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    rep.save_figure(fig, "junction_mesh_dependence.png", "QFSG/SEG/QFSG switch (V_G = -0.6 V, V_D = -0.3 V): drain "
                    "current vs. junction mesh spacing for SG, TE and TFE junction treatments (T-12).",
                    {"h_nm": hs, **{f"I_{k}_A_m": np.abs(v) for k, v in I.items()}})
    plt.close(fig)


def _fig_transfer(rep, tr, VT, SS):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.semilogy(tr["V_G"], np.abs(tr["I"]), "-")
    ax.axvline(VT, color="0.6", lw=0.8)
    ax.text(VT, ax.get_ylim()[0] * 10, " V_T", fontsize=8)
    ax.set_xlabel("V_G [V]")
    ax.set_ylabel("I_D [A/m]  (V_DS = 50 mV)")
    ax.set_title(f"SS = {SS:.1f} mV/dec", fontsize=9)
    rep.save_figure(fig, "seg_transfer_ideal.png", "Ideal long-channel SEG n-FET (L_g = 1 um, EOT 4.3 nm, n+ access by "
                    "fixed donors 1e13 cm^-2): transfer characteristic (T-10).",
                    {"V_G": tr["V_G"], "I_A_m": np.abs(tr["I"])})
    plt.close(fig)


def _fig_band(rep, tr, VT):
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    x = tr["x"]
    keys = sorted(tr["states"])
    cols = {"x_nm": x}
    for lab, target, c in (("off", VT - 0.8, "C0"), ("V_T", VT, "C1"), ("on", VT + 0.4, "C2")):
        v = min(keys, key=lambda q: abs(q - target))
        psi, phin, phip = tr["states"][v]
        Ec = (-tr["c_n"] - psi) * UT
        Ev = Ec - seg().E_g / EV
        ax.plot(x, Ec, "-", color=c, label=f"{lab} (V_G = {v:+.2f} V)")
        ax.plot(x, Ev, "-", color=c)
        ax.plot(x, -phin * UT, "--", color=c, lw=0.8)
        ax.plot(x, -phip * UT, ":", color=c, lw=0.8)
        cols[f"Ec_{lab}"], cols[f"Ev_{lab}"], cols[f"EFn_{lab}"], cols[f"EFp_{lab}"] = Ec, Ev, -phin * UT, -phip * UT
    ax.set_xlabel("s [nm]")
    ax.set_ylabel("energy [eV]")
    ax.legend(fontsize=7)
    rep.save_figure(fig, "band_diagram_seg.png", "E_c, E_v (solid), E_Fn (dashed), E_Fp (dotted) along the SEG n-FET at "
                    "V_DS = 50 mV in the off state, at V_T and in the on state.", cols)
    plt.close(fig)


def _fig_zhao(rep, z):
    E = np.linspace(-1.0, 1.0, 401)
    peak = float(z[np.argmax(z[:, 1]), 0])
    rho = s2_resistivity(E - peak)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.semilogy(z[:, 0], z[:, 1], "k-", label="Zhao Fig. 4a, 300 K (calculated DOS)")
    ax.semilogy(E, rho, "C1--", label="S2 (m* = 0.25, E_g = 0.6 eV), mu = 4000")
    ax.set_xlabel("gate voltage / E_F [V] (midgap aligned to Zhao's peak)")
    ax.set_ylabel("sheet resistivity [ohm/sq]")
    ax.legend(fontsize=7)
    rep.save_figure(fig, "seg_vs_zhao_fig4.png", "Model-to-model: S2 sheet resistivity vs. Zhao 2024 Fig. 4a at 300 K "
                    "(E_F = e V_g, ideal dielectric).", {"E_V": E, "rho_S2": rho})
    plt.close(fig)
    rep.notes.append(f"Zhao Fig. 4a (300 K): peak {z[:, 1].max():.3e} ohm/sq at {peak:+.3f} V; S2: peak "
                     f"{rho.max():.3e} ohm/sq (ratio {z[:, 1].max() / rho.max():.1f}); S2 on/off over [-1, 1] V: "
                     f"{rho.max() / max(rho[0], rho[-1]):.2e} (Zhao: > 1e6).")
