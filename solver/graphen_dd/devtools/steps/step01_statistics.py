"""Step 01 - carrier statistics engine (TDD 13.2 step 1, PS 3.1).

Verification content: analytic F0/F1 against independent quadrature; tabulated statistics against the analytic
fast paths (S1, S2) and through TabulatedDOS; derivative and inverse consistency; asymptotics; disorder
calibration sigma_p <-> n0; SEG intrinsic density; quantum capacitance C_q(n).
"""

from __future__ import annotations

import math
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from graphen_dd.constants import HBAR, K_B, Q_E
from graphen_dd.devtools.report import StepReport
from graphen_dd.parallel.mpi import is_root
from graphen_dd.physics import fermi
from graphen_dd.physics.closed_form import dirac_cq_T0, dirac_cq_min, dirac_ni_clean
from graphen_dd.physics.dos import (BroadenedDiracDOS, DiracDOS, Parabolic2DDOS, PuddleDiracDOS, TabulatedDOS,
                                    puddle_sigma_for_n0)
from graphen_dd.physics.statistics import (DiracStatistics, ParabolicStatistics, SheetStatistics,
                                           carrier_statistics)

CM2 = 1e-4
MEV = 1e-3 * Q_E


def _max_rel(a, b):
    return float(np.max(np.abs(a / b - 1.0)))


def _fd_checks(rep, models, eta):
    rows = []
    for name, st in models.items():
        h = 1e-5
        fd = (st.F(eta + h) - st.F(eta - h)) / (2 * h)
        err_dF = _max_rel(st.dF(eta), fd)
        fdl = (st.log_gamma(eta + h) - st.log_gamma(eta - h)) / (2 * h)
        err_dl = float(np.max(np.abs(st.dlog_gamma(eta) - fdl)))
        rep.check(f"dF vs central FD, {name}", 0.0, err_dF, tol=1e-6, mode="max", note="max rel., eta in [-40, 300]")
        rep.check(f"dlog_gamma vs central FD, {name}", 0.0, err_dl, tol=1e-6, mode="max", note="max abs.")
        rows.append((name, err_dF, err_dl))
    return rows


def run() -> StepReport | None:
    rep = StepReport(
        1, "statistics", title="Carrier statistics engine",
        purpose=("Fermi-Dirac sheet statistics over an arbitrary D(E) (PS 3.1): DOS models S1 (Dirac), S1b "
                 "(Dirac with Gaussian disorder), S2 (gapped parabolic) and S3 (tabulated); tabulated master path "
                 "(quadrature -> Hermite cubic of ln F with exact node slopes) and analytic fast paths F1, F0; "
                 "verification of accuracy, derivatives, inverse, asymptotics and of the disorder calibration."))
    T = 300.0
    rep.add_input("T", "300 K")
    rep.add_input("eta grid", "[-60, 600]: step 0.25 / 0.02 on [-20, 40] / 0.25 (5401 nodes)")
    rep.add_input("quadrature", "composite 16-pt Gauss-Legendre, unit pieces near eta, truncation at max(eta,0)+50")
    rep.add_input("graphene", "v_F = 1e6 m/s, g_s g_v = 4")
    rep.add_input("SEG", "m*_e = m*_h = 0.25 m0, g_v = 1, E_g = 0.6 eV")

    # --- 1. analytic F0/F1 vs independent quadrature -------------------------------------
    rep.check("F1(0) = pi^2/12", math.pi ** 2 / 12, float(fermi.fd1(0.0)), tol=1e-14, mode="rel")
    errs = []
    for et in (-30.0, -5.0, -0.5, 0.0, 0.7, 3.0, 20.0, 80.0):
        ref1 = quad(lambda x: x / (1 + math.exp(min(x - et, 700))), 0, max(et, 0) + 60, limit=200,
                    epsabs=0, epsrel=1e-13)[0]
        ref0 = math.log1p(math.exp(et)) if et < 30 else et + math.log1p(math.exp(-et))
        errs.append(max(abs(float(fermi.fd1(et)) / ref1 - 1), abs(float(fermi.fd0(et)) / ref0 - 1)))
    rep.check("analytic F1, F0 vs scipy.quad at 8 points", 0.0, max(errs), tol=1e-11, mode="max", note="max rel.")
    eta = np.linspace(-40.0, 300.0, 68001)
    dl = np.max(np.abs(fermi.fd1(eta) + fermi.fd1(-eta) - (eta ** 2 / 2 + math.pi ** 2 / 6)) / (eta ** 2 / 2 + math.pi ** 2 / 6))
    rep.check("F1 reflection identity F1(e)+F1(-e) = e^2/2 + pi^2/6", 0.0, float(dl), tol=1e-14, mode="max")

    # --- 2. build models --------------------------------------------------------------
    t0 = time.perf_counter()
    dirac, seg = DiracDOS(), Parabolic2DDOS(0.25, 0.25, 0.6 * Q_E, 1)
    s1_tab = carrier_statistics(dirac, "n", T)
    t_build = time.perf_counter() - t0
    s1_an = DiracStatistics(T)
    s2_tab, s2_an = carrier_statistics(seg, "n", T), ParabolicStatistics(seg.D_e, T)
    s1b = SheetStatistics(BroadenedDiracDOS(82 * MEV), T)              # TDD original (reference only)
    sig_p = puddle_sigma_for_n0(5e11 / CM2, T)                          # S1p default for n0 = 5e11 (DEV-003)
    s1p = SheetStatistics(PuddleDiracDOS(sig_p), T)
    # S3 tabulated DOS: (a) sampled clean Dirac cone with linear tails, (b) SEG table with constant tails
    Et = np.linspace(-2.0, 2.0, 4001) * Q_E
    s3_dirac = carrier_statistics(TabulatedDOS(Et, dirac.D(Et), 0.0, 0.0, tail="linear"), "n", T)
    Es = np.linspace(-1.5, 1.5, 3001) * Q_E
    s3_seg = carrier_statistics(TabulatedDOS(Es, seg.D(Es), seg.E_c, seg.E_v, tail="constant"), "n", T)
    rep.check("table build time (one carrier, 5401 nodes)", 0.0, t_build, tol=5.0, unit="s", mode="max")

    # --- 3. tabulated vs analytic -------------------------------------------------------
    rep.check("N_ref tabulated / N_g (S1)", 1.0, s1_tab.N_ref / s1_an.N_ref, tol=1e-12, mode="rel")
    rep.check("N_ref tabulated / N_c (S2)", 1.0, s2_tab.N_ref / s2_an.N_ref, tol=1e-12, mode="rel")
    cmp = {"S1 tabulated": (s1_tab, s1_an), "S2 tabulated": (s2_tab, s2_an),
           "S3 table of Dirac DOS": (s3_dirac, s1_an), "S3 table of SEG DOS": (s3_seg, s2_an)}
    err_rows = {}
    for name, (tab, an) in cmp.items():
        eF = _max_rel(tab.F(eta), an.F(eta))
        edF = _max_rel(tab.dF(eta), an.dF(eta))
        err_rows[name] = np.abs(tab.F(eta) / an.F(eta) - 1.0)
        rep.check(f"{name} vs analytic: F", 0.0, eF, tol=1e-6, mode="max", note="max rel., eta in [-40, 300]")
        rep.check(f"{name} vs analytic: dF", 0.0, edF, tol=1e-6, mode="max", note="max rel.")
    # --- 4. derivatives ---------------------------------------------------------------
    _fd_checks(rep, {"S1 analytic": s1_an, "S1 tabulated": s1_tab, "S1b (82 meV) tabulated": s1b.n,
                     f"S1p ({sig_p / MEV:.1f} meV) tabulated": s1p.n,
                     "S2 analytic": s2_an, "S2 tabulated": s2_tab}, eta)
    # --- 5. inverse -------------------------------------------------------------------
    eta_wide = np.concatenate([eta, [-80.0, -61.0, 601.0, 900.0]])
    for name, st in {"S1 analytic": s1_an, "S1 tabulated": s1_tab, "S1b tabulated": s1b.n, "S1p tabulated": s1p.n,
                     "S2 analytic": s2_an, "S2 tabulated": s2_tab}.items():
        err = float(np.max(np.abs(st.inverse(st.F(eta_wide)) - eta_wide)))
        rep.check(f"inverse round trip |eta(F(eta)) - eta|, {name}", 0.0, err, tol=1e-10, mode="max",
                  note="eta in [-40, 300] + tails -80, -61, 601, 900")
    # --- 6. asymptotics ---------------------------------------------------------------
    for et in (300.0, 1000.0):
        ref = math.log(et ** 2 / 2 + math.pi ** 2 / 6) - et
        rep.check(f"S1 ln gamma at eta = {et:g} vs ln(eta^2/2 + pi^2/6) - eta", ref,
                  float(s1_tab.log_gamma(et)), tol=1e-8, mode="rel")
        rep.check(f"S2 ln gamma at eta = {et:g} vs ln(eta) - eta", math.log(et) - et,
                  float(s2_tab.log_gamma(et)), tol=1e-8, mode="rel")
    for name, st in {"S1": s1_tab, "S1b (82 meV)": s1b.n, "S2": s2_tab}.items():
        rep.check(f"Boltzmann limit |gamma - 1| at eta = -20, {name}", 0.0,
                  float(abs(math.exp(st.log_gamma(-20.0)) - 1.0)), tol=1e-8, mode="max")
    rep.check("Boltzmann limit |gamma - 1| at eta = -50, S1p", 0.0,
              float(abs(math.exp(s1p.n.log_gamma(-50.0)) - 1.0)), tol=1e-8, mode="max",
              note="S1p correction ~ exp(eta + 1.5 s^2)/4, s = sigma/kT = 2.6")
    # tail joins (value continuity at the grid ends)
    g = s1_tab.eta_nodes
    jump = max(abs(float(s1_tab.log_gamma(g[0] - 1e-12) - s1_tab.log_gamma(g[0] + 1e-12))),
               abs(float(s1_tab.log_gamma(g[-1] + 1e-9) - s1_tab.log_gamma(g[-1] - 1e-9))))
    rep.check("tail joins at eta = -60 and 600: |jump of ln gamma|", 0.0, jump, tol=1e-8, mode="max")
    fine = np.linspace(-70, 700, 400001)
    rep.check("dF > 0 everywhere (S1, S1b, S1p, S2 tabulated, eta in [-70, 700])", True,
              bool(all(np.all(m.dF(fine) > 0) for m in (s1_tab, s1b.n, s1p.n, s2_tab))),
              mode="bool")

    # --- 7. physical calibration points (disorder: model S1p, owner decision DEV-003 option C) ---------
    s = sig_p / (K_B * T)
    gh_err = []
    for et in (-40.0, -10.0, -2.0, 0.0, 1.5, 7.0, 40.0, 300.0):
        ref = quad(lambda v: float(fermi.fd1(et - v)) * math.exp(-v * v / (2 * s * s)) / (math.sqrt(2 * math.pi) * s),
                   -14 * s, 14 * s, epsrel=1e-13, epsabs=0, limit=400)[0]
        gh_err.append(abs(float(s1p.n.F(et)) * math.exp(0.5 * s * s) / ref - 1.0))
    rep.check("S1p puddle average (Gauss-Hermite + table) vs scipy.quad at 8 points", 0.0, max(gh_err), tol=1e-10,
              mode="max", note="max rel.")

    def n0_S1p(sig_meV):
        st = SheetStatistics(PuddleDiracDOS(sig_meV * MEV), T, eta_grid=np.linspace(-30, 30, 1201))
        n, p = st.densities(0.0)
        return float(n + p)

    sig_cal = brentq(lambda x: n0_S1p(x) - 5e11 / CM2, 30.0, 200.0, xtol=1e-6)
    rep.check("sigma_p reproducing n + p = 5e11 cm^-2 at eta = 0 (S1p, 300 K), numeric vs closed form",
              sig_p / MEV, sig_cal, tol=1.0, unit="meV", mode="abs",
              note="TDD criterion with the owner-approved S1p model (DEV-003); closed form sigma^2/(pi hbar^2 v^2) + 2 n_i")
    n_p, p_p = s1p.densities(0.0)
    rep.check("S1p default sigma_p: n + p at eta = 0", 5e11, float(n_p + p_p) * CM2, tol=1e-8, unit="cm^-2", mode="rel")
    E = np.linspace(-0.5, 0.5, 2001) * Q_E
    s1b_same = SheetStatistics(BroadenedDiracDOS(sig_p), T)
    rep.check("S1p vs S1b (same sigma): C_q(E_F), E_F in [-0.5, 0.5] eV", 0.0,
              _max_rel(s1p.quantum_capacitance(E), s1b_same.quantum_capacitance(E)), tol=1e-6, mode="max",
              note="max rel.; identical average DOS")
    nb, pb = s1b_same.densities(E)
    npd, ppd = s1p.densities(E)
    rep.check("S1p vs S1b (same sigma): net charge p - n", 0.0,
              float(np.max(np.abs((ppd - npd) - (pb - nb))) / np.max(np.abs(pb - nb))), tol=1e-6, mode="max",
              note="max abs. / max |p - n|")
    n_b, p_b = s1b.densities(0.0)
    rep.notes.append(
        f"DEV-003 (resolved, option C): the TDD value sigma_p = 82 meV follows from the T = 0 relation "
        f"n0 = sigma^2/(pi hbar^2 v_F^2); with the S1b DOS convolution it gives n + p = {(n_b + p_b) * CM2:.3e} cm^-2 "
        f"at 300 K.  The puddle-averaged model S1p reproduces n0 = 5e11 cm^-2 at 300 K with sigma_p = {sig_p / MEV:.2f} meV "
        f"and C_q,min = {float(s1p.quantum_capacitance(0.0)) / 1e-2:.3f} uF/cm^2; it is the default for disordered graphene.")
    seg_st = SheetStatistics(seg, T)
    n_mid, p_mid = seg_st.densities(0.0)
    rep.check("SEG n_i at midgap (tabulated S2)", 2.5e7, float(n_mid) * CM2, tol=0.02, unit="cm^-2", mode="rel")
    rep.check("SEG n_i = p_i at midgap (symmetric masses)", 1.0, float(n_mid / p_mid), tol=1e-10, mode="rel")
    clean = SheetStatistics(dirac, T)
    cq0 = float(clean.quantum_capacitance(0.0))
    rep.check("C_q,min clean graphene (tabulated) vs Appendix A", 0.844, cq0 / 1e-2, tol=0.005, unit="uF/cm^2",
              mode="rel")
    rep.check("C_q,min clean: tabulated vs closed form 4e^2 kT ln2/(pi hbar^2 v^2)", dirac_cq_min(T), cq0,
              tol=1e-8, unit="F/m^2", mode="rel")
    rep.check("clean n_i (tabulated) vs N_g pi^2/12", dirac_ni_clean(T), float(clean.densities(0.0)[0]),
              tol=1e-8, unit="m^-2", mode="rel")
    cqp = float(s1p.quantum_capacitance(0.0))
    rep.check(f"C_q,min of S1p (sigma_p = {sig_p / MEV:.1f} meV), TDD observer value 'approx. 1.5'", 1.5, cqp / 1e-2,
              tol=0.10, unit="uF/cm^2", mode="rel", note="DEV-003")
    # degenerate limit: C_q at n = 1e13 approaches the T = 0 value
    EF13 = Q_E * brentq(lambda e: float(np.subtract(*clean.densities(e * Q_E))) - 1e13 / CM2, 0.0, 1.0, xtol=1e-12)
    rep.check("C_q(n = 1e13 cm^-2, 300 K) vs T = 0 value 8.69 uF/cm^2", float(dirac_cq_T0(1e17)) / 1e-2,
              float(clean.quantum_capacitance(EF13)) / 1e-2, tol=0.01, unit="uF/cm^2", mode="rel")

    # --- figures ------------------------------------------------------------------------
    _fig_n_vs_eta(rep, s1_an, s1_tab, s1p, s1b, s2_an, s2_tab, eta, err_rows, sig_p)
    _fig_dos(rep, dirac, PuddleDiracDOS(sig_p), seg, T)
    _fig_cq(rep, T, sig_p / MEV)

    # --- table -------------------------------------------------------------------------
    et = np.array([-40, -20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20, 40, 100, 300], dtype=float)
    rep.save_csv("statistics_table.csv", {
        "eta": et,
        "F_S1_analytic": s1_an.F(et), "F_S1_tabulated": s1_tab.F(et), "dF_S1_tabulated": s1_tab.dF(et),
        "lngamma_S1_tabulated": s1_tab.log_gamma(et),
        "F_S1p_default": s1p.n.F(et), "N_ref_S1p_default_m-2": np.full_like(et, s1p.n.N_ref),
        "F_S1b_82meV": s1b.n.F(et), "N_ref_S1b_82meV_m-2": np.full_like(et, s1b.n.N_ref),
        "F_S2_analytic": s2_an.F(et), "F_S2_tabulated": s2_tab.F(et), "dF_S2_tabulated": s2_tab.dF(et),
    }, description="F, dF, ln gamma at selected eta (N_ref: S1 = N_g, S2 = N_c)")

    rep.assumptions += [
        "A-0101: statistics normalisation N_ref = int g(eps) exp(-eps/kT) deps (Boltzmann effective density) for "
        "every DOS, so that gamma -> 1 for eta -> -inf; S1: N_ref = N_g, S2: N_ref = N_c (TDD leaves N_ref open for "
        "tabulated DOS).",
        "A-0102: S1b splits electrons/holes at the global Dirac point (TDD 4.4 integration limits E_ref).",
        "A-0103: TabulatedDOS beyond the table: 'constant' (default) or 'linear' extension, clipped at 0.",
        "A-0105: disordered graphene uses model S1p (puddle-averaged clean-cone densities; owner decision DEV-003 "
        "option C); sigma_p is derived from n0 at the simulation temperature: n0 = sigma^2/(pi hbar^2 v_F^2) + 2 n_i(T) "
        "(n0 = 5e11 cm^-2 -> sigma_p = 67.87 meV at 300 K).  S1b remains available.",
        "A-0104: tabulated ln F uses cubic Hermite interpolation with exact quadrature slopes (C^1) instead of a "
        "PCHIP fit; tails: Boltzmann (eta < -60) and power law (eta > 600), value- and slope-continuous.",
    ]
    rep.limitations += [
        "Band tails / localized states (S4, charge only) belong to the charge-sheet models of step 9.",
        "Disorder broadening is implemented in closed form for the Dirac cone only; other broadened DOS must be "
        "supplied as tables (S3).",
    ]
    rep.tests += ["tests/unit/test_fermi.py", "tests/unit/test_dos.py", "tests/unit/test_statistics.py"]
    if is_root():
        rep.finalize()
    return rep


def _fig_n_vs_eta(rep, s1_an, s1_tab, s1p, s1b, s2_an, s2_tab, eta, err_rows, sig_p):
    e = np.linspace(-15, 25, 801)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a = ax[0]
    a.semilogy(e, s1_an.N_ref * s1_an.F(e) * CM2, "C0-", lw=2, label="S1 clean Dirac, analytic $N_gF_1$")
    em = e[::25]
    a.semilogy(em, s1_tab.N_ref * s1_tab.F(em) * CM2, "C0o", ms=5, mfc="none", label="S1 tabulated")
    a.semilogy(e, s1p.n.N_ref * s1p.n.F(e) * CM2, "C1-", lw=1.8,
               label=rf"S1p puddles $\sigma_p$ = {sig_p / MEV:.1f} meV (default)")
    a.semilogy(e, s1b.n.N_ref * s1b.n.F(e) * CM2, "C1:", lw=1.2, label=r"S1b $\sigma_p$ = 82 meV (TDD original)")
    a.semilogy(e, s2_an.N_ref * s2_an.F(e) * CM2, "C2-", lw=2, label="S2 SEG ($m^*$=0.25), analytic $N_cF_0$")
    a.semilogy(em, s2_tab.N_ref * s2_tab.F(em) * CM2, "C2s", ms=5, mfc="none", label="S2 tabulated")
    a.semilogy(e, s1_an.N_ref * np.exp(e) * CM2, "k:", lw=1, label=r"Boltzmann $N e^{\eta}$")
    ep = e[e > 2]
    a.semilogy(ep, s1_an.N_ref * ep ** 2 / 2 * CM2, "C0--", lw=1, label=r"degenerate Dirac $N_g\eta^2/2$")
    a.semilogy(ep, s2_an.N_ref * ep * CM2, "C2--", lw=1, label=r"degenerate S2 $N_c\eta$")
    a.semilogy(e, s2_an.N_ref * np.exp(e) * CM2, "k:", lw=1)
    a.set_ylim(1e4, 1e15)
    a.set_xlabel(r"reduced Fermi level $\eta$")
    a.set_ylabel(r"sheet density $n$ [cm$^{-2}$]")
    a.set_title("(a) n($\\eta$), T = 300 K")
    a.grid(alpha=0.3)
    a.legend(fontsize=7.5, loc="lower right")
    b = ax[1]
    for (name, err), c in zip(err_rows.items(), ("C0", "C2", "C4", "C5")):
        b.semilogy(eta, np.maximum(err, 1e-17), c, lw=0.8, label=name)
    b.axhline(1e-6, color="r", ls="--", label="tolerance 1e-6")
    b.set_xlabel(r"$\eta$")
    b.set_ylabel(r"$|F_{tab}/F_{analytic} - 1|$")
    b.set_title("(b) tabulated vs analytic, relative error")
    b.set_ylim(1e-17, 1e-4)
    b.grid(alpha=0.3)
    b.legend(fontsize=8)
    fig.suptitle("Carrier statistics, isothermal T = 300 K", fontsize=10)
    rep.save_figure(fig, "n_vs_eta.png",
                    "n(eta) for S1/S1b/S2 with Boltzmann and degenerate asymptotes; panel (b) shows that the tabulated "
                    "path reproduces F1, F0 below the 1e-6 tolerance everywhere on [-40, 300].",
                    data={"eta": e, "n_S1_cm-2": s1_an.N_ref * s1_an.F(e) * CM2,
                          "n_S1p_default_cm-2": s1p.n.N_ref * s1p.n.F(e) * CM2,
                          "n_S1b_82meV_cm-2": s1b.n.N_ref * s1b.n.F(e) * CM2,
                          "n_S2_cm-2": s2_an.N_ref * s2_an.F(e) * CM2})
    plt.close(fig)


def _fig_dos(rep, dirac, broad, seg, T):
    kT = K_B * T
    E = np.linspace(-0.6, 0.6, 2401) * Q_E
    unit = Q_E * CM2 / 1e14                     # J^-1 m^-2 -> 1e14 eV^-1 cm^-2
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    fig.subplots_adjust(wspace=0.55)
    data = {"E_eV": E / Q_E}
    panels = ((dirac, "S1 clean Dirac", 0.0, "linear"),
              (broad, rf"S1p Dirac + puddles, $\sigma_p$ = {broad.sigma / MEV:.1f} meV (mean DOS)", 0.0, "linear"),
              (seg, "S2 SEG, $E_g$ = 0.6 eV", 0.2, "log"))
    for a, (dos, title, EFs, scale) in zip(ax, panels):
        D = dos.D(E) * unit
        f = 1.0 / (1.0 + np.exp((E - EFs * Q_E) / kT))
        up, dn = E >= dos.E_c, E <= dos.E_v
        nD, pD = np.where(up, D * f, 0.0), np.where(dn, D * (1 - f), 0.0)
        key = title.split(",")[0].split(" ")[0]
        data[f"D_{key}_1e14/eVcm2"] = D
        data[f"n_dens_{key}_EF{EFs}"] = nD
        data[f"p_dens_{key}_EF{EFs}"] = pD
        floor = 1e-10 if scale == "log" else 0.0
        a.fill_between(E[up] / Q_E, floor, np.maximum(nD[up], floor), color="C0", alpha=0.5,
                       label=f"electrons D f, $E_F$ = {EFs} eV")
        a.fill_between(E[dn] / Q_E, floor, np.maximum(pD[dn], floor), color="C3", alpha=0.5,
                       label=f"holes D (1-f), $E_F$ = {EFs} eV")
        a.plot(E / Q_E, np.maximum(D, floor), "k-", lw=1.8, label="D(E)")
        a.set_yscale(scale)
        if scale == "log":
            a.set_ylim(1e-10, 10)
        a2 = a.twinx()
        for EFv, ls in ((0.0, ":"), (0.2, "--"), (0.4, "-.")):
            a2.plot(E / Q_E, 1.0 / (1.0 + np.exp((E - EFv * Q_E) / kT)), "C2" + ls, lw=1,
                    label=f"f(E), $E_F$ = {EFv} eV")
        a2.set_ylim(0, 1.05)
        a2.set_ylabel("occupation f(E)", color="C2")
        a.set_xlabel("E [eV] (0 = Dirac point / midgap)")
        a.set_ylabel(r"D(E) and densities [$10^{14}$ eV$^{-1}$cm$^{-2}$]")
        a.set_title(title)
        a.grid(alpha=0.3)
        h1, l1 = a.get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        a.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper center")
    fig.suptitle("DOS and occupation, T = 300 K (shaded: occupied electron states and empty hole states)", fontsize=10)
    rep.save_figure(fig, "dos_occupation.png",
                    "D(E) of the clean and broadened Dirac cone (shading at E_F = 0: broadening fills the Dirac point) "
                    "and of SEG (log scale, shading at E_F = 0.2 eV: electrons ~e^-4, holes ~e^-19 relative to the "
                    "band DOS); Fermi functions at E_F = 0, 0.2, 0.4 eV.", data=data)
    plt.close(fig)


def _fig_cq(rep, T, sig_p_meV):
    EF = np.linspace(-0.45, 0.45, 1801) * Q_E
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    data = {}
    curves = [(None, "C0", r"clean ($\sigma_p$ = 0)"),
              (sig_p_meV, "C1", rf"S1p $\sigma_p$ = {sig_p_meV:.1f} meV (default, $n_0$ = 5e11 at 300 K)"),
              (82.0, "C3", r"$\sigma_p$ = 82 meV (TDD original value)")]
    for sig, c, lab in curves:
        st = SheetStatistics(DiracDOS() if sig is None else PuddleDiracDOS(sig * MEV), T)
        n, p = st.densities(EF)
        net = (n - p) * CM2
        cq = st.quantum_capacitance(EF) / 1e-2
        ax[0].plot(net / 1e12, cq, c, lw=1.8, label=lab)
        pos = net > 1e9
        ax[1].loglog(net[pos], cq[pos], c, lw=1.8, label=lab)
        key = "clean" if sig is None else f"sigma_{sig:.1f}meV"
        data[f"n_net_{key}_cm-2"] = net
        data[f"Cq_{key}_uF/cm2"] = cq
    nn = np.logspace(10, 13.3, 200)
    cqT0 = np.array([dirac_cq_T0(x / CM2) for x in nn]) / 1e-2
    ax[0].plot(np.concatenate([-nn[::-1], nn]) / 1e12, np.concatenate([cqT0[::-1], cqT0]), "k--", lw=1,
               label=r"T = 0: $C_q = 2e^2\sqrt{\pi n}/(\pi\hbar v_F)$")
    ax[1].loglog(nn, cqT0, "k--", lw=1, label=r"T = 0 ($\propto\sqrt{n}$)")
    for a in ax:
        a.axhline(0.844, color="C0", ls=":", lw=1)
        a.axhline(1.5, color="C1", ls=":", lw=1)
        a.grid(alpha=0.3, which="both")
        a.set_ylabel(r"$C_q$ [$\mu$F/cm$^2$]")
    ax[0].text(-9.5, 0.95, "0.844 (Appendix A)", color="C0", fontsize=8)
    ax[0].text(-9.5, 1.58, "TDD observer value 1.5", color="C1", fontsize=8)
    ax[0].set_xlim(-10, 10)
    ax[0].set_ylim(0, 9.5)
    ax[0].set_xlabel(r"net density $n - p$ [$10^{12}$ cm$^{-2}$]")
    ax[0].set_title("(a) quantum capacitance vs net density")
    ax[0].legend(fontsize=7.5, loc="upper center")
    ax[1].set_xlabel(r"$n - p$ [cm$^{-2}$]")
    ax[1].set_title(r"(b) log-log: $\sqrt{n}$ growth at high density")
    ax[1].legend(fontsize=7.5)
    fig.suptitle("Graphene quantum capacitance, isothermal T = 300 K", fontsize=10)
    rep.save_figure(fig, "cq_vs_n.png",
                    "C_q(n) with finite minima: 0.844 uF/cm^2 (clean, Appendix A) and 1.54 uF/cm^2 for the default "
                    "S1p disorder (TDD observer value approx. 1.5); 82 meV (1.77) shown for reference; all curves join "
                    "the T = 0 sqrt(n) line.",
                    data=data)
    plt.close(fig)
