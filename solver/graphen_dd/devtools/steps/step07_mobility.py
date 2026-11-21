"""Step 07 - mobility and saturation models as pure functions (TDD 13.2 step 7, PS 3.2).

Verification content: tabulated screened-Coulomb angular integral and the remote-impurity factor G(k_F d, r_s);
LA-phonon limit; Matthiessen limits; analytic derivatives (SymPy-generated closed forms + Hermite tables) vs.
finite differences; Caughey-Thomas shapes (beta = 1, 2); ballistic factors (TDD 3.3); Dorgan v_sat vs. Meric;
calibration of the TOS impurity plane against Choi 3 L / 4 L; the TDD estimate of the D2 gated mobility.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from graphen_dd.constants import HBAR, Q_E
from graphen_dd.devtools.report import StepReport
from graphen_dd.parallel.mpi import is_root
from graphen_dd.physics.angular_integral import get_table
from graphen_dd.physics.codegen import generate_mobility
from graphen_dd.physics.materials import load_database
from graphen_dd.physics.split_mobility import (ScatteringEnvironment, SheetTransport, ballistic_factor, field_mobility,
                                               low_field_mobility, mean_free_path, saturation_velocity)

CM2 = 1e4                    # cm^-2 -> m^-2
WSE2_LAYER_NM = 0.65         # TDD 4.5: 0.65 nm per WSe2 layer (3 L = 1.95 nm ~ 2.0 nm)
CHOI = {"3L": (1e13, 17000.0, 3), "4L": (4e12, 24000.0, 4)}         # density cm^-2, mobility cm^2/Vs, layers
CHOI_0L = (3.2e13, 2000.0)
MERIC_VSAT = [(1e13, 6.3e6), (5e11, 5.5e7)]                         # (density cm^-2, v_sat cm/s), TDD 2.1


def environments(tos_cm2: float | str = "TOS") -> dict[str, ScatteringEnvironment]:
    """Reference environments of the benchmark devices (manual stacks; the probe derives them in step 8)."""
    E = ScatteringEnvironment.from_stack
    return {
        "D1 gate (SiO2 / Gr / HfO2)": E("HfO2", "SiO2", [("SiO2_graphene", 0.0), ("HfO2_graphene_D1", 0.0)],
                                        [("SiO2", 0.0), ("HfO2", 0.0)]),
        "D1 access (SiO2 / Gr / air)": E("vacuum", "SiO2", [("SiO2_graphene", 0.0)], [("SiO2", 0.0)]),
        "D2 access (hBN / Gr / 3L WSe2 / TOS)": E("WSe2", "hBN", [(tos_cm2, 3 * WSE2_LAYER_NM), ("hBN", 0.0)],
                                                  [("hBN", 0.0)]),
        "D2 gate (hBN / Gr / 3L WSe2 / HfO2)": E("WSe2", "hBN", [("HfO2_on_WSe2_D2", 2.0), ("hBN", 0.0)],
                                                 [("hBN", 0.0), ("HfO2", 2.0)]),
    }


TDD_HBN = (1e11, 1e5)          # original TDD 4.6 hBN impurity density [cm^-2] and remote-phonon mobility [cm^2/Vs]


def choi_env(tos_cm2: float, layers: int, hbn_imp: bool = True, hbn_rp: bool = True,
             hbn: tuple[float, float] | None = None) -> ScatteringEnvironment:
    """Choi Hall-bar environment; hbn = (impurity density, remote-phonon mobility) overrides the database values."""
    imp = [(tos_cm2, layers * WSE2_LAYER_NM)]
    if hbn_imp:
        imp.append((hbn[0], 0.0) if hbn else ("hBN", 0.0))
    env = ScatteringEnvironment.from_stack("WSe2", "hBN", imp, [("hBN", 0.0)] if hbn_rp else [])
    if hbn and hbn_rp:
        env.rp_mu0 = np.array([hbn[1] * 1e-4])
    return env


def choi_fit(sheet: SheetTransport, hbn_imp: bool, hbn_rp: bool, hbn: tuple[float, float] | None = None):
    """Least-squares fit of n_imp,TOS to the 3 L and 4 L mobilities; returns (n_TOS cm^-2, {sample: rel. error})."""
    def mu(sample, lg):
        n, _, L = CHOI[sample]
        env = choi_env(10 ** lg, L, hbn_imp, hbn_rp, hbn)
        return float(low_field_mobility(np.array([n * CM2]), sheet, env)[0][0]) * 1e4

    def cost(lg):
        return sum((mu(s, lg) / CHOI[s][1] - 1.0) ** 2 for s in CHOI)
    r = minimize_scalar(cost, bounds=(9.0, 14.0), method="bounded", options={"xatol": 1e-6})
    return 10 ** r.x, {s: mu(s, r.x) / CHOI[s][1] - 1.0 for s in CHOI}


def _fd_check(sheet, env, n, F):
    mu, dmu_dn, dmu_dF, _ = field_mobility(n, F, sheet, env)
    hn, hF = 1e-6 * n, 1e-6 * F
    fdn = (field_mobility(n + hn, F, sheet, env)[0] - field_mobility(n - hn, F, sheet, env)[0]) / (2 * hn)
    fdF = (field_mobility(n, F + hF, sheet, env)[0] - field_mobility(n, F - hF, sheet, env)[0]) / (2 * hF)
    # errors of the logarithmic derivatives d ln mu / d ln n and d ln mu / d ln F (natural scales mu/n, mu/F;
    # d mu/dn crosses zero where mu0(n) is non-monotonic, so a relative error of d mu/dn itself is meaningless)
    en = np.max(np.abs(fdn - dmu_dn) * n / mu)
    eF = np.max(np.abs(fdF - dmu_dF) * F / mu)
    return float(max(en, eF))


def run() -> StepReport | None:
    rep = StepReport(
        7, "mobility", title="Mobility and saturation models (split 2D/3D Matthiessen)",
        purpose=("Pure-function implementation of the split 2D/3D scattering model of PS 3.2: intrinsic LA phonons, "
                 "in-plane and remote charged impurities through the exact screened-Coulomb angular integral, remote "
                 "surface-optical phonons, ballistic correction, Caughey-Thomas high-field law and the Dorgan "
                 "saturation velocity with an environment-weighted SO-phonon energy; closed-form derivatives "
                 "generated with SymPy; SO-mode and impurity-plane tables in materials.yaml."))
    rep.add_input("graphene", "v_F = 1e6 m/s, rho_LA = 30 ohm (65 ohm variant), n0 floor 5e11 cm^-2, alpha = 0.55, beta = 1")
    rep.add_input("screening", "kappa_ref = 2.45, r_s = 2.19/kappa, mu_A = 20 e/(h n_imp) (Adam 2007)")
    rep.add_input("SO modes", "Konar 2010 Table I (Fischetti 2001 parameters); amorphous ALD HfO2: single 52.87 meV mode")
    rep.add_input("WSe2 spacer", f"{WSE2_LAYER_NM} nm per layer")
    sheet = SheetTransport.from_database("graphene")

    # --- 1. angular integral and G --------------------------------------------------------------------------
    worst = 0.0
    for chiral in (True, False):
        for rs in (0.2, 0.5, 0.89, 1.5):
            tab = get_table(rs, chiral)
            for x in (0.0, 0.4, 1.12, 3.0, 10.0, 30.0):
                f = (lambda t: math.sin(t) ** 2) if chiral else (lambda t: 1 - math.cos(t))
                ref = quad(lambda t: f(t) * math.exp(-4 * x * math.sin(t / 2)) / (2 * math.sin(t / 2) + 4 * rs) ** 2,
                           0, 2 * math.pi, epsabs=0, epsrel=1e-13, limit=400)[0]
                worst = max(worst, abs(float(tab.eval(np.array([x]))[0][0]) / ref - 1))
    rep.check("angular integral table I(x, r_s) vs scipy.quad (chiral and parabolic, 4 r_s x 6 x)", 0.0, worst,
              tol=1e-10, mode="max", note="max rel.")
    t05 = get_table(0.5)
    kF = lambda n_cm2: math.sqrt(math.pi * n_cm2 * CM2)
    for n, d, ref, e2 in ((1e13, 2.0, 10.4, 9.4), (5e12, 2.0, 5.8, 4.9), (4e12, 2.6, 7.3, 6.3)):
        x = kF(n) * d * 1e-9
        G = float(t05.G(np.array([x]))[0])
        rep.check(f"G(k_F d, r_s = 0.5) at p = {n:.0e} cm^-2, d = {d} nm (exact TF angular integral)", ref, G, tol=0.1,
                  mode="abs", note="TDD 13.2 step 7 / App. A")
        rep.check(f"e^(2 k_F d) at p = {n:.0e} cm^-2, d = {d} nm (leading-order form)", e2, math.exp(2 * x), tol=0.01,
                  mode="rel")
        rep.notes.append(f"G / e^(2 k_F d) = {G / math.exp(2 * x):.3f} at p = {n:.0e}, d = {d} nm "
                         f"(k_F d = {x:.2f}).")
    # --- 2. LA, Matthiessen, environment factor ------------------------------------------------------------------
    bare = ScatteringEnvironment(kappa_env=2.45)
    muLA = float(low_field_mobility(np.array([1e13 * CM2]), sheet, bare)[0][0]) * 1e4
    rep.check("mu_LA(1e13 cm^-2) at rho_LA = 30 ohm", 2.08e4, muLA, tol=0.005, unit="cm^2/Vs", mode="rel")
    env_imp = ScatteringEnvironment.from_stack("vacuum", "SiO2", [(1e12, 0.0)])
    no_la = SheetTransport.from_database("graphene", rho_LA=None)
    mu_imp_only = float(low_field_mobility(np.array([5e12 * CM2]), no_la, env_imp)[0][0])
    kenv = 0.5 * (1.0 + 3.9)
    tab_r, tab_e = get_table(2.19 / 2.45), get_table(2.19 / kenv)
    mu_imp_ref = 20 * Q_E / (6.62607015e-34 * 1e16) * (kenv / 2.45) ** 2 * tab_r.I0 / tab_e.I0
    rep.check("single mechanism: Matthiessen returns the impurity mobility (n_imp = 1e12 at d = 0)", mu_imp_ref,
              mu_imp_only, tol=1e-12, unit="m^2/Vs", mode="rel")
    two = ScatteringEnvironment.from_stack("vacuum", "SiO2", [(1e12, 0.0), (1e12, 0.0)])
    rep.check("Matthiessen: two identical planes halve the mobility", 0.5 * mu_imp_only,
              float(low_field_mobility(np.array([5e12 * CM2]), no_la, two)[0][0]), tol=1e-12, mode="rel")
    ref_env = ScatteringEnvironment(kappa_env=2.45, imp_density=np.array([1e16]), imp_distance=np.array([0.0]))
    rep.check("reference environment (kappa = 2.45, d = 0): mu_imp = 20 e/(h n_imp) = 4836 cm^2/Vs", 4836.0,
              float(low_field_mobility(np.array([5e12 * CM2]), no_la, ref_env)[0][0]) * 1e4, tol=1e-3,
              unit="cm^2/Vs", mode="rel")
    k_d2 = 0.5 * (3.8 + math.sqrt(3.76 * 6.9))
    envf = lambda k: (k / 2.45) ** 2 * tab_r.I0 / get_table(2.19 / k).I0
    rep.notes.append(f"Net environment-screening factor (kappa/kappa_ref)^2 I(0, r_s,ref)/I(0, r_s): D2 gate stack "
                     f"{envf(k_d2):.2f} (TDD ~1.5), HfO2/SiO2 {envf(0.5 * (16 + 3.9)):.2f} (TDD ~3.5).")

    # --- 3. derivatives ---------------------------------------------------------------------------------------------
    envs = environments()
    n = np.geomspace(1e10, 3e13, 60) * CM2
    worst = 0.0
    for name, env in envs.items():
        for beta in (1.0, 2.0):
            sh = SheetTransport.from_database("graphene", beta=beta, L_ballistic=250e-9)
            for F in (1e4, 3e5, 3e6):
                worst = max(worst, _fd_check(sh, env, n, np.full_like(n, F)))
    seg = SheetTransport.from_database("SEG")
    env_seg = ScatteringEnvironment.from_stack("Al2O3", "SiC", [("AlOx_defective", 0.0)], [("SiC", 0.0), ("Al2O3", 0.0)])
    worst = max(worst, _fd_check(seg, env_seg, n, np.full_like(n, 1e5)))
    rep.check("analytic d mu/dn and d mu/dF vs central FD (4 graphene environments x beta = 1, 2 x 3 fields, "
              "with ballistic term; SEG defective), n = 1e10 ... 3e13 cm^-2", 0.0, worst, tol=1e-7, mode="max",
              note="max error of d ln mu / d ln n and d ln mu / d ln F")
    rep.check("SymPy-generated code is up to date (physics/codegen/mobility_generated.py)", True,
              generate_mobility.check_up_to_date(), mode="bool")

    # --- 4. high-field shapes ---------------------------------------------------------------------------------------
    env = envs["D1 gate (SiO2 / Gr / HfO2)"]
    n1 = np.array([5e12 * CM2])
    for beta, ref in ((1.0, 0.5), (2.0, 2 ** -0.5)):
        sh = SheetTransport.from_database("graphene", beta=beta)
        _, _, _, info = field_mobility(n1, np.array([1.0]), sh, env)
        Fc = info["vsat"] / info["mu0"]
        mu = field_mobility(n1, Fc, sh, env)[0]
        rep.check(f"Caughey-Thomas beta = {beta:g}: mu(F = v_sat/mu0) / mu0", ref, float(mu[0] / info["mu0"][0]),
                  tol=1e-12, mode="rel")
        Fbig = 1e5 * Fc
        v = field_mobility(n1, Fbig, sh, env)[0] * Fbig
        rep.check(f"Caughey-Thomas beta = {beta:g}: drift velocity -> v_sat at F = 1e5 v_sat/mu0", float(info["vsat"][0]),
                  float(v[0]), tol=1e-4, unit="m/s", mode="rel")

    # --- 5. ballistic factors (TDD 3.3, App. A) -----------------------------------------------------------------------
    cases = [("D2 access", 1e13, 17000, 250, 0.20), ("D2 access", 1e13, 17000, 1000, 0.50), ("D1 gated", 1e12, 1200, 250, 0.92)]
    for lab, nc, mu_c, L, ref in cases:
        l = float(mean_free_path(nc * CM2, mu_c * 1e-4))
        rep.check(f"ballistic factor mu_eff/mu, {lab} (l = {l * 1e9:.0f} nm), L = {L} nm", ref,
                  float(ballistic_factor(l, L * 1e-9)), tol=0.01, mode="abs", note="TDD 3.3 table values (2 digits)")
    for l, L, ref in ((220, 250, 0.42), (220, 1000, 0.74), (600, 250, 0.21), (600, 1000, 0.51)):
        rep.check(f"ballistic factor for l = {l} nm, L = {L} nm (App. A)", ref, float(ballistic_factor(l * 1e-9, L * 1e-9)),
                  tol=0.01, mode="abs")
    sh_b = SheetTransport.from_database("graphene", rho_LA=None, L_ballistic=250e-9)
    env_c = ScatteringEnvironment(kappa_env=2.45, imp_density=np.array([1e16]), imp_distance=np.array([0.0]))
    mu_w = float(low_field_mobility(np.array([1e17]), no_la, env_c)[0][0])
    mu_b = float(low_field_mobility(np.array([1e17]), sh_b, env_c)[0][0])
    rep.check("ballistic Matthiessen term = 1/(1 + pi l/(2L)) (model vs formula, n = 1e13, L = 250 nm)",
              float(ballistic_factor(mean_free_path(1e17, mu_w), 250e-9)), mu_b / mu_w, tol=2e-3, mode="rel",
              note="n0 floor shifts k_F by 0.1 %")

    # --- 6. v_sat vs Meric ------------------------------------------------------------------------------------------
    env55 = ScatteringEnvironment(kappa_env=2.45, so_energy=np.array([55e-3 * Q_E]), so_weight=np.array([1.0]),
                                  so_distance=np.array([0.0]))
    ratios = []
    for nc, vm in MERIC_VSAT:
        nn = math.sqrt(max(nc ** 2 - 5e11 ** 2, 0.0)) * CM2           # Meric's total density = sqrt(n^2 + n0^2)
        v = float(saturation_velocity(np.array([nn]), sheet, env55)[0][0]) * 100
        ratios.append(max(v / vm, vm / v))
        rep.check(f"Dorgan v_sat (hbar Omega = 55 meV) vs Meric extraction at n = {nc:.0e} cm^-2 (within factor 1.6)",
                  1.0, max(v / vm, vm / v), tol=1.6, mode="max", note=f"model {v:.2e} vs {vm:.1e} cm/s")
    Om_w = float(saturation_velocity(n1, sheet, env)[2][0]) / Q_E * 1e3
    sh_min = SheetTransport.from_database("graphene", omega_rule="min_energy")
    Om_m = float(saturation_velocity(n1, sh_min, env)[2][0]) / Q_E * 1e3
    rep.notes.append(f"Effective SO energy of the D1 gate environment (SiO2 below, amorphous HfO2 above, d = 0): "
                     f"'weighted' rule {Om_w:.1f} meV, 'min_energy' rule {Om_m:.1f} meV; Meric extracted 54 meV. "
                     "The weighted rule is pulled up by the strongly coupled 146.5 meV SiO2 mode (DEV-005, D1-CAL step 8).")

    # --- 7. Choi calibration ------------------------------------------------------------------------------------------
    fits = {"full environment (database, DEV-004 option B)": choi_fit(sheet, True, True),
            "full environment, original TDD hBN values (1e11, 1e5)": choi_fit(sheet, True, True, TDD_HBN),
            "LA + TOS only": choi_fit(sheet, False, False)}
    nt, err = fits["full environment (database, DEV-004 option B)"]
    rep.check("Choi 3 L (17 000 @ 1e13) and 4 L (24 000 @ 4e12) reproduced within 15 % after fitting n_imp,TOS only "
              "(full D2 access environment: LA + TOS + hBN impurities + hBN phonons)", 0.0,
              max(abs(e) for e in err.values()), tol=0.15, mode="max",
              note=f"3L {err['3L']:+.1%}, 4L {err['4L']:+.1%}, n_TOS = {nt:.2e}")
    rep.check("fitted n_imp,TOS within 0.5-2e12 cm^-2 (full environment)", True, bool(5e11 <= nt <= 2e12), mode="bool",
              note=f"{nt:.2e} cm^-2")
    db_tos = load_database()["impurity_planes"]["TOS"]["density_cm2"]
    rep.check("materials.yaml TOS density equals the fitted value", nt, db_tos, tol=0.01, unit="cm^-2", mode="rel")
    nt_tdd, err_tdd = fits["full environment, original TDD hBN values (1e11, 1e5)"]
    rep.notes.append(f"DEV-004 (resolved, option B): with the original TDD hBN values the best fit gives 3L "
                     f"{err_tdd['3L']:+.1%} (n_TOS -> {nt_tdd:.1e}); the database now uses hBN impurities 3e10 cm^-2 "
                     "and hBN remote-phonon mobility 1e6 cm^2/Vs.")
    rows = {"variant": [], "n_TOS_cm-2": [], "err_3L": [], "err_4L": []}
    for k, (ntk, ek) in fits.items():
        rows["variant"].append(k)
        rows["n_TOS_cm-2"].append(ntk)
        rows["err_3L"].append(ek["3L"])
        rows["err_4L"].append(ek["4L"])
    rep.save_csv("choi_calibration.csv", rows, description="n_imp,TOS fit for four environment variants")
    nt0, _ = fits["LA + TOS only"]
    mu0L = float(low_field_mobility(np.array([CHOI_0L[0] * CM2]), sheet,
                                    ScatteringEnvironment.from_stack("vacuum", "hBN", [(nt0, 0.0)]))[0][0]) * 1e4
    rep.notes.append(f"Choi 0 L (TOS in direct contact, 2000 @ 3.2e13): the remote-impurity model gives {mu0L:.0f} "
                     "cm^2/Vs with the fitted n_TOS; the extra short-range/direct-contact disorder is not modelled "
                     "(documented deviation, TDD 13.2 step 7).")
    # TDD App. A estimate of the D2 gated mobility
    mu_g = float(low_field_mobility(np.array([5e12 * CM2]), sheet, envs["D2 gate (hBN / Gr / 3L WSe2 / HfO2)"])[0][0]) * 1e4
    rep.check("D2 gated mobility at 5e12 (TDD App. A estimate approx. 8e3)", 8.0e3, mu_g, tol=0.15, unit="cm^2/Vs",
              mode="rel")

    # --- figures ----------------------------------------------------------------------------------------------------
    _fig_mobility_vs_density(rep, sheet)
    _fig_decomposition(rep, sheet)
    _fig_spacer(rep, sheet)
    _fig_vsat(rep, sheet, env)
    _fig_field(rep, sheet, env)

    rep.assumptions += [
        "A-0705: hBN charged-impurity density 3e10 cm^-2 and hBN remote-phonon mobility 1e6 cm^2/Vs (TDD 4.6: 1e11, 1e5) "
        "- owner decision DEV-004 option B; consistent with Choi's 3 L / 4 L samples on hBN reaching the LA-phonon limit "
        "(TDD 2.2, Wang et al. 2013, TDD ref. 29).",
        "A-0701: SO-phonon energies are the surface-optical energies of Konar 2010 Table I (SiO2 59.98/146.51, HfO2 "
        "19.42/52.87, Al2O3 55.01/94.29, SiC 116/167.58 meV) instead of the bulk TO energies quoted in TDD 4.6; thin "
        "ALD HfO2 is amorphous with a single 52.87 meV mode (Konar 2010, Zou 2010); coupling weights g = hbar w_SO "
        "[1/(eps_inf+1) - 1/(eps0+1)] (Konar Eq. 8).",
        "A-0702: hBN SO parameters: eps0 = sqrt(3.76 x 6.9) = 5.09, eps_inf = 3.8 (approximate), single 100 meV mode.",
        "A-0703: the disorder floor n~ = sqrt(n^2 + n0^2) is used in k_F of all n-dependent terms (impurity, remote "
        "phonon, ballistic, v_sat) so that every derivative stays finite at n -> 0; the LA term uses n.",
        "A-0704: SEG charged impurities: mu_imp = mu_imp_ref (1e12 cm^-2 / n_imp) I(0)/I(k_F d) with the non-chiral "
        "integral, k_F = sqrt(2 pi n~) and the graphene-like screening parameter r_s = 2.19/kappa_env.",
    ]
    rep.limitations += [
        "Pure functions only; the per-edge integration with the environment probe and the coupled Jacobian chain rule "
        "follow in step 8.",
        "Meric's v_sat points are the two values quoted in TDD 2.1 (digitised Fig. 4b data are not yet available).",
    ]
    rep.tests += ["tests/unit/test_angular_integral.py", "tests/unit/test_split_mobility.py"]
    if is_root():
        rep.finalize()
    return rep


# ----------------------------------------------------------------------------------------------------------------
def _parts_cm2(sheet, env, n):
    mu0, _, parts = low_field_mobility(n, sheet, env)
    groups = {"LA": 0.0, "impurities": 0.0, "remote phonons": 0.0, "other": 0.0}
    for k, v in parts.items():
        g = "LA" if k == "LA" else "impurities" if k.startswith("imp") else "remote phonons" if k.startswith("rp") else "other"
        groups[g] = groups[g] + v
    return mu0 * 1e4, {k: v for k, v in groups.items() if np.any(np.asarray(v) != 0)}


def _fig_mobility_vs_density(rep, sheet):
    n = np.geomspace(1e11, 4e13, 200) * CM2
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    data = {"n_cm-2": n / CM2}
    for a, (name, env) in zip(ax.ravel(), environments().items()):
        mu0, groups = _parts_cm2(sheet, env, n)
        for g, inv in groups.items():
            a.loglog(n / CM2, 1e4 / inv, "--", lw=1.2, label=f"mu_{g}")
        a.loglog(n / CM2, mu0, "k-", lw=2, label="mu total (Matthiessen)")
        data[f"mu_total_{name.split()[0]}_{name.split()[1]}"] = mu0
        if name.startswith("D2 access"):
            for s, (nc, mu_c, L) in CHOI.items():
                a.plot(nc, mu_c, "o", ms=9, mfc="none", color="C3", label=f"Choi {s} ({L * WSE2_LAYER_NM:.2f} nm spacer)")
        if name.startswith("D1 gate"):
            a.plot(1e12, 1200, "s", ms=9, mfc="none", color="C3", label="Meric mu_FE = 1200 (gate, step-8 calibration)")
        a.set_title(name, fontsize=10)
        a.set_ylim(1e2, 1e6)
        a.set_xlabel("carrier density n [cm^-2]")
        a.set_ylabel("mobility [cm^2/Vs]")
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=7)
    fig.suptitle("Split 2D/3D mobility model (database values, DEV-004 option B), isothermal T = 300 K", fontsize=10)
    rep.save_figure(fig, "mobility_vs_density.png",
                    "mechanism-resolved mobilities per environment with Choi (3 L, 4 L) and Meric reference points; the "
                    "D2 access curve passes through the Choi points with the calibrated n_TOS = 8.1e11 cm^-2.",
                    data=data)
    plt.close(fig)


def _fig_decomposition(rep, sheet):
    dens = [1e12, 5e12, 1e13]
    envs = environments()
    fig, ax = plt.subplots(figsize=(12, 5))
    colors = {"LA": "C0", "impurities": "C1", "remote phonons": "C2", "other": "C4"}
    x0 = 0
    ticks, labels = [], []
    for name, env in envs.items():
        for j, nc in enumerate(dens):
            _, groups = _parts_cm2(sheet, env, np.array([nc * CM2]))
            bottom = 0.0
            for g, inv in groups.items():
                v = float(np.asarray(inv)[0])                  # Vs/m^2 = 1e-4 Vs/cm^2
                ax.bar(x0 + j, v, bottom=bottom, color=colors[g], label=g if x0 == 0 and j == 0 else None)
                bottom += v
            ticks.append(x0 + j)
            labels.append(f"{nc:.0e}")
        ax.text(x0 + 1, ax.get_ylim()[1] * 0.0 + 0.0, "", fontsize=8)
        ax.annotate(name.split("(")[0].strip(), (x0 + 1, 0), xytext=(0, -38), textcoords="offset points",
                    ha="center", fontsize=9)
        x0 += 4
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.set_ylabel(r"1/$\mu$ [$10^{-4}$ Vs/cm$^2$]")
    ax.set_title("Stacked inverse mobilities at n = 1e12, 5e12, 1e13 cm^-2 per environment (limiting mechanism visible)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, list(colors), fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.subplots_adjust(bottom=0.2)
    rep.save_figure(fig, "mobility_decomposition.png",
                    "Matthiessen decomposition: HfO2 impurities and remote phonons limit the D1 gate, SiO2 impurities "
                    "the D1 access region, LA phonons + TOS impurities the D2 access region, HfO2 phonons the D2 gate.")
    plt.close(fig)


def _fig_spacer(rep, sheet):
    d = np.linspace(0.0, 4.0, 161)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    nt_fit, _ = choi_fit(sheet, False, False)
    tab = get_table(2.19 / (0.5 * (3.8 + math.sqrt(3.76 * 6.9))))
    x = math.sqrt(math.pi * 1e13 * CM2) * d * 1e-9
    ax[0].semilogy(d, tab.G(x), "k-", lw=2, label="G = I(0)/I(k_F d) (exact TF integral)")
    ax[0].semilogy(d, np.exp(2 * x), "C3--", label="e^(2 k_F d) (leading order)")
    for L in range(5):
        ax[0].axvline(L * WSE2_LAYER_NM, color="0.6", lw=0.8, ls=":")
        ax[0].text(L * WSE2_LAYER_NM + 0.03, 1.2, f"{L}L", fontsize=8)
    ax[0].set_xlabel("spacer thickness d [nm]")
    ax[0].set_ylabel("remote-impurity suppression factor")
    ax[0].set_title("(a) p = 1e13 cm^-2, r_s = 0.49 (WSe2/hBN)")
    ax[0].legend(fontsize=8)
    variants = (("LA + TOS only (fitted)", None, "C0"),
                ("original TDD hBN: 1e11 + phonons 1e5, n_TOS = 1e12 (nominal)", (1e11, 1e5, 1e12), "C3"),
                ("database (option B): hBN 3e10 + phonons 1e6, fitted n_TOS", (3e10, 1e6, None), "C2"))
    for variant, opt, c in variants:
        if opt is None:
            ntv, imp_h, rp_h = choi_fit(sheet, False, False)[0], [], None
        else:
            imp_h, rp_h = [(opt[0], 0.0)], opt[1]
            ntv = opt[2] if opt[2] is not None else _fit_custom(sheet, opt[0], opt[1])
        mus, mui = [], []
        for dd in d:
            env = ScatteringEnvironment.from_stack("WSe2", "hBN", [(ntv, dd)] + imp_h, [("hBN", 0.0)] if rp_h else [])
            if rp_h:
                env.rp_mu0 = np.array([rp_h * 1e-4])
            mu0, _, parts = low_field_mobility(np.array([1e13 * CM2]), sheet, env)
            mus.append(float(mu0[0]) * 1e4)
            mui.append(1e4 / float(parts["imp0"][0]))
        ax[1].semilogy(d, mus, c, lw=2, label=f"mu total, {variant} (n_TOS = {ntv:.2e})")
        ax[1].semilogy(d, mui, c + ":", lw=1.2, label=f"mu_TOS impurity, {variant}")
    ax[1].plot(3 * WSE2_LAYER_NM, 17000, "o", color="k", mfc="none", ms=9, label="Choi 3 L (1e13)")
    ax[1].set_xlabel("WSe2 spacer d [nm]")
    ax[1].set_ylabel("mobility at p = 1e13 [cm^2/Vs]")
    ax[1].set_title("(b) mobility vs spacer at p = 1e13 cm^-2")
    ax[1].set_ylim(2e3, 3e6)
    ax[1].legend(fontsize=6, loc="upper left")
    for a in ax:
        a.grid(alpha=0.3, which="both")
    rep.save_figure(fig, "mobility_vs_spacer.png",
                    "(a) exact remote-impurity factor vs the exponential approximation (x10 suppression across 2 nm at "
                    "1e13); (b) total and TOS-limited mobility vs spacer for the database (option B), the original TDD hBN values "
                    "and LA + TOS only, with the Choi 3 L point.")
    plt.close(fig)


def _fit_custom(sheet, hbn_imp_cm2: float, hbn_rp_cm2: float) -> float:
    """n_TOS fit with a custom hBN impurity density and hBN remote-phonon mobility (option B of DEV-004)."""
    def mu(sample, lg):
        n, _, L = CHOI[sample]
        env = ScatteringEnvironment.from_stack("WSe2", "hBN", [(10 ** lg, L * WSE2_LAYER_NM), (hbn_imp_cm2, 0.0)],
                                               [("hBN", 0.0)])
        env.rp_mu0 = np.array([hbn_rp_cm2 * 1e-4])
        return float(low_field_mobility(np.array([n * CM2]), sheet, env)[0][0]) * 1e4
    r = minimize_scalar(lambda lg: sum((mu(s_, lg) / CHOI[s_][1] - 1) ** 2 for s_ in CHOI), bounds=(9, 14),
                        method="bounded", options={"xatol": 1e-6})
    return 10 ** r.x


def _fig_vsat(rep, sheet, env_d1):
    n = np.geomspace(1e11, 3e13, 200) * CM2
    fig, ax = plt.subplots(figsize=(8, 5.5))
    data = {"n_cm-2": n / CM2}
    for E_meV, c in ((20, "C0"), (48, "C1"), (55, "C2"), (100, "C3"), (116, "C4")):
        env = ScatteringEnvironment(kappa_env=2.45, so_energy=np.array([E_meV * 1e-3 * Q_E]), so_weight=np.array([1.0]),
                                    so_distance=np.array([0.0]))
        v = saturation_velocity(n, sheet, env)[0] * 100
        ax.loglog(n / CM2, v, c, label=f"Dorgan, single mode {E_meV} meV")
        data[f"vsat_{E_meV}meV_cm/s"] = v
    v_w, _, Om = saturation_velocity(n, sheet, env_d1)
    ax.loglog(n / CM2, v_w * 100, "k-", lw=2.5, label=f"D1 gate, 'weighted' rule (Omega_eff = {Om[0] / Q_E * 1e3:.0f} meV)")
    sh_min = SheetTransport.from_database("graphene", omega_rule="min_energy")
    v_m, _, Om_m = saturation_velocity(n, sh_min, env_d1)
    ax.loglog(n / CM2, v_m * 100, "k--", lw=1.5, label=f"D1 gate, 'min_energy' rule ({Om_m[0] / Q_E * 1e3:.1f} meV)")
    ef = HBAR * 1e6 * np.sqrt(math.pi * n)
    ax.loglog(n / CM2, 1e6 * 54e-3 * Q_E / ef * 100, "C5:", label="Meric: v_F hbar Omega / E_F, 54 meV")
    for nc, vm in MERIC_VSAT:
        ax.plot(nc, vm, "s", color="C5", ms=9, mfc="none")
    ax.plot([], [], "s", color="C5", mfc="none", label="Meric extracted (TDD 2.1)")
    ax.set_xlabel("carrier density [cm^-2]")
    ax.set_ylabel("saturation velocity [cm/s]")
    ax.set_title("v_sat(n): Dorgan form, cap alpha v_F = 5.5e7 cm/s, n0 = 5e11 cm^-2")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    rep.save_figure(fig, "vsat_vs_n.png",
                    "saturation velocity for single SO modes of 20-116 meV, the D1-gate result of both combination "
                    "rules and Meric's points; the 1/sqrt(n) trend is reproduced, the weighted rule overestimates v_sat "
                    "at high density (DEV-005).", data=data)
    plt.close(fig)


def _fig_field(rep, sheet, env):
    F = np.geomspace(1e3, 1e8, 300)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for beta, ls in ((1.0, "-"), (2.0, "--")):
        sh = SheetTransport.from_database("graphene", beta=beta)
        for nc, c in ((1e12, "C0"), (5e12, "C1"), (1e13, "C2")):
            nn = np.full_like(F, nc * CM2)
            mu = field_mobility(nn, F, sh, env)[0]
            ax[0].loglog(F / 1e5, mu * 1e4, c + ls, label=f"n = {nc:.0e}, beta = {beta:g}")
            ax[1].loglog(F / 1e5, mu * F * 100, c + ls)
    ax[0].set_xlabel("driving force |grad phi| [kV/cm]")
    ax[0].set_ylabel("mobility [cm^2/Vs]")
    ax[0].set_title("(a) mu(F), D1 gate environment")
    ax[0].legend(fontsize=7)
    ax[1].set_xlabel("driving force [kV/cm]")
    ax[1].set_ylabel("drift velocity [cm/s]")
    ax[1].set_title("(b) v = mu F saturates at v_sat(n)")
    for a in ax:
        a.grid(alpha=0.3, which="both")
    rep.save_figure(fig, "mu_vs_field.png", "Caughey-Thomas high-field law for beta = 1 and 2 at three densities.")
    plt.close(fig)
