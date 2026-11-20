"""Step 02 - Bernoulli function and degenerate Scharfetter-Gummel edge kernel (TDD 13.2 step 2, 5.11.6).

Verification content: Bernoulli branches (accuracy vs. 50-digit mpmath, continuity at the switch points,
identities, overflow safety); SG edge flux (thermodynamic consistency for 1000 random edges incl. heterojunction
constants and mixed statistics, antisymmetry, Boltzmann limit, drift/diffusion limits, analytic derivatives
vs. finite differences incl. the mobility chain rule, Numba vs. NumPy agreement and speed).
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

from graphen_dd.constants import Q_E
from graphen_dd.core.bernoulli import (X_LARGE, X_SERIES_B, X_SERIES_DB, bernoulli_pair,
                                       bernoulli_pair_numba)
from graphen_dd.core.sg_edge import carrier_vertex_state, edge_flux, edge_flux_compiled
from graphen_dd.devtools.report import StepReport
from graphen_dd.parallel.mpi import is_root
from graphen_dd.physics.dos import DiracDOS, Parabolic2DDOS, PuddleDiracDOS, puddle_sigma_for_n0
from graphen_dd.physics.statistics import SheetStatistics

N0 = 1e16
mp.mp.dps = 50


def _ref_B(x):
    x = mp.mpf(x)
    return mp.mpf(1) if x == 0 else x / mp.expm1(x)


def _ref_dB(x):
    x = mp.mpf(x)
    return mp.mpf(-0.5) if x == 0 else (mp.expm1(x) - x * mp.exp(x)) / mp.expm1(x) ** 2


class _Materials:
    """Statistics of the three sheet materials used in the random tests."""

    def __init__(self):
        self.names = ["graphene S1", "graphene S1p", "SEG S2"]
        self.st = [SheetStatistics(DiracDOS()), SheetStatistics(PuddleDiracDOS(puddle_sigma_for_n0(5e15, 300.0))),
                   SheetStatistics(Parabolic2DDOS(0.25, 0.25, 0.6 * Q_E))]

    def state(self, carrier, m, psi, phi, c_band):
        st = self.st[m].n if carrier == "n" else self.st[m].p
        return carrier_vertex_state(carrier, st, np.atleast_1d(psi), np.atleast_1d(phi), c_band, np.log(st.N_ref / N0))


def _flux(mats, carrier, mk, ml, x, cbk, cbl, T, mu_model, other=None):
    """Edge flux as a function of x = (psi_k, psi_l, phi_k, phi_l[, phi'_k, phi'_l]) with a density-dependent mobility."""
    a = mats.state(carrier, mk, x[0], x[2], cbk)
    b = mats.state(carrier, ml, x[1], x[3], cbl)
    mu, dmu = mu_model(carrier, mats, mk, ml, x, a, b, cbk, cbl)
    return edge_flux(carrier, np.atleast_1d(T), mu, np.atleast_1d(x[0]), np.atleast_1d(x[1]), a[5], b[5],
                     a[1], b[1], a[2], b[2], a[3], b[3], a[4], b[4], dmu=dmu)


def _mu_total_density(carrier, mats, mk, ml, x, a, b, cbk, cbl, mu0=5.0, nref=30.0):
    """Synthetic mobility mu = mu0 / (1 + (n_k + n_l + p_k + p_l)/nref) with exact derivatives (E, 6).

    The other carrier sits at fixed band constants (c_band = -cb - 1) with quasi-Fermi potentials x[4], x[5].
    """
    other = "p" if carrier == "n" else "n"
    ok = mats.state(other, mk, x[0], x[4], -cbk - 1.0)
    ol = mats.state(other, ml, x[1], x[5], -cbl - 1.0)
    s = 1.0 if carrier == "n" else -1.0          # d eta/d psi of the carrier
    so = -s
    tot = a[1] + b[1] + ok[1] + ol[1]
    mu = mu0 / (1.0 + tot / nref)
    dmu_dtot = -mu0 / nref / (1.0 + tot / nref) ** 2
    dmu = np.zeros((1, 6))
    dmu[:, 0] = dmu_dtot * (s * a[2] + so * ok[2])
    dmu[:, 1] = dmu_dtot * (s * b[2] + so * ol[2])
    dmu[:, 2] = dmu_dtot * (-s * a[2])
    dmu[:, 3] = dmu_dtot * (-s * b[2])
    dmu[:, 4] = dmu_dtot * (-so * ok[2])
    dmu[:, 5] = dmu_dtot * (-so * ol[2])
    return mu, dmu


def run() -> StepReport | None:
    rep = StepReport(
        2, "sg_kernel", title="Bernoulli function and degenerate SG edge kernel",
        purpose=("Edge kernel of the surface finite-volume scheme on Gamma: Bernoulli pair with overflow-safe branches "
                 "and the excess-chemical-potential Scharfetter-Gummel flux for arbitrary statistics with analytic "
                 "derivatives (NumPy reference and Numba production kernel)."))
    rep.add_input("units", "scaled: potentials in U_T, densities in N0 = 1e12 cm^-2")
    rep.add_input("materials in random tests", "graphene S1, graphene S1p (sigma_p = 67.9 meV), SEG S2 (E_g = 0.6 eV)")
    rep.add_input("random edges", "1000 per carrier; psi in [-30, 30], phi in [-10, 10], band constants in [-12, 2]")
    rng = np.random.default_rng(20251120)

    # ======================= Bernoulli ===============================================
    xs = np.concatenate([-np.logspace(-12, np.log10(700), 1500)[::-1], [0.0], np.logspace(-12, np.log10(700), 1500)])
    B, Bm, dB, dBm = bernoulli_pair(xs)
    errs = {"B(x)": [], "B(-x)": [], "B'(x)": [], "B'(-x)": []}
    for i, x in enumerate(xs):
        for key, val, f, sg in (("B(x)", B[i], _ref_B, 1), ("B(-x)", Bm[i], _ref_B, -1),
                                ("B'(x)", dB[i], _ref_dB, 1), ("B'(-x)", dBm[i], _ref_dB, -1)):
            r = f(sg * x)
            errs[key].append(np.nan if abs(r) < 1e-290 else abs(float(val / r - 1)))
    errs = {k: np.array(v) for k, v in errs.items()}
    rep.check("B(x), B(-x) vs mpmath (50 digits), x in +-[1e-12, 700]", 0.0,
              float(np.nanmax(np.concatenate([errs["B(x)"], errs["B(-x)"]]))), tol=1e-15, mode="max",
              note="max rel.; values below 1e-290 (underflow) excluded")
    rep.check("B'(x), B'(-x) vs mpmath", 0.0, float(np.nanmax(np.concatenate([errs["B'(x)"], errs["B'(-x)"]]))),
              tol=1e-14, mode="max", note="max rel.")
    jumps = []
    for xsw, idx in ((X_SERIES_B, 0), (X_LARGE, 0), (X_SERIES_DB, 2), (X_LARGE, 2)):
        for sgn in (1.0, -1.0):
            lo, hi = np.nextafter(xsw, 0.0) * sgn, np.nextafter(xsw, 1e3) * sgn
            vl, vh = bernoulli_pair(np.array([lo]))[idx][0], bernoulli_pair(np.array([hi]))[idx][0]
            jumps.append(abs(vl - vh) / abs(vh))
    rep.check("branch continuity at the switch points (B: 1e-4, 40; B': 0.1, 40; both signs)", 0.0,
              float(max(jumps)), tol=1e-12, mode="max", note="relative jump across one ulp")
    ident = np.max(np.abs(bernoulli_pair(-xs)[0] - (B + xs)) / (1.0 + np.abs(xs)))
    rep.check("identity B(-x) = B(x) + x", 0.0, float(ident), tol=1e-15, mode="max", note="abs/(1+|x|)")
    ident_d = np.max(np.abs(dBm - (-1.0 - dB)))
    rep.check("identity B'(-x) = -1 - B'(x)", 0.0, float(ident_d), tol=1e-15, mode="max")
    xg = np.linspace(-60, 60, 120001)
    hh = 1e-6
    fd = (bernoulli_pair(xg + hh)[0] - bernoulli_pair(xg - hh)[0]) / (2 * hh)
    rep.check("B' vs central finite differences on [-60, 60]", 0.0,
              float(np.max(np.abs(fd - bernoulli_pair(xg)[2]) / np.maximum(np.abs(bernoulli_pair(xg)[2]), 1e-3))),
              tol=1e-7, mode="max")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        ext = bernoulli_pair(np.array([-800.0, 800.0]))
    finite = all(np.all(np.isfinite(v)) for v in ext)
    rep.check("no overflow at x = +-800: B(-800) = 800, B'(-800) = -1, B(800) = 0", True,
              bool(finite and ext[0][0] == 800.0 and ext[2][0] == -1.0 and ext[0][1] == 0.0), mode="bool")
    nb = bernoulli_pair_numba(xs)
    rep.check("Numba Bernoulli vs NumPy", 0.0, float(max(np.max(np.abs(a - b)) for a, b in zip(nb, (B, Bm, dB, dBm)))),
              tol=1e-15, mode="max", note="max abs. difference")

    # ======================= SG edge flux ============================================
    mats = _Materials()
    T_e, mu_e = 0.7, 3.0
    zero_rows, worst_zero = [], {"n": 0.0, "p": 0.0}
    for carrier in ("n", "p"):
        for _ in range(1000):
            mk, ml = (int(v) for v in rng.integers(0, 3, 2))
            psi_k, psi_l = rng.uniform(-30, 30, 2)
            phi = rng.uniform(-10, 10)
            cbk, cbl = rng.uniform(-12, 2, 2)
            a = mats.state(carrier, mk, psi_k, phi, cbk)
            b = mats.state(carrier, ml, psi_l, phi, cbl)
            F, _ = edge_flux(carrier, np.atleast_1d(T_e), np.atleast_1d(mu_e), np.atleast_1d(psi_k),
                             np.atleast_1d(psi_l), a[5], b[5], a[1], b[1], a[2], b[2], a[3], b[3], a[4], b[4])
            scale = T_e * mu_e * max(float(a[1][0]), float(b[1][0]))
            worst_zero[carrier] = max(worst_zero[carrier], abs(float(F[0])) / scale)
    for carrier in ("n", "p"):
        rep.check(f"T-3 zero flux at equal quasi-Fermi potentials, {'electrons' if carrier == 'n' else 'holes'} "
                  "(1000 random edges, mixed materials and band constants)", 0.0, worst_zero[carrier], tol=1e-14,
                  mode="max", note="|F| / (T mu max(dens_k, dens_l))")

    # antisymmetry
    asym = 0.0
    for carrier in ("n", "p"):
        for _ in range(200):
            mk, ml = (int(v) for v in rng.integers(0, 3, 2))
            x = rng.uniform(-10, 10, 4)
            cbk, cbl = rng.uniform(-8, 2, 2)
            a = mats.state(carrier, mk, x[0], x[2], cbk)
            b = mats.state(carrier, ml, x[1], x[3], cbl)
            args_kl = (a[5], b[5], a[1], b[1], a[2], b[2], a[3], b[3], a[4], b[4])
            args_lk = (b[5], a[5], b[1], a[1], b[2], a[2], b[3], a[3], b[4], a[4])
            Fkl = edge_flux(carrier, np.ones(1), np.ones(1), np.atleast_1d(x[0]), np.atleast_1d(x[1]), *args_kl)[0]
            Flk = edge_flux(carrier, np.ones(1), np.ones(1), np.atleast_1d(x[1]), np.atleast_1d(x[0]), *args_lk)[0]
            asym = max(asym, abs(float(Fkl[0] + Flk[0])) / max(abs(float(Fkl[0])), 1e-300))
    rep.check("antisymmetry F(k,l) = -F(l,k) (400 random edges)", 0.0, asym, tol=1e-14, mode="max", note="rel.")

    # Boltzmann limit: degenerate = classical SG for non-degenerate densities
    st = mats.st[0].n
    psi = np.linspace(-1, 1, 201)
    a = carrier_vertex_state("n", st, np.zeros_like(psi), np.full_like(psi, 20.0), 0.0, 0.0)
    b = carrier_vertex_state("n", st, psi, np.full_like(psi, 20.3), 0.0, 0.0)
    args = (np.ones_like(psi), np.ones_like(psi), np.zeros_like(psi), psi, a[5], b[5], a[1], b[1], a[2], b[2],
            a[3], b[3], a[4], b[4])
    Fd = edge_flux("n", *args)[0]
    Fc = edge_flux("n", *args, classical=True)[0]
    rep.check("degenerate SG = classical SG in the Boltzmann limit (eta ~ -20)", 0.0,
              float(np.max(np.abs(Fd - Fc) / np.abs(Fc))), tol=1e-8, mode="max", note="max rel.")

    # drift and diffusion limits
    dlt = np.linspace(-50, 50, 1001)
    one = np.ones_like(dlt)
    nn = 3.7 * one
    F = edge_flux("n", 0.5 * one, 2.0 * one, 0 * one, dlt, 0 * one, 0 * one, nn, nn, one, one, 0 * one, 0 * one,
                  0 * one, 0 * one)[0]
    rep.check("drift limit (n_k = n_l): F = -T mu n d", 0.0, float(np.max(np.abs(F + 0.5 * 2.0 * 3.7 * dlt) / (1 + np.abs(F)))),
              tol=1e-13, mode="max")
    nk, nl = 2.0 * one, np.linspace(0.1, 10, dlt.size)
    F = edge_flux("n", 0.5 * one, 2.0 * one, 0 * one, 0 * one, 0 * one, 0 * one, nk, nl, one, one, 0 * one, 0 * one,
                  0 * one, 0 * one)[0]
    rep.check("diffusion limit (d = 0): F = T mu (n_l - n_k)", 0.0, float(np.max(np.abs(F - 1.0 * (nl - nk)))),
              tol=1e-14, mode="max")
    Fp = edge_flux("p", 0.5 * one, 2.0 * one, 0 * one, 0 * one, 0 * one, 0 * one, nk, nl, one, one, 0 * one, 0 * one,
                   0 * one, 0 * one)[0]
    rep.check("hole diffusion limit: F = T mu (p_k - p_l) (hole current along -grad p)", 0.0,
              float(np.max(np.abs(Fp - 1.0 * (nk - nl)))), tol=1e-14, mode="max")

    # analytic derivatives vs FD (incl. 6-column mobility chain rule)
    fd_rows = {"case": [], "carrier": [], "max_err_psi_k": [], "max_err_psi_l": [], "max_err_phi_k": [],
               "max_err_phi_l": [], "max_err_phi'_k": [], "max_err_phi'_l": []}
    worst = 0.0
    for carrier in ("n", "p"):
        for mk in range(3):
            for ml in range(3):
                emax = np.zeros(6)
                for _ in range(25):
                    x0 = np.concatenate([rng.uniform(-8, 8, 2), rng.uniform(-3, 3, 4)])
                    cbk, cbl = rng.uniform(-6, 2, 2)
                    F0, J0 = _flux(mats, carrier, mk, ml, x0, cbk, cbl, 0.8, _mu_total_density)
                    sc = np.max(np.abs(J0))
                    for j in range(6):
                        h = 1e-6
                        xp, xm = x0.copy(), x0.copy()
                        xp[j] += h
                        xm[j] -= h
                        fd = (_flux(mats, carrier, mk, ml, xp, cbk, cbl, 0.8, _mu_total_density)[0][0]
                              - _flux(mats, carrier, mk, ml, xm, cbk, cbl, 0.8, _mu_total_density)[0][0]) / (2 * h)
                        emax[j] = max(emax[j], abs(fd - J0[0, j]) / sc)
                worst = max(worst, emax.max())
                fd_rows["case"].append(f"{mats.names[mk]} -> {mats.names[ml]}")
                fd_rows["carrier"].append(carrier)
                for j, k in enumerate(list(fd_rows)[2:]):
                    fd_rows[k].append(emax[j])
    rep.save_csv("sg_fd_errors.csv", fd_rows,
                 description="max |FD - analytic| / max|dF| per derivative column, 25 random states per case, "
                             "density-dependent mobility (6 columns)")
    rep.check("analytic edge-flux derivatives vs central FD (2 carriers x 9 material pairs x 25 states, "
              "density-dependent mobility, 6 columns)", 0.0, worst, tol=1e-7, mode="max",
              note="|FD - analytic| / max|dF|")

    # Numba vs NumPy
    n = 1_000_000
    args = [rng.uniform(0.1, 2, n), rng.uniform(1, 20, n), rng.uniform(-30, 30, n), rng.uniform(-30, 30, n),
            rng.uniform(-5, 5, n), rng.uniform(-5, 5, n), rng.uniform(0.01, 100, n), rng.uniform(0.01, 100, n),
            rng.uniform(0.01, 100, n), rng.uniform(0.01, 100, n), rng.uniform(-3, 0, n), rng.uniform(-3, 0, n),
            rng.uniform(-1, 0, n), rng.uniform(-1, 0, n)]
    dmu = rng.normal(size=(n, 6))
    tnp = tnb = 0.0
    dev = 0.0
    for carrier in ("n", "p"):
        edge_flux_compiled(carrier, *[a[:10] for a in args], dmu=dmu[:10])   # JIT warm-up
        t = time.perf_counter()
        Fa, Ja = edge_flux(carrier, *args, dmu=dmu)
        tnp += time.perf_counter() - t
        t = time.perf_counter()
        Fb, Jb = edge_flux_compiled(carrier, *args, dmu=dmu)
        tnb += time.perf_counter() - t
        dev = max(dev, float(np.max(np.abs(Fa - Fb) / np.maximum(np.abs(Fa), 1e-300))),
                  float(np.max(np.abs(Ja - Jb)) / np.max(np.abs(Ja))))
    rep.check("Numba edge kernel vs NumPy reference (1e6 random edges, both carriers)", 0.0, dev, tol=1e-12,
              mode="max", note="max rel.")
    rep.check("Numba edge kernel throughput", 0.0, 2 * n / tnb / 1e6, tol=5.0, unit="Medges/s", mode="min",
              note=f"NumPy reference {2 * n / tnp / 1e6:.1f} Medges/s")

    # ======================= figures =================================================
    _fig_bernoulli(rep, xs, errs)
    _fig_flux_maps(rep, mats)

    rep.assumptions.append("A-0201: B' uses a 5-term series for |x| < 0.1 (TDD: 3 terms for |x| < 1e-3) to avoid the "
                           "cancellation in 1 - x - B(x); accuracy 3.5e-15 relative everywhere.")
    rep.notes.append("Derivative columns of the kernel: (psi_k, psi_l, phi_k, phi_l, phi'_k, phi'_l); the last two "
                     "(other carrier) are non-zero only through a mobility that depends on the total density.")
    rep.notes.append("Throughput figures are for a single run on the development machine (Numba parallel loop); "
                     "they are informational.")
    rep.limitations.append("Mobility models are synthetic in this step (density-dependent test model); the physical "
                           "models and their derivatives follow in step 7.")
    rep.tests += ["tests/unit/test_bernoulli.py", "tests/unit/test_sg_edge.py"]
    if is_root():
        rep.finalize()
    return rep


def _fig_bernoulli(rep, xs, errs):
    x = np.linspace(-60, 60, 2401)
    B, Bm, dB, dBm = bernoulli_pair(x)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    ax[0].plot(x, B, "C0", lw=2, label="B(x)")
    ax[0].plot(x, Bm, "C1--", lw=2, label="B(-x) = B(x) + x")
    ax[0].set_xlabel("x")
    ax[0].set_ylabel("B")
    ax[0].set_title("(a) Bernoulli pair")
    ax[1].plot(x, dB, "C0", lw=2, label="B'(x)")
    ax[1].plot(x, dBm, "C1--", lw=2, label="B'(-x) = -1 - B'(x)")
    ax[1].set_xlabel("x")
    ax[1].set_ylabel("B'")
    ax[1].set_title("(b) derivatives")
    for a in ax[:2]:
        a.grid(alpha=0.3)
        a.legend()
    a = ax[2]
    pos = xs > 0
    for key, c, ls in (("B(x)", "C0", "-"), ("B(-x)", "C1", "-"), ("B'(x)", "C2", "-"), ("B'(-x)", "C3", "-")):
        a.loglog(xs[pos], np.maximum(errs[key][pos], 1e-18), c, lw=0.8, ls=ls, label=f"{key}, x > 0")
    for xsw, lab in ((X_SERIES_B, "B series 1e-4"), (X_SERIES_DB, "B' series 0.1"), (X_LARGE, "large-|x| 40")):
        a.axvline(xsw, color="k", ls=":", lw=1)
        a.text(xsw * 1.1, 3e-18, lab, rotation=90, fontsize=7, va="bottom")
    a.axhline(1e-15, color="r", ls="--", lw=1, label="tolerance B (1e-15)")
    a.axhline(1e-14, color="m", ls="--", lw=1, label="tolerance B' (1e-14)")
    a.set_ylim(1e-18, 1e-12)
    a.set_xlabel("|x|")
    a.set_ylabel("relative error vs mpmath (50 digits)")
    a.set_title("(c) accuracy and branch joins")
    a.grid(alpha=0.3, which="both")
    a.legend(fontsize=7, loc="upper left")
    rep.save_figure(fig, "bernoulli.png",
                    "B, B(-x), B' on [-60, 60]; panel (c): relative error against 50-digit references over 1e-12..700 "
                    "with the switch points marked - no visible jumps, errors below 1e-15 (B) and 4e-15 (B').",
                    data={"x": x, "B": B, "B_minus": Bm, "dB": dB, "dB_minus": dBm})
    plt.close(fig)


def _fig_flux_maps(rep, mats):
    dpsi = np.linspace(-40, 40, 801)
    one = np.ones_like(dpsi)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    fig.subplots_adjust(wspace=0.3)
    data = {"dpsi": dpsi}
    # (a) zero flux at equal phi for several materials / heterojunctions
    cases = [("graphene S1, eta_k = 5", 0, 0, 0.0, 0.0), ("graphene S1p, eta_k = 0", 1, 1, 0.0, 0.0),
             ("SEG S2, eta_k = -8", 2, 2, 0.0, 0.0), ("hetero QFSG(S1p) -> SEG(S2), c = 0 / -7.7", 1, 2, 0.0, -7.7)]
    for (lab, mk, ml, cbk, cbl), c in zip(cases, ("C0", "C1", "C2", "C3")):
        phi_k = {0: -5.0, 1: 0.0, 2: 8.0}[mk]
        a_ = mats.state("n", mk, 0 * one, phi_k * one, cbk)
        b_ = mats.state("n", ml, dpsi, phi_k * one, cbl)
        F = edge_flux("n", one, one, 0 * one, dpsi, a_[5], b_[5], a_[1], b_[1], a_[2], b_[2], a_[3], b_[3], a_[4], b_[4])[0]
        scale = np.maximum(a_[1], b_[1])
        rel = np.abs(F) / scale
        ax[0].semilogy(dpsi, np.maximum(rel, 1e-19), c, lw=0.9, label=lab)
        data[f"zero_flux_rel_{mk}{ml}"] = rel
    ax[0].axhline(1e-14, color="r", ls="--", lw=1, label="tolerance 1e-14")
    ax[0].set_ylim(1e-19, 1e-10)
    ax[0].set_xlabel(r"$\Delta\psi = \psi_l - \psi_k$ [$U_T$]")
    ax[0].set_ylabel(r"$|F| / (T\mu\,\max(n_k, n_l))$")
    ax[0].set_title(r"(a) T-3: zero flux at $\Delta\varphi_n = 0$ (floor 1e-19)")
    ax[0].legend(fontsize=7)
    # (b) F vs dphi at several dpsi (graphene S1p, eta_k = 3)
    dphi = np.linspace(-4, 4, 401)
    o2 = np.ones_like(dphi)
    for dps, c in zip((-4.0, -1.0, 0.0, 1.0, 4.0), ("C0", "C1", "C2", "C3", "C4")):
        a_ = mats.state("n", 1, 0 * o2, -3.0 * o2, 0.0)
        b_ = mats.state("n", 1, dps * o2, -3.0 + dphi, 0.0)
        F = edge_flux("n", o2, o2, 0 * o2, dps * o2, a_[5], b_[5], a_[1], b_[1], a_[2], b_[2], a_[3], b_[3], a_[4], b_[4])[0]
        ax[1].plot(dphi, F, c, lw=1.5, label=rf"$\Delta\psi$ = {dps:g}")
        data[f"F_vs_dphi_dpsi_{dps:g}"] = F
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].axvline(0, color="k", lw=0.5)
    ax[1].set_xlabel(r"$\Delta\varphi_n = \varphi_{n,l} - \varphi_{n,k}$ [$U_T$]")
    ax[1].set_ylabel(r"$F^n_{kl}$ [scaled, $T = \mu = 1$]")
    ax[1].set_title(r"(b) flux vs $\Delta\varphi_n$ (S1p, $\eta_k$ = 3)")
    ax[1].legend(fontsize=8)
    # (c) classical vs degenerate SG at eta = 10 (equilibrium, dphi = 0)
    dps = np.linspace(-3, 3, 301)
    o3 = np.ones_like(dps)
    for eta_k, c in ((10.0, "C3"), (-10.0, "C0")):
        a_ = mats.state("n", 0, 0 * o3, -eta_k * o3, 0.0)
        b_ = mats.state("n", 0, dps, -eta_k * o3, 0.0)
        args = (o3, o3, 0 * o3, dps, a_[5], b_[5], a_[1], b_[1], a_[2], b_[2], a_[3], b_[3], a_[4], b_[4])
        Fd = edge_flux("n", *args)[0] / a_[1]
        Fc = edge_flux("n", *args, classical=True)[0] / a_[1]
        ax[2].plot(dps, Fc, c + "--", lw=1.6, label=rf"classical SG, $\eta_k$ = {eta_k:g}")
        ax[2].plot(dps, Fd, c + "-", lw=1.6, label=rf"degenerate SG, $\eta_k$ = {eta_k:g}")
        data[f"classical_eta{eta_k:g}"] = np.interp(dpsi, dps, Fc)
    ax[2].set_xlabel(r"$\Delta\psi$ [$U_T$] at $\Delta\varphi_n = 0$ (equilibrium)")
    ax[2].set_ylabel(r"$F / (T\mu n_k)$")
    ax[2].set_title("(c) classical vs degenerate SG at equilibrium")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Degenerate Scharfetter-Gummel edge flux (electrons; holes mirrored)", fontsize=10)
    rep.save_figure(fig, "sg_flux_maps.png",
                    "(a) flux at equal quasi-Fermi potentials stays at round-off (< 1e-14) for any potential step, "
                    "incl. a QFSG/SEG heterojunction; (b) flux vs quasi-Fermi difference; (c) classical SG produces "
                    "an equilibrium current on a degenerate sheet (eta = 10), the degenerate scheme does not; both agree "
                    "for eta = -10.", data=data)
    plt.close(fig)
