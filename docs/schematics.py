"""Schematic figures of the GRAPHEN-DD documentation (docs/img/schem/*.svg).

    python docs/schematics.py            # also called by docs/build_docs.py

The figures are *schematics*: shapes follow the model formulas (DOS, Fermi functions, saturation law) with illustrative
parameters, but they are not simulation results.  Simulation results enter the documentation only as figures copied
from the verification reports (see build_docs.py, <fig> tags).  Set SCHEM_PREVIEW=<dir> to also write PNG previews.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent / "img" / "schem"

# palette (matches docs/style.css and the report figures)
C_E = "#1f5fa8"        # electrons
C_H = "#c0392b"        # holes
C_MET = "#d9b44a"      # metal
C_MET_E = "#8a6d1a"
C_OX = "#f3d9a4"       # gate oxide (HfO2 / Al2O3)
C_SUB = "#cfe0f1"      # substrate oxide (SiO2)
C_SIC = "#dcdcdc"      # SiC
C_WSE = "#cde8cf"      # WSe2
C_HBN = "#e6dcf2"      # hBN
C_SHEET = "#d62728"    # transport sheet Gamma
C_TOS = "#6a1b9a"
C_GRID = "#9aa3b0"
C_TXT = "#1d2129"
C_ACC = "#2e7d32"      # accent (green): Fermi levels, phonons
C_LA = "#7b3fa0"
KT = 0.025852          # eV at 300 K

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "mathtext.fontset": "dejavusans", "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 10,
    "legend.fontsize": 8.5, "legend.frameon": False, "figure.dpi": 100, "svg.hashsalt": "graphen-dd",
})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.08, facecolor="white",
                metadata={"Date": None})
    if os.environ.get("SCHEM_PREVIEW"):
        fig.savefig(Path(os.environ["SCHEM_PREVIEW"]) / f"{name}.png", bbox_inches="tight", dpi=80, facecolor="white")
    plt.close(fig)
    return OUT / f"{name}.svg"


def _arrow(ax, p, q, color=C_TXT, lw=1.2, style="-|>", ms=10, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def _dim(ax, p, q, color=C_TXT, lw=1.0):
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="<|-|>", color=color, lw=lw, shrinkA=0, shrinkB=0,
                                          mutation_scale=8))


def _fermi(E, EF):
    return 1.0 / (1.0 + np.exp(np.clip((E - EF) / KT, -60, 60)))


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _metal(ax, x, y, w, h, label=None, fs=8.5):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=C_MET, edgecolor=C_MET_E, hatch="//", lw=0.8))
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
                bbox=dict(facecolor=C_MET, edgecolor="none", pad=1.0))


# ---------------------------------------------------------------------------------------------------------------------
def dos_models():
    """D(E) and occupied states of the statistics models."""
    E = np.linspace(-0.5, 0.5, 1201)
    s = 0.068
    Ew = np.linspace(-0.9, 0.9, 2161)                            # wide grid: no truncation at the plot edges
    g = np.exp(-0.5 * (E[:, None] - Ew[None, :]) ** 2 / s ** 2) / (np.sqrt(2 * np.pi) * s) * (Ew[1] - Ew[0])
    puddle = g @ np.abs(Ew)
    Ec, Ev = 0.3, -0.3
    seg = np.where(np.abs(E) > Ec, 0.32, 0.0)
    tab = np.where(np.abs(E) > 0.3, 0.2 + 0.35 * (np.abs(E) - 0.3) + 0.12 * np.exp(-((E - 0.38) / 0.03) ** 2)
                   + 0.08 * np.exp(-((E + 0.40) / 0.04) ** 2), 0.0)
    panels = [
        ("S1: clean Dirac cone", np.abs(E), 0.0, 0.12, r"$D(E)=\dfrac{2|E|}{\pi\hbar^2v_F^2}$" + "\nn-type: $E_F$ above\nthe Dirac point"),
        ("S1p / S1b: cone + puddles", puddle, 0.0, 0.0, "Gaussian-averaged cone,\n$D(0)>0$; at the CNP\nelectrons AND holes"),
        ("S2: gapped parabolic (SEG)", seg, None, 0.25, r"$D=g_v m^*/\pi\hbar^2$ per band" + "\n$E_g$ = 0.6 eV, $E_F$ near $E_C$"),
        ("S3: tabulated D(E)", tab, None, -0.24, "any table (e.g. measured);\nconstant outside the table\np-type: $E_F$ near $E_V$"),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 4.4), sharey=True)
    for ax, (title, D, ref, EF, note) in zip(axs, panels):
        split = 0.0
        occ_e = D * _fermi(E, EF) * (E >= split)
        occ_h = D * (1 - _fermi(E, EF)) * (E < split)
        ax.fill_betweenx(E, 0, occ_e, color=C_E, alpha=0.55, lw=0, label="filled conduction states: $n$")
        ax.fill_betweenx(E, 0, occ_h, color=C_H, alpha=0.55, lw=0, label="empty valence states: $p$")
        ax.plot(D, E, color=C_TXT, lw=1.6, label="$D(E)$")
        ax.axhline(EF, color=C_ACC, ls="--", lw=1.2)
        ax.text(0.48, EF + 0.012, "$E_F$", color=C_ACC, ha="right", va="bottom")
        if ref is None:
            ax.axhspan(Ev, Ec, color="#efefef", zorder=0)
            ax.text(0.03, 0.05, "gap", color="#666", va="center")
            ax.text(0.48, Ec + 0.008, "$E_C$", ha="right", va="bottom", fontsize=9, color=C_E)
            ax.text(0.48, Ev - 0.008, "$E_V$", ha="right", va="top", fontsize=9, color=C_H)
        else:
            ax.axhline(ref, color=C_GRID, lw=0.8, ls=":")
            ax.text(0.48, ref - 0.012, "Dirac point", ha="right", va="top", fontsize=8.5, color="#555")
        ax.set_title(title)
        ax.set_xlim(0, 0.5)
        ax.set_ylim(-0.5, 0.5)
        ax.set_xlabel("$D(E)$  (arb. units)")
        ax.set_xticks([])
        ax.text(0.015, -0.485, note, fontsize=8.5, color="#333", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    axs[0].set_ylabel("energy $E$  [eV]")
    axs[0].legend(loc="upper left", fontsize=8)
    return _save(fig, "dos_models")


def fermi_window():
    E = np.linspace(-0.25, 0.25, 801)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axs[0]
    for EF, c in ((-0.1, C_H), (0.0, C_TXT), (0.1, C_E)):
        ax.plot(E, _fermi(E, EF), color=c, lw=1.6, label=rf"$E_F-E_\mathrm{{ref}}$ = {EF:+.1f} eV  ($\eta$ = {EF / KT:+.1f})")
    ax.set_xlabel(r"$E-E_\mathrm{ref}$  [eV]")
    ax.set_ylabel("occupation $f(E)$")
    ax.set_title("Fermi-Dirac occupation, $k_BT$ = 25.9 meV")
    ax.legend(loc="upper right", fontsize=8)
    ax = axs[1]
    eta = np.linspace(-6, 8, 300)
    F1 = []
    for e in eta:
        x = np.linspace(0, max(e, 0) + 40, 4000)
        F1.append(np.trapezoid(x / (1 + np.exp(np.clip(x - e, -60, 60))), x))
    ax.semilogy(eta, F1, color=C_E, lw=1.8, label=r"Dirac (S1): $n/N_g=\mathcal{F}_1(\eta)$")
    ax.semilogy(eta, np.log1p(np.exp(eta)), color=C_ACC, lw=1.8, label=r"parabolic (S2): $n/N_c=\ln(1+e^\eta)$")
    ax.semilogy(eta, np.exp(eta), color=C_GRID, ls="--", lw=1.2, label=r"Boltzmann limit $e^\eta$")
    ax.axvline(0, color="#999", lw=0.8, ls=":")
    ax.text(-5.8, 2.0, "non-degenerate\n(Boltzmann)", fontsize=8.5, color="#555")
    ax.text(2.8, 0.03, "degenerate:\n" + r"$n\propto\eta^2$ (Dirac)" + "\n" + r"$n\propto\eta$ (parabolic)", fontsize=8.5,
            color="#555")
    ax.set_ylim(1e-3, 80)
    ax.set_xlabel(r"reduced Fermi level $\eta=(E_F-E_\mathrm{ref})/k_BT$")
    ax.set_ylabel(r"$n/N_\mathrm{ref}$")
    ax.set_title("Density vs reduced Fermi level")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return _save(fig, "fermi_window")


def energy_reference():
    fig, ax = plt.subplots(figsize=(11, 5.4))
    _clean(ax)
    ax.set_xlim(-0.2, 11.2)
    ax.set_ylim(-6.1, 0.95)
    ax.plot([-0.1, 11.0], [0, 0], color=C_TXT, lw=1.4)
    ax.text(11.0, 0.1, r"local vacuum level $E_\mathrm{vac}=\Phi_0-e\psi$", ha="right", fontsize=9.5)
    # metal
    ax.add_patch(Rectangle((0.2, -5.9), 1.8, 1.1, color=C_MET, alpha=0.6, lw=0))
    ax.plot([0.2, 2.0], [-4.8, -4.8], color=C_TXT, lw=1.6)
    ax.text(1.1, -5.35, "metal electrode", ha="center", va="center", fontsize=9)
    _dim(ax, (0.55, 0), (0.55, -4.8))
    ax.text(0.65, -2.4, r"$\Phi_m$", fontsize=11)
    ax.text(1.15, -4.7, r"$E_{F,m}=-eV$", ha="center", fontsize=8.5, va="bottom")
    # graphene
    xg = 4.0
    for sgn, c in ((1, C_E), (-1, C_H)):
        ax.plot([xg - 0.9, xg, xg + 0.9], [-4.5 + sgn * 0.6, -4.5, -4.5 + sgn * 0.6], color=c, lw=1.8)
    ax.plot([xg - 1.0, xg + 1.0], [-4.32, -4.32], color=C_ACC, lw=1.4, ls="--")
    ax.text(xg + 1.05, -4.32, "$E_F$", color=C_ACC, va="center", fontsize=9.5)
    ax.text(xg, -5.6, "graphene / QFSG\n" + r"$\chi=\Phi_0$ = 4.5 eV (Dirac point)", ha="center", fontsize=9)
    _dim(ax, (xg - 0.35, 0), (xg - 0.35, -4.5))
    ax.text(xg - 0.28, -2.4, r"$\Phi_0$", fontsize=11)
    _dim(ax, (xg + 0.6, -4.5), (xg + 0.6, -4.32))
    ax.text(xg + 0.68, -4.7, r"$\eta\,k_BT$", fontsize=9)
    # SEG
    xs, x0, x1 = 8.3, 7.0, 9.6
    Ec, Ev = -4.3, -4.9
    EFn, EFp = -4.36, -4.72
    ax.plot([x0, x1], [Ec, Ec], color=C_E, lw=2)
    ax.plot([x0, x1], [Ev, Ev], color=C_H, lw=2)
    ax.text(x1 + 0.05, Ec, "$E_C$", color=C_E, va="center")
    ax.text(x1 + 0.05, Ev, "$E_V$", color=C_H, va="center")
    ax.plot([x0, x1], [EFn, EFn], color=C_E, lw=1.2, ls="--")
    ax.plot([x0, x1], [EFp, EFp], color=C_H, lw=1.2, ls="--")
    ax.text(x0 - 0.08, EFn - 0.02, r"$E_{Fn}=-e\varphi_n$", color=C_E, ha="right", va="center", fontsize=9)
    ax.text(x0 - 0.08, EFp, r"$E_{Fp}=-e\varphi_p$", color=C_H, ha="right", va="center", fontsize=9)
    _dim(ax, (xs - 0.7, 0), (xs - 0.7, Ec))
    ax.text(xs - 0.6, -2.0, r"$\chi$ = 4.3 eV", fontsize=10)
    _dim(ax, (x1 - 0.25, Ec), (x1 - 0.25, Ev))
    ax.text(x1 - 0.2, -4.62, "$E_g$", fontsize=10)
    _dim(ax, (xs - 0.1, EFn), (xs - 0.1, Ec), color=C_E)
    ax.text(xs - 0.25, -4.24, r"$-\eta_n k_BT$", color=C_E, fontsize=9, va="bottom", ha="center")
    _dim(ax, (xs + 0.35, EFp), (xs + 0.35, Ev), color=C_H)
    ax.text(xs + 0.35, -4.95, r"$-\eta_p k_BT$", color=C_H, fontsize=9, va="top", ha="center")
    ax.text(xs, -5.75, "SEG (gapped sheet), out of equilibrium:\n" + r"$\varphi_n\neq\varphi_p$, both carriers non-degenerate",
            ha="center", fontsize=9)
    ax.text(5.5, 0.55, r"$\psi$ moves all levels of a sheet column rigidly by $-e\psi$; the applied voltage $V$ moves the "
            r"metal Fermi level by $-eV$", ha="center", fontsize=9, color="#444")
    return _save(fig, "energy_reference")


def puddles():
    rng = np.random.default_rng(3)
    x = np.linspace(0, 200, 800)
    ED = np.zeros_like(x)
    for _ in range(40):
        ED += rng.normal(0, 0.05) * np.exp(-((x - rng.uniform(0, 200)) / rng.uniform(6, 14)) ** 2)
    ED *= 0.068 / ED.std()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axs[0]
    ax.fill_between(x, ED, 0, where=ED > 0, color=C_H, alpha=0.4, lw=0, label="hole puddle ($E_D>E_F$)")
    ax.fill_between(x, ED, 0, where=ED < 0, color=C_E, alpha=0.4, lw=0, label="electron puddle ($E_D<E_F$)")
    ax.plot(x, ED, color=C_TXT, lw=1.4, label="local Dirac point $E_D(x)$")
    ax.axhline(0.0, color=C_ACC, ls="--", lw=1.2, label="Fermi level (gate at the CNP)")
    ax.set_xlabel("position $x$  [nm]")
    ax.set_ylabel("energy  [eV]")
    ax.set_title("Electron-hole puddles from charged impurities in the substrate")
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    ax.set_ylim(-0.3, 0.22)
    ax = axs[1]
    v = np.linspace(-0.3, 0.22, 300)
    pdf = np.exp(-0.5 * (v / 0.068) ** 2)
    ax.plot(pdf, v, color=C_TXT, lw=1.6)
    ax.fill_betweenx(v, 0, pdf, color=C_GRID, alpha=0.3)
    _dim(ax, (1.08, -0.068), (1.08, 0.068))
    ax.text(1.14, 0.0, r"$2\sigma_p$" + "\n68 meV for\n" + r"$n_0=5\times10^{11}$", fontsize=8.5, va="center")
    ax.set_xlabel("probability")
    ax.set_xticks([])
    ax.set_xlim(0, 1.9)
    ax.set_title("Gaussian of $E_D$ (model S1p)")
    ax.set_ylim(-0.3, 0.22)
    fig.tight_layout()
    return _save(fig, "puddles")


def quantum_capacitance():
    e, hb, vF = 1.602176634e-19, 1.054571817e-34, 1e6
    EF = np.linspace(-0.4, 0.4, 801)
    x = np.linspace(-1.5, 1.5, 6001)
    Dev = 2 * np.abs(x) * e ** 2 / (np.pi * hb ** 2 * vF ** 2)          # states / (eV m^2)
    cq = np.array([e * np.trapezoid(Dev / (4 * KT * np.cosh((x - m) / (2 * KT)) ** 2), x) for m in EF]) * 100
    s = 0.068
    xs = np.linspace(-4 * s, 4 * s, 81)
    w = np.exp(-0.5 * (xs / s) ** 2)
    w /= w.sum()
    cqp = np.array([np.sum(w * np.interp(m + xs, EF, cq)) for m in EF])
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    ax.plot(EF, cq, color=C_E, lw=1.8, label=rf"S1 clean: $C_{{q,\min}}$ = {cq.min():.2f} $\mu$F/cm$^2$")
    ax.plot(EF, cqp, color=C_H, lw=1.8, label=rf"S1p, $\sigma_p$ = 68 meV: $C_{{q,\min}}$ = {cqp.min():.2f}")
    ax.axhline(0.803, color=C_ACC, ls=":", lw=1.4)
    ax.text(0.0, 0.85, r"$C_\mathrm{ox}$ of HfO$_2$, EOT 4.3 nm", color=C_ACC, ha="center", fontsize=8.5)
    ax.set_xlabel(r"$E_F-E_D$  [eV]")
    ax.set_ylabel(r"$C_q$  [$\mu$F/cm$^2$]")
    ax.set_title("Quantum capacitance of graphene, 300 K")
    ax.legend(loc="upper center", fontsize=8)
    ax.set_xlim(-0.4, 0.4)
    ax.set_ylim(0, 6.5)
    ax = axs[1]
    _clean(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.3)

    def cap(yc, lab):
        for dy in (0.15, -0.15):
            ax.plot([4.3, 5.7], [yc + dy, yc + dy], color=C_TXT, lw=2.2)
        ax.text(6.0, yc, lab, va="center", fontsize=10)
    ax.plot([5, 5], [5.6, 4.15], color=C_TXT)
    cap(4.0, r"$C_\mathrm{ox}$ (gate stack)")
    ax.plot([5, 5], [3.85, 2.35], color=C_TXT)
    cap(2.2, r"$C_q$ (sheet DOS)")
    ax.plot([5, 5], [2.05, 0.7], color=C_TXT)
    ax.text(5, 5.7, "gate, $V_G$", ha="center", va="bottom")
    ax.text(5, 0.55, "sheet quasi-Fermi level", ha="center", va="top")
    ax.plot([4.5, 5.0], [3.1, 3.1], color=C_TXT)
    ax.text(4.4, 3.1, r"$\psi$ on $\Gamma$", ha="right", va="center", fontsize=9.5)
    ax.set_title(r"$C_{gg}=(1/C_\mathrm{ox}+1/C_q)^{-1}$")
    fig.tight_layout()
    return _save(fig, "quantum_capacitance")


def mobility_mechanisms():
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    _clean(ax)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(-3.2, 3.6)
    _metal(ax, 0, 2.5, 7.5, 0.9, "gate metal", fs=9)
    ax.add_patch(Rectangle((0, 0.04), 7.5, 2.46, color=C_OX, lw=0))
    ax.text(0.15, 2.3, r"HfO$_2$ gate oxide (polar, high-$\kappa$)", fontsize=8.5, va="top")
    ax.add_patch(Rectangle((0, -3.0), 7.5, 2.96, color=C_SUB, lw=0))
    ax.text(0.15, -2.85, r"SiO$_2$ substrate (polar)", fontsize=8.5)
    ax.plot([0, 7.5], [0, 0], color=C_SHEET, lw=3)
    ax.text(0.15, -0.28, r"graphene sheet $\Gamma$", color=C_SHEET, fontsize=8.5, va="top")
    ax.plot([3.0], [0], "o", color=C_E, ms=9, zorder=5)
    _arrow(ax, (3.1, 0.0), (4.0, 0.0), color=C_E, lw=1.6)
    ax.text(3.0, 0.22, "carrier", color=C_E, fontsize=8, ha="center")
    for xi in np.arange(0.5, 7.3, 0.8):
        ax.text(xi, 0.75, "+", color=C_H, fontsize=13, ha="center", va="center", weight="bold")
        ax.text(xi + 0.4, -0.8, "$-$", color=C_E, fontsize=13, ha="center", va="center")
    ax.plot([0, 7.5], [0.75, 0.75], color=C_H, lw=0.6, ls=":")
    ax.plot([0, 7.5], [-0.8, -0.8], color=C_E, lw=0.6, ls=":")
    _dim(ax, (6.65, 0.03), (6.65, 0.72))
    ax.text(6.75, 0.38, "$d_i$", fontsize=10)
    ax.text(0.15, 1.05, r"impurity plane $i$ (density $n_{\mathrm{imp},i}$)", color=C_H, fontsize=8.3)
    xx = np.linspace(1.2, 3.4, 200)
    ax.plot(xx, 1.65 + 0.1 * np.sin(14 * xx), color=C_ACC, lw=1.4)
    ax.text(3.6, 1.65, r"SO phonon field of HfO$_2$ (19, 53 meV)" + "\n" + r"coupling decays as $e^{-2k_Fd}$",
            color=C_ACC, fontsize=8.3, va="center")
    ax.plot(xx + 0.5, -1.8 + 0.1 * np.sin(14 * xx), color=C_ACC, lw=1.4)
    ax.text(4.1, -1.8, r"SO modes of SiO$_2$ (60, 147 meV)", color=C_ACC, fontsize=8.3, va="center")
    xx = np.linspace(4.6, 6.2, 200)
    ax.plot(xx, 0.07 * np.sin(28 * xx), color=C_LA, lw=1.1)
    ax.text(5.4, -0.3, "LA phonons", color=C_LA, fontsize=8.3, ha="center", va="top")
    # right: formula and legend
    xt = 7.9
    ax.text(xt, 3.35, r"$\dfrac{1}{\mu_0}=\dfrac{1}{\mu_\mathrm{LA}}+\sum_i\dfrac{1}{\mu_{\mathrm{imp},i}}"
            r"+\sum_j\dfrac{1}{\mu_{\mathrm{rp},j}}\;\left(+\dfrac{1}{\mu_B}\right)$", fontsize=12, va="top")
    rows = [(r"$\mu_\mathrm{LA}$", "intrinsic acoustic phonons of graphene", C_LA),
            (r"$\mu_{\mathrm{imp},i}$", "charged impurities of plane $i$ at\ndistance $d_i$ (screened Coulomb)", C_H),
            (r"$\mu_{\mathrm{rp},j}$", "remote SO phonons of polar\ndielectric $j$", C_ACC),
            (r"$\mu_B$", "ballistic limit of a segment of\nlength $L_{\\mathrm{seg}}$ (optional)", C_TXT)]
    y = 1.85
    for sym, txt, c in rows:
        ax.text(xt, y, sym, color=c, fontsize=12, va="top")
        ax.text(xt + 1.0, y, txt, fontsize=8.8, va="top")
        y -= 0.85
    ax.text(xt, y - 0.05, "then the high-field law:\n" + r"$\mu(F)=\mu_0\,/\,[1+(\mu_0F/v_\mathrm{sat}(n))^\beta]^{1/\beta}$",
            fontsize=9.5, va="top", color=C_E)
    return _save(fig, "mobility_mechanisms")


def matthiessen_sum():
    n = np.logspace(11, 13.3, 200)
    kF = np.sqrt(np.pi * n * 1e4)
    mu_la = 1.0 / (1.602e-19 * n * 1e4 * 30.0) * 1e4
    mu_imp = 2500 * np.ones_like(n)
    mu_so = 3e3 * np.exp(2 * kF * 0.3e-9)
    mu_tot = 1 / (1 / mu_la + 1 / mu_imp + 1 / mu_so)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.loglog(n, mu_la, color=C_LA, lw=1.4, label=r"LA phonons ($\rho_\mathrm{LA}$ = 30 $\Omega$)")
    ax.loglog(n, mu_imp, color=C_H, lw=1.4, label="charged impurities (held constant here)")
    ax.loglog(n, mu_so, color=C_ACC, lw=1.4, label=r"remote SO phonons (HfO$_2$, $d$ = 0.3 nm)")
    ax.loglog(n, mu_tot, color=C_TXT, lw=2.6, label=r"Matthiessen total $\mu_0$")
    ax.set_xlabel(r"carrier density $n$  [cm$^{-2}$]")
    ax.set_ylabel(r"mobility  [cm$^2$/Vs]")
    ax.set_ylim(3e2, 1e5)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Matthiessen's rule: the lowest mobility dominates\n(illustrative parameters)", fontsize=10)
    return _save(fig, "matthiessen_sum")


def velocity_saturation():
    F = np.logspace(3, 8, 400)
    mu0 = 0.12
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axs[0]
    for vs, c, lab in ((5.5e5, C_E, "low density"), (1.5e5, C_H, "high density")):
        for beta, ls in ((1, "-"), (2, "--")):
            v = mu0 * F / (1 + (mu0 * F / vs) ** beta) ** (1 / beta)
            ax.loglog(F * 1e-5, v * 1e2, color=c, ls=ls, lw=1.6, label=rf"{lab}, $\beta$ = {beta}")
        ax.axhline(vs * 1e2, color=c, lw=0.7, ls=":")
    ax.loglog(F * 1e-5, mu0 * F * 1e2, color=C_GRID, lw=1, ls="-.", label=r"ohmic $v=\mu_0F$")
    ax.text(0.02, 6.5e7, r"$v_\mathrm{sat}$ (low $n$)", color=C_E, fontsize=8.5)
    ax.text(0.02, 1.75e7, r"$v_\mathrm{sat}$ (high $n$)", color=C_H, fontsize=8.5)
    ax.set_ylim(1e4, 3e8)
    ax.set_xlabel(r"driving force $F=|\nabla\varphi|$  [kV/cm]")
    ax.set_ylabel("drift velocity  [cm/s]")
    ax.set_title("Caughey-Thomas law, $\\mu_0$ = 1200 cm$^2$/Vs")
    ax.legend(fontsize=7.5, loc="lower right")
    ax = axs[1]
    n = np.logspace(11, 13.5, 300) * 1e4
    hb, vF, e = 1.0546e-34, 1e6, 1.602e-19
    for Om, c in ((0.055, C_ACC), (0.147, C_E)):
        Omj = Om * e
        nt = np.sqrt(n ** 2 + (5e11 * 1e4) ** 2)
        vs = (2 / np.pi) * Omj / (hb * np.sqrt(np.pi * nt)) * np.sqrt(
            np.clip(1 - Omj ** 2 / (4 * np.pi * nt * hb ** 2 * vF ** 2), 0, 1))
        ax.loglog(n * 1e-4, np.minimum(0.55 * vF, vs) * 1e2, color=c, lw=1.8,
                  label=rf"$\hbar\Omega$ = {Om * 1e3:.0f} meV")
    ax.axhline(0.55 * vF * 1e2, color=C_GRID, ls=":", lw=1)
    ax.text(1.1e11, 0.55 * vF * 1e2 * 1.12, r"cap $\alpha v_F$", fontsize=8.5, color="#555")
    ax.set_ylim(4e6, 9e7)
    ax.set_xlabel(r"carrier density $n$  [cm$^{-2}$]")
    ax.set_ylabel(r"$v_\mathrm{sat}$  [cm/s]")
    ax.set_title(r"Dorgan $v_\mathrm{sat}(n)$ before calibration ($c$ = 1)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    return _save(fig, "velocity_saturation")


def contact_geometries():
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.1))
    titles = ["top contact (geometry: top)", "edge contact (geometry: edge)", "line contact (geometry: line)"]
    for k, (ax, t) in enumerate(zip(axs, titles)):
        _clean(ax)
        ax.set_xlim(0, 10)
        ax.set_ylim(-3.2, 3.6)
        ax.set_title(t, loc="left")
        ax.add_patch(Rectangle((0, -3.0), 10, 3.0, color=C_SUB, lw=0))
        ax.text(9.8, -2.85, "substrate", ha="right", fontsize=8.5)
        if k == 0:
            _metal(ax, 0.2, 0.05, 4.0, 1.9, "metal pad\n(Dirichlet $\\psi$ on\nwalls and top)")
            ax.plot([0.2, 10], [0, 0], color=C_SHEET, lw=3)
            _dim(ax, (0.2, -0.5), (4.2, -0.5))
            ax.text(2.2, -0.8, r"footprint $L_c$: distributed $\rho_c$", ha="center", fontsize=8.5, va="top")
            ax.plot([4.2], [0], "o", ms=10, mfc="white", mec=C_TXT, mew=1.8, zorder=6)
            ax.text(4.45, 0.4, "contact line:\nlumped $R_CW$", fontsize=8.5)
        elif k == 1:
            _metal(ax, 0.2, -0.6, 4.0, 2.8, "metal block\n(from the substrate\nsurface up)")
            ax.add_patch(Rectangle((4.2, 0.03), 5.8, 0.28, color=C_HBN, lw=0))
            ax.add_patch(Rectangle((4.2, -0.33), 5.8, 0.30, color=C_HBN, lw=0))
            ax.plot([4.2, 10], [0, 0], color=C_SHEET, lw=3)
            ax.plot([4.2], [0], "o", ms=10, mfc="white", mec=C_TXT, mew=1.8, zorder=6)
            ax.text(4.45, 0.65, "sheet ends on the metal wall:\nlumped $R_CW$ at the end vertex\n"
                    r"(1D edge contact, 100-150 $\Omega\,\mu$m)", fontsize=8.5)
            ax.text(7.1, -0.6, "hBN encapsulation", fontsize=8.5, ha="center", va="top")
        else:
            ax.plot([0.0, 10], [0, 0], color=C_SHEET, lw=3)
            ax.plot([0.0, 0.0], [-3.0, 3.4], color=C_TXT, lw=1.2, ls="--")
            ax.plot([0.0], [0], "o", ms=10, mfc="white", mec=C_TXT, mew=1.8, zorder=6, clip_on=False)
            ax.text(0.35, 0.5, "sheet ends at the lateral box wall:\n"
                    r"ideal ($\varphi_n=\varphi_p=V_c$) or lumped $R_CW$;" + "\nno metal is meshed (test devices)",
                    fontsize=8.5)
        ax.text(9.8, 0.12, r"$\Gamma$", color=C_SHEET, ha="right", va="bottom", fontsize=11)
    fig.text(0.01, -0.02, r"Sheet vertices that touch metal are never Dirichlet in $\psi$: the sheet couples to the metal "
             "only through the contact model (A-1603).  Open circle = contact vertex / contact line.",
             fontsize=9, color="#444")
    fig.tight_layout()
    return _save(fig, "contact_geometries")


def _resistor(ax, p, q, n=6, amp=0.12, color=C_TXT, lw=1.3):
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    t = d / np.hypot(*d)
    nrm = np.array([-t[1], t[0]])
    s = np.linspace(0.2, 0.8, 2 * n + 1)
    pts = [p, p + 0.2 * d] + [p + si * d + ((-1) ** i) * amp * nrm for i, si in enumerate(s[1:-1])] + [p + 0.8 * d, q]
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw)


def contact_circuits():
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 4.2), gridspec_kw={"width_ratios": [1, 1.55]})
    ax = axs[0]
    _clean(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.8, 3.3)
    ax.set_title("lumped line contact: one Robin term at the contact vertex", loc="left")
    xs = [1.0, 3.5, 6.0, 8.5]
    for a, b in zip(xs[:-1], xs[1:]):
        _resistor(ax, (a, 0), (b, 0), color=C_SHEET)
    for x in xs:
        ax.plot([x], [0], "o", color=C_SHEET, ms=6)
    ax.text(4.75, -0.5, r"sheet edges: SG fluxes ($R_\mathrm{sh}$)", color=C_SHEET, ha="center", fontsize=8.5)
    _resistor(ax, (1.0, 0), (1.0, 2.2))
    ax.text(1.3, 1.1, "$R_CW$", fontsize=11)
    _metal(ax, 0.2, 2.2, 1.6, 0.6)
    ax.text(2.0, 2.5, "metal at $V_c$", va="center", fontsize=9)
    ax.text(0.1, -1.1, r"$J=(\varphi_{F,k}-V_c)/(R_CW)$, split between electrons and holes" + "\n"
            r"in the ratio $n\mu_n : p\mu_p$ (conductance share)", fontsize=9, va="top")
    ax = axs[1]
    _clean(ax)
    ax.set_xlim(0, 15)
    ax.set_ylim(-2.4, 3.3)
    ax.set_title(r"distributed footprint (TLM): current crowds within $L_T=\sqrt{\rho_c/R_\mathrm{sh}}$", loc="left")
    _metal(ax, 0.5, 2.2, 8.5, 0.6, "metal pad at $V_c$", fs=9)
    xs = np.linspace(1.0, 8.5, 6)
    for a, b in zip(xs[:-1], xs[1:]):
        _resistor(ax, (a, 0), (b, 0), color=C_SHEET, n=4)
    _resistor(ax, (8.5, 0), (11.5, 0), color=C_SHEET, n=4)
    for x in xs:
        ax.plot([x], [0], "o", color=C_SHEET, ms=5)
        _resistor(ax, (x, 0), (x, 2.2), n=4, amp=0.1)
    ax.text(11.7, 0.0, "to the channel", color=C_SHEET, fontsize=9, va="center")
    ax.text(0.3, 1.1, r"$\rho_c/|\omega_k|$", fontsize=9.5, rotation=90, va="center")
    xx = np.linspace(1.0, 8.5, 200)
    j = np.cosh((xx - 1.0) / 1.6) / np.cosh(7.5 / 1.6)
    ax.fill_between(xx, -0.5, -0.5 - 1.5 * j, color=C_E, alpha=0.3, lw=0)
    ax.plot(xx, -0.5 - 1.5 * j, color=C_E, lw=1.4)
    ax.text(1.0, -0.75, r"contact current density $j_c(x)\propto\cosh(x/L_T)$", fontsize=8.8, color=C_E, va="top")
    ax.text(9.3, -1.5, r"$R_CW=\sqrt{\rho_cR_\mathrm{sh}}\,\coth(L_c/L_T)$", fontsize=11)
    ax.text(9.3, 2.5, "+ thin-gap Robin term in Poisson:\n" + r"$C_\mathrm{gap}=\varepsilon_0/0.3$ nm = 2.9 $\mu$F/cm$^2$",
            fontsize=9, va="center")
    fig.tight_layout()
    return _save(fig, "contact_circuits")


def metal_band_diagrams():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
    ax = axs[0]
    x = np.linspace(-60, 140, 600)
    dE = 0.25                                            # Dirac point above E_F under the metal: p-doping
    ED = np.where(x < 0, dE, dE * np.exp(-x / 18.0))
    _metal(ax, -60, 0.47, 60, 0.1, "metal on top")
    ax.plot(x, ED, color=C_TXT, lw=1.8, label="Dirac point $E_D(x)$")
    ax.axhline(0.0, color=C_ACC, ls="--", lw=1.3, label="Fermi level")
    for xc, ec in ((-30, dE), (95, 0.0)):
        c = np.linspace(-0.14, 0.14, 30)
        ax.plot(xc + c * 90, ec + np.abs(c), color=C_E, lw=1.0)
        ax.plot(xc + c * 90, ec - np.abs(c), color=C_H, lw=1.0)
        top = ec - np.abs(c)
        ax.fill_between(xc + c * 90, np.minimum(top, ec), np.maximum(top, 0), where=top > 0, color=C_H, alpha=0.35,
                        lw=0)
    ax.axvline(0, color=C_GRID, lw=0.8, ls=":")
    ax.text(-58, -0.36, "under the metal: $\\Phi_m>\\Phi_\\mathrm{Gr}$, electrons leave\n"
            "graphene -> p-doped (Dirac point above $E_F$)", fontsize=8.5)
    ax.text(25, 0.3, "transition (screening, a few nm)", fontsize=8.5)
    ax.set_xlabel("$x$  [nm]  (pad edge at 0)")
    ax.set_ylabel("electron energy  [eV]")
    ax.set_ylim(-0.42, 0.6)
    ax.set_title("metal / graphene: work-function doping")
    ax.legend(loc="lower right", fontsize=8)
    ax = axs[1]
    _clean(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(-5.0, 0.6)
    ax.plot([0, 10], [0, 0], color=C_TXT, lw=1.2)
    ax.text(9.9, 0.1, r"$E_\mathrm{vac}$", ha="right", fontsize=9.5)
    EFm, chi, Eg = -3.0, -2.2, 1.6                           # not to scale
    ax.add_patch(Rectangle((0.2, -4.6), 2.6, EFm + 4.6, color=C_MET, alpha=0.6, lw=0))
    ax.plot([0.2, 2.8], [EFm, EFm], color=C_TXT, lw=1.6)
    ax.text(1.5, -3.9, "metal", ha="center", va="center")
    _dim(ax, (0.6, 0), (0.6, EFm))
    ax.text(0.7, -1.5, r"$\Phi_m$", fontsize=11)
    xc = np.linspace(2.8, 9.6, 200)
    bend = (EFm - chi + 0.25) * 0.0 + 0.45 * np.exp(-(xc - 2.8) / 1.1)
    ax.plot(xc, chi + bend - 0.45, color=C_E, lw=2)
    ax.plot(xc, chi - Eg + bend - 0.45, color=C_H, lw=2)
    ax.plot([2.8, 9.6], [EFm, EFm], color=C_ACC, ls="--", lw=1.2)
    ax.text(9.7, EFm, "$E_F$", color=C_ACC, va="center")
    ax.text(9.7, chi - 0.45, "$E_C$", color=C_E, va="center")
    ax.text(9.7, chi - Eg - 0.45, "$E_V$", color=C_H, va="center")
    _dim(ax, (3.0, EFm), (3.0, chi), color=C_E)
    ax.text(3.15, -2.55, r"$\phi_{Bn}=\Phi_m-\chi$", color=C_E, fontsize=9.5)
    _dim(ax, (3.0, EFm), (3.0, chi - Eg), color=C_H)
    ax.text(3.15, -3.55, r"$\phi_{Bp}=E_g-\phi_{Bn}$", color=C_H, fontsize=9.5)
    ax.text(4.6, -1.0, "thermionic emission over the barrier:\n"
            r"$j=J_0\,[e^{\pm(V_c-\varphi)/U_T}-1]$,  $J_0\propto T^{3/2}e^{-\phi_B/k_BT}$" + "\n(lateral 2D law)",
            fontsize=9)
    ax.set_title("metal / gapped sheet (SEG): Schottky contact (not to scale)")
    fig.tight_layout()
    return _save(fig, "metal_band_diagrams")


def neutral_contact():
    x = np.linspace(0, 25, 400)
    p_far = 8.0e12
    p_pin = p_far * np.exp(np.log(2.4e11 / p_far) * np.exp(-x / 1.0))
    p_neu = p_far - (p_far - 5.9e12) * np.exp(-x / 1.6)
    fig, ax = plt.subplots(figsize=(7.8, 3.7))
    ax.semilogy(x, p_pin, color=C_H, lw=2, label=r"work_function: Phi0 (wall pins the sheet end near its Dirac point)")
    ax.semilogy(x, p_neu, color=C_E, lw=2, label="work_function: neutral (A-2107): no metal-induced bending")
    ax.axvspan(0, 5, color=C_GRID, alpha=0.18, lw=0)
    ax.text(2.5, 1.6e12, "$v_\\mathrm{sat}$-free\nstrip, 5 nm\n(A-2106)", ha="center", fontsize=8.5)
    ax.add_patch(Rectangle((-1.5, 1e11), 1.5, 2e13, facecolor=C_MET, edgecolor=C_MET_E, hatch="//"))
    ax.text(-0.75, 3e12, "metal", rotation=90, ha="center", va="center", fontsize=8.5)
    ax.set_xlim(-1.5, 25)
    ax.set_ylim(1e11, 2e13)
    ax.set_xlabel("distance from the metal wall  [nm]")
    ax.set_ylabel(r"hole density $p$  [cm$^{-2}$]")
    ax.set_title("D2 edge contact: holes next to the wall (shape schematic, end values of step 21)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, "neutral_contact")


def recombination_r1():
    x = np.linspace(0, 1, 400)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    E_D = 0.55 - 0.5 * (1 / (1 + np.exp(-(x - 0.5) / 0.08)))
    efp = 0.85 - 0.8 * x ** 1.8
    efn = 0.85 - 0.8 * x ** 0.55
    ax.plot(x, E_D, color=C_TXT, lw=1.6, label="Dirac point")
    ax.plot(x, efp, color=C_H, lw=1.8, ls="--", label="$E_{Fp}$ (holes injected by the source)")
    ax.plot(x, efn, color=C_E, lw=1.8, ls="--", label="$E_{Fn}$ (electrons injected by the drain)")
    ax.fill_between(x, efp, efn, color=C_GRID, alpha=0.25, lw=0)
    ax.text(0.47, 0.75, r"$E_{Fn}\neq E_{Fp}$: R1 pulls both" + "\n" + r"towards a common $\varphi^*$", fontsize=8.8,
            ha="center")
    ax.text(0.02, 0.88, "S", weight="bold")
    ax.text(0.97, 0.02, "D", weight="bold")
    ax.set_xlabel("position along the channel (source -> drain)")
    ax.set_ylabel("electron energy (arb.)")
    ax.set_yticks([])
    ax.set_title("ambipolar channel at large $V_{DS}$: two quasi-Fermi levels")
    ax.legend(loc="lower left", fontsize=8)
    ax = axs[1]
    _clean(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    for y, c, lab in ((7.5, C_E, r"$E_{Fn}$"), (2.5, C_H, r"$E_{Fp}$")):
        ax.plot([2, 8], [y, y], color=c, lw=2)
        ax.text(8.2, y, lab, color=c, va="center", fontsize=11)
    ax.plot([2, 8], [4.6, 4.6], color=C_ACC, lw=1.5, ls="--")
    ax.text(8.2, 4.6, r"$-e\varphi^*$", color=C_ACC, va="center", fontsize=11)
    _arrow(ax, (5, 7.3), (5, 4.9), color=C_E)
    _arrow(ax, (5, 2.7), (5, 4.3), color=C_H)
    ax.text(5.3, 6.1, r"$\tau_r$", fontsize=12)
    ax.text(5.0, 9.4, r"$\varphi^*$: common level with the same net charge $p-n$", ha="center", fontsize=9)
    ax.text(5.0, 0.6, r"$R=(p-p(\varphi^*))/\tau_r$,   $\tau_r\approx$ 1 ps", ha="center", fontsize=10)
    ax.set_title("R1 Fermi-level relaxation (one vertex)")
    fig.tight_layout()
    return _save(fig, "recombination_r1")


def heterojunction():
    """QFSG / SEG / QFSG at flat band: E_F = 0, QFSG Dirac point 0.26 eV above E_F (p = 5e12)."""
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ED, Ec, Ev = 0.26, 0.46, -0.14
    xa, xb = 3.5, 7.0
    for xc in (1.7, 8.8):
        c = np.linspace(-1.1, 1.1, 40)
        ax.plot(xc + c, ED + 0.42 * np.abs(c), color=C_E, lw=1.4)
        ax.plot(xc + c, ED - 0.42 * np.abs(c), color=C_H, lw=1.4)
        cc = c[np.abs(c) <= 0.62]
        ax.fill_between(xc + cc, np.maximum(ED - 0.42 * np.abs(cc), 0), ED - 0.42 * np.abs(cc),
                        where=ED - 0.42 * np.abs(cc) > 0, color=C_H, alpha=0.35, lw=0)
    ax.plot([0, xa], [ED, ED], color=C_GRID, lw=0.8, ls=":")
    ax.plot([xb, 10.5], [ED, ED], color=C_GRID, lw=0.8, ls=":")
    ax.text(0.05, ED + 0.015, "Dirac point", fontsize=8, color="#555")
    ax.plot([xa, xb], [Ec, Ec], color=C_E, lw=2.4)
    ax.plot([xa, xb], [Ev, Ev], color=C_H, lw=2.4)
    for xx in (xa, xb):
        ax.plot([xx, xx], [-0.55, 0.85], color=C_GRID, lw=0.7, ls="--")
    ax.axhline(0, color=C_ACC, ls="--", lw=1.2)
    ax.text(10.45, 0.015, "$E_F$", color=C_ACC, ha="right", va="bottom", fontsize=10)
    ax.text((xa + xb) / 2, Ec + 0.03, "$E_C$ (SEG)", color=C_E, ha="center")
    ax.text((xa + xb) / 2, Ev - 0.03, "$E_V$ (SEG)", color=C_H, ha="center", va="top")
    _dim(ax, (xa + 0.25, ED), (xa + 0.25, Ec))
    ax.text(xa + 0.35, (ED + Ec) / 2, r"$\Delta E_C$ = 0.20 eV", va="center", fontsize=8.8)
    _dim(ax, (xa + 1.75, ED), (xa + 1.75, Ev))
    ax.text(xa + 1.85, 0.12, r"$\Delta E_V$ = 0.40 eV", va="center", fontsize=8.8)
    _dim(ax, (xb + 0.2, 0), (xb + 0.2, Ev), color=C_H)
    ax.text(xb + 0.3, -0.36, "hole barrier\n" + r"$\Delta E_V-|E_F|\approx$ 0.14 eV", color=C_H, fontsize=8.5,
            ha="left", va="center")
    ax.add_patch(FancyArrowPatch((2.5, -0.02), (4.6, -0.02), connectionstyle="arc3,rad=0.45", arrowstyle="-|>",
                                 mutation_scale=11, color=C_H, lw=1.5))
    ax.text(1.2, -0.42, "TE: holes are emitted over\nthe barrier (down in electron energy)", color=C_H, fontsize=8.5)
    ax.text(5.5, 0.66, "TFE adds tunnelling through the barrier tip when the\nlocal field bends the band edge (WKB, "
            r"$F_\mathrm{loc}$ over 5 nm)", fontsize=8.5, ha="center", color="#444")
    ax.text(1.7, 0.78, "QFSG access\n" + r"($p\approx5\times10^{12}$ cm$^{-2}$)", ha="center", fontsize=8.8)
    ax.text((xa + xb) / 2, -0.5, "SEG channel, $E_g$ = 0.6 eV", ha="center", fontsize=8.8)
    ax.text(8.8, 0.78, "QFSG access", ha="center", fontsize=8.8)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-0.55, 0.92)
    ax.set_xticks([])
    ax.set_ylabel("electron energy  [eV]")
    ax.set_title("Abrupt in-plane QFSG / SEG / QFSG junctions of D3 (flat band, schematic)", loc="left")
    return _save(fig, "heterojunction")


def charge_sheets():
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.1), gridspec_kw={"width_ratios": [1.2, 0.9, 1.1]})
    ax = axs[0]
    _clean(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(-2.4, 3.6)
    ax.add_patch(Rectangle((0, -2.3), 10, 1.9, color=C_HBN, lw=0))
    ax.text(9.8, -2.15, r"hBN / SiO$_2$", ha="right", fontsize=8.5)
    ax.add_patch(Rectangle((0, -0.35), 10, 2.0, color=C_WSE, lw=0))
    ax.text(9.8, 0.55, r"WSe$_2$ spacer, 2 nm", ha="right", fontsize=8.5)
    ax.plot([0, 10], [-0.4, -0.4], color=C_SHEET, lw=3)
    ax.text(9.8, -0.6, r"graphene ($\Gamma$)", color=C_SHEET, ha="right", fontsize=8.5, va="top")
    ax.plot([0, 10], [1.7, 1.7], color=C_TOS, lw=3)
    ax.text(9.8, 1.85, "TOS layer (offset charge sheet)", color=C_TOS, ha="right", fontsize=8.5)
    for xi in np.arange(0.5, 6.0, 0.9):
        ax.text(xi, 2.15, "$-$", color=C_E, fontsize=13, ha="center", va="center")
        ax.text(xi + 0.45, -0.95, "+", color=C_H, fontsize=12, ha="center", va="center", weight="bold")
    _arrow(ax, (7.0, -0.3), (7.0, 1.6), color=C_E, lw=1.4)
    ax.text(7.15, 0.2, "e$^-$", color=C_E, fontsize=10)
    ax.text(0.1, 3.05, "TOS: Gaussian acceptor band with a high work function\n"
            r"takes electrons -> holes $\sim10^{13}$ cm$^{-2}$ in the access", fontsize=8.5, va="center")
    ax.set_title("D2: TOS modulation doping", loc="left")
    ax = axs[1]
    E = np.linspace(-0.3, 0.3, 400)
    D = np.exp(-0.5 * (E / 0.1) ** 2)
    ax.fill_betweenx(E[E > 0], 0, D[E > 0], color=C_E, alpha=0.4, lw=0, label="acceptor-like ($-$ when filled)")
    ax.fill_betweenx(E[E <= 0], 0, D[E <= 0], color=C_H, alpha=0.4, lw=0, label="donor-like (+ when empty)")
    ax.plot(D, E, color=C_TXT, lw=1.4)
    ax.axhline(0.3, color=C_E, lw=2)
    ax.axhline(-0.3, color=C_H, lw=2)
    ax.axhline(0, color=C_GRID, ls=":", lw=1)
    ax.text(1.03, 0.0, "CNL\n(midgap)", fontsize=8.5, va="center")
    ax.text(1.03, 0.285, "$E_C$", color=C_E, va="top")
    ax.text(1.03, -0.285, "$E_V$", color=C_H, va="bottom")
    ax.set_xlim(0, 1.5)
    ax.set_ylim(-0.42, 0.32)
    ax.set_xticks([])
    ax.set_xlabel(r"$D_{it}(E)$ (gaussian_midgap)")
    ax.set_ylabel("$E-$ midgap  [eV]")
    ax.set_title("D3: amphoteric interface traps", loc="left")
    ax.legend(loc="lower center", fontsize=7.5, ncol=1, bbox_to_anchor=(0.5, -0.02))
    ax = axs[2]
    _clean(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(-2.4, 3.6)
    ax.add_patch(Rectangle((0, -2.3), 10, 2.2, color=C_SIC, lw=0))
    ax.text(9.8, -2.15, "4H-SiC (hexagonal, polar)", ha="right", fontsize=8.5)
    ax.plot([0, 10], [0, 0], color=C_SHEET, lw=3)
    ax.text(9.8, 0.75, r"QFSG ($\Gamma$)", color=C_SHEET, ha="right", fontsize=8.5)
    for xi in np.arange(0.4, 9.9, 0.9):
        ax.text(xi, -0.45, "$-$", color=C_E, fontsize=13, ha="center", va="center")
        ax.text(xi + 0.45, 0.35, "+", color=C_H, fontsize=11, ha="center", va="center", weight="bold")
    ax.text(0.1, 2.3, "spontaneous polarization of SiC acts as a fixed sheet\n"
            r"charge $\sigma_\mathrm{pol}$ on $\Gamma$; the runner calibrates it to the" + "\n"
            "target hole density with a 1D stack (A-2002)", fontsize=8.5, va="center")
    ax.set_title("D3: polarization doping (fixed charge)", loc="left")
    fig.tight_layout()
    return _save(fig, "charge_sheets")


def mixed_dimensional():
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    _clean(ax)
    nx, ny = 11, 5
    X, Y = np.meshgrid(np.linspace(0, 10, nx), np.linspace(-2, 2, ny))
    for j in range(ny - 1):
        for i in range(nx - 1):
            p = [(X[j, i], Y[j, i]), (X[j, i + 1], Y[j, i + 1]), (X[j + 1, i + 1], Y[j + 1, i + 1]), (X[j + 1, i], Y[j + 1, i])]
            ax.add_patch(Polygon(p, closed=True, facecolor=C_OX if Y[j, i] >= 0 else C_SUB, edgecolor="none"))
            ax.plot([p[0][0], p[2][0]], [p[0][1], p[2][1]], color="#8899aa", lw=0.5)
    for j in range(ny):
        ax.plot(X[j], Y[j], color="#8899aa", lw=0.5)
    for i in range(nx):
        ax.plot(X[:, i], Y[:, i], color="#8899aa", lw=0.5)
    _metal(ax, 2, 2.0, 6, 0.4, r"gate electrode: $\psi=V_G+(\Phi_0-\Phi_m)/e$")
    ax.plot(X[2], Y[2], color=C_SHEET, lw=3.2, zorder=4)
    ax.plot(X[2], Y[2], "o", color=C_SHEET, ms=6, zorder=5)
    k, l = 4, 5
    ax.add_patch(Rectangle((X[2, k] - 0.5, -0.13), 1.0, 0.26, facecolor="none", edgecolor=C_E, lw=1.8, zorder=6))
    ax.text(X[2, k], -0.4, r"dual cell $\omega_k$" + "\n(between edge midpoints)", color=C_E, ha="center", va="top",
            fontsize=8.8, bbox=dict(facecolor=C_SUB, edgecolor="none", pad=0.5))
    _arrow(ax, (X[2, k] + 0.15, 0.28), (X[2, l] - 0.15, 0.28), color=C_ACC, lw=1.8)
    ax.text(X[2, k] + 0.5, 0.4, r"SG flux $F_{kl}$", color=C_ACC, ha="center", fontsize=8.8,
            bbox=dict(facecolor=C_OX, edgecolor="none", pad=0.5))
    ax.text(10.2, 0.0, r"$\Gamma$: unknowns $\psi,\varphi_n,\varphi_p$" + "\n(sheet vertices are bulk vertices)",
            va="center", fontsize=9.5, color=C_SHEET)
    ax.text(10.2, 1.2, r"$\Omega$ (gate oxide): $\psi$ only, P1 FEM", va="center", fontsize=9.5)
    ax.text(10.2, -1.2, r"$\Omega$ (substrate): $\psi$ only", va="center", fontsize=9.5)
    ax.text(10.2, -2.0, "back plane: Dirichlet or Neumann", va="center", fontsize=9.5)
    ax.text(0.0, 2.75, r"jump condition on $\Gamma$:  $[\varepsilon\nabla\psi\cdot\nu]_\Gamma=-\sigma_\Gamma"
            r"=-e(p-n)-\sigma_\mathrm{sheets}$", fontsize=10.5)
    ax.set_xlim(-0.2, 15.2)
    ax.set_ylim(-2.2, 3.05)
    return _save(fig, "mixed_dimensional")


def development_timeline():
    phases = [
        ("Core numerics", "#e3eefa", [("0", "skeleton,\nunits, MPI"), ("1", "statistics"), ("2", "Bernoulli,\nSG kernel"),
                                     ("3", "sheet\nresistor"), ("4", "Poisson,\nMOS cap"), ("5", "coupled\nGFET")]),
        ("Physics", "#fdf0dc", [("6", "recombi-\nnation"), ("7", "mobility"), ("8", "probe,\nD1-CAL"),
                                ("9", "contacts,\nsheets"), ("10", "hetero-\njunctions"), ("11", "curved\nsheets")]),
        ("Solvers, 3D", "#e6f4ea", [("12", "linear\nsolvers"), ("13", "3D/2D\npath")]),
        ("Workflow", "#f1e6f7", [("14", "geometry\n(gmsh)"), ("15", "meshing"), ("16", "decks,\nrunner"),
                                 ("17", "metrics,\nexport")]),
        ("Benchmarks", "#fde4e4", [("19", "D1 Meric\nGFET"), ("20", "D2 and\nD3"), ("21", "curvature,\n3D, report")]),
    ]
    fig, ax = plt.subplots(figsize=(15, 2.8))
    _clean(ax)
    x = 0.0
    W, G = 1.08, 0.08
    for name, col, steps in phases:
        x0 = x
        for num, lab in steps:
            ax.add_patch(FancyBboxPatch((x, 0.25), W, 1.25, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        facecolor=col, edgecolor="#8899aa", lw=0.8))
            ax.text(x + W / 2, 1.22, num, ha="center", va="center", fontsize=10, weight="bold")
            ax.text(x + W / 2, 0.68, lab, ha="center", va="center", fontsize=7.2)
            x += W + G
        ax.plot([x0, x - G], [1.68, 1.68], color="#555", lw=1.2)
        ax.text((x0 + x - G) / 2, 1.76, name, ha="center", va="bottom", fontsize=9.5, weight="bold")
        x += 0.22
    ax.text(0, 0.1, "Gate G1 after step 13: all core verification problems pass.  Step 18 (optional extensions) "
            "was skipped by owner decision.", fontsize=8.5, color="#444", va="top")
    ax.set_xlim(-0.05, x)
    ax.set_ylim(-0.2, 2.1)
    return _save(fig, "development_timeline")


def library_map():
    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    _clean(ax)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.4)

    def box(x, y, w, h, title, libs, col):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", facecolor=col,
                                    edgecolor="#8899aa", lw=0.9))
        ax.text(x + 0.12, y + h - 0.15, title, fontsize=9.5, weight="bold", va="top")
        ax.text(x + 0.12, y + h - 0.55, libs, fontsize=8.5, va="top", color="#333", linespacing=1.4)
    box(0.1, 4.3, 3.9, 1.9, "Workflow: geometry, mesh (M1, M2)",
        "gmsh (OpenCASCADE CAD, meshing)\nmeshio (XDMF mesh files)\nh5py (HDF5 heavy data)", "#f1e6f7")
    box(4.3, 4.3, 3.9, 1.9, "Workflow: decks, runner, metrics",
        "pydantic (deck schema C-1)\nPyYAML (decks, materials)\nh5py (results.h5), matplotlib", "#f1e6f7")
    box(8.5, 4.3, 3.9, 1.9, "Parallel runs",
        "mpi4py (task farm over variants)\nimpi-rt (Intel MPI runtime, mpiexec)", "#fde4e4")
    box(0.1, 2.1, 3.9, 1.9, "Solver core (M3, M5, M6)",
        "numpy (arrays)\nscipy.sparse (CSR assembly)\nnumba (JIT edge / vertex kernels)", "#e3eefa")
    box(4.3, 2.1, 3.9, 1.9, "Linear solvers (M7)",
        "scipy SuperLU (default direct)\npypardiso + MKL (PARDISO)\npyamg (AMG in FGMRES fieldsplit)\nthreadpoolctl",
        "#e6f4ea")
    box(8.5, 2.1, 3.9, 1.9, "Physics models (M4)",
        "scipy.special (dilogarithm, expit, erf)\nnumpy Gauss quadratures\nsympy (generated derivatives, build time)",
        "#fdf0dc")
    box(0.1, 0.1, 6.0, 1.7, "Verification and reports",
        "pytest, pytest-xdist (regression suite)\nmpmath (50-digit references)\nmatplotlib (report figures)",
        "#f4f6f9")
    box(6.4, 0.1, 6.0, 1.7, "Runtime and viewers",
        "CPython 3.13 (Windows 11 venv)\nParaView / VTK: optional viewer for exported VTU / XDMF", "#f4f6f9")
    return _save(fig, "library_map")


def device_stacks():
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))
    specs = [("D1: zero-gap GFET (Meric 2008)", "top"), ("D2: TOS / WSe$_2$ modulation-doped GFET", "edge"),
             ("D3: SEG-FET on SiC", "top")]
    for k, (ax, (title, ctype)) in enumerate(zip(axs, specs)):
        _clean(ax)
        ax.set_xlim(0, 10)
        ax.set_ylim(-2.4, 2.4)
        ax.set_title(title, loc="left", fontsize=10)
        if k == 0:
            ax.add_patch(Rectangle((0, -2.3), 10, 2.3, color=C_SUB, lw=0))
            ax.text(9.8, -2.15, r"SiO$_2$ 300 nm on Si back gate", ha="right", fontsize=8)
            glab = "HfO$_2$\n(EOT 4.3 nm)"
        elif k == 1:
            ax.add_patch(Rectangle((0, -2.3), 10, 1.6, color=C_SUB, lw=0))
            ax.add_patch(Rectangle((0, -0.7), 10, 0.7, color=C_HBN, lw=0))
            ax.text(9.5, -2.15, r"SiO$_2$", ha="right", fontsize=8)
            ax.text(9.5, -0.55, "hBN", ha="right", fontsize=8)
            glab = r"HfO$_2$ on" + "\n" + r"WSe$_2$"
        else:
            ax.add_patch(Rectangle((0, -2.3), 10, 2.3, color=C_SIC, lw=0))
            ax.text(9.8, -2.15, "4H-SiC", ha="right", fontsize=8)
            glab = "Al$_2$O$_3$"
        ax.add_patch(Rectangle((3.4, 0.03), 3.2, 0.8, color=C_OX, lw=0))
        ax.text(5.0, 0.43, glab, ha="center", va="center", fontsize=7.5)
        _metal(ax, 3.4, 0.83, 3.2, 0.6, "gate", fs=8)
        if k == 2:
            ax.plot([0.3, 3.4], [0, 0], color="#ff7f0e", lw=3)
            ax.plot([6.6, 9.7], [0, 0], color="#ff7f0e", lw=3)
            ax.plot([3.4, 6.6], [0, 0], color=C_SHEET, lw=3)
            ax.text(1.8, -0.3, "QFSG access", fontsize=8, ha="center", color="#b85c00", va="top")
            ax.text(5.0, -0.3, "SEG channel", fontsize=8, ha="center", color=C_SHEET, va="top")
        else:
            ax.plot([0.3, 9.7], [0, 0], color=C_SHEET, lw=3)
            ax.text(5.0, -0.25, "graphene", fontsize=8, ha="center", color=C_SHEET, va="top")
        if k == 1:
            for x0 in (1.0, 6.6):
                ax.add_patch(Rectangle((x0, 0.03), 2.4, 0.22, color=C_WSE, lw=0))
                ax.plot([x0, x0 + 2.4], [0.27, 0.27], color=C_TOS, lw=2)
            ax.text(2.2, 0.45, "TOS", color=C_TOS, fontsize=8, ha="center")
            ax.text(7.8, 0.45, "TOS", color=C_TOS, fontsize=8, ha="center")
        if ctype == "top":
            for x0, lab in ((0.3, "S"), (7.6, "D")):
                _metal(ax, x0, 0.03, 2.1, 0.7)
                ax.text(x0 + 1.05, 0.95, lab, ha="center", weight="bold")
        else:
            for x0, lab in ((0.0, "S"), (9.7, "D")):
                _metal(ax, x0, -0.7, 0.3, 1.9)
                ax.text(x0 + 0.15, 1.35, lab, ha="center", weight="bold")
    fig.text(0.01, -0.01, "Schematic, not to scale.  Exact gmsh geometries: step-14 figures on the Workflow page.",
             fontsize=8.5, color="#444")
    fig.tight_layout()
    return _save(fig, "device_stacks")


ALL = [dos_models, fermi_window, energy_reference, puddles, quantum_capacitance, mobility_mechanisms, matthiessen_sum,
       velocity_saturation, contact_geometries, contact_circuits, metal_band_diagrams, neutral_contact,
       recombination_r1, heterojunction, charge_sheets, mixed_dimensional, development_timeline, library_map,
       device_stacks]


def build() -> list[Path]:
    return [f() for f in ALL]


if __name__ == "__main__":
    for p in build():
        print("wrote", p.relative_to(OUT.parent.parent))
