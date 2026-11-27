"""Split 2D/3D mobility and saturation-velocity model as pure functions.

All quantities SI (densities m^-2, distances m, mobilities m^2/(V s), velocities m/s, fields V/m).  For one carrier
with sheet density n (array) in a fixed scattering environment:

    1/mu0 = e n rho_LA                              (intrinsic LA phonons, graphene / QFSG)
          + 1/mu_int                                 (constant intrinsic limit: SEG 5500, QFSG SiC term)
          + sum_i I(k_F d_i, r_s) / [mu_A,i (kappa/kappa_ref)^2 I(0, r_s,ref)]      (charged impurities)
          + sum_i 1 / [mu_rp0,i exp(2 k_F d_i)]     (remote SO phonons)
          + h k_F / (4 e L)                          (ballistic, optional)
    mu   = mu0 / [1 + (mu0 F / v_sat)^beta]^(1/beta),     F = sqrt(F_drive^2 + F_min^2)
    v_sat = min{alpha v_F, (2/pi) Omega_eff / sqrt(pi n~) sqrt(1 - Omega_eff^2/(4 pi n~ v_F^2)) / (N_OP + 1)}
                                                     (Dorgan form, default)
    v_sat = min{alpha v_F, max{v_F (hbar Omega / E_F - b), v_min}},  E_F = hbar v_F sqrt(pi n~)
                                                     (Meric form: rigidly shifted Fermi disc, one phonon energy)

with n~ = sqrt(n^2 + n0^2) (disorder floor, also used in k_F so that all n-derivatives stay finite at n = 0;
ASSUMPTION A-0703), k_F = sqrt(pi n~) for graphene and sqrt(2 pi n~) for a parabolic band (g_v = 1).  Omega_eff
is the coupling-weighted SO-mode energy (rule 'weighted': 1/Omega^2 = sum w_i Omega_i^-2 / sum w_i,
w_i = g_i exp(-2 k_F d_i); rule 'min_energy') or a constant v_sat (SEG).  Every function returns analytic
derivatives w.r.t. n (and F); the closed-form pieces come from SymPy-generated code (physics/codegen).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from graphen_dd.constants import H_PLANCK, HBAR, K_B, Q_E
from graphen_dd.physics.angular_integral import get_table
from graphen_dd.physics.codegen.mobility_generated import (caughey_thomas, dorgan_vsat_energy,
                                                           inv_mu_ballistic, remote_factor)
from graphen_dd.physics.materials import dielectric, load_database

CM2 = 1e-4          # cm^2 -> m^2 (mobilities) ; densities: cm^-2 * 1e4 -> m^-2


# ---------------------------------------------------------------------------------------------------------
@dataclass
class ScatteringEnvironment:
    """Environment of a sheet edge/vertex as delivered by the normal-distance probe (step 8)."""

    kappa_env: float                                        # (kappa_above + kappa_below) / 2
    imp_density: np.ndarray = field(default_factory=lambda: np.empty(0))   # m^-2 per impurity plane
    imp_distance: np.ndarray = field(default_factory=lambda: np.empty(0))  # m
    rp_mu0: np.ndarray = field(default_factory=lambda: np.empty(0))        # m^2/(V s) per polar dielectric
    rp_distance: np.ndarray = field(default_factory=lambda: np.empty(0))   # m
    so_energy: np.ndarray = field(default_factory=lambda: np.empty(0))     # J per SO mode
    so_weight: np.ndarray = field(default_factory=lambda: np.empty(0))     # relative coupling g_i
    so_distance: np.ndarray = field(default_factory=lambda: np.empty(0))   # m
    label: str = ""

    @staticmethod
    def kappa_of(name: str) -> float:
        """Screening permittivity of a dielectric: sqrt(eps_normal eps_inplane)."""
        d = dielectric(name)
        return math.sqrt(d.eps_normal * d.eps_inplane)

    @classmethod
    def from_stack(cls, above: str, below: str, impurity_planes=(), polar=(), label: str = "",
                   phases: dict | None = None) -> "ScatteringEnvironment":
        """Build from dielectric names and lists of (impurity-plane name or density [cm^-2], distance [nm]) and
        (polar dielectric name, distance [nm]) using materials.yaml (manual construction; the probe automates it)."""
        db = load_database()
        dens, dist = [], []
        for plane, d_nm in impurity_planes:
            nimp = db["impurity_planes"][plane]["density_cm2"] if isinstance(plane, str) else float(plane)
            dens.append(nimp * 1e4)
            dist.append(d_nm * 1e-9)
        mu0, rpd, en, wt, sod = [], [], [], [], []
        for name, d_nm in polar:
            rp = db["remote_phonons"][name]
            mu0.append(rp["mu_rp0_cm2"] * CM2)
            rpd.append(d_nm * 1e-9)
            modes = rp["so_modes_meV"]
            if isinstance(modes, dict):
                modes = modes[(phases or {}).get(name, rp.get("default_phase"))]
            g = so_coupling(rp["eps0"], rp["eps_inf"])
            for m in modes:
                en.append(m * 1e-3 * Q_E)
                wt.append(g * m)
                sod.append(d_nm * 1e-9)
        kappa = 0.5 * (cls.kappa_of(above) + cls.kappa_of(below))
        a = np.asarray
        return cls(kappa, a(dens, float), a(dist, float), a(mu0, float), a(rpd, float), a(en, float), a(wt, float),
                   a(sod, float), label)


def so_coupling(eps0: float, eps_inf: float, eps_env: float = 1.0) -> float:
    """Froehlich coupling factor of an SO mode per unit energy (Konar 2010 Eq. 8): 1/(eps_inf+1) - 1/(eps0+1)."""
    return 1.0 / (eps_inf + eps_env) - 1.0 / (eps0 + eps_env)


@dataclass
class SheetTransport:
    """Sheet-material transport parameters (materials.yaml 'sheet_transport')."""

    band: str = "dirac"                 # 'dirac' (graphene, QFSG) or 'parabolic' (SEG)
    rho_LA: float | None = 30.0         # ohm (None: no LA term)
    mu_int: float | None = None         # m^2/(V s) constant intrinsic limit
    mu_imp_ref: float | None = None     # m^2/(V s) at n_imp = 1e12 cm^-2 (parabolic band)
    v_F: float = 1.0e6
    n0: float = 5.0e15                  # m^-2 density floor n~ = sqrt(n^2 + n0^2)
    alpha: float = 0.55                 # v_sat cap alpha v_F
    beta: float = 1.0
    vsat_const: float | None = None     # m/s, overrides the Dorgan form
    vsat_prefactor: float = 1.0         # calibration factor on the Dorgan form (D1-CAL) or the Meric form
    vsat_model: str = "dorgan"          # 'dorgan' | 'meric' (DEV-011); ignored when vsat_const is set
    vsat_hw: float = 54e-3 * Q_E        # J, phonon energy hbar Omega of the Meric form
    vsat_offset: float = 0.0            # offset b of the Meric form, in units of v_F
    L_ballistic: float | None = None    # m, None = off
    omega_rule: str = "weighted"        # 'weighted' | 'min_energy'
    T: float = 300.0
    kappa_ref: float = 2.45
    rs_coefficient: float = 2.19
    adam_prefactor: float = 20.0

    @classmethod
    def from_database(cls, name: str, **overrides) -> "SheetTransport":
        db = load_database()["sheet_transport"]
        p = db[name]
        scr = db["screening"]
        kw = dict(kappa_ref=scr["kappa_ref"], rs_coefficient=scr["rs_coefficient"],
                  adam_prefactor=scr["adam_prefactor"])
        if name == "SEG":
            kw.update(band="parabolic", rho_LA=None, mu_int=p["mu_int_cm2"] * CM2, mu_imp_ref=p["mu_imp_ref_cm2"] * CM2,
                      vsat_const=p["vsat_const_cm_s"] * 1e-2, beta=float(p["vsat_beta"]))
        else:
            kw.update(band="dirac", rho_LA=p["rho_LA_ohm"], v_F=p["v_F"], alpha=p["vsat_alpha"],
                      beta=float(p["vsat_beta"]), mu_int=p["mu_int_cm2"] * CM2 if "mu_int_cm2" in p else None)
            if "vsat_meric_hw_meV" in p:
                kw["vsat_hw"] = p["vsat_meric_hw_meV"] * 1e-3 * Q_E
        kw.update(overrides)
        return cls(**kw)


# ---------------------------------------------------------------------------------------------------------
def _ntilde(n, n0):
    n = np.asarray(n, dtype=float)
    nt = np.sqrt(n * n + n0 * n0)
    return nt, n / nt


def _kF_scale(band: str) -> float:
    """k_F = sqrt(c pi n~): c = 1 (Dirac, g_s g_v = 4), 2 (parabolic, g_v = 1)."""
    return 1.0 if band == "dirac" else 2.0


def low_field_mobility(n, sheet: SheetTransport, env: ScatteringEnvironment):
    """(mu0, dmu0/dn, parts) where parts maps mechanism -> 1/mu contribution (arrays, (V s)/m^2)."""
    n = np.asarray(n, dtype=float)
    nt, dnt = _ntilde(n, sheet.n0)
    c = _kF_scale(sheet.band)
    kF = np.sqrt(c * math.pi * nt)
    dkF = 0.5 * kF / nt * dnt                       # d k_F / d n
    inv = np.zeros_like(n)
    dinv = np.zeros_like(n)
    parts = {}
    if sheet.rho_LA is not None:
        parts["LA"] = Q_E * n * sheet.rho_LA
        inv += parts["LA"]
        dinv += Q_E * sheet.rho_LA
    if sheet.mu_int is not None:
        parts["intrinsic"] = np.full_like(n, 1.0 / sheet.mu_int)
        inv += parts["intrinsic"]
    if env.imp_density.size:
        rs = sheet.rs_coefficient / env.kappa_env
        chiral = sheet.band == "dirac"
        tab = get_table(rs, chiral)
        if chiral:
            tab_ref = get_table(sheet.rs_coefficient / sheet.kappa_ref, True)
            scale_env = (env.kappa_env / sheet.kappa_ref) ** 2 * tab_ref.I0
        else:
            scale_env = tab.I0                     # mu_imp_ref is the d = 0 value in this environment
        for k, (nimp, d) in enumerate(zip(env.imp_density, env.imp_distance)):
            if chiral:
                muA = sheet.adam_prefactor * Q_E / (H_PLANCK * nimp)
            else:
                muA = sheet.mu_imp_ref * (1e16 / nimp)
            I, dI = tab.eval(kF * d)
            parts[f"imp{k}"] = I / (muA * scale_env)
            inv += parts[f"imp{k}"]
            dinv += dI * d * dkF / (muA * scale_env)
    for k, (mu_r, d) in enumerate(zip(env.rp_mu0, env.rp_distance)):
        f, df = remote_factor(c * nt, d)            # exp(2 k_F d), k_F = sqrt(pi (c n~))
        parts[f"rp{k}"] = 1.0 / (mu_r * f)
        inv += parts[f"rp{k}"]
        dinv += -df * c * dnt / (mu_r * f * f)
    if sheet.L_ballistic is not None:
        ib, dib = inv_mu_ballistic(c * nt, sheet.L_ballistic, Q_E, H_PLANCK)
        parts["ballistic"] = ib
        inv += ib
        dinv += dib * c * dnt
    mu0 = 1.0 / inv
    return mu0, -dinv * mu0 * mu0, parts


def omega_eff(n, sheet: SheetTransport, env: ScatteringEnvironment):
    """Effective SO-phonon energy [J] and d/dn (rules 'weighted' / 'min_energy')."""
    n = np.asarray(n, dtype=float)
    if env.so_energy.size == 0:
        raise ValueError("no SO modes within reach: use vsat_const")
    if sheet.omega_rule == "min_energy":
        return np.full_like(n, float(np.min(env.so_energy))), np.zeros_like(n)
    nt, dnt = _ntilde(n, sheet.n0)
    c = _kF_scale(sheet.band)
    kF = np.sqrt(c * math.pi * nt)
    dkF = 0.5 * kF / nt * dnt
    w = env.so_weight[None, :] * np.exp(-2.0 * np.outer(kF, env.so_distance))
    dw = w * (-2.0 * env.so_distance[None, :]) * dkF[:, None]
    inv2 = env.so_energy ** -2.0
    S1, S0 = w @ inv2, w.sum(axis=1)
    dS1, dS0 = dw @ inv2, dw.sum(axis=1)
    q = S1 / S0                                     # 1/Omega^2
    dq = (dS1 * S0 - S1 * dS0) / S0 ** 2
    Om = q ** -0.5
    return Om, -0.5 * q ** -1.5 * dq


MERIC_VMIN_FRACTION = 0.01      # v_min / v_F of the Meric form with an offset b > 0


def meric_vsat(n, sheet: SheetTransport):
    """Meric form v_sat = c v_F (hbar Omega / E_F - b), capped at alpha v_F: (v_sat, dv_sat/dn, hbar Omega [J]).

    Meric et al., Nat. Nanotechnol. 3, 654 (2008), supplementary information: once a carrier reaches the phonon
    threshold it emits at once, so the Fermi disc shifts rigidly by delta k = Omega / v_F.  The current of the shifted
    disc, e v_F k_F delta k / pi, over e n with n = k_F^2 / pi gives v_sat = v_F hbar Omega / E_F.  The paper's fit to
    the extracted v_sat(1/E_F) gives hbar Omega = 54 meV; b is an optional offset of that straight line.  No Bose
    factor and no low-density correction (the paper states the form is not valid near the Dirac point).
    """
    if sheet.band != "dirac":
        raise ValueError("the Meric v_sat form needs a Dirac band")
    n = np.asarray(n, dtype=float)
    nt, dnt = _ntilde(n, sheet.n0)
    # ASSUMPTION: A-2203 E_F of the Meric form uses the floored density n~ = sqrt(n^2 + n0^2) of the split model
    EF = HBAR * sheet.v_F * np.sqrt(math.pi * nt)
    c, hw, vF = sheet.vsat_prefactor, sheet.vsat_hw, sheet.v_F
    v = c * vF * (hw / EF - sheet.vsat_offset)
    dv = -c * vF * hw / (2.0 * EF * nt) * dnt                 # dE_F/dn~ = E_F / (2 n~)
    # ASSUMPTION: A-2204 with an offset b > 0 the Meric form turns negative at high density; it is floored at 0.01 v_F
    vmin = c * MERIC_VMIN_FRACTION * vF
    low = v < vmin
    v, dv = np.where(low, vmin, v), np.where(low, 0.0, dv)
    cap = sheet.alpha * vF
    capped = v > cap
    return np.where(capped, cap, v), np.where(capped, 0.0, dv), np.full_like(n, hw)


def saturation_velocity(n, sheet: SheetTransport, env: ScatteringEnvironment):
    """(v_sat, dv_sat/dn, Omega_eff [J])."""
    n = np.asarray(n, dtype=float)
    if sheet.vsat_const is not None:
        return np.full_like(n, sheet.vsat_const), np.zeros_like(n), np.full_like(n, np.nan)
    if sheet.vsat_model == "meric":
        return meric_vsat(n, sheet)
    if sheet.vsat_model != "dorgan":
        raise ValueError(f"unknown v_sat model '{sheet.vsat_model}'")
    Om, dOm = omega_eff(n, sheet, env)
    nt, dnt = _ntilde(n, sheet.n0)
    v, dv_dnt, dv_dOm = dorgan_vsat_energy(nt, Om, sheet.v_F, HBAR, K_B * sheet.T)
    v = sheet.vsat_prefactor * v
    dv = sheet.vsat_prefactor * (dv_dnt * dnt + dv_dOm * dOm)
    cap = sheet.alpha * sheet.v_F
    capped = v > cap
    return np.where(capped, cap, v), np.where(capped, 0.0, dv), Om


def field_mobility(n, F, sheet: SheetTransport, env: ScatteringEnvironment):
    """(mu, dmu/dn, dmu/dF, details) with the Caughey-Thomas high-field law; F must be > 0 (regularised)."""
    mu0, dmu0, parts = low_field_mobility(n, sheet, env)
    vs, dvs, Om = saturation_velocity(n, sheet, env)
    mu, dmu_dmu0, dmu_dF, dmu_dvs = caughey_thomas(mu0, np.asarray(F, dtype=float), vs, sheet.beta)
    return mu, dmu_dmu0 * dmu0 + dmu_dvs * dvs, dmu_dF, {"mu0": mu0, "vsat": vs, "Omega": Om, "parts": parts}


# ---------------------------------------------------------------------------------------------------------
def mean_free_path(n, mu, band: str = "dirac"):
    """l = hbar k_F mu / e [m]."""
    return HBAR * np.sqrt(_kF_scale(band) * math.pi * np.asarray(n, dtype=float)) * mu / Q_E


def ballistic_factor(l, L):
    """mu_eff / mu = 1 / (1 + pi l / (2 L))."""
    return 1.0 / (1.0 + math.pi * np.asarray(l) / (2.0 * L))
