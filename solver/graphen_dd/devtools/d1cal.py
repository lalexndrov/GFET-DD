"""D1-CAL: reproduction of Meric et al., Nat. Nanotechnol. 3, 654 (2008) (TDD 9.1, 13.2 step 8).

Python-dict parameter set (decks follow in the workflow phase), the drift-diffusion device builder (full device with
1 um access regions, or channel only with lumped series resistances), a closed-form charge-sheet reference with the
same physics (single Fermi level, Caughey-Thomas beta = 1 with v_sat(n), series resistances; Meric's model class),
and the digitised Fig. 4a data.

Electrostatics (D1-CAL): 285 nm SiO2 back gate at V_bg = -40 V; HfO2 15 nm with eps_eff = C_e t/eps0 (C_e = 762 nF/cm^2);
a uniform fixed sheet charge sigma_f = -C_back V0_back puts the ungated Dirac point at V_bg = V0_back = 2.7 V, and the gate
work function puts the top-gate Dirac point at V_gs-top = V0_top = 1.45 V for V_bg = 0 (TDD 9.1).  The p-channel is driven
with the source grounded and the drain at -V_sd; I_d > 0 is the current from source to drain.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from graphen_dd.constants import EPS0, PHI0_EV, Q_E
from graphen_dd.core.assembler import CoupledAssembler
from graphen_dd.core.poisson import Electrode, stiffness
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.devtools.cases import Structure, graphene
from graphen_dd.meshmodel.builtin import Layer, RegionOverride, layered_mesh_2d
from graphen_dd.meshmodel.orientation import cell_permittivity
from graphen_dd.meshmodel.probe import EnvironmentProbe, scattering_environment
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.physics.contacts import EdgeContact
from graphen_dd.physics.materials import dielectric
from graphen_dd.physics.mobility import SplitEdgeMobility
from graphen_dd.physics.recombination import FermiLevelRelaxation
from graphen_dd.physics.split_mobility import ScatteringEnvironment, SheetTransport, saturation_velocity

DATA_DIR = Path(__file__).resolve().parents[2] / "tests" / "data" / "meric2008"
VGS_FIG4A = (0.0, -1.5, -1.9, -3.0)          # bottom to top (caption of Fig. 4a)

D1CAL = {
    "L_g_nm": 1000.0, "L_acc_nm": 1000.0, "W_m": 2.1e-6, "t_sub_nm": 285.0, "t_ox_nm": 15.0, "C_e_nF_cm2": 762.0,
    "t_air_nm": 60.0, "V_back": -40.0, "V0_top": 1.45, "V0_back": 2.7, "n0_cm2": 5e11,
    "mu_ch_cm2": 550.0, "R_s_ohm": 700.0, "R_CW_ohm_um": 500.0, "vsat_prefactor": 1.0, "omega_rule": "weighted",
    "alpha": 0.55, "beta": 1.0, "tau_r_s": 1e-12, "dV0": 0.0, "h_x_nm": 20.0,
    "access_saturation": "none",      # 'none' (linear R_s, Meric's convention, A-0803) | 'dorgan' (uncalibrated)
}

# calibrated values (closed form fitted to Fig. 4a within the paper ranges, step 8 report; mu at the paper's 550)
D1CAL_FIT = {"mu_ch_cm2": 550.0, "vsat_prefactor": 0.2634, "R_s_ohm": 780.4, "dV0": 0.1958}


# --- electrostatic constants -----------------------------------------------------------------------------------
def capacitances(p: dict) -> tuple[float, float]:
    """(C_e, C_back) [F/m^2]."""
    return p["C_e_nF_cm2"] * 1e-5, 3.9 * EPS0 / (p["t_sub_nm"] * 1e-9)


def sigma_fixed(p: dict) -> float:
    """Uniform fixed sheet charge [C/m^2] placing the ungated Dirac point at V_bg = V0_back."""
    return -capacitances(p)[1] * p["V0_back"]


def gate_offset(p: dict) -> float:
    """(Phi0 - Phi_m)/e [V] of the gate: top-gate Dirac point at V0_top (+ dV0) for V_bg = 0."""
    Ce, _ = capacitances(p)
    return -sigma_fixed(p) / Ce - (p["V0_top"] + p["dV0"])


def eps_ox_eff(p: dict) -> float:
    return p["C_e_nF_cm2"] * 1e-5 * p["t_ox_nm"] * 1e-9 / EPS0


# --- 1D sheet balance (shared by the closed form and the access-density estimate) -----------------------------------
def _sheet_densities(psi, phi, T=300.0):
    """(n, p, C_q/e^2 kT-free derivative) [m^-2] of S1p graphene at potential psi and quasi-Fermi phi [V]."""
    st = graphene("S1p").stats
    from graphen_dd.constants import K_B
    UT = K_B * T / Q_E
    en, ep = (psi - phi) / UT, (phi - psi) / UT
    n = st.n.N_ref * st.n.F(en)
    pp = st.p.N_ref * st.p.F(ep)
    dn = st.n.N_ref * st.n.dF(en) / UT
    dp = st.p.N_ref * st.p.dF(ep) / UT
    return n, pp, dn + dp


def solve_psi(Vg_eff, V_b, phi, p: dict, gated: bool = True, psi0=None):
    """Sheet potential from C_e (Vg_eff - psi) + C_b (V_b - psi) + sigma_f + e (p - n) = 0 (vectorised over phi)."""
    Ce, Cb = capacitances(p)
    if not gated:
        Ce = 0.0
    sf = sigma_fixed(p)
    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    lo, hi = np.full_like(phi, -6.0), np.full_like(phi, 6.0)
    x = np.clip(phi if psi0 is None else np.asarray(psi0, dtype=float).ravel(), lo, hi)
    for _ in range(200):
        n, pp, cq = _sheet_densities(x, phi)
        f = Ce * (Vg_eff - x) + Cb * (V_b - x) + sf + Q_E * (pp - n)
        df = -Ce - Cb - Q_E * cq
        hi = np.where(f < 0, x, hi)
        lo = np.where(f > 0, x, lo)
        xn = x - f / df
        bad = ~((xn > lo) & (xn < hi))
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        if np.max(np.abs(xn - x)) < 1e-13:
            x = xn
            break
        x = xn
    return x


def access_density(p: dict) -> float:
    """Hole density of the ungated access regions at V_bg [m^-2]."""
    psi = solve_psi(0.0, p["V_back"], 0.0, p, gated=False)
    n, pp, _ = _sheet_densities(psi, 0.0)
    return float((n + pp)[0])


def access_mobility(p: dict) -> float:
    """Access mobility [cm^2/Vs] giving R_s = R_acc + R_C at V_bg (R_C W fixed at R_CW_ohm_um)."""
    R_C = p["R_CW_ohm_um"] * 1e-6 / p["W_m"]
    R_acc = p["R_s_ohm"] - R_C
    if R_acc <= 0:
        raise ValueError("R_s smaller than the contact resistance")
    sheet = R_acc * p["W_m"] / (p["L_acc_nm"] * 1e-9)
    return 1.0 / (sheet * Q_E * access_density(p)) * 1e4


# --- mobility parameters ---------------------------------------------------------------------------------------------
def transport(p: dict, mu_cm2: float, region: str = "channel") -> SheetTransport:
    """Constant mu0 with Caughey-Thomas saturation; the access regions are linear (vsat -> inf) or use the
    uncalibrated Dorgan form, see p['access_saturation']."""
    kw = dict(rho_LA=None, mu_int=mu_cm2 * 1e-4, n0=p["n0_cm2"] * 1e4, alpha=p["alpha"], beta=p["beta"],
              vsat_prefactor=p["vsat_prefactor"], omega_rule=p["omega_rule"])
    if region == "access":
        if p["access_saturation"] == "none":
            kw["vsat_const"] = 1e30
        else:
            kw["vsat_prefactor"] = 1.0
    return SheetTransport.from_database("graphene", **kw)


def gate_environment() -> ScatteringEnvironment:
    """SO modes of the D1 gate stack (SiO2 below, amorphous HfO2 above, d = 0); no low-field remote scattering."""
    env = ScatteringEnvironment.from_stack("HfO2", "SiO2", [], [("SiO2", 0.0), ("HfO2", 0.0)])
    env.rp_mu0, env.rp_distance = np.empty(0), np.empty(0)
    return env


# --- drift-diffusion device -------------------------------------------------------------------------------------------
def build(p: dict, configuration: str = "full", scaling: Scaling = Scaling()) -> Structure:
    """configuration 'full' (1 um access regions, lumped R_C at the sheet ends) or 'channel' (sheet under the gate
    only, gate overlapping by 100 nm, lumped R_s at the sheet ends)."""
    Lg, La, h = p["L_g_nm"], p["L_acc_nm"], p["h_x_nm"]
    t_ox, t_air = p["t_ox_nm"], p["t_air_nm"]
    if configuration == "full":
        Ltot, g0, g1, sheet_range = 2 * La + Lg, La, La + Lg, None
    else:
        Ltot, g0, g1 = Lg + 200.0, 0.0, Lg + 200.0
        sheet_range = (100.0 - 1e-9, 100.0 + Lg + 1e-9)
    x = np.linspace(0.0, Ltot, int(round(Ltot / h)) + 1)
    layers = [Layer("substrate", "SiO2", p["t_sub_nm"], 24, 30.0), Layer("oxide", "HfO2", t_ox, 6),
              Layer("air", "vacuum", t_air, 6, 3.0)]
    mesh = layered_mesh_2d(x, layers, gamma_below=0, sheet_x_range=sheet_range,
                           overrides=[RegionOverride("gate", "metal", (g0 - 1e-9, g1 + 1e-9), (t_ox, t_ox + 0.5 * t_air))])
    hf = dielectric("HfO2")
    eps = cell_permittivity(mesh, {"HfO2": replace(hf, eps_normal=eps_ox_eff(p), eps_inplane=eps_ox_eff(p))})
    K = stiffness(mesh, eps)
    channel = (mesh.X[:, 0] > g0 - 1e-6) & (mesh.X[:, 0] < g1 + 1e-6)
    order = mesh.interface_polyline("gamma")
    mat_v = np.where(channel[order], 1, 0) if configuration == "full" else np.ones(order.size, dtype=int)
    g = SheetGraph.from_mesh_interface(mesh, mat_v=mat_v)
    gate_v = mesh.vertices_of_regions("gate")
    electrodes = {"G": gate_v, "B": mesh.vertices_of_boundary("bottom")}
    probe = EnvironmentProbe(mesh, electrodes, 10.0)
    envs = [scattering_environment(r, include_impurities=False, remote_phonon_mobility=False)
            for r in probe.probe_edges(g)]
    mu_acc = access_mobility(p) if configuration == "full" else p["mu_ch_cm2"]
    mob = SplitEdgeMobility(g, [transport(p, mu_acc, "access"), transport(p, p["mu_ch_cm2"])], envs, scaling)
    mat = graphene("S1p", p["n0_cm2"])
    R_CW = (p["R_CW_ohm_um"] * 1e-6) if configuration == "full" else p["R_s_ohm"] * p["W_m"]
    N = g.n_vertices
    sh = SheetDD(g, [mat, mat], mob, [EdgeContact("S", (0,), "lumped", R_CW), EdgeContact("D", (N - 1,), "lumped", R_CW)],
                 scaling, recombination=FermiLevelRelaxation(p["tau_r_s"] / scaling.t0))
    Phi0 = PHI0_EV * Q_E
    el = [Electrode("B", tuple(electrodes["B"]), Phi0), Electrode("G", tuple(gate_v), Phi0 - Q_E * gate_offset(p))]
    asm = CoupledAssembler(K, sh, el, {"G": 0.0, "B": p["V_back"] / scaling.U_T, "S": 0.0, "D": 0.0},
                           sigma_fixed=sigma_fixed(p) / scaling.sigma0, scaling=scaling)
    st = Structure(mesh, sh, asm, eps, scaling)
    st.probe = probe
    st.edge_envs = envs
    return st


def dd_output_curve(p: dict, Vgs: float, Vsd, configuration: str = "full") -> np.ndarray:
    """I_d [mA] at the given V_sd values (drain at -V_sd) for one top-gate voltage."""
    from graphen_dd.core.assembler import EquilibriumPoisson
    from graphen_dd.nonlinear.continuation import ramp
    from graphen_dd.nonlinear.newton import newton_solve
    from graphen_dd.post.currents import terminal_quantities

    s = build(p, configuration)
    a = s.asm
    eq = EquilibriumPoisson(a, 0.0)
    r = newton_solve(eq, eq.initial_guess())
    if not r.converged:
        raise RuntimeError("D1-CAL equilibrium did not converge")
    psi = r.u
    u = ramp(a, eq.full_state(psi), {"G": Vgs}).u
    out = []
    for v in Vsd:
        u = ramp(a, u, {"D": -float(v)}).u
        out.append(-terminal_quantities(a, u, p["W_m"])["current"]["D"] * 1e3)
    return np.array(out)


# --- closed-form charge-sheet model (Meric's model class with this solver's physics) --------------------------------
def closed_form_current(p: dict, Vgs: float, Vsd: float, n_gauss: int = 48) -> float:
    """I_d [mA] of the single-Fermi-level charge-sheet model with Caughey-Thomas (beta = 1) velocity saturation,
    v_sat(n) of the D1 gate environment and lumped series resistances R_s at source and drain:

        I = W e mu int n_tot dphi / (L + mu int dphi / v_sat(n_tot)),   phi from V_D + I R_s to -I R_s.
    """
    if Vsd <= 0.0:
        return 0.0
    Ce, Cb = capacitances(p)
    Vg_eff = Vgs + gate_offset(p)
    mu = p["mu_ch_cm2"] * 1e-4
    L, W, Rs = p["L_g_nm"] * 1e-9, p["W_m"], p["R_s_ohm"]
    tr, env = transport(p, p["mu_ch_cm2"]), gate_environment()
    xg, wg = np.polynomial.legendre.leggauss(n_gauss)

    def model(I):
        a, b = -Vsd + I * Rs, -I * Rs                    # drain-side and source-side quasi-Fermi potentials
        if b <= a:
            return 0.0
        phi = 0.5 * (b - a) * xg + 0.5 * (a + b)
        w = 0.5 * (b - a) * wg
        psi = solve_psi(Vg_eff, p["V_back"], phi, p)
        n, pp, _ = _sheet_densities(psi, phi)
        ntot = n + pp
        vs = saturation_velocity(ntot, tr, env)[0]
        return W * Q_E * mu * np.dot(w, ntot) / (L + mu * np.dot(w, 1.0 / vs))

    from scipy.optimize import brentq
    Imax = Vsd / (2 * Rs)
    f = lambda I: model(I) - I
    if f(Imax * (1 - 1e-12)) > 0:
        return Imax * 1e3
    return brentq(f, 0.0, Imax * (1 - 1e-12), xtol=1e-15, rtol=1e-12) * 1e3


# --- data ---------------------------------------------------------------------------------------------------------------
def load_fig4a(kind: str = "data") -> dict[float, tuple[np.ndarray, np.ndarray]]:
    """{V_gs-top: (V_sd [V], I_d [mA])} of Fig. 4a ('data' or 'model'), V_gs assigned bottom-to-top at V_sd = 0.5 V."""
    rows = {}
    with open(DATA_DIR / f"fig4a_{kind}.csv", encoding="utf-8") as fh:
        for r in csv.reader(line for line in fh if not line.startswith("#")):
            if r[0] == "curve_id":
                continue
            rows.setdefault(int(r[0]), []).append((float(r[1]), float(r[2])))
    curves = []
    for k, v in rows.items():
        a = np.array(sorted(v))
        curves.append((float(np.interp(0.5, a[:, 0], a[:, 1])), a[:, 0], a[:, 1]))
    curves.sort(key=lambda c: c[0])
    return {vg: (c[1], c[2]) for vg, c in zip(VGS_FIG4A, curves)}


def closed_form_curve(p: dict, Vgs: float, Vsd, n_gauss: int = 48, iters: int = 60) -> np.ndarray:
    """Vectorised closed_form_current over V_sd (bisection on I for all points at once); I_d in mA."""
    Vsd = np.atleast_1d(np.asarray(Vsd, dtype=float))
    out = np.zeros_like(Vsd)
    pos = Vsd > 0
    if not np.any(pos):
        return out
    V = Vsd[pos]
    Vg_eff = Vgs + gate_offset(p)
    mu = p["mu_ch_cm2"] * 1e-4
    L, W, Rs = p["L_g_nm"] * 1e-9, p["W_m"], p["R_s_ohm"]
    tr, env = transport(p, p["mu_ch_cm2"]), gate_environment()
    xg, wg = np.polynomial.legendre.leggauss(n_gauss)

    warm = {}

    def model(I):
        a, b = -V + I * Rs, -I * Rs
        span = np.maximum(b - a, 0.0)
        phi = 0.5 * span[:, None] * xg[None, :] + (0.5 * (a + b))[:, None]
        w = 0.5 * span[:, None] * wg[None, :]
        psi = solve_psi(Vg_eff, p["V_back"], phi.ravel(), p, psi0=warm.get("psi")).reshape(phi.shape)
        warm["psi"] = psi
        n, pp, _ = _sheet_densities(psi, phi)
        ntot = n + pp
        vs = saturation_velocity(ntot.ravel(), tr, env)[0].reshape(ntot.shape)
        return W * Q_E * mu * np.sum(w * ntot, axis=1) / (L + mu * np.sum(w / vs, axis=1))

    # vectorised Illinois (modified regula falsi) on f(I) = model(I) - I, f(0) > 0 > f(V / 2 R_s)
    a, b = np.zeros_like(V), V / (2 * Rs) * (1 - 1e-12)
    fa, fb = model(a) - a, model(b) - b
    side = np.zeros_like(V)
    c = a
    for _ in range(iters):
        c = (a * fb - b * fa) / (fb - fa)
        fc = model(c) - c
        if np.max(np.abs(fc) / np.maximum(c, 1e-30)) < 1e-11:
            break
        left = np.sign(fc) == np.sign(fa)
        a, fa = np.where(left, c, a), np.where(left, fc, fa)
        b, fb = np.where(left, b, c), np.where(left, fb, fc)
        fb = np.where(left & (side == 1), 0.5 * fb, fb)
        fa = np.where(~left & (side == -1), 0.5 * fa, fa)
        side = np.where(left, 1, -1)
    out[pos] = c * 1e3
    return out
