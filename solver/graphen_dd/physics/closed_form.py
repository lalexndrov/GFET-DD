"""Closed-form reference expressions (TDD Appendix A).

These scalar formulas are used as verification references and for quick estimates.  They are
not used inside the assembly kernels.  All inputs and outputs are SI unless stated otherwise.
"""

from __future__ import annotations

import math

from graphen_dd.constants import EPS0, HBAR, K_B, M_E, Q_E, T_DEFAULT, V_F_GRAPHENE


# --- Dirac cone (clean graphene, g_s = g_v = 2) ----------------------------------------
def dirac_Ng(T: float = T_DEFAULT, v_F: float = V_F_GRAPHENE) -> float:
    """Effective sheet density N_g = (2/pi) (k_B T / (hbar v_F))^2 [m^-2].

    With n = N_g * F_1(eta) for the clean Dirac cone (TDD 4.4, model S1).
    """
    return (2.0 / math.pi) * (K_B * T / (HBAR * v_F)) ** 2


def dirac_ni_clean(T: float = T_DEFAULT, v_F: float = V_F_GRAPHENE) -> float:
    """Intrinsic density per carrier of clean graphene n_i = N_g * pi^2 / 12 [m^-2]."""
    return dirac_Ng(T, v_F) * math.pi ** 2 / 12.0


def dirac_cq_min(T: float = T_DEFAULT, v_F: float = V_F_GRAPHENE) -> float:
    """Minimum quantum capacitance at the Dirac point, 4 e^2 k_B T ln2 / (pi hbar^2 v_F^2) [F/m^2]."""
    return 4.0 * Q_E ** 2 * K_B * T * math.log(2.0) / (math.pi * HBAR ** 2 * v_F ** 2)


def dirac_EF_T0(n: float, v_F: float = V_F_GRAPHENE) -> float:
    """Fermi energy at T = 0 for sheet density n [m^-2]: E_F = hbar v_F sqrt(pi n) [J]."""
    return HBAR * v_F * math.sqrt(math.pi * n)


def dirac_cq_T0(n: float, v_F: float = V_F_GRAPHENE) -> float:
    """Quantum capacitance at T = 0: C_q = 2 e^2 E_F / (pi (hbar v_F)^2) [F/m^2]."""
    return 2.0 * Q_E ** 2 * dirac_EF_T0(n, v_F) / (math.pi * (HBAR * v_F) ** 2)


# --- 2D parabolic band (g_s = 2) -------------------------------------------------------
def parabolic_dos(m_eff: float, g_v: int = 1) -> float:
    """Sheet DOS of a 2D parabolic band, g_v m* / (pi hbar^2) [J^-1 m^-2]; m_eff in units of m_0."""
    return g_v * m_eff * M_E / (math.pi * HBAR ** 2)


def parabolic_Nc(m_eff: float, g_v: int = 1, T: float = T_DEFAULT) -> float:
    """Effective band-edge density N_c = DOS * k_B T [m^-2] (n = N_c ln(1 + e^eta))."""
    return parabolic_dos(m_eff, g_v) * K_B * T


def parabolic_ni(m_eff_e: float, m_eff_h: float, E_g: float, g_v: int = 1, T: float = T_DEFAULT) -> float:
    """Boltzmann intrinsic density sqrt(N_c N_v) exp(-E_g / (2 k_B T)) [m^-2]; E_g in J."""
    Nc = parabolic_Nc(m_eff_e, g_v, T)
    Nv = parabolic_Nc(m_eff_h, g_v, T)
    return math.sqrt(Nc * Nv) * math.exp(-E_g / (2.0 * K_B * T))


# --- gate electrostatics ---------------------------------------------------------------
def cox_from_eot(eot: float) -> float:
    """Oxide capacitance per area for an equivalent oxide thickness eot [m] (eps_SiO2 = 3.9) [F/m^2]."""
    return 3.9 * EPS0 / eot


def eot_from_layer(t: float, eps_r: float) -> float:
    """Equivalent oxide thickness of one dielectric layer, t * 3.9 / eps_r [m]."""
    return t * 3.9 / eps_r


def layer_capacitance(t: float, eps_r: float) -> float:
    """Parallel-plate capacitance per area eps0 eps_r / t [F/m^2]."""
    return EPS0 * eps_r / t


def ideal_subthreshold_swing(T: float = T_DEFAULT) -> float:
    """Ideal subthreshold swing ln(10) k_B T / e [V/decade]."""
    return math.log(10.0) * K_B * T / Q_E


def sheet_resistance(n: float, mu: float) -> float:
    """Sheet resistance 1 / (e n mu) [ohm/sq] for density n [m^-2] and mobility mu [m^2/(V s)]."""
    return 1.0 / (Q_E * n * mu)
