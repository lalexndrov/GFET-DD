"""Fundamental physical constants (SI, CODATA 2018).

Only constants live here; closed-form physics expressions built from them are in
``graphen_dd.physics.closed_form``.  All values are in SI units.
"""

from __future__ import annotations

import math

# --- exact SI defining constants (CODATA 2018) -----------------------------------------
Q_E: float = 1.602176634e-19          # elementary charge [C]
K_B: float = 1.380649e-23             # Boltzmann constant [J/K]
H_PLANCK: float = 6.62607015e-34      # Planck constant [J s]
HBAR: float = H_PLANCK / (2.0 * math.pi)  # reduced Planck constant [J s]

# --- measured constants (CODATA 2018) -------------------------------------------------
EPS0: float = 8.8541878128e-12        # vacuum permittivity [F/m]
M_E: float = 9.1093837015e-31         # electron rest mass [kg]

# --- derived convenience constants ----------------------------------------------------
K_B_EV: float = K_B / Q_E             # Boltzmann constant [eV/K]
HBAR_EV: float = HBAR / Q_E           # reduced Planck constant [eV s]

# --- project-wide defaults (TDD 4.1, 3.10.1) ------------------------------------------
T_DEFAULT: float = 300.0              # global lattice temperature [K]; the solver is isothermal
PHI0_EV: float = 4.5                  # global reference work function Phi_0 [eV] (= chi_graphene)
V_F_GRAPHENE: float = 1.0e6           # graphene Fermi velocity [m/s]


def thermal_energy(T: float = T_DEFAULT) -> float:
    """Thermal energy k_B T [J]."""
    return K_B * T


def thermal_voltage(T: float = T_DEFAULT) -> float:
    """Thermal voltage U_T = k_B T / e [V]."""
    return K_B * T / Q_E
