"""Contact specifications on Gamma (TDD 4.8).

* ``EdgeContact``: at boundary vertex/vertices of Gamma (2D/1D: one end vertex; 3D/2D: a boundary line)
    - 'ideal'    Dirichlet phi_n = phi_p = V_c
    - 'lumped'   Robin line contact: current leaving Gamma per unit width (phi_F - V_c)/(R_C W), split between
                 carriers by the conductance share n mu_n / (n mu_n + p mu_p)
    - 'schottky' lateral 2D thermionic emission per unit width (Ang, Yang, Ang, PRL 121, 056802 (2018)):
                 e Phi_n^out = J0n [exp((V_c - phi_n)/U_T) - 1],  e Phi_p^out = J0p [exp((phi_p - V_c)/U_T) - 1]
* ``FootprintContact``: distributed contact over Gamma vertices under a metal pad (length L_c)
    - 'ohmic'    e Phi_n^out = g_n (V_c - phi_n), e Phi_p^out = g_p (phi_p - V_c), g_n + g_p = 1/rho_c,
                 g_n = (1/rho_c) n mu_n / (n mu_n + p mu_p)  (per unit area)
    - 'schottky' the thermionic law above with J0 per unit area
  plus the thin-gap Robin coupling of the Poisson equation, eps d psi/dn|_top = C_gap (psi_m - psi) (``robin_gap``).

Exchange terms enter the continuity rows as F_n,k += w_k (electron current leaving Gamma), F_p,k likewise; the
terminal current into the device is minus their sum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from graphen_dd.constants import EPS0, HBAR, K_B, M_E, PHI0_EV, Q_E

D_GAP_NM = 0.3                   # TDD 4.8 thin metal/graphene gap
EPS_GAP = 1.0


@dataclass(frozen=True)
class EdgeContact:
    """Contact at boundary vertices of Gamma.

    terminal : terminal name ('S', 'D', ...)
    vertices : local sheet vertex ids
    kind     : 'ideal' | 'lumped' | 'schottky'
    R_CW     : contact resistance times width [ohm m] for 'lumped' (500 ohm um = 5e-4 ohm m)
    J0n, J0p : saturation current densities per unit width [A/m] for 'schottky' (schottky_J0_line)
    """

    terminal: str
    vertices: tuple[int, ...]
    kind: str = "ideal"
    R_CW: float = 0.0
    J0n: float = 0.0
    J0p: float = 0.0

    def __post_init__(self):
        if self.kind not in ("ideal", "lumped", "schottky"):
            raise ValueError("kind must be 'ideal', 'lumped' or 'schottky'")
        if self.kind == "lumped" and not self.R_CW > 0.0:
            raise ValueError("lumped contact needs R_CW > 0 (use kind='ideal' for R_C -> 0)")
        if self.kind == "schottky" and not (self.J0n > 0.0 or self.J0p > 0.0):
            raise ValueError("schottky contact needs J0n > 0 or J0p > 0")


@dataclass(frozen=True)
class FootprintContact:
    """Distributed contact under a metal pad.

    vertices : local sheet vertex ids under the pad (contiguous); the exchange is integrated over the footprint
               edges only (weights from footprint_weights)
    law      : 'ohmic' (rho_c [ohm m^2]) or 'schottky' (J0n, J0p [A/m^2])
    C_gap    : thin-gap capacitance per area [F/m^2] of the Robin coupling (default eps0/0.3 nm, TDD 4.8);
               None disables the Robin term (e.g. sheet-only problems)
    work_function : Phi_m of the pad [J]
    """

    terminal: str
    vertices: tuple[int, ...]
    law: str = "ohmic"
    rho_c: float = 5e-11                     # 5e-7 ohm cm^2
    J0n: float = 0.0
    J0p: float = 0.0
    C_gap: float | None = EPS_GAP * EPS0 / (D_GAP_NM * 1e-9)
    work_function: float = PHI0_EV * Q_E

    @property
    def kind(self) -> str:
        return "footprint"

    def __post_init__(self):
        if self.law not in ("ohmic", "schottky"):
            raise ValueError("law must be 'ohmic' or 'schottky'")
        if self.law == "ohmic" and not self.rho_c > 0.0:
            raise ValueError("ohmic footprint needs rho_c > 0")
        if self.law == "schottky" and not (self.J0n > 0.0 or self.J0p > 0.0):
            raise ValueError("schottky footprint needs J0n > 0 or J0p > 0")
        if len(self.vertices) < 2:
            raise ValueError("a footprint needs at least two vertices (one edge)")


def footprint_weights(graph, vertices) -> np.ndarray:
    """Dual measure of each footprint vertex restricted to the footprint [L0^(d-1)]: sum of h/2 over edges with both
    end points in the footprint (2D/1D); mixed Voronoi areas of the triangles with all three vertices in the
    footprint (3D/2D)."""
    v = np.asarray(vertices, dtype=np.int64)
    inside = np.zeros(graph.n_vertices, dtype=bool)
    inside[v] = True
    if graph.dim == 3:
        from graphen_dd.meshmodel.kernels3d import mixed_areas

        t = graph.tris[np.all(inside[graph.tris], axis=1)]
        return mixed_areas(graph.X, t)[v]
    e = inside[graph.edges[:, 0]] & inside[graph.edges[:, 1]]
    w = np.zeros(graph.n_vertices)
    np.add.at(w, graph.edges[e, 0], 0.5 * graph.h[e])
    np.add.at(w, graph.edges[e, 1], 0.5 * graph.h[e])
    return w[v]


def robin_gap(contact: FootprintContact, graph, scaling):
    """RobinGap (core/poisson.py) of a footprint: weights w_k = |w_k| C_gap L0/eps0 on the global vertex ids."""
    from graphen_dd.core.poisson import RobinGap

    w = footprint_weights(graph, contact.vertices)
    gv = graph.verts[np.asarray(contact.vertices, np.int64)]
    return RobinGap(contact.terminal, tuple(int(x) for x in gv),
                    tuple(float(x) for x in RobinGap.weight(w, contact.C_gap, scaling)), contact.work_function)


def schottky_J0_line(phi_B: float, T: float = 300.0, m_eff: float = 0.25, g_v: int = 1) -> float:
    """Lateral 2D thermionic saturation current per unit width [A/m] over a barrier phi_B [J].

    Half-Maxwellian flux of a parabolic 2D band through a line (spin 2, valley g_v):
        J0 = g_v e sqrt(m*) (k_B T)^(3/2) / (sqrt(2 pi) pi hbar^2) exp(-phi_B / k_B T),
    i.e. A*_2D T^(3/2) exp(-phi_B/k_B T) (Ang, Yang, Ang 2018 T^(3/2) scaling).
    """
    kT = K_B * T
    return g_v * Q_E * math.sqrt(m_eff * M_E) * kT ** 1.5 / (math.sqrt(2 * math.pi) * math.pi * HBAR ** 2) \
        * math.exp(-phi_B / kT)


def richardson_J0_area(phi_B: float, T: float = 300.0, A_star: float = 1.2017e6) -> float:
    """Vertical thermionic saturation current per area [A/m^2]: A* T^2 exp(-phi_B/k_B T) (A* in A m^-2 K^-2)."""
    return A_star * T ** 2 * math.exp(-phi_B / (K_B * T))
