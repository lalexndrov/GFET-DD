"""Reusable verification structures built on the built-in meshes (used by step reports and tests).

All builders return plain objects of the core API; lengths are in nm (= L0 with the default scaling).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from graphen_dd.constants import EPS0, PHI0_EV, Q_E
from graphen_dd.core.assembler import CoupledAssembler, EquilibriumPoisson
from graphen_dd.core.poisson import Electrode, RobinGap, stiffness
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.meshmodel.builtin import Layer, RegionOverride, layered_mesh_2d
from graphen_dd.meshmodel.model import MeshModel
from graphen_dd.meshmodel.orientation import cell_permittivity
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.physics.contacts import EdgeContact
from graphen_dd.physics.dos import DiracDOS, PuddleDiracDOS, puddle_sigma_for_n0
from graphen_dd.physics.mobility import ConstantMobility
from graphen_dd.physics.sheet_material import SheetMaterial
from graphen_dd.physics.statistics import SheetStatistics

T_HFO2_D1 = 4.3 * 16.0 / 3.9          # nm, EOT 4.3 nm (TDD 3.11)
_MAT_CACHE: dict = {}


def graphene(model: str = "S1", n0_cm2: float = 5e11) -> SheetMaterial:
    """Graphene sheet material: 'S1' clean Dirac cone or 'S1p' puddle model with residual density n0."""
    key = (model, n0_cm2)
    if key not in _MAT_CACHE:
        if model == "S1":
            dos = DiracDOS()
        elif model == "S1p":
            dos = PuddleDiracDOS(puddle_sigma_for_n0(n0_cm2 * 1e4, 300.0))
        else:
            raise ValueError(model)
        _MAT_CACHE[key] = SheetMaterial(f"graphene-{model}", SheetStatistics(dos), PHI0_EV * Q_E)
    return _MAT_CACHE[key]


@dataclass
class Structure:
    mesh: MeshModel
    sheet: SheetDD
    asm: CoupledAssembler
    eps: np.ndarray
    scaling: Scaling


def mos_capacitor(material: SheetMaterial, width: float = 100.0, nx: int = 6, t_ox: float = T_HFO2_D1,
                  ox: str = "HfO2", n_ox: int = 8, t_sub: float = 300.0, n_sub: int = 30, gate: str = "dirichlet",
                  C_gap: float = 2.9e-2, scaling: Scaling = Scaling()) -> Structure:
    """Planar graphene MOS capacitor: back plane B (Dirichlet) / SiO2 / Gamma / oxide / gate G.

    gate = 'dirichlet' (metal on the oxide) or 'robin' (lumped gap C_gap [F/m^2] between oxide and metal).
    """
    mesh = layered_mesh_2d(np.linspace(0.0, width, nx),
                           [Layer("substrate", "SiO2", t_sub, n_sub, 20.0), Layer("oxide", ox, t_ox, n_ox)],
                           gamma_below=0)
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    g = SheetGraph.from_mesh_interface(mesh)
    sh = SheetDD(g, [material], ConstantMobility(1.0, 1.0), [], scaling)
    top = mesh.vertices_of_boundary("top")
    electrodes = [Electrode("B", tuple(mesh.vertices_of_boundary("bottom")))]
    robin = []
    if gate == "dirichlet":
        electrodes.append(Electrode("G", tuple(top)))
    else:
        w = boundary_dual_measure(mesh, "top")[top]
        robin.append(RobinGap("G", tuple(top), tuple(RobinGap.weight(w, C_gap, scaling))))
    asm = CoupledAssembler(K, sh, electrodes, {"G": 0.0, "B": 0.0}, robin=robin, scaling=scaling)
    return Structure(mesh, sh, asm, eps, scaling)


def boundary_dual_measure(mesh: MeshModel, name: str) -> np.ndarray:
    """(N,) half-facet-length sums of a boundary (2D) [L0]."""
    f = mesh.boundary_facets[mesh.boundary_id == mesh._id_of("facet_boundaries", name)]
    L = np.linalg.norm(mesh.X[f[:, 1]] - mesh.X[f[:, 0]], axis=1)
    out = np.zeros(mesh.n_vertices)
    np.add.at(out, f[:, 0], 0.5 * L)
    np.add.at(out, f[:, 1], 0.5 * L)
    return out


def analytic_moscap_cgg(material: SheetMaterial, V_G, t_ox_nm: float = T_HFO2_D1, eps_ox: float = 16.0,
                        t_sub_nm: float = 300.0, C_gap: float | None = None, T: float = 300.0):
    """1D MOS capacitor: sheet potential, C_q and C_gg = (1/C_gap + 1/C_ox + 1/(C_q + C_back))^-1 [F/m^2]."""
    from scipy.optimize import brentq

    from graphen_dd.constants import K_B

    kT = K_B * T
    Cox = eps_ox * EPS0 / (t_ox_nm * 1e-9)
    Cb = 3.9 * EPS0 / (t_sub_nm * 1e-9)
    Cs = Cox if C_gap is None else 1.0 / (1.0 / Cox + 1.0 / C_gap)
    st = material.stats
    out = []
    for V in np.atleast_1d(V_G):
        def bal(s):
            eta = s * Q_E / kT
            sig = Q_E * (st.p.N_ref * st.p.F(-eta) - st.n.N_ref * st.n.F(eta))
            return float(Cs * (V - s) - Cb * s + sig)
        ps = brentq(bal, -3.0, 3.0, xtol=1e-15)
        eta = ps * Q_E / kT
        cq = float(Q_E ** 2 / kT * (st.n.N_ref * st.n.dF(eta) + st.p.N_ref * st.p.dF(-eta)))
        out.append((ps, cq, 1.0 / (1.0 / Cs + 1.0 / (cq + Cb))))
    return np.array(out)


def gated_sheet(material: SheetMaterial, L_g: float = 250.0, L_acc: float = 250.0, L_c: float = 100.0,
                t_ox: float = T_HFO2_D1, t_sub: float = 300.0, t_air: float = 60.0, h_x: float = 5.0,
                contacts: str = "lumped", R_CW: float = 5e-4, mu: float = 1.0, scaling: Scaling = Scaling()) -> Structure:
    """Planar top-gated graphene strip (GFET-like built-in mesh): back plane B, SiO2, Gamma, conformal oxide over
    the whole length, air above, metal gate block G on the oxide over the channel; sheet contacts S/D at the ends.
    """
    Ltot = 2 * L_c + 2 * L_acc + L_g
    x = np.linspace(0.0, Ltot, int(round(Ltot / h_x)) + 1)
    xg0, xg1 = L_c + L_acc, L_c + L_acc + L_g
    layers = [Layer("substrate", "SiO2", t_sub, 24, 30.0), Layer("oxide", "HfO2", t_ox, 4),
              Layer("air", "vacuum", t_air, 8, 4.0)]
    gate = RegionOverride("gate", "metal", (xg0, xg1), (t_ox, t_ox + 0.5 * t_air))
    mesh = layered_mesh_2d(x, layers, gamma_below=0, overrides=[gate])
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    g = SheetGraph.from_mesh_interface(mesh)
    N = g.n_vertices
    kind = "lumped" if contacts == "lumped" else "ideal"
    sh = SheetDD(g, [material], ConstantMobility(mu, mu),
                 [EdgeContact("S", (0,), kind, R_CW if kind == "lumped" else 0.0),
                  EdgeContact("D", (N - 1,), kind, R_CW if kind == "lumped" else 0.0)], scaling)
    electrodes = [Electrode("B", tuple(mesh.vertices_of_boundary("bottom"))),
                  Electrode("G", tuple(mesh.vertices_of_regions("gate")))]
    asm = CoupledAssembler(K, sh, electrodes, {"G": 0.0, "B": 0.0, "S": 0.0, "D": 0.0}, scaling=scaling)
    return Structure(mesh, sh, asm, eps, scaling)
