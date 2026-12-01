"""Reusable verification structures built on the built-in meshes (used by step reports and tests).

All builders return plain objects of the core API; lengths are in nm (= L0 with the default scaling).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from graphen_dd.constants import EPS0, PHI0_EV, Q_E, T_DEFAULT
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

T_HFO2_D1 = 4.3 * 16.0 / 3.9          # nm, EOT 4.3 nm
_MAT_CACHE: dict = {}


N0_REFERENCE_T = 300.0                  # K, temperature at which the residual density n0 of model S1p is stated


def graphene(model: str = "S1", n0_cm2: float = 5e11, T: float = T_DEFAULT) -> SheetMaterial:
    """Graphene sheet material at temperature T [K]: 'S1' clean Dirac cone or 'S1p' puddle model with residual
    density n0 (stated at 300 K)."""
    key = (model, n0_cm2, float(T))
    if key not in _MAT_CACHE:
        if model == "S1":
            dos = DiracDOS()
        elif model == "S1p":
            # ASSUMPTION: A-0106 the puddle width sigma_p is a property of the disorder, not of T: it is derived once
            # from n0 at the reference temperature 300 K and kept fixed at other temperatures (n + p at the CNP
            # then follows T through the thermal carriers)
            dos = PuddleDiracDOS(puddle_sigma_for_n0(n0_cm2 * 1e4, N0_REFERENCE_T))
        else:
            raise ValueError(model)
        _MAT_CACHE[key] = SheetMaterial(f"graphene-{model}", SheetStatistics(dos, T), PHI0_EV * Q_E)
    return _MAT_CACHE[key]


def seg(chi_eV: float = 4.3, E_g_eV: float = 0.6, m_eff: float = 0.25, T: float = T_DEFAULT) -> SheetMaterial:
    """Semiconducting epigraphene at temperature T [K], parabolic model S2 (m* = 0.25, E_g = 0.6 eV, chi = 4.3 eV).
    E_g, chi and m* do not depend on T."""
    from graphen_dd.physics.dos import Parabolic2DDOS

    key = ("S2", chi_eV, E_g_eV, m_eff, float(T))
    if key not in _MAT_CACHE:
        _MAT_CACHE[key] = SheetMaterial("SEG-S2", SheetStatistics(Parabolic2DDOS(m_eff, m_eff, E_g_eV * Q_E), T),
                                        chi_eV * Q_E)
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
                contacts: str = "lumped", R_CW: float = 5e-4, mu: float = 1.0, scaling: Scaling = Scaling(),
                gate_wf: float = PHI0_EV * Q_E, back_wf: float = PHI0_EV * Q_E, recombination=None,
                profile=None, n_ox: int = 4, y=None, n_sub: int = 24, n_air: int = 8) -> Structure:
    """Top-gated graphene strip (GFET-like built-in mesh): back plane B, SiO2, Gamma, conformal oxide over the whole
    length, air above, metal gate block G on the oxide over the channel; sheet contacts S/D at the ends.

    profile: optional curved Gamma (meshmodel.curved Profile, lengths in nm; e.g. Sin2Bend(A, 250, L_c + L_acc)
    under the gate): the oxide becomes an exact conformal shell, the gate block follows the stack top, substrate and
    air rows are blended to the flat box bottom/top.  Gate and contact x-ranges are logical (unmapped) coordinates.
    y: optional y node planes [nm] -> 3D/2D device by extrusion (tetrahedra, triangulated Gamma, line contacts at
    the two ends of the sheet, Neumann side walls).
    """
    from graphen_dd.meshmodel.builtin import extrude_y
    from graphen_dd.meshmodel.curved import mesh_2d

    Ltot = 2 * L_c + 2 * L_acc + L_g
    x = np.linspace(0.0, Ltot, int(round(Ltot / h_x)) + 1)
    xg0, xg1 = L_c + L_acc, L_c + L_acc + L_g
    layers = [Layer("substrate", "SiO2", t_sub, n_sub, 30.0), Layer("oxide", "HfO2", t_ox, n_ox),
              Layer("air", "vacuum", t_air, n_air, 4.0)]
    gate = RegionOverride("gate", "metal", (xg0, xg1), (t_ox, t_ox + 0.5 * t_air))
    mesh = mesh_2d(x, layers, 0, profile, overrides=[gate])
    if y is not None:
        mesh = extrude_y(mesh, y)
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    g = SheetGraph.from_mesh_interface(mesh)
    kind = "lumped" if contacts == "lumped" else "ideal"
    rc = R_CW if kind == "lumped" else 0.0
    sh = SheetDD(g, [material], ConstantMobility(mu, mu),
                 [EdgeContact("S", tuple(g.boundary_line("min")), kind, rc),
                  EdgeContact("D", tuple(g.boundary_line("max")), kind, rc)], scaling,
                 recombination=recombination)
    electrodes = [Electrode("B", tuple(mesh.vertices_of_boundary("bottom")), back_wf),
                  Electrode("G", tuple(mesh.vertices_of_regions("gate")), gate_wf)]
    asm = CoupledAssembler(K, sh, electrodes, {"G": 0.0, "B": 0.0, "S": 0.0, "D": 0.0}, scaling=scaling,
                           dim=mesh.dim)
    return Structure(mesh, sh, asm, eps, scaling)


def long_channel_gfet(material: SheetMaterial, L_g: float = 1000.0, overlap: float = 100.0, h_x: float = 10.0,
                      t_ox: float = T_HFO2_D1, t_sub: float = 300.0, mu: float = 1.0, contacts: str = "ideal",
                      R_CW: float = 5e-4, scaling: Scaling = Scaling(), gate_wf: float = PHI0_EV * Q_E,
                      back_wf: float = PHI0_EV * Q_E, recombination=None) -> Structure:
    """Uniformly gated graphene channel for the gradual-channel comparison.

    The gate (Dirichlet, Phi_m = Phi0) covers the whole top of the oxide and overlaps the sheet by ``overlap`` on
    both sides, so the channel electrostatics are one-dimensional up to the sheet ends; contacts at the sheet ends.
    """
    Ltot = L_g + 2.0 * overlap
    x = np.linspace(0.0, Ltot, int(round(Ltot / h_x)) + 1)
    mesh = layered_mesh_2d(x, [Layer("substrate", "SiO2", t_sub, 24, 30.0), Layer("oxide", "HfO2", t_ox, 6)],
                           gamma_below=0, sheet_x_range=(overlap - 1e-9, overlap + L_g + 1e-9))
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    g = SheetGraph.from_mesh_interface(mesh)
    N = g.n_vertices
    kind = "lumped" if contacts == "lumped" else "ideal"
    rc = R_CW if kind == "lumped" else 0.0
    sh = SheetDD(g, [material], ConstantMobility(mu, mu),
                 [EdgeContact("S", (0,), kind, rc), EdgeContact("D", (N - 1,), kind, rc)], scaling,
                 recombination=recombination)
    electrodes = [Electrode("B", tuple(mesh.vertices_of_boundary("bottom")), back_wf),
                  Electrode("G", tuple(mesh.vertices_of_boundary("top")), gate_wf)]
    asm = CoupledAssembler(K, sh, electrodes, {"G": 0.0, "B": 0.0, "S": 0.0, "D": 0.0}, scaling=scaling)
    return Structure(mesh, sh, asm, eps, scaling)


def gradual_channel_current(material: SheetMaterial, V_G: float, V_DS: float, L_g_nm: float = 1000.0,
                            mu_cm2: float = 1000.0, t_ox_nm: float = T_HFO2_D1, eps_ox: float = 16.0,
                            t_sub_nm: float = 300.0, T: float = 300.0, n_gauss: int = 24) -> float:
    """Charge-sheet / gradual-channel drain current per unit width [A/m] with the C_ox - C_q series.

    I = (mu/L) int_0^V_DS e [n + p](phi) dphi, where at local quasi-Fermi potential phi the sheet potential solves
    C_ox (V_G - psi) - C_back psi + sigma(psi, phi) = 0 (gate work function = Phi0, back plane at 0 V).
    """
    from scipy.optimize import brentq

    from graphen_dd.constants import K_B

    kT = K_B * T
    Cox = eps_ox * EPS0 / (t_ox_nm * 1e-9)
    Cb = 3.9 * EPS0 / (t_sub_nm * 1e-9)
    st = material.stats
    x, w = np.polynomial.legendre.leggauss(n_gauss)
    phis = 0.5 * V_DS * (x + 1.0)
    tot = 0.0
    for phi, wi in zip(phis, w):
        def bal(s):
            en, ep = (s - phi) * Q_E / kT, (phi - s) * Q_E / kT
            sig = Q_E * (st.p.N_ref * st.p.F(ep) - st.n.N_ref * st.n.F(en))
            return float(Cox * (V_G - s) - Cb * s + sig)
        s = brentq(bal, -3.0, 3.0, xtol=1e-15)
        en, ep = (s - phi) * Q_E / kT, (phi - s) * Q_E / kT
        tot += wi * Q_E * float(st.n.N_ref * st.n.F(en) + st.p.N_ref * st.p.F(ep))
    return mu_cm2 * 1e-4 / (L_g_nm * 1e-9) * tot * 0.5 * V_DS


def equilibrium_start(struct: Structure, newton_policy=None, hooks=None) -> np.ndarray:
    """Coupled state [psi | 0 | 0] from the equilibrium Poisson solution at the current terminal voltages."""
    from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve

    eq = EquilibriumPoisson(struct.asm, 0.0)
    r = newton_solve(eq, eq.initial_guess(), newton_policy or NewtonPolicy(), hooks=hooks)
    if not r.converged:
        raise RuntimeError("equilibrium Poisson did not converge")
    return eq.full_state(r.u)


def qfsg_seg_fet(L_g: float = 250.0, L_acc: float = 250.0, h_x: float = 5.0, junction: str = "te",
                 t_ox: float = T_HFO2_D1, t_sub: float = 300.0, t_air: float = 40.0, sigma_pol: float = -8.08e-3,
                 mu_qfsg_cm2: float = 3000.0, mu_seg_cm2: float = 4000.0, gate_wf: float = PHI0_EV * Q_E,
                 contacts: str = "ideal", R_CW: float = 5e-4, seg_material: SheetMaterial | None = None,
                 tau_srh: float = 1e-9, tau_r1: float = 1e-12, scaling: Scaling = Scaling(), h_junction: float | None = None,
                 gate_overlap: float = 0.0) -> Structure:
    """Planar D3-like switch: QFSG (graphene, p-doped by the SiC polarization charge sigma_pol [C/m^2]) | SEG channel
    under the gate | QFSG, on SiC with a grounded back plane, conformal HfO2 (EOT 4.3 nm), gate over the SEG channel.
    junction: 'sg' | 'te' | 'tfe' treatment of the two QFSG/SEG edges.  h_junction: optional finer spacing within
    50 nm of each junction.  Material ids: 0 = QFSG, 1 = SEG."""
    from graphen_dd.physics.recombination import FermiLevelRelaxation, srh_for_material
    from graphen_dd.physics.sheets import fixed_on_gamma

    Ltot = 2 * L_acc + L_g
    xj = (L_acc, L_acc + L_g)
    if h_junction is None:
        x = np.linspace(0.0, Ltot, int(round(Ltot / h_x)) + 1)
    else:
        pts = [0.0, xj[0] - 50.0, xj[0] + 50.0, xj[1] - 50.0, xj[1] + 50.0, Ltot]
        segs = []
        for a, b, hh in zip(pts[:-1], pts[1:], (h_x, h_junction, h_x, h_junction, h_x)):
            segs.append(np.linspace(a, b, int(round((b - a) / hh)) + 1)[:-1])
        x = np.concatenate(segs + [np.array([Ltot])])
    layers = [Layer("substrate", "SiC", t_sub, 24, 30.0), Layer("oxide", "HfO2", t_ox, 4),
              Layer("air", "vacuum", t_air, 6, 4.0)]
    gate = RegionOverride("gate", "metal", (xj[0] - gate_overlap - 1e-9, xj[1] + gate_overlap + 1e-9),
                          (t_ox, t_ox + 0.5 * t_air))
    mesh = layered_mesh_2d(x, layers, gamma_below=0, overrides=[gate])
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    order = mesh.interface_polyline("gamma")
    xs = (mesh.X if mesh.X_ref is None else mesh.X_ref)[order, 0]
    mat_v = np.where((xs > xj[0] - 1e-6) & (xs < xj[1] + 1e-6), 1, 0)
    g = SheetGraph.from_mesh_interface(mesh, mat_v=mat_v)
    seg_mat = seg_material or seg()
    mats = [graphene("S1p"), seg_mat]
    both_seg = (mat_v[g.edges[:, 0]] == 1) & (mat_v[g.edges[:, 1]] == 1)
    mu = np.where(both_seg, mu_seg_cm2, mu_qfsg_cm2) * 1e-4 / scaling.mu0
    N = g.n_vertices
    kind = "lumped" if contacts == "lumped" else "ideal"
    rc = R_CW if kind == "lumped" else 0.0
    rec = {0: FermiLevelRelaxation(tau_r1 / scaling.t0), 1: srh_for_material(seg_mat, scaling, tau_srh)}
    sh = SheetDD(g, mats, ConstantMobility(mu, mu), [EdgeContact("S", (0,), kind, rc), EdgeContact("D", (N - 1,), kind, rc)],
                 scaling, recombination=rec, junctions={(0, 1): junction})
    charges = [fixed_on_gamma(sh, sigma_pol, "sigma_pol", mask=mat_v == 0)]
    electrodes = [Electrode("B", tuple(mesh.vertices_of_boundary("bottom"))),
                  Electrode("G", tuple(mesh.vertices_of_regions("gate")), gate_wf)]
    asm = CoupledAssembler(K, sh, electrodes, {"G": 0.0, "B": 0.0, "S": 0.0, "D": 0.0}, scaling=scaling,
                           charges=charges)
    return Structure(mesh, sh, asm, eps, scaling)
