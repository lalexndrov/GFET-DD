"""Solver structures on M2 meshes (geometry.json + gmsh mesh -> stiffness, SheetGraph, SheetDD, electrodes).

Used by the step-15 re-run of the core verification problems on gmsh meshes, by the adaptivity loop and later by the
runner.  ``builtin_twin_*`` are templates reproducing the solver's built-in test devices (devtools/cases.py) so that
the same acceptance criteria can be evaluated on gmsh meshes.
"""

from __future__ import annotations

import math

import numpy as np

from graphen_dd.core.assembler import CoupledAssembler
from graphen_dd.core.poisson import Electrode, stiffness
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.devtools.cases import Structure
from graphen_dd.meshmodel.orientation import cell_permittivity
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.physics.contacts import EdgeContact
from graphen_dd.physics.mobility import ConstantMobility

from graphen_dd_workflow.geometry.template import Bend, Contact, DeviceTemplate, Layer, Segment

T_HFO2_D1 = 4.3 * 16.0 / 3.9


def _line_segments(L_acc: float):
    return (Segment("access_S", "contact_S_end", "gate_start"), Segment("channel", "gate_start", "gate_end"),
            Segment("access_D", "gate_end", "contact_D_start")) if L_acc > 0 else \
        (Segment("channel", "gate_start", "gate_end"),)


def builtin_twin_gfet(L_g: float = 250.0, L_acc: float = 250.0, L_c: float = 100.0, t_air: float = 60.0,
                      bends: tuple = (), stack_extent: str = "sheet") -> DeviceTemplate:
    """devtools.cases.gated_sheet: SiO2 300 nm / Gamma over the whole width / conformal HfO2 (EOT 4.3) / air t_air
    with the gate block of height t_air/2 over the channel; line contacts at the sheet ends on the lateral walls."""
    return DeviceTemplate(device="twin-gated_sheet", L_g=L_g, L_acc_S=L_c + L_acc, L_acc_D=L_c + L_acc, L_c=0.0,
                          margin=0.0, t_air=0.5 * t_air, t_gate_metal=0.5 * t_air, W=1000.0, EOT=4.3,
                          gate_stack=(Layer("oxide", "HfO2", None, stack_extent),),
                          substrate=(Layer("substrate", "SiO2", 300.0, "all"),),
                          contacts=(Contact("S", "line"), Contact("D", "line")), segments=_line_segments(L_c + L_acc),
                          bends=bends)


def builtin_twin_moscap(width: float = 100.0, t_ox: float = T_HFO2_D1, material: str = "HfO2",
                        bends: tuple = (), t_sub: float = 300.0) -> DeviceTemplate:
    """devtools.cases.mos_capacitor: back plane / SiO2 / Gamma / oxide / gate on the whole oxide top (the gate block
    covers the box width; a 1 nm air layer above it is shielded)."""
    return DeviceTemplate(device="twin-mos_capacitor", L_g=width, L_acc_S=0.0, L_acc_D=0.0, L_c=0.0, margin=0.0,
                          t_air=1.0, t_gate_metal=1.0, EOT=None,
                          gate_stack=(Layer("oxide", material, t_ox, "gate"),),
                          substrate=(Layer("substrate", "SiO2", t_sub, "all"),),
                          contacts=(Contact("S", "line"), Contact("D", "line")),
                          segments=(Segment("channel", "gate_start", "gate_end"),), bends=bends, R_allowed=50.0)


def arc_train_shell(material: str = "HfO2", t: float = 17.6) -> DeviceTemplate:
    """step 11 local C_ox case: ArcTrain(R = 50 nm, theta0 = 50 deg, 2 hills) under a conformal shell, gate on top."""
    width = 4 * 2 * 50.0 * math.sin(math.radians(50.0))
    return builtin_twin_moscap(width + 120.0, t, material,
                               bends=(Bend(profile="arc", R=50.0, theta0_deg=50.0, n_hills=2, center="gate_center"),))


def sheet_graph(res, mat_v: bool = True, up=None) -> SheetGraph:
    """SheetGraph of the mesh's Gamma (polyline order of res.gamma; material index per vertex)."""
    mv = res.gamma["mat_v"] if mat_v else None
    if mv is not None and res.mesh.dim == 3:                 # extruded: surface vertices j * N2 + v, increasing ids
        n2 = res.mesh.tags["extruded"]["n2"]
        gid = res.mesh.interface_facets[res.mesh.interface_id == res.mesh._id_of("facet_interfaces", "gamma")]
        gv = np.unique(gid)
        pos = np.full(n2, -1, np.int64)
        pos[res.gamma["order"]] = np.arange(res.gamma["order"].size)
        mv = mv[pos[gv % n2]]
    return SheetGraph.from_mesh_interface(res.mesh, mat_v=mv, up=up)


def gfet(res, materials, mu: float = 1.0, contacts: str = "lumped", R_CW: float = 5e-4,
         scaling: Scaling = Scaling(), gate_wf: float | None = None, back_wf: float | None = None,
         recombination=None, junctions=None, charges=None) -> Structure:
    """Coupled structure on a meshed template: electrodes B (back) and G (gate boundary), sheet contacts at the
    contact-line vertices of Gamma (edge contacts 'lumped' or 'ideal')."""
    from graphen_dd.constants import PHI0_EV, Q_E

    gate_wf = PHI0_EV * Q_E if gate_wf is None else gate_wf
    back_wf = PHI0_EV * Q_E if back_wf is None else back_wf
    mesh = res.mesh
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    g = sheet_graph(res)
    kind = "lumped" if contacts == "lumped" else "ideal"
    rc = R_CW if kind == "lumped" else 0.0
    line = res.gamma["contact_line"]
    if mesh.dim == 2:
        cS, cD = (line["S"],), (line["D"],)
    else:
        cS, cD = tuple(g.boundary_line("min")), tuple(g.boundary_line("max"))
    sh = SheetDD(g, list(materials), ConstantMobility(mu, mu), [EdgeContact("S", cS, kind, rc),
                                                                EdgeContact("D", cD, kind, rc)], scaling,
                 recombination=recombination, junctions=junctions or {})
    el = [Electrode("B", tuple(mesh.vertices_of_boundary("back")), back_wf),
          Electrode("G", tuple(mesh.vertices_of_boundary("gate")), gate_wf)]
    asm = CoupledAssembler(K, sh, el, {"G": 0.0, "B": 0.0, "S": 0.0, "D": 0.0}, scaling=scaling, dim=mesh.dim,
                           charges=charges(sh) if callable(charges) else (charges or []))
    return Structure(mesh, sh, asm, eps, scaling)


def moscap(res, material, scaling: Scaling = Scaling()) -> Structure:
    mesh = res.mesh
    eps = cell_permittivity(mesh)
    K = stiffness(mesh, eps)
    g = sheet_graph(res)
    sh = SheetDD(g, [material], ConstantMobility(1.0, 1.0), [], scaling)
    el = [Electrode("B", tuple(mesh.vertices_of_boundary("back"))),
          Electrode("G", tuple(mesh.vertices_of_boundary("gate")))]
    asm = CoupledAssembler(K, sh, el, {"G": 0.0, "B": 0.0}, scaling=scaling)
    return Structure(mesh, sh, asm, eps, scaling)


def local_index(res, global_ids) -> np.ndarray:
    """Positions in the Gamma polyline order (= SheetGraph local ids in 2D) of global vertex ids."""
    pos = {int(v): i for i, v in enumerate(res.gamma["order"])}
    return np.array([pos[int(v)] for v in np.atleast_1d(global_ids)], dtype=np.int64)
