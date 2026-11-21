"""Step 13 - 3D/2D path on a built-in extruded mesh (TDD 13.2 step 13, T-7, T-8; 4.9 EQ-1).

Verification content: surface measures of triangulated sheets on structured meshes (exact dual areas and cotangent
transmissibilities), negative-transmissibility detection and Delaunay flips (MR-2); T-8 manufactured solutions of the
surface FV operator on a sphere and a cylinder; sheet resistor wrapped on a cylinder vs. the 2D/1D resistor; T-7
y-invariant 3D/2D vs. 2D/1D equivalence of the coupled GFET (planar and curved Gamma); 3D environment probe (T-14 on
extruded stacks); 3D footprint and offset-sheet measures; FGMRES + fieldsplit iteration counts vs. h in 3D.  The
PETSc PCFIELDSPLIT configuration of the TDD is replaced by the in-house fieldsplit (DEV-008).
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.core.sheet_problem import SheetOnlyProblem
from graphen_dd.devtools.cases import T_HFO2_D1, equilibrium_start, gated_sheet, graphene
from graphen_dd.devtools.report import StepReport
from graphen_dd.diagnostics.spy import rcm_permutation, spy_blocks
from graphen_dd.linsolve.api import make_solver
from graphen_dd.meshmodel.builtin import Layer, RegionOverride, extrude_y, layered_mesh_2d
from graphen_dd.meshmodel.curved import Sin2Bend
from graphen_dd.meshmodel.kernels3d import boundary_edges, delaunay_flip, triangle_geometry
from graphen_dd.meshmodel.probe import EnvironmentProbe
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.meshmodel.surfaces import cylinder, equilateral_grid, icosphere, rectangle_grid, surface_operator
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.newton import newton_solve
from graphen_dd.parallel.mpi import is_root, parallel_map
from graphen_dd.physics.contacts import EdgeContact, FootprintContact, footprint_weights
from graphen_dd.physics.mobility import ConstantMobility
from graphen_dd.physics.recombination import FermiLevelRelaxation
from graphen_dd.physics.sheets import offset_interface
from graphen_dd.post.currents import terminal_quantities

SC = Scaling()
W3 = 20.0                       # nm, width of the y-invariant 3D devices
TOL_NM = 0.05


# --- surface measures -----------------------------------------------------------------------------------------------
def measures_check() -> dict:
    out = {}
    X, F = rectangle_grid(8.0, 6.0, 8, 4)                       # h_x = 1, h_y = 1.5
    g = SheetGraph.from_triangulation(X, F, renumber=False)
    hx, hy = 1.0, 1.5
    nb = np.isin(np.arange(g.n_vertices), g.bverts)
    xi, yi = g.X[:, 0], g.X[:, 1]
    exp_area = hx * hy * np.where((xi == 0) | (xi == 8.0), 0.5, 1.0) * np.where((yi == 0) | (yi == 6.0), 0.5, 1.0)
    out["rect_area_err"] = float(np.max(np.abs(g.area - exp_area)))
    e = g.edges
    d = g.X[e[:, 1]] - g.X[e[:, 0]]
    on_bnd = nb[e[:, 0]] & nb[e[:, 1]] & ((np.abs(d[:, 0]) < 1e-12) & ((xi[e[:, 0]] == 0) | (xi[e[:, 0]] == 8))
                                         | (np.abs(d[:, 1]) < 1e-12) & ((yi[e[:, 0]] == 0) | (yi[e[:, 0]] == 6)))
    exp_T = np.where(np.abs(d[:, 1]) < 1e-12, hy / hx, np.where(np.abs(d[:, 0]) < 1e-12, hx / hy, 0.0))
    exp_T = np.where(on_bnd, 0.5 * exp_T, exp_T)
    out["rect_T_err"] = float(np.max(np.abs(g.T - exp_T)))
    X, F = equilateral_grid(8, 8, 2.0)
    g = SheetGraph.from_triangulation(X, F, renumber=False)
    be = {tuple(r) for r in np.sort(boundary_edges(g.tris), axis=1).tolist()}
    interior = np.array([tuple(r) not in be for r in np.sort(g.edges, axis=1).tolist()])
    out["equilateral_T_err"] = float(np.max(np.abs(g.T[interior] - 1 / math.sqrt(3))))
    inner_v = np.setdiff1d(np.arange(g.n_vertices), g.bverts)
    out["equilateral_area_err"] = float(np.max(np.abs(g.area[inner_v] - math.sqrt(3) / 2 * 4.0)))
    X, F = icosphere(5.0, 3)
    g = SheetGraph.from_triangulation(X, F)
    A_tri, _, _ = triangle_geometry(g.X, g.tris)
    out["sphere_area_sum_err"] = float(abs(g.area.sum() - A_tri.sum()) / A_tri.sum())
    out["sphere_area_vs_4piR2"] = float(g.area.sum() / (4 * math.pi * 25.0) - 1)
    return out


def flip_case(seed: int = 4):
    """Planar grid with perturbed vertices: negative T before, none after Delaunay flips."""
    rng = np.random.default_rng(seed)
    X, F = rectangle_grid(10.0, 10.0, 10, 10)
    inner = (X[:, 0] > 0) & (X[:, 0] < 10) & (X[:, 1] > 0) & (X[:, 1] < 10)
    X[inner, :2] += rng.uniform(-0.38, 0.38, (int(inner.sum()), 2))
    g0 = SheetGraph.from_triangulation(X, F, renumber=False)
    F1, nflip = delaunay_flip(X, F)
    g1 = SheetGraph.from_triangulation(X, F1, renumber=False)
    return g0, g1, nflip


# --- T-8 --------------------------------------------------------------------------------------------------------------
def mms_sphere(levels=(1, 2, 3, 4, 5), R: float = 1.0):
    """-Delta_Gamma u + u = f on the sphere, u = x^2 - y^2 (l = 2: -Delta u = 6 u / R^2)."""
    out = []
    for lev in levels:
        X, F = icosphere(R, lev)
        g = SheetGraph.from_triangulation(X, F, renumber=False)
        A = surface_operator(g) + sp.diags_array(g.area)
        ue = g.X[:, 0] ** 2 - g.X[:, 1] ** 2
        u = spla.spsolve(sp.csc_array(A), g.area * (6 / R ** 2 + 1) * ue)
        out.append((float(g.h.mean()), float(np.sqrt(np.sum(g.area * (u - ue) ** 2))), g.n_vertices))
    return out


def mms_cylinder(ns=(16, 32, 64, 128), R: float = 1.0, Lc: float = 2.0):
    """-Delta_Gamma u = 0 on the cylinder, u = cos(2 theta) cosh(2 y / R), Dirichlet data on both end circles."""
    out = []
    for n in ns:
        X, F = cylinder(R, Lc, n, n // 2)
        g = SheetGraph.from_triangulation(X, F, renumber=False)
        th = np.arctan2(g.X[:, 2], g.X[:, 0])
        ue = np.cos(2 * th) * np.cosh(2 * g.X[:, 1] / R)
        L = surface_operator(g)
        bd = g.bverts
        fr = np.setdiff1d(np.arange(g.n_vertices), bd)
        u = ue.copy()
        u[fr] = spla.spsolve(sp.csc_array(L[fr][:, fr]), -(L[fr][:, bd] @ ue[bd]))
        out.append((float(g.h.mean()), float(np.sqrt(np.sum(g.area * (u - ue) ** 2))), g.n_vertices))
    return out


def order(rows):
    h, e = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    return float(np.polyfit(np.log(h[1:]), np.log(e[1:]), 1)[0])


def cylinder_resistor(n_theta: int = 32, n_y: int = 40, R: float = 20.0, Lc: float = 200.0, V: float = 0.3):
    """Sheet-only graphene resistor wrapped on a cylinder (contact rings at y = 0 and y = Lc) vs. the 2D/1D
    resistor of the same length times the polygon perimeter (exact for the structured cylinder mesh)."""
    X, F = cylinder(R, Lc, n_theta, n_y)
    g = SheetGraph.from_triangulation(X, F, up=None)
    rad = g.X * np.array([1.0, 0.0, 1.0])
    g.normal[:] = rad / np.linalg.norm(rad, axis=1)[:, None]                  # outward (not used by the transport)
    S = g.boundary_line("min", axis=1)
    D = g.boundary_line("max", axis=1)
    mat = graphene("S1")
    sh = SheetDD(g, [mat], ConstantMobility(1.0, 1.0), [EdgeContact("S", tuple(S)), EdgeContact("D", tuple(D))], SC)
    psi = 5.0 + 3.0 * g.X[:, 1] / Lc
    pr = SheetOnlyProblem(sh, psi, {"S": 0.0, "D": V / SC.U_T})
    phi0 = V / SC.U_T * g.X[:, 1] / Lc
    r = newton_solve(pr, np.concatenate([phi0, phi0]))
    I3 = pr.terminal_currents(r.u)["D"] * SC.I0
    x = np.linspace(0.0, Lc, n_y + 1)
    g2 = SheetGraph.from_polyline(np.stack([x, np.zeros_like(x)], 1))
    sh2 = SheetDD(g2, [mat], ConstantMobility(1.0, 1.0), [EdgeContact("S", (0,)), EdgeContact("D", (n_y,))], SC)
    pr2 = SheetOnlyProblem(sh2, 5.0 + 3.0 * x / Lc, {"S": 0.0, "D": V / SC.U_T})
    r2 = newton_solve(pr2, pr2.initial_guess())
    I2 = pr2.terminal_currents(r2.u)["D"] * SC.J0
    perim = n_theta * 2 * R * math.sin(math.pi / n_theta) * 1e-9
    return I3, I2 * perim, r.converged and r2.converged


# --- T-7 --------------------------------------------------------------------------------------------------------------
def gfet(A: float = 0.0, y=None, h_x: float = 5.0, refine: int = 1):
    prof = None if A == 0 else Sin2Bend(A, 250.0, 350.0)
    return gated_sheet(graphene("S1p"), t_air=120.0, h_x=h_x, n_ox=6 * refine, n_sub=24 * refine, n_air=8 * refine,
                       recombination=FermiLevelRelaxation(1e-12 / SC.t0), profile=prof, y=y)


def t7_case(A: float, n_y: int = 2, VG=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """(I_D/W) vs V_G at V_DS = 0.1 V for the 2D/1D device and its y-invariant 3D/2D extrusion (width 20 nm)."""
    out = {}
    for key, y in (("2d", None), ("3d", np.linspace(0.0, W3, n_y + 1))):
        s = gfet(A, y)
        a = s.asm
        sv = make_solver("pardiso")
        u = ramp(a, equilibrium_start(s), {"D": 0.1}, solver=sv).u
        I, cons = [], 0.0
        W = 1e-6 if y is None else W3 * 1e-9
        for v in VG:
            u = ramp(a, u, {"G": float(v)}, solver=sv).u
            q = terminal_quantities(a, u, W)
            I.append(q["current"]["D"] / W)
            cons = max(cons, q["conservation"])
        out[key] = np.array(I)
        out[f"cons_{key}"] = cons
        if y is not None:                                     # y-invariance of the 3D psi field
            psi = u[:a.K.shape[0]]
            n2 = s.mesh.tags["extruded"]["n2"]
            P = psi.reshape(n_y + 1, n2)
            var = np.max(np.abs(P - P.mean(axis=0)), axis=0) * SC.U_T * 1e3          # mV per 2D column
            out["y_variation_mV"] = float(var.max())
            out["y_variation_gamma_mV"] = float(var[s.sheet.graph.verts % n2].max())
            out["n_3d"] = int(a.dofmap.n)
    out["VG"] = np.array(VG)
    return out


# --- 3D probe / footprint / offset ------------------------------------------------------------------------------------
def d2_like_3d():
    x = np.linspace(0.0, 400.0, 81)
    layers = [Layer("hbn", "hBN", 20.0, 8, 3.0), Layer("wse2", "WSe2", 2.0, 4), Layer("hfo2", "HfO2", 9.22, 6),
              Layer("air", "vacuum", 20.0, 4, 2.0)]
    m2 = layered_mesh_2d(x, layers, gamma_below=0,
                         overrides=[RegionOverride("gate", "metal", (100.0, 300.0), (11.22, 21.22)),
                                    RegionOverride("spacer", "vacuum", (0.0, 100.0), (2.0, 11.22)),
                                    RegionOverride("spacer2", "vacuum", (300.0, 400.0), (2.0, 11.22))],
                         extra_interfaces=[("gamma_TOS", 2.0, [(0.0, 100.0), (300.0, 400.0)])])
    m3 = extrude_y(m2, np.linspace(0.0, 40.0, 5))
    el = {"G": m3.vertices_of_regions("gate"), "B": m3.vertices_of_boundary("bottom")}
    return m3, EnvironmentProbe(m3, el, d_max=15.0, interfaces=("gamma_TOS",))


def probe3d_checks() -> dict:
    m3, pr = d2_like_3d()
    out = {}
    r = pr.probe([200.0, 17.0, 0.0], [0.0, 0.0, 1.0])
    out["wse2"] = r.above.layers[0].thickness - 2.0
    out["hfo2"] = r.above.layers[1].thickness - 9.22
    out["gate"] = r.above.electrode[1] - 11.22
    ra = pr.probe([50.0, 23.0, 0.0], [0.0, 0.0, 1.0])
    out["tos"] = (ra.above.interfaces[0][1] if ra.above.interfaces else math.nan) - 2.0
    out["tos_under_gate"] = len(r.above.interfaces)
    th = math.radians(30.0)
    ro = pr.probe([200.0, 20.0, 0.0], [0.0, math.sin(th), math.cos(th)])
    out["oblique_y"] = ro.above.electrode[1] - 11.22 / math.cos(th)
    s = gfet(40.0, np.linspace(0.0, W3, 3))
    g = s.sheet.graph
    pg = EnvironmentProbe(s.mesh, {"G": s.mesh.vertices_of_regions("gate")}, d_max=40.0)
    xr = s.mesh.X_ref[g.verts, 0]
    sel = np.nonzero((xr > 370.0) & (xr < 580.0))[0]
    dt, de = [], []
    for k in sel:
        rr = pg.probe(g.X[k], g.normal[k])
        dt.append(rr.above.layers[0].thickness - T_HFO2_D1)
        de.append(rr.above.electrode[1] - T_HFO2_D1)
    out["curved_hfo2"] = float(np.max(np.abs(dt)))
    out["curved_gate"] = float(np.max(np.abs(de)))
    out["curved_n"] = int(sel.size)
    # footprint and offset-sheet measures in 3D
    gS = SheetGraph.from_mesh_interface(m3)
    fp = gS.X[:, 0] <= 50.0 + 1e-9
    w = footprint_weights(gS, np.nonzero(fp)[0])
    out["footprint_area"] = float(w.sum()) - 50.0 * 40.0
    sh = SheetDD(gS, [graphene("S1")], ConstantMobility(1.0, 1.0),
                 [FootprintContact("S", tuple(np.nonzero(fp)[0]))], SC)
    out["footprint_in_sheet"] = float(sh.lumped[0][2].sum()) - 50.0 * 40.0
    tos = offset_interface(m3, "gamma_TOS", sh, sigma_C_m2=1e-3)
    out["tos_area"] = float(tos.weights.sum()) - 200.0 * 40.0
    return out


# --- FGMRES iterations vs h (3D) --------------------------------------------------------------------------------------
def fgmres_3d(refine: int):
    n_y = 2 * refine
    s = gfet(0.0, np.linspace(0.0, W3, n_y + 1), h_x=10.0 / refine, refine=refine)
    a = s.asm
    from graphen_dd.core.assembler import EquilibriumPoisson
    a.V["G"], a.V["D"] = 0.5 / SC.U_T, 0.1 / SC.U_T
    eq = EquilibriumPoisson(a, 0.0)
    psi = eq.initial_guess()
    u = a.prepare(np.concatenate([psi, np.zeros(2 * s.sheet.graph.n_vertices)]))
    F, J = a.residual_jacobian(u)
    out = {"N": int(J.shape[0]), "N_Gamma": int(s.sheet.graph.n_vertices)}
    for amg in ("rs", "sa"):
        fs = make_solver("fieldsplit", dofmap=a.dofmap, amg=amg, tol=1e-10)
        r = fs.setup(J).solve(-F)
        out[amg] = int(r.iterations)
        out[f"{amg}_converged"] = bool(r.stats["converged"])
        out[f"{amg}_hist"] = fs.last_info["history"]
    if refine == 1:
        out["J"] = J
        out["dofmap_sizes"] = (a.K.shape[0], s.sheet.graph.n_vertices)
    return out


# --- run --------------------------------------------------------------------------------------------------------------
def run() -> StepReport | None:
    rep = StepReport(
        13, "threeD", title="3D/2D path on a built-in extruded mesh",
        purpose=("P1 tetrahedra with tensor permittivity, conforming y-extrusion of the built-in 2D meshes, "
                 "triangulated transport sheets (cotangent transmissibilities, mixed Voronoi areas, area-weighted "
                 "normals, RCM numbering, line contacts with dual lengths along the contact), surface Delaunay "
                 "check/flip, 3D environment probe, 3D footprints and offset sheets; the core (SheetDD, assembler, "
                 "Newton, linear solvers) is unchanged and dimension-agnostic (EQ-1)."))
    rep.add_input("3D devices", f"y-invariant extrusions of the step-11/12 GFETs, width {W3:g} nm, Neumann side walls, "
                                "line contacts at both sheet ends (lumped R_C W = 500 ohm um)")
    rep.add_input("MMS", "sphere: -Lap u + u = f, u = x^2 - y^2 (icosphere levels 1-5); cylinder: Laplace, "
                         "u = cos(2 theta) cosh(2y/R), Dirichlet end circles")

    # --- 1. measures, MR-2 ------------------------------------------------------------------------------------------
    m = measures_check()
    rep.check("structured rectangle surface mesh: dual areas = h_x h_y (halves/quarters on the boundary)", 0.0,
              m["rect_area_err"], tol=1e-12, mode="max")
    rep.check("structured rectangle surface mesh: T_kl = h_y/h_x, h_x/h_y, 0 on diagonals (half on the boundary)", 0.0,
              m["rect_T_err"], tol=1e-12, mode="max")
    rep.check("equilateral mesh: interior T_kl = 1/sqrt(3), dual area sqrt(3)/2 h^2", 0.0,
              max(m["equilateral_T_err"], m["equilateral_area_err"]), tol=1e-12, mode="max")
    rep.check("icosphere: mixed Voronoi areas sum to the polyhedral area", 0.0, m["sphere_area_sum_err"], tol=1e-13,
              mode="max", note=f"vs 4 pi R^2: {m['sphere_area_vs_4piR2']:.1e} (level 3)")
    g0, g1, nflip = flip_case()
    n0, n1 = len(g0.check()["negative_T_edges"]), len(g1.check()["negative_T_edges"])
    rep.check("MR-2: negative transmissibilities detected on a perturbed mesh and removed by Delaunay flips", True,
              n0 > 0 and n1 == 0 and abs(g1.area.sum() - 100.0) < 1e-10, mode="bool",
              note=f"{n0} negative edges -> {n1} after {nflip} flips; area preserved")
    _fig_dual(rep, g0, g1)

    # --- 2. T-8 -------------------------------------------------------------------------------------------------------
    ms, mc = mms_sphere(), mms_cylinder()
    rep.check("T-8 sphere: observed L2 order of the surface FV operator", 2.0, order(ms), tol=0.1, mode="abs",
              note=", ".join(f"{e:.2e}" for _, e, _ in ms))
    rep.check("T-8 cylinder: observed L2 order (Dirichlet ends)", 2.0, order(mc), tol=0.1, mode="abs",
              note=", ".join(f"{e:.2e}" for _, e, _ in mc))
    _fig_mms(rep, ms, mc)
    I3, I2p, ok = cylinder_resistor()
    rep.check("sheet resistor on a cylinder (nonlinear SG, V = 0.3 V) = 2D/1D resistor x polygon perimeter", 0.0,
              abs(I3 / I2p - 1), tol=1e-10, mode="max", note=f"I = {I3:.4e} A")

    # --- 3. T-7 -------------------------------------------------------------------------------------------------------
    t7 = parallel_map(t7_case, [0.0, 40.0])
    for res, A, tol in zip(t7, (0.0, 40.0), (0.01, 0.02)):
        dev = float(np.max(np.abs(res["3d"] / res["2d"] - 1)))
        rep.check(f"T-7 EQ-1: I_3D/2D = W I_2D/1D, {'planar' if A == 0 else 'curved (A = 40 nm)'} GFET, V_G 0-1 V",
                  0.0, dev, tol=tol, mode="max", note=f"N_3D = {res['n_3d']}; psi y-variation on Gamma "
                                                      f"{res['y_variation_gamma_mV']:.2f} mV, max "
                                                      f"{res['y_variation_mV']:.1f} mV at the gate corners; "
                                                      f"conservation {res['cons_3d']:.1e}")
    _fig_equiv(rep, t7)

    # --- 4. probe / footprint / offset --------------------------------------------------------------------------------
    pc = probe3d_checks()
    rep.check("T-14 3D (extruded D2 stack): WSe2 / HfO2 thickness and gate distance", 0.0,
              max(abs(pc["wse2"]), abs(pc["hfo2"]), abs(pc["gate"])), tol=TOL_NM, unit="nm", mode="max")
    rep.check("T-14 3D: TOS sheet crossed at 2.0 nm in the access region, not under the gate", 0.0,
              abs(pc["tos"]) + pc["tos_under_gate"], tol=TOL_NM, unit="nm", mode="max")
    rep.check("T-14 3D: oblique ray (30 deg in the y-z plane) hits the gate at 11.22/cos(theta)", 0.0,
              abs(pc["oblique_y"]), tol=TOL_NM, unit="nm", mode="max")
    rep.check("T-14 3D curved stack (A = 40 nm): HfO2 thickness and gate distance along the vertex normals", 0.0,
              max(pc["curved_hfo2"], pc["curved_gate"]), tol=TOL_NM, unit="nm", mode="max",
              note=f"{pc['curved_n']} Gamma vertices under the gate")
    rep.check("3D footprint weights and offset (TOS) sheet weights sum to their areas", 0.0,
              max(abs(pc["footprint_area"]), abs(pc["footprint_in_sheet"]), abs(pc["tos_area"])), tol=1e-9,
              unit="nm^2", mode="max")

    # --- 5. FGMRES vs h in 3D -----------------------------------------------------------------------------------------
    fr = parallel_map(fgmres_3d, [1, 2, 4])
    its = [r["rs"] for r in fr]
    rep.check("FGMRES + fieldsplit (Ruge-Stuben AMG on psi, LU on Gamma) in 3D: iterations under h -> h/4 "
              "(<= 1.5x the coarse count)", max(its[0], 1), max(its), tol=1.5 * its[0], mode="max",
              note="iterations " + " / ".join(map(str, its)) + " for N = " + " / ".join(str(r["N"]) for r in fr) +
                   "; smoothed aggregation " + " / ".join(str(r["sa"]) for r in fr))
    rep.check("FGMRES converged on all 3D meshes", True, all(r["rs_converged"] for r in fr), mode="bool")
    _fig_fgmres(rep, fr)
    _fig_spy3d(rep, fr[0])

    rep.assumptions += [
        "A-1301: prisms of the y-extrusion are split by the minimum-index rule (a < b < c: (a,b,c,c'), (a,b,b',c'), "
        "(a,a',b',c')), which cuts every quadrilateral face along p - q' (p < q) from both sides (conforming).",
        "A-1302: line-contact weights in 3D/2D are the dual lengths along the contact line only (boundary edges along "
        "the side walls do not count); with the full boundary dual length the corner vertices over-weight the "
        "contact (T-7 deviation 1.7 % instead of 4e-6).",
        "A-1303: the 3D footprint and offset-sheet weights are mixed Voronoi areas of the triangles fully inside the "
        "footprint / sheet; Gamma vertices are renumbered by RCM on the surface graph.",
        "A-1304: Delaunay flips are extrinsic (combinatorial flips of the embedded triangles), valid for nearly flat "
        "neighbourhoods before volume meshing; intrinsic flips for strongly curved discrete surfaces follow with the "
        "gmsh path (step 15).",
    ]
    rep.limitations += [
        "Heterojunction TE/TFE edges (step 10) and the edge-integrated split mobility (step 8) are verified in 2D/1D "
        "only; on 3D/2D sheets the TFE field path and the ballistic segment length need the surface parametrization "
        "(workflow phase).",
        "No PCFIELDSPLIT/hypre (DEV-008): the 3D iterative path is the in-house FGMRES fieldsplit with pyamg.",
        "3D meshes here are y-invariant extrusions; general tetrahedral meshes (gmsh/TetGen) arrive in steps 14-15.",
    ]
    rep.tests += ["tests/unit/test_threeD.py"]
    if is_root():
        rep.finalize()
    return rep


# --- figures --------------------------------------------------------------------------------------------------------
def _dual_polys(g):
    P = g.X[g.tris][:, :, :2]
    polys = []
    for t in range(P.shape[0]):
        a, b, c = P[t]
        A2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        ang = []
        for j in range(3):
            u, v = P[t, (j + 1) % 3] - P[t, j], P[t, (j + 2) % 3] - P[t, j]
            ang.append(np.dot(u, v))
        ob = [j for j in range(3) if ang[j] < 0]
        if ob:
            j = ob[0]
            C = 0.5 * (P[t, (j + 1) % 3] + P[t, (j + 2) % 3])
        else:
            d = 2 * A2
            ax, ay, bx, by, cx, cy = a[0], a[1], b[0], b[1], c[0], c[1]
            C = np.array([((ax ** 2 + ay ** 2) * (by - cy) + (bx ** 2 + by ** 2) * (cy - ay) + (cx ** 2 + cy ** 2) *
                           (ay - by)) / d, ((ax ** 2 + ay ** 2) * (cx - bx) + (bx ** 2 + by ** 2) * (ax - cx) +
                                            (cx ** 2 + cy ** 2) * (bx - ax)) / d])
        for j in range(3):
            pj, pk, pl = P[t, j], P[t, (j + 1) % 3], P[t, (j + 2) % 3]
            polys.append([pj, 0.5 * (pj + pk), C, 0.5 * (pj + pl)])
    return polys


def _fig_dual(rep, g0, g1):
    from matplotlib.collections import LineCollection, PolyCollection

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, g, t in zip(axs, (g0, g1), ("perturbed mesh", "after Delaunay flips")):
        pc = PolyCollection(_dual_polys(g), facecolors="none", edgecolors="C0", linewidths=0.4)
        ax.add_collection(pc)
        segs = g.X[g.edges][:, :, :2]
        neg = g.T < -1e-12 * np.abs(g.T).max()
        ax.add_collection(LineCollection(segs[~neg], colors="0.3", linewidths=0.6))
        ax.add_collection(LineCollection(segs[neg], colors="r", linewidths=2.0))
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-0.5, 10.5)
        ax.set_aspect("equal")
        ax.set_title(f"{t}: {int(neg.sum())} edges with T_kl < 0 (red)", fontsize=8)
    rep.save_figure(fig, "surface_dual_cells.png", "Triangulated sheet (grey) with the mixed Voronoi dual cells "
                    "(blue); non-Delaunay edges with negative transmissibility in red (MR-2), removed by edge flips.",
                    None)
    plt.close(fig)


def _fig_mms(rep, ms, mc):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for rows, lab, c in ((ms, "sphere (icosphere levels 1-5)", "C0"), (mc, "cylinder (structured)", "C1")):
        h, e = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        ax.loglog(h, e, "o-", color=c, label=f"{lab}: order {order(rows):.2f}")
    hh = np.array([0.03, 0.6])
    ax.loglog(hh, 0.4 * hh ** 2, "k--", lw=0.8, label="O(h^2)")
    ax.set_xlabel("mean edge length h / R")
    ax.set_ylabel("L2 error (dual-area weighted)")
    ax.legend(fontsize=7)
    rep.save_figure(fig, "mms_convergence.png", "T-8: manufactured solutions of the surface FV (cotangent / mixed "
                    "Voronoi) operator on a sphere and a cylinder.",
                    {"sphere_h": [r[0] for r in ms], "sphere_err": [r[1] for r in ms],
                     "cyl_h": [r[0] for r in mc], "cyl_err": [r[1] for r in mc]})
    plt.close(fig)


def _fig_equiv(rep, t7):
    fig, axs = plt.subplots(2, 1, figsize=(5.5, 5.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    cols = {"V_G": t7[0]["VG"]}
    for res, lab, c in zip(t7, ("planar", "curved A = 40 nm"), ("C0", "C3")):
        axs[0].plot(res["VG"], res["2d"], "-", color=c, label=f"2D/1D, {lab}")
        axs[0].plot(res["VG"], res["3d"], "o", color=c, mfc="none", label=f"3D/2D / W, {lab}")
        axs[1].semilogy(res["VG"], np.abs(res["3d"] / res["2d"] - 1), "o-", color=c)
        cols[f"I2d_{lab}"], cols[f"I3d_{lab}"] = res["2d"], res["3d"]
    axs[1].axhline(0.01, color="C0", ls="--", lw=0.8, label="1 % (planar)")
    axs[1].axhline(0.02, color="C3", ls="--", lw=0.8, label="2 % (curved)")
    axs[0].set_ylabel("I_D / W [A/m] (V_DS = 0.1 V)")
    axs[0].legend(fontsize=7)
    axs[1].set_xlabel("V_G [V]")
    axs[1].set_ylabel("|I_3D/(W I_2D) - 1|")
    axs[1].legend(fontsize=7)
    rep.save_figure(fig, "equivalence_3d_2d.png", f"T-7 (EQ-1): y-invariant 3D/2D GFET (W = {W3:g} nm, Neumann side "
                    "walls) vs. the 2D/1D device, planar and curved Gamma.", cols)
    plt.close(fig)


def _fig_fgmres(rep, fr):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    N = [r["N"] for r in fr]
    axs[0].semilogx(N, [r["rs"] for r in fr], "o-", label="Ruge-Stuben AMG")
    axs[0].semilogx(N, [r["sa"] for r in fr], "s--", label="smoothed aggregation")
    axs[0].set_xlabel("number of unknowns N (3D, refinement 1, 2, 4)")
    axs[0].set_ylabel("FGMRES iterations (tol 1e-10)")
    axs[0].legend(fontsize=7)
    for r in fr:
        axs[1].semilogy(r["rs_hist"], label=f"N = {r['N']}")
    axs[1].set_xlabel("iteration")
    axs[1].set_ylabel("relative residual")
    axs[1].legend(fontsize=7)
    rep.save_figure(fig, "fgmres_iterations_vs_h.png", "FGMRES with the psi | Gamma fieldsplit preconditioner on "
                    "the 3D/2D GFET Jacobian (V_G = 0.5 V, V_DS = 0.1 V) under uniform refinement.",
                    {"N": N, "rs": [r["rs"] for r in fr], "sa": [r["sa"] for r in fr]})
    plt.close(fig)


def _fig_spy3d(rep, r):
    from graphen_dd.core.dofmap import DofMap

    J = r["J"]
    dm = DofMap.coupled(*r["dofmap_sizes"])
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
    spy_blocks(axs[0], J, dm, markersize=0.2)
    axs[0].set_title(f"3D/2D Jacobian, field-blocked: N = {J.shape[0]}, nnz = {J.nnz}", fontsize=8)
    spy_blocks(axs[1], J, None, rcm_permutation(J), markersize=0.2)
    axs[1].set_title("RCM ordering", fontsize=8)
    rep.save_figure(fig, "spy_3d.png", "Sparsity of the coupled 3D/2D Jacobian (psi | phi_n | phi_p) and after RCM.",
                    None)
    plt.close(fig)


if __name__ == "__main__":
    run()
