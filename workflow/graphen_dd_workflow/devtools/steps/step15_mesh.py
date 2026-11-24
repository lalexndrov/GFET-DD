"""Step 15: mesh module M2 - gmsh driver, semi-structured conformal shell, size fields, C-3 files, MR-1 ...
MR-10 checks, re-run of the core verification problems (steps 3-13) on gmsh meshes, adaptivity cycles (gmsh only,
DEV-009)."""

from __future__ import annotations

import math
import time

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.devtools.cases import equilibrium_start, graphene
from graphen_dd.linsolve.api import make_solver
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve
from graphen_dd.physics.recombination import FermiLevelRelaxation
from graphen_dd.post.currents import terminal_quantities

from graphen_dd_workflow.devtools import mesh_reruns as R
from graphen_dd_workflow.devtools.geometry_cases import case_template
from graphen_dd_workflow.devtools.report import workflow_report
from graphen_dd_workflow.geometry.template import Bend
from graphen_dd_workflow.meshing import quality as Q
from graphen_dd_workflow.meshing import structures as ST
from graphen_dd_workflow.meshing.adapt import adapt_loop
from graphen_dd_workflow.meshing.gmsh_driver import extrude
from graphen_dd_workflow.meshing.io import read_mesh, write_mesh
from graphen_dd_workflow.meshing.sizing import MeshSpec

CASES = ("D1", "D1-CAL", "D2", "D3", "D1_A40", "D2_A20", "D1_arc", "D1_step")
SC = R.SC
UT = SC.U_T


def exact_rows(res) -> float:
    """Max distance of every shell vertex from its offset row zeta_lo + j (zeta_hi - zeta_lo)/n (exact normals)."""
    geom, mesh = res.geometry, res.mesh
    b = geom.builder
    worst = 0.0
    z = 0.0
    lay = []
    for l in geom.stack:
        lay.append((l, z, z + l.thickness))
        z += l.thickness
    z = 0.0
    for l in reversed(geom.substrate[1:]):
        lay.append((l, z - l.thickness, z))
        z -= l.thickness
    for l, lo, hi in lay:
        v = np.unique(mesh.cells[mesh.cell_region == mesh.region_id(l.name)])
        _, d = b.foot(mesh.X[v])
        n = res.spec.layer_count(l.name, l.thickness)
        rows = np.linspace(lo, hi, n + 1)
        worst = max(worst, float(np.max(np.min(np.abs(d[:, None] - rows[None, :]), axis=1))))
    return worst


def footprint_facets(res) -> int:
    return sum(max(0, len(v) - 1) for v in res.gamma["footprints"].values())


def _draw_mesh(ax, res, xl=None, zl=None, lw=0.15):
    m = res.mesh
    cols = {"SiO2": "#cfe3f5", "HfO2": "#f6d58e", "Al2O3": "#f2c6a0", "hBN": "#c8e6c9", "WSe2": "#7fcdc3",
            "SiC": "#d6d6d6", "vacuum": "#ffffff"}
    from matplotlib.collections import PolyCollection

    mats = {rid: m.tags["region_material"][nm] for rid, nm in m.tags["cell_regions"].items()}
    P = m.X[m.cells]
    if xl is not None:
        c = P.mean(axis=1)
        sel = (c[:, 0] > xl[0] - 50) & (c[:, 0] < xl[1] + 50) & (c[:, 1] > zl[0] - 50) & (c[:, 1] < zl[1] + 50)
    else:
        sel = np.ones(len(P), bool)
    fc = [cols.get(mats[int(r)], "#eee") for r in m.cell_region[sel]]
    ax.add_collection(PolyCollection(P[sel], facecolors=fc, edgecolors="#333333", linewidths=lw))
    X = m.X[res.gamma["order"]]
    ax.plot(X[:, 0], X[:, 1], "k-", lw=1.4)
    box = res.geometry.data["box"]
    ax.set_xlim(xl or box["x"])
    ax.set_ylim(zl or box["z"])
    ax.set_aspect("equal")
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("z [nm]")


def run():
    from graphen_dd.parallel.mpi import is_root

    if not is_root():                     # serial step: under mpiexec only rank 0 runs (shared results.h5 files)
        return None
    rep = workflow_report(15, "mesh", "Mesh module M2 (gmsh driver, conformal shell, MR checks, re-runs, adaptivity)",
                          "Fitted, tagged simplicial meshes of the step-14 geometries with gmsh only (owner decision "
                          "DEV-009, no TetGen / MMG): exact Gamma node distribution from the MR-3 size function, "
                          "semi-structured conformal shell whose rows are exact offsets of Gamma (transfinite strips), "
                          "unstructured remainder with MR-5 grading, C-3 files (XDMF + tags.json), MR-1 ... MR-10 "
                          "checks, the core verification problems of steps 3-13 re-run on gmsh meshes with the "
                          "original tolerances, and an adaptivity loop (MR-9) with solution transfer.")
    spec = MeshSpec()
    rep.add_input("size function", f"h_gamma {spec.h_gamma} nm, h_fine {spec.h_fine} nm within {spec.fine_radius} nm "
                  f"of feature points, h <= R/10 on bends, h_margin {spec.h_margin} nm, grading {spec.grading}")
    rep.add_input("shell", f">= {spec.min_layers} element layers per conformal layer (>= {spec.min_layers_thin} for "
                  f"layers < {spec.thin_t} nm), element thickness <= h_gamma; transfinite strips, diagonal 'Left'")
    rep.add_input("remainder", f"gmsh Frontal-Delaunay, h = min(h_gamma + {spec.bulk_grading} d, 0.75 h_cap), h_cap = "
                  f"{spec.h_back} nm below Gamma / {spec.h_top} nm above")
    rep.add_input("3D", f"y-extrusion of the 2D mesh (conforming prism split), h_y = {spec.h_y} nm (MR-8)")
    rep.add_input("cases", ", ".join(CASES) + "; 3D: D1, D2_A20 extruded (W = 100 nm)")

    # --- meshes and MR checks ---------------------------------------------------------------------------------------
    results, qual, times = {}, {}, {}
    for c in CASES:
        t0 = time.perf_counter()
        res = R.meshed(case_template(c))
        times[c] = time.perf_counter() - t0
        results[c] = res
        qual[c] = Q.report(res)
    for c in ("D1", "D2_A20"):
        r3 = extrude(results[c], W=100.0)
        results[f"{c}_3d"] = r3
        qual[f"{c}_3d"] = Q.report(r3)
    allq = list(qual.values())
    q2 = [qual[c] for c in CASES]
    rep.check("MR-1: every Gamma / Gamma_c facet is a facet of the bulk mesh (all 2D and 3D cases)", 0,
              sum(i["in_0_cells"] for q in allq for i in q["MR-1"]["interfaces"].values()), tol=0, mode="max")
    fp_ok = all(qual[c]["MR-1"]["interfaces"]["gamma"]["in_1_cell"] == footprint_facets(results[c]) for c in CASES)
    rep.check("MR-1: interior Gamma facets shared by 2 cells, footprint facets (top contacts) by 1 cell", True, fp_ok,
              mode="bool")
    rep.check("MR-1 / MR-7: untagged exterior facets and non-manifold facets (all cases)", 0,
              sum(q["MR-1"]["untagged_exterior_facets"] + q["MR-1"]["non_manifold_facets"] for q in allq), tol=0,
              mode="max")
    rep.check("MR-2: negative transmissibility edges on Gamma (3D extruded D1, D2_A20; trivially 0 in 2D)", 0,
              sum(qual[k]["MR-2"]["negative_T_edges"] for k in ("D1_3d", "D2_A20_3d")), tol=0, mode="max")
    rep.check("MR-3: Gamma edge length within the fine radius of feature points <= h_fine", spec.h_fine,
              max(q["MR-3"]["h_max_near_features"] for q in q2), tol=spec.h_fine + 1e-9, unit="nm", mode="max")
    rep.check("MR-3: Gamma edge length in the sheet <= h_gamma (chord on bends)", spec.h_gamma,
              max(q["MR-3"]["h_max_sheet"] for q in q2), tol=spec.h_gamma * 1.15, unit="nm", mode="max",
              note="chord of an edge of xi-length h_gamma on a slope; MR-3 limit 5 nm")
    rep.check("MR-3: h / R on bends <= 1/10", 0.1, max(q["MR-3"]["h_over_R_max"] for q in q2), tol=0.1, mode="max")
    lay = [(c, n, v["element_layers"], v["thickness"]) for c in CASES for n, v in qual[c]["MR-4"].items()]
    ok4 = all(L >= (2 if t < spec.thin_t else 3) for _, _, L, t in lay)
    rep.check("MR-4: element layers per conformal layer >= 3 (>= 2 across 2 nm WSe2)", True, ok4, mode="bool",
              note="min " + ", ".join(sorted({f"{n} {L}" for _, n, L, _ in lay})))
    rep.check("conformal shell rows = exact offsets of Gamma (max distance of shell vertices from their row)", 0.0,
              max(exact_rows(results[c]) for c in CASES), tol=1e-6, unit="nm", mode="max",
              note="gmsh transfinite interpolation in floating point")
    rep.check("Gamma nodes on the exact profile (max normal distance)", 0.0,
              max(float(np.max(np.abs(results[c].gamma["dist"]))) for c in CASES), tol=1e-9, unit="nm", mode="max")
    rep.check("MR-5: largest substrate edge at the back plane <= 50 nm", 50.0,
              max(q["MR-5"]["h_max_back"] for q in q2), tol=50.0, unit="nm", mode="max")
    rep.check("MR-5: largest air edge at the box top <= 100 nm", 100.0, max(q["MR-5"]["h_max_top"] for q in q2),
              tol=100.0, unit="nm", mode="max")
    rep.check("MR-6: all triangles positively oriented (2D)", True,
              all(v["positive"] for q in q2 for k, v in q["MR-6"].items() if k != "all"), mode="bool")
    rep.check("MR-6: max aspect ratio of the 2D triangles <= 20", 20.0, max(q["MR-6"]["all"]["max_aspect"] for q in q2),
              tol=20.0, mode="max", note=f"min angle {min(q['MR-6']['all']['min_angle_deg'] for q in q2):.1f} deg")
    rep.check("MR-10: cells straddling two conformal layers (all cases)", 0,
              sum(q["MR-10"]["straddling_cells"] for q in allq), tol=0, mode="max")
    rep.check("MR-10: exported layer normal vs analytic offset-surface normal, max |dn|", 0.0,
              max(q["MR-10"]["normal_max_dev"] for q in allq), tol=1e-12, mode="max")
    # C-3 files
    out = rep.dir / "meshes"
    rt = 0.0
    for c in ("D1", "D2", "D3", "D1_A40"):
        write_mesh(results[c], out / c)
        m2 = read_mesh(out / c)
        m = results[c].mesh
        same = (np.array_equal(m2.cells, m.cells) and np.array_equal(m2.cell_region, m.cell_region)
                and np.array_equal(m2.boundary_facets, m.boundary_facets) and np.array_equal(m2.boundary_id,
                                                                                              m.boundary_id)
                and np.array_equal(m2.interface_facets, m.interface_facets) and m2.tags["facet_interfaces"] ==
                m.tags["facet_interfaces"])
        rt = max(rt, float(np.max(np.abs(m2.X - m.X))) + float(np.max(np.abs(m2.cell_normal - m.cell_normal)))
                 + (0.0 if same else math.inf))
    rep.check("C-3 round trip (mesh.xdmf + facets.xdmf + tags.json -> MeshModel): max difference", 0.0, rt, tol=0.0,
              mode="max")
    rep.files.append(("meshes/<case>/", "mesh.xdmf (+ .h5), facets.xdmf, tags.json, gamma.csv for D1, D2, D3, D1_A40"))

    # --- re-runs of steps 3-13 on gmsh meshes -------------------------------------------------------------------------
    twin = R.meshed(ST.builtin_twin_gfet())
    for kind in ("ideal", "lumped"):
        o = R.ohm_on_gamma(twin, kind)
        rep.check(f"[step 3] Ohm's law on the graded gmsh Gamma (h = {o['h_min']:.2f}-{o['h_max']:.2f} nm), {kind} "
                  "contacts", 0.0, o["rel"], tol=1e-8, mode="max", note=f"conservation {o['cons']:.1e}, edge-current "
                  f"constancy {o['edge_const']:.1e} (tol 1e-12 / 1e-10)")
    cg = R.cgg_moscap("S1")
    rep.check("[step 4] T-1 C_gg(V_G) vs analytic series, S1, gmsh MOS capacitor, V_G in [-1, 1] V", 0.0,
              cg["max_rel"], tol=5e-3, mode="max")
    ga = R.gauss_law(twin)
    rep.check("[step 4] discrete Gauss law, gated strip with gate block and air (gmsh, V_G = 1 V)", 0.0, ga["gauss"],
              tol=1e-12, mode="max")
    fd = R.jacobian_fd(twin)
    rep.check("[step 4] coupled Jacobian vs central FD (120 random free columns, random state, gmsh)", 0.0, fd["fd"],
              tol=1e-7, mode="max", note=f"psi block asymmetry {fd['psi_block_asym']:.1e}")
    rep.check("[step 5] T-3 equilibrium: max edge current, random sheet charges and work functions (gmsh)", 0.0,
              R.t3_equilibrium(twin), tol=1e-12, mode="max")
    vb = R.gfet_vs_builtin(twin)
    rep.check("[step 5] GFET transfer (V_DS = 0.1 V, V_G = -0.5 ... 1 V): gmsh vs built-in mesh", 0.0, vb["max_rel"],
              tol=0.01, mode="max", note=f"N = {vb['n_gmsh']} (gmsh, h_Gamma 1-2 nm) vs {vb['n_builtin']} "
                                         "(built-in, h_x = 5 nm); discretisation difference")
    cr = R.conservation_and_rate(twin)
    rep.check("[step 5] current conservation at V_DS = 1 V (V_G = -0.5, 0, 0.5 V, gmsh)", 0.0, cr["cons"], tol=1e-8,
              mode="max")
    rep.check("[step 5] quadratic Newton convergence (gmsh, V_G = 0.5, V_DS = 1 V)", 2.0, cr["q"], tol=0.5,
              mode="abs")
    pd = R.probe_d2(results["D2_A20"])
    rep.check("[step 8] T-14 probe on the curved gmsh D2 stack: WSe2 / HfO2 / hBN thickness, gate and TOS distance "
              "along the normals (max deviation)", 0.0,
              max(pd["wse2"], pd["hfo2"], pd["hbn"], pd["gate"], pd["tos"]), tol=0.05, unit="nm", mode="max")
    rep.check("[step 8] TOS sheet hit under the gate (TOS gate overlap 0)", 0, pd["tos_under_gate"], tol=0, mode="max")
    pc = R.probe_curved(R.meshed(ST.builtin_twin_gfet(t_air=120.0, bends=(Bend(A=40.0),))))
    rep.check("[step 11] T-14 curved stack A = 40 nm (gmsh): HfO2 thickness and gate distance along the normal", 0.0,
              max(pc["thickness"], pc["gate"]), tol=0.05, unit="nm", mode="max", note=f"{pc['n']} vertices")
    tl = R.tlm_footprints(results["D1"])
    rep.check("[step 9] T-2 TLM on the gmsh D1 footprints (L_c = L_T = 200 nm): R_C W vs sqrt(rho_c R_sh) coth(1)",
              tl["expected"] * 1e6, tl["RCW"] * 1e6, tol=0.01, unit="ohm um", mode="rel")
    te = R.te_on_gamma(results["D3"])
    rep.check("[step 10] TE limit QFSG/SEG/QFSG on the gmsh D3 Gamma vs analytic two-junction series", 0.0,
              te["max_rel"], tol=0.02, mode="max", note=f"{te['n_junction_edges']} junction edges")
    t5 = R.t5_curved(results["D1_A40"])
    rep.check("[step 11] T-5 curved gmsh Gamma (A = 40 nm) = straight resistor with the same edge lengths", 0.0,
              t5["same_edges"], tol=1e-12, mode="max", note=f"chord defect vs arc length {t5['chord_defect']:.1e}")
    for mat in ("HfO2", "hBN"):
        cx = R.local_cox(mat)
        rep.check(f"[step 11] local C_ox at a hill (arc train R = 50 nm, t = 17.6 nm, {mat}, gmsh) vs coaxial",
                  cx["hill_exp"], cx["hill"], tol=0.02, mode="rel")
        rep.check(f"[step 11] local C_ox in a valley ({mat}, gmsh) vs coaxial", cx["valley_exp"], cx["valley"],
                  tol=0.02, mode="rel")
    bk = R.backends(twin)
    rep.check("[step 12] PARDISO, FGMRES fieldsplit and static condensation vs SuperLU + refinement on the gmsh "
              "Jacobian (V_G = 0.5, V_DS = 0.5 V)", 0.0,
              max(v["rel_diff"] for k, v in bk.items() if k != "fingerprint"), tol=1e-9, mode="max",
              note=f"FGMRES {bk['fieldsplit_gs']['iterations']} it.")
    fp = bk["fingerprint"]
    rep.check("[step 12] fingerprint: psi block numerically symmetric, phi_n / phi_p blocks Z-matrices (gmsh)", True,
              bool(fp["symmetry"]["psi"]["numeric"] < 1e-12 and fp["sign"]["phin"]["z_matrix"]
                   and fp["sign"]["phip"]["z_matrix"]), mode="bool",
              note=f"psi block Z-matrix: {fp['sign']['psi']['z_matrix']} (unstructured remainder not Delaunay)")
    t7 = R.t7_gmsh(twin)
    rep.check("[step 13] T-7 extruded gmsh mesh (W = 40 nm) vs 2D x W, V_G = 0 / 0.5 / 1 V", 0.0, t7["max_rel"],
              tol=0.01, mode="max", note=f"N = {t7['n_3d']} / {t7['n_2d']}")
    rep.save_csv("cgg_gmsh_moscap.csv", {"V_G": cg["V"], "C_gg_F_m2": cg["C"], "C_gg_analytic_F_m2": cg["C_ana"]},
                 description="step-4 T-1 on the gmsh MOS capacitor")
    rep.save_csv("gfet_gmsh_vs_builtin.csv",
                 {"V_G": vb["VG"], "I_D_gmsh_A": vb["gmsh"], "I_D_builtin_A": vb["builtin"]},
                 description="step-5 GFET transfer at V_DS = 0.1 V, W = 1 um")

    # --- adaptivity ---------------------------------------------------------------------------------------------------
    tpl = ST.builtin_twin_gfet()
    VG, VD = 0.5, 1.0

    def build(res):
        return ST.gfet(res, [graphene("S1p")], recombination=FermiLevelRelaxation(1e-12 / SC.t0))

    def solve(st, u0):
        a = st.asm
        if u0 is None:
            u = ramp(a, equilibrium_start(st), {"G": VG}, solver=make_solver("pardiso")).u
            u = ramp(a, u, {"D": VD}, solver=make_solver("pardiso")).u
            it = -1
        else:
            a.V.update({"G": VG / UT, "D": VD / UT})
            r = newton_solve(a, u0, NewtonPolicy(max_iter=60), solver=make_solver("pardiso"))
            if not r.converged:
                raise RuntimeError("Newton from the transferred state failed: " + r.reason)
            u, it = r.u, r.iterations
        return u, {"qoi": terminal_quantities(a, u, 1e-6)["current"]["D"], "newton_from_transfer": it}

    ref = R.meshed(tpl, MeshSpec(h_gamma=0.5, h_fine=0.5))
    Iref = solve(build(ref), None)[1]["qoi"]
    uni = []
    for h in (10.0, 5.0, 2.5, 1.25):
        r = R.meshed(tpl, MeshSpec(h_gamma=h, h_fine=h))
        uni.append((r.gamma["order"].size, abs(solve(build(r), None)[1]["qoi"] / Iref - 1), h))
    tol = 0.25
    cyc = adapt_loop(lambda sp: R.meshed(tpl, sp), build, solve, MeshSpec(h_gamma=10.0, h_fine=10.0), cycles=5,
                     tol=tol, h_min=0.25)
    err = [abs(c["qoi"] / Iref - 1) for c in cyc]
    its = [c["newton_from_transfer"] for c in cyc[1:]]
    rep.check("MR-9 adaptivity: Newton from the transferred (P1-interpolated) state converges in every cycle", True,
              all(i >= 0 for i in its), mode="bool", note=f"iterations {its}")
    rep.check("MR-9 adaptivity: final max indicator <= 1.1 x tol (tol = 0.25 U_T)", 1.1 * tol, cyc[-1]["eta_max"],
              tol=1.1 * tol, mode="max", note="eta_max per cycle " + ", ".join(f"{c['eta_max']:.2f}" for c in cyc))
    rep.check("MR-9 adaptivity: I_D error vs reference (h = 0.5 nm) reduced >= 5x from the coarse start", 0.2,
              err[-1] / err[0], tol=0.2, mode="max",
              note=f"{err[0]:.1e} (N_Gamma = {cyc[0]['n_gamma']}) -> {err[-1]:.1e} (N_Gamma = {cyc[-1]['n_gamma']}); "
                   f"uniform 2.5 / 1.25 nm: {uni[-2][1]:.1e} / {uni[-1][1]:.1e} at N_Gamma = {uni[-2][0]} / "
                   f"{uni[-1][0]}")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for c in cyc:
        ax[0].semilogy(c["xm"], c["h"], drawstyle="steps-mid", lw=1.0, label=f"cycle {c['cycle']} (N = {c['n_gamma']})")
    for xg in (350.0, 600.0):
        ax[0].axvline(xg, color="#999", ls=":", lw=0.8)
    ax[0].set_xlabel("x [nm]")
    ax[0].set_ylabel("Gamma edge length h [nm]")
    ax[0].set_title("Gamma size per adaptivity cycle (gate edges dotted)")
    ax[0].legend(fontsize=7)
    ax[1].loglog([u[0] for u in uni], [u[1] for u in uni], "o-", label="uniform h = 10, 5, 2.5, 1.25 nm")
    ax[1].loglog([c["n_gamma"] for c in cyc], err, "s-", label=f"adaptive (indicator tol {tol} U_T)")
    ax[1].set_xlabel("Gamma vertices")
    ax[1].set_ylabel("|I_D / I_D,ref - 1|")
    ax[1].set_title("I_D at V_G = 0.5 V, V_DS = 1 V (pinch-off, R1 1 ps)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    rep.save_figure(fig, "adaptivity_cycles.png", caption="MR-9 loop on the twin GFET: Gamma edge length per cycle and "
                    "the drain-current error vs the number of Gamma vertices, adaptive vs uniform refinement")
    plt.close(fig)
    rep.save_csv("adaptivity_cycles.csv", {"cycle": [c["cycle"] for c in cyc], "n_gamma": [c["n_gamma"] for c in cyc],
                                           "n": [c["n"] for c in cyc], "I_D_A_per_um": [c["qoi"] for c in cyc],
                                           "rel_err": err, "eta_max": [c["eta_max"] for c in cyc],
                                           "newton_from_transfer": [c["newton_from_transfer"] for c in cyc]},
                 description="adaptivity cycles (I_ref from h = 0.5 nm)")

    # --- figures ------------------------------------------------------------------------------------------------------
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.1])
    a0 = fig.add_subplot(gs[0, :])
    _draw_mesh(a0, results["D1"], lw=0.05)
    a0.set_title(f"D1 mesh: {results['D1'].mesh.n_vertices} vertices, {results['D1'].mesh.n_cells} triangles, "
                 f"{results['D1'].gamma['order'].size} Gamma vertices")
    for k, (xl, zl, lab) in enumerate((((180, 240), (-20, 30), "contact edge (footprint end, pad wall)"),
                                       ((430, 470), (-12, 30), "gate edge: HfO2 shell (9 rows), graded remainder"))):
        ax = fig.add_subplot(gs[1, k])
        _draw_mesh(ax, results["D1"], xl, zl)
        ax.set_title(lab, fontsize=9)
    fig.tight_layout()
    rep.save_figure(fig, "mesh_D1_overview.png", caption="D1 template mesh (gmsh, h_Gamma 1-2 nm) with zooms")
    plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    _draw_mesh(ax[0], results["D2_A20"], (425, 475), (-30, 25))
    ax[0].set_title("D2 (A = 20 nm): hBN 13 / WSe2 2 / HfO2 5 rows", fontsize=9)
    _draw_mesh(ax[1], results["D1_A40"], (430, 520), (-15, 75))
    ax[1].set_title("D1 A = 40 nm: rows along the exact normals", fontsize=9)
    _draw_mesh(ax[2], results["D1_step"], (410, 500), (-15, 60))
    ax[2].set_title("D1 with a 15 nm step at the gate edge", fontsize=9)
    fig.tight_layout()
    rep.save_figure(fig, "mesh_zoom_gate_edge.png", caption="conformal shells at the gate edge on curved geometries")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for mat in ("HfO2", "hBN"):
        cx = R.local_cox(mat)
        ax.plot(cx["xi"], cx["C"], label=f"{mat} shell (gmsh)")
    ax.axhline(R.coaxial_cox_ratio(50.0, 17.6, "hill"), color="#999", ls="--", lw=0.8, label="coaxial hill / valley")
    ax.axhline(R.coaxial_cox_ratio(50.0, 17.6, "valley"), color="#999", ls="--", lw=0.8)
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("C_ox(s) / (eps eps0 / t)")
    ax.legend(fontsize=8)
    ax.set_title("local C_ox of the arc-train shell on a gmsh mesh")
    rep.save_figure(fig, "local_cox_gmsh.png", caption="step-11 local C_ox case re-run on a gmsh mesh")
    plt.close(fig)

    # --- quality table ------------------------------------------------------------------------------------------------
    md = ["# Mesh quality report (MR-1 ... MR-10)", "",
          "| case | vertices | cells | Gamma vertices | layers (element rows) | h near features / sheet [nm] | "
          "h back / top [nm] | min angle [deg] | max aspect | 3D min dihedral [deg] | t_mesh [s] |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, q in qual.items():
        lays = ", ".join(f"{n} {v['element_layers']}" for n, v in q["MR-4"].items())
        m3 = q.get("MR-3", {})
        md.append(f"| {k} | {q['counts']['vertices']} | {q['counts']['cells']} | {q['counts']['gamma_vertices']} | "
                  f"{lays} | {m3.get('h_max_near_features', float('nan')):.2f} / "
                  f"{m3.get('h_max_sheet', float('nan')):.2f}"
                  f" | {q['MR-5']['h_max_back']:.1f} / {q['MR-5']['h_max_top']:.1f} | "
                  f"{q['MR-6']['all'].get('min_angle_deg', float('nan')):.1f} | "
                  f"{q['MR-6']['all'].get('max_aspect', float('nan')):.2f} | "
                  f"{q['MR-6']['all'].get('min_dihedral_deg', float('nan')):.2f} | {times.get(k, float('nan')):.2f} |")
    rep.save_text("mesh_quality_report.md", "\n".join(md) + "\n", description="per-case mesh statistics")

    rep.assumptions += [
        "A-1501: the Gamma size function is the minimum of h_gamma (sheet), h_fine (within the fine radius of feature "
        "points and segment junctions), R/10 (bends), h_margin (outside the sheet) and an optional adaptivity map, "
        "Lipschitz-smoothed with slope 0.2; all conformal levels share the xi nodes of Gamma.",
        "A-1502: element thickness in the shell <= h_gamma (HfO2 17.6 nm: 9 rows, 9.2 nm: 5, hBN 25 nm: 13, "
        "WSe2 2 nm: 2).",
        "A-1503: adaptivity indicator per Gamma edge eta = |d psi| + |d phi_n| + |d phi_p| + |d ln n| + |d ln p| (U_T "
        "units), new size h tol / eta clipped to [h/2, 2h]; regeneration with gmsh (DEV-009).",
    ]
    rep.limitations += [
        "3D meshes are y-extrusions (y-invariant devices, MR-8); with h_y = 20-50 nm and h_Gamma = 1-2 nm the tets "
        "are anisotropic (min dihedral ~1 deg < 5 deg of MR-6 at h_y = 25 nm), which is harmless for y-invariant "
        "fields (T-7 4.7e-5) but conflicts with the letter of MR-6; general unstructured 3D meshing with surface "
        "Delaunay repair before volume meshing is not implemented.",
        "Embedded charge sheets inside a conformal layer (offset between two layer boundaries) are not supported by "
        "the transfinite shell.",
        "The unstructured remainder is not Delaunay: the psi block is not a Z-matrix (P1 FEM, harmless; Gamma blocks "
        "are Z-matrices).",
        "Gate / pad walls standing on Gamma (top contacts) make the footprint end vertices Dirichlet psi vertices; the "
        "runner (step 16) must decide the electrode treatment of pads (re-runs use line contacts like the built-in "
        "devices).",
    ]
    rep.notes += [
        "Gamma nodes are placed by moving the 1D transfinite nodes of every level curve to Gamma(xi_i) + zeta n(xi_i) "
        "before the 2D meshing (gmsh setNode with the curve parameter of the exact point); the strips' transfinite "
        "interpolation then puts the interior rows on the exact normals.",
        "MR-5 targets 0.75 of the limits because gmsh edges exceed the requested size by up to ~25 %.",
        "Uniform-refinement reference of the adaptivity test: "
        + ", ".join(f"h = {u[2]:g} nm: {u[1]:.1e}" for u in uni) + ".",
        "Adaptivity: the first cycles halve h everywhere (indicator above tol on every edge, clip 1/2); afterwards the "
        "indicator equidistributes the edge jumps (refinement at the gate edges, coarser channel centre).  The I_D "
        "error then stagnates at ~1e-4, the level set by the bulk / shell discretisation and the h = 0.5 nm "
        "reference itself, not by Gamma; the indicator is a jump indicator, not an error estimator for I_D.",
    ]
    rep.tests += ["tests/unit/test_mesh.py"]
    rep.finalize(command="cd workflow && python -m graphen_dd_workflow.devtools.make_report step15")
    return rep
