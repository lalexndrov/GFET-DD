"""Step 14: geometry module M1 - gmsh-OCC templates D1 / D1-CAL / D2 / D3, curvature profiles,
orientation spec, geometry.json (C-2), validity checks, 2D <-> 3D consistency."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.meshmodel.curved import CurvatureError

from graphen_dd_workflow.devtools.geometry_cases import CASES_2D, CASES_3D, GOLDEN, build_and_check, golden_diffs
from graphen_dd_workflow.devtools.report import workflow_report
from graphen_dd_workflow.geometry import plot as gplot
from graphen_dd_workflow.geometry.curvature import offset_polyline, polyline_self_intersections
from graphen_dd_workflow.geometry.occ import GeometryBuilder
from graphen_dd_workflow.geometry.stacks import StackError, resolve_gate_stack
from graphen_dd_workflow.geometry.template import Layer, preset, with_bend

C2_KEYS = ("schema", "dimension", "units", "source", "regions", "boundaries", "interfaces", "curve", "feature_points",
           "size_hints", "charge_sheets", "stack", "curvature_mode", "entities")


def _figure_device(rep, name: str, fname: str, zooms, normals: int = 0, title: str = ""):
    def fig_fn(gmsh, model):
        tris = gplot.visual_triangles(gmsh, model)
        fig = plt.figure(figsize=(13, 8.2))
        gs = fig.add_gridspec(2, len(zooms), height_ratios=[1.0, 1.15])
        ax0 = fig.add_subplot(gs[0, :])
        gplot.draw(gmsh, model, ax0, tris, labels=True)
        ax0.set_title(title or f"{name}: regions, Gamma segments, electrodes and boundaries (2D, x-z)")
        ax0.legend(handles=gplot.legend_handles(model), fontsize=7, loc="lower right", ncol=3, framealpha=0.9)
        for k, (xl, zl, lab) in enumerate(zooms):
            ax = fig.add_subplot(gs[1, k])
            gplot.draw(gmsh, model, ax, tris, xlim=xl, zlim=zl, labels=False, normals=normals if k == 0 else 0)
            ax.set_title(lab, fontsize=9)
            ax0.add_patch(plt.Rectangle((xl[0], zl[0]), xl[1] - xl[0], zl[1] - zl[0], fill=False, ec="#d81b60",
                                        lw=1.0, zorder=9))
        fig.tight_layout()
        rep.save_figure(fig, fname, caption=title)
        plt.close(fig)
        return fname
    return fig_fn


def run():
    from graphen_dd.parallel.mpi import is_root

    if not is_root():                     # serial step: under mpiexec only rank 0 runs (shared results.h5 files)
        return None
    rep = workflow_report(14, "geometry", "Geometry module M1 (gmsh-OCC templates, curvature, geometry.json)",
                          "Tagged template geometries of D1, D1-CAL, D2 and D3 in 2D (x-z) and 3D (x-y-z) built with "
                          "the gmsh OpenCASCADE kernel from exact offset curves of the curved sheet Gamma: "
                          "EOT-derived stacks, curvature profiles and validity checks (R_min, slope, "
                          "self-intersection), orientation spec, charge sheets, C-2 geometry.json + .brep + Gamma "
                          "samples; verified against "
                          "analytic areas and arc lengths, exact offsets, topological conformity, the .brep round trip "
                          "and 2D <-> 3D cross sections.")
    out_root = rep.dir / "geometries"
    T = preset("D1")
    f = T.features
    rep.add_input("template (D1, nm)", f"L_g {T.L_g:g}, L_acc {T.L_acc_S:g}, L_c {T.L_c:g}, margins {T.margin:g}, "
                  f"t_air {T.t_air:g} above the gate, metal pads {T.contacts[0].height:g}, gate metal "
                  f"{T.t_gate_metal:g}, W {T.W:g}")
    rep.add_input("cases 2D", ", ".join(CASES_2D))
    rep.add_input("cases 3D", ", ".join(CASES_3D))
    rep.add_input("spline sampling", "400 exact offset points per bend width with exact unit tangents (OCC C2 spline); "
                  "straight lines where Gamma is flat")
    rep.add_input("gmsh", "OpenCASCADE kernel, fragment() of the box with all surfaces; metals removed after fragment")

    # --- stacks ------------------------------------------------------------------------------------------------------
    eot = {}
    for d in ("D1", "D2", "D3", "D1-CAL"):
        st, r = resolve_gate_stack(preset(d).gate_stack, preset(d).EOT)
        eot[d] = (st, r)
    t_hfo2_d1 = eot["D1"][0][0].thickness
    rep.check("D1: HfO2 thickness from EOT 4.3 nm (4.3 x 16 / 3.9)", 4.3 * 16 / 3.9, t_hfo2_d1, tol=1e-12, unit="nm")
    rep.check("D2: HfO2 thickness from EOT 4.3 nm with 2.0 nm WSe2 (9.22 nm)",
              (4.3 - 2.0 * 3.9 / 3.8) * 16 / 3.9, eot["D2"][0][1].thickness, tol=1e-12, unit="nm")
    rep.check("D3: Al2O3 thickness from EOT 4.3 nm (9.92 nm)", 4.3 * 9 / 3.9, eot["D3"][0][0].thickness,
              tol=1e-12, unit="nm")
    rep.check("D1-CAL: EOT of 15 nm HfO2 with eps_eff from C_e = 762 nF/cm^2 (4.53 nm)", 4.53,
              eot["D1-CAL"][1]["EOT_obtained"], tol=0.005, unit="nm", mode="abs")
    try:
        resolve_gate_stack((Layer("WSe2", "WSe2", 2.0, "sheet"), Layer("HfO2", "HfO2", 7.5, "gate")), 4.3)
        caught = False
    except StackError:
        caught = True
    rep.check("EOT inconsistency detected (D2 with a nominal 7.5 nm HfO2 + 2 nm WSe2 vs EOT 4.3 nm)", True,
              caught, mode="bool", note="StackError")

    # --- curvature validity -------------------------------------------------------------------------------------------
    for A in (40.0, 20.0, 10.0):
        b = GeometryBuilder(with_bend(preset("D1"), A), 2)
        rep.check(f"R_min exact (sin^2 bend A = {A:g}, L_bend = 250 nm) vs L^2 / (2 pi^2 A)",
                  250.0 ** 2 / (2 * math.pi ** 2 * A), b.curv_report["R_min"], tol=1e-9, unit="nm")
    try:
        GeometryBuilder(with_bend(preset("D1"), 40.0, L_bend=100.0), 2)
        rejected = False
    except CurvatureError:
        rejected = True
    rep.check("invalid bend rejected (A = 40, L_bend = 100 nm: R_min = 12.7 nm < R_allowed = 50 nm)", True, rejected,
              mode="bool")
    from graphen_dd.meshmodel.curved import Sin2Bend
    sharp = Sin2Bend(-20.0, 60.0, 0.0)              # dip: R_min = 9.1 nm on the gate side
    n_cross = len(polyline_self_intersections(offset_polyline(sharp, -50.0, 110.0, 15.0)))
    n_ok = len(polyline_self_intersections(offset_polyline(sharp, -50.0, 110.0, 5.0)))
    rep.check("sweep-line self-intersection test: offset 15 nm beyond R_min = 9.1 nm folds, 5 nm does not",
              True, n_cross > 0 and n_ok == 0, mode="bool", note=f"{n_cross} / {n_ok} crossings")

    # --- builds -------------------------------------------------------------------------------------------------------
    figs = {
        "D1": ("geometry_D1.png", [((150, 260), (-15, 40), "source contact (top pad on the Gamma footprint)"),
                                   ((420, 480), (-8, 30), "gate edge: HfO2 (17.64 nm), gate metal")], 0,
               "D1 (Meric-type GFET): SiO2 300 nm, HfO2 from EOT 4.3 nm under the gate, top contacts"),
        "D2": ("geometry_D2.png", [((185, 230), (-30, 25), "edge contact: metal wall at the end of Gamma and WSe2"),
                                   ((430, 470), (-28, 22), "gate edge: hBN / Gamma / 3L WSe2 / TOS / HfO2")], 0,
               "D2 (TOS/WSe2 modulation doping): SiO2 275 + hBN 25 nm, WSe2 2 nm, HfO2 9.22 nm, TOS sheet (dashed)"),
        "D3": ("geometry_D3.png", [((170, 240), (-15, 40), "QFSG footprint under the source pad"),
                                   ((430, 470), (-8, 25), "QFSG / SEG junction at the gate edge, Al2O3 9.92 nm")], 0,
               "D3 (SEG-FET, seamless QFSG access): 4H-SiC, Al2O3 from EOT 4.3 nm"),
        "D1_A40": ("geometry_curved_A40.png", [((430, 720), (-25, 120), "bend under the gate with the analytic "
                                                "layer-normal field n(xi) (follow_offset_surface)"),
                                               ((440, 500), (-10, 50), "gate edge on the bend foot")], 40,
                   "D1 with a sin^2 bend A = 40 nm, L_bend = 250 nm under the gate (R_min = 79.2 nm)"),
    }
    res2, res3 = {}, {}
    for c in CASES_2D:
        fig = _figure_device(rep, c, *figs[c][:2], normals=figs[c][2], title=figs[c][3]) if c in figs else None
        res2[c] = build_and_check(c, 2, out_root / f"{c}_2d", figure=fig)
    for c in CASES_3D:
        res3[c] = build_and_check(c, 3, out_root / f"{c}_3d")

    allres = list(res2.values()) + list(res3.values())
    rep.check("Gamma spline representation: max |distance to the exact profile| (all 2D cases)", 0.0,
              max(r["repr"]["L0"] for r in res2.values()), tol=1e-6, unit="nm", mode="max")
    rep.check("offset curves: max |distance to Gamma - zeta| over all conformal boundaries (all 2D cases)", 0.0,
              max(max(v for k, v in r["repr"].items() if k != "L0") for r in res2.values()), tol=1e-6, unit="nm",
              mode="max")
    rep.check("region areas vs analytic (Steiner strips, parametric quadrature; Green areas of OCC faces), max rel",
              0.0, max(max(r["areas"]["rel"].values()) for r in res2.values()), tol=1e-9, mode="max")
    rep.check("metal (gate / pad) areas vs analytic (OCC mass integration), max rel", 0.0,
              max(max(r["areas"]["rel_metals"].values()) for r in res2.values()), tol=1e-6, mode="max")
    rep.check("box partition: sum of all fragment surfaces = box area, max rel", 0.0,
              max(r["areas"]["box_rel"] for r in res2.values()), tol=1e-8, mode="max")
    rep.check("Gamma segment arc lengths vs exact arc length, max rel", 0.0,
              max(r["segments"]["max_rel"] for r in res2.values()), tol=1e-9, mode="max")
    nviol = sum(len(r["conformity"]["violations"]) for r in allres)
    rep.check("conformity: Gamma / charge / internal entities shared by 2 regions, footprints, electrodes, box "
              "boundaries by 1 (all 2D and 3D cases): violations", 0, nviol, tol=0, mode="max")
    rep.check("one connected air region per case", True, all(r["conformity"]["n_air_pieces"] == 1 for r in allres),
              mode="bool")
    rt_ok = all(r["roundtrip"]["matched"] == r["roundtrip"]["entities"] for r in allres)
    rep.check(".brep round trip: every geometry.json entity found again (centroid + measure)", True, rt_ok,
              mode="bool", note=f"{sum(r['roundtrip']['entities'] for r in allres)} entities; tags preserved for "
              f"{sum(r['roundtrip']['tags_preserved'] for r in allres)} (M2 matches by centroid)")
    rep.check("geometry.json carries the C-2 fields", True,
              all(all(k in r["record"] for k in C2_KEYS) for r in allres), mode="bool")

    # charge sheets
    d2 = res2["D2"]["record"]
    tos = [i for i in d2["interfaces"] if i["name"] == "gamma_TOS"][0]
    L_tos = sum(res2["D2"]["model"].curve2d[t]["length"] for t in tos["entities"])
    rep.check("D2: TOS sheet length (on the WSe2 top over both access regions)", 2 * 250.0, L_tos, tol=1e-12,
              unit="nm")
    x_tos = [res2["D2"]["model"].curve2d[t]["xi"] for t in tos["entities"]]
    under_gate = sum(max(0.0, min(b, 700.0) - max(a, 450.0)) for a, b in x_tos)
    rep.check("D2: TOS length under the gate (TOS gate overlap 0)", 0.0, under_gate, tol=1e-9, unit="nm", mode="abs")
    m_ov = res2["D2_TOS_overlap20"]["model"]
    L_ov = sum(r["length"] for r in m_ov.curve2d.values() if r["kind"] == "charge")
    rep.check("D2 with TOS gate overlap +20 nm: TOS length", 2 * 270.0, L_ov, tol=1e-12, unit="nm")
    d3 = res2["D3"]["record"]
    rep.check("D3: D_it (channel) and polarization sheet (access) coincident with Gamma, segment ranges", True,
              all(s["coincident_with_gamma"] for s in d3["charge_sheets"])
              and d3["charge_sheets"][0]["x"] == [[450.0, 700.0]]
              and d3["charge_sheets"][1]["x"] == [[200.0, 450.0], [700.0, 950.0]], mode="bool")
    segm = {s["name"]: s["material"] for s in d3["interfaces"][0]["segments"]}
    rep.check("D3: segments QFSG / SEG / QFSG and QFSG footprints", True,
              segm == {"access_S": "QFSG", "channel": "SEG", "access_D": "QFSG"}
              and all(fp["material"] == "QFSG" for fp in d3["interfaces"][0]["footprints"]), mode="bool")

    # orientation spec
    def orient(rec):
        return {r["name"]: r["orientation"]["spec"] for r in rec["regions"]}
    o2, o3, o3f = orient(d2), orient(d3), orient(res2["D3_A20_facet"]["record"])
    rep.check("orientation spec: D2 hBN / WSe2 / HfO2 follow_offset_surface, SiO2 and air isotropic", True,
              o2 == {"SiO2": "isotropic", "hBN": "follow_offset_surface", "WSe2": "follow_offset_surface",
                     "HfO2": "follow_offset_surface", "air": "isotropic"}, mode="bool")
    rep.check("orientation spec: D3 SiC follow_membrane (membrane mode) / fixed c axis (facet mode)", True,
              o3["SiC"] == "follow_membrane" and o3f["SiC"] == "fixed"
              and [r for r in res2["D3_A20_facet"]["record"]["regions"] if r["name"] == "SiC"][0]["orientation"]
              ["axis"] == [0.0, 1.0], mode="bool")

    # facet mode (A = 10 nm at L_bend = 250 nm, max slope 7 deg -> survives; A >= 20 nm -> shunts)
    cm10 = res2["D3_A10"]["record"]["curvature_mode"]
    cm20 = res2["D3_A20_facet"]["record"]["curvature_mode"]
    rep.check("max inclination of a sin^2 bend A = 10 nm, L_bend = 250 nm vs atan(pi A / L)",
              math.degrees(math.atan(math.pi * 10 / 250)), cm10["max_inclination_deg"], tol=1e-3, unit="deg")
    rep.check("facet mode: no Gamma range above theta_c = 10 deg for A = 10 nm, inclined ranges for A = 20 nm", True,
              cm10["inclined_ranges"] == [] and len(cm20["inclined_ranges"]) == 2, mode="bool",
              note=f"A = 20 nm: {cm20['max_inclination_deg']:.2f} deg, ranges "
                   + ", ".join(f"[{a:.1f}, {b:.1f}]" for a, b in cm20["inclined_ranges"]))

    # 3D
    rep.check("3D: region volumes = W x 2D areas, max rel (OCC mass integration)", 0.0,
              max(r["volumes"]["max_rel"] for r in res3.values()), tol=1e-5, mode="max")
    rep.check("3D: Gamma / footprint / charge face areas = W x 2D lengths, max rel", 0.0,
              max(r["volumes"]["gamma_face_max_rel"] for r in res3.values()), tol=1e-5, mode="max")
    rep.check("3D <-> 2D cross sections: OCC section y = W/2 of every volume vs analytic 2D areas, max rel", 0.0,
              max(r["sections"]["max_rel"] for r in res3.values()), tol=1e-6, mode="max")
    rep.check("3D: level faces on the exact extruded offset surfaces, max deviation", 0.0,
              max(max(r["face_repr"].values()) for r in res3.values()), tol=1e-6, unit="nm", mode="max")
    rep.check("3D: contact lines (Gamma edge at the metal / inner footprint edge) found for S and D", True,
              all(all(len(c["line_entities"]) == 1 for c in r["record"]["interfaces"][0]["contacts"])
                  for r in res3.values()), mode="bool")

    # golden
    gd = [(n, d, golden_diffs((res2 if d == 2 else res3)[n]["record"], n, d)) for n, d in GOLDEN]
    have = [g for g in gd if g[2] is not None]
    rep.check("golden geometry.json (tests/golden/geometry): differences (rtol 1e-7)", 0,
              sum(len(g[2]) for g in have), tol=0, mode="max", note=f"{len(have)}/{len(gd)} golden files present")

    # --- tables -------------------------------------------------------------------------------------------------------
    rows = []
    for r in allres:
        rec = r["record"]
        cv = rec["curve"]
        regs = "; ".join(f"{g['name']} {g['measure']:.6g}" for g in rec["regions"])
        rows.append({"case": r["case"], "dim": r["dim"], "build_s": r["t_build_s"],
                     "R_min_nm": cv["R_min"] if cv["R_min"] is not None else math.inf,
                     "max_angle_deg": cv["max_angle_deg"], "arc_length_nm": cv["arc_length"],
                     "z_top_nm": rec["box"]["z"][1], "n_entities": sum(len(v) for v in rec["entities"].values()),
                     "max_area_rel_err": max(r["areas"]["rel"].values()) if r["dim"] == 2
                     else r["volumes"]["max_rel"],
                     "repr_err_nm": max(r["repr"].values()), "regions (area nm^2 / volume nm^3)": regs})
    rep.save_csv("geometry_summary.csv", {k: [row[k] for row in rows] for k in rows[0]},
                 description="per case: build time, R_min, max inclination, Gamma arc length, box top, entity count, "
                             "measure errors, region measures")
    md = ["| case | dim | build [s] | R_min [nm] | max angle [deg] | Gamma length [nm] | entities | "
          "max rel. measure error | repr. error [nm] |", "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        md.append(f"| {row['case']} | {row['dim']} | {row['build_s']:.2f} | {row['R_min_nm']:.4g} | "
                  f"{row['max_angle_deg']:.3g} | {row['arc_length_nm']:.6g} | {row['n_entities']} | "
                  f"{row['max_area_rel_err']:.1e} | {row['repr_err_nm']:.1e} |")
    rep.save_text("geometry_summary.md", "\n".join(md) + "\n", description="the same as a Markdown table")
    rep.save_text("eot_table.md", "\n".join(
        ["| device | layers (thickness nm, eps for EOT) | EOT target [nm] | EOT obtained [nm] | derived |",
         "|---|---|---|---|---|"]
        + [f"| {d} | " + ", ".join(f"{l['name']} {l['thickness']:.4f} (eps {l['eps_eot']:.3g})" for l in r["layers"])
           + f" | {r['EOT_target']} | {r['EOT_obtained']:.4f} | {', '.join(r['derived']) or '-'} |"
           for d, (_, r) in eot.items()]) + "\n", description="EOT-derived gate stacks")
    for c in ("D1", "D2", "D3", "D1_A40"):
        rep.files.append((f"geometries/{c}_2d/geometry.json", f"C-2 record of {c} (2D); .brep and "
                                                               "gamma_samples.csv next to it"))
    rep.files.append(("geometries/<case>_<2d|3d>/", "geometry.json, geometry.brep, gamma_samples.csv of every case"))

    rep.assumptions += [
        "A-1401: gate electrode height 50 nm above the stack top (free parameter; irrelevant for the field "
        "below the gate, it only sets the air box top = gate top + t_air).",
        "A-1402: in D1 / D3 the gate dielectric covers the gate range only (access regions uncapped, consistent with "
        "the deck environments 'SiO2_uncapped' and v_sat 'vacuum above' of the D1 deck); in D2 the "
        "3L WSe2 spans the whole sheet and HfO2 the gate range.  A different extent is one template field.",
        "A-1403: layer end faces follow the normal of Gamma (exact offset strips); gate and contact walls are "
        "vertical; the bend must be flat (zero slope and curvature) at the box ends.",
        "A-1404: D2 1D edge contacts are metal blocks over the contact range from the substrate surface (height "
        "50 nm) that end Gamma and the WSe2 at their walls; D1 / D3 top contacts are pads on the Gamma footprint.",
    ]
    rep.limitations += [
        "Metal regions are holes (not meshed); a meshed-metal option (solver material 'metal') is not offered.",
        "3D geometries are y-extrusions of the 2D section (W); y-dependent ripple z(x, y) and the symmetry half-width "
        "option are not implemented (pass W/2 and tag y_max as symmetry plane in the deck if needed).",
        "Rounded gate corners (r_g = 5 nm, optional) are not implemented.",
        "OCC mass integration of spline-bounded faces / solids is only ~1e-6 accurate; exact checks use Green areas of "
        "the OCC boundary curves (2D faces, 3D sections) instead.",
        "Step 18 (process-simulator adapter) will feed discrete Gamma surfaces into the same C-2 contract.",
    ]
    rep.notes += [
        "Gamma pieces are OCC C2 splines through exact offset points with the exact unit tangent at every point; "
        "without tangents the deviation is 1e-6 nm (201 points) and with end tangents only 8e-3 nm (scaling of the "
        "end derivatives), so all tangents are imposed.",
        "Entity tags survive the .brep round trip only partly (gmsh renumbers on import); geometry.json therefore "
        "lists centroid and measure of every entity of the top two dimensions, and M2 (step 15) re-identifies by "
        "those.",
        "The facet-mode re-labelling itself (Gamma segments with inclination > theta_c become graphene) is done by M3 "
        "from the exported inclination ranges and Gamma samples.",
    ]
    rep.tests += ["tests/unit/test_geometry.py"]
    rep.finalize(command="cd workflow && python -m graphen_dd_workflow.devtools.make_report step14")
    return rep
