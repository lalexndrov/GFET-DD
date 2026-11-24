"""Figures of built 2D geometries (regions, tags, Gamma segments, charge sheets, electrodes, normal field).

Region fills use a throw-away visualisation triangulation of the OCC model (gmsh, Distance/Threshold size field);
it is cleared afterwards and is not the M2 mesh.
"""

from __future__ import annotations

import numpy as np

REGION_COLORS = {"SiO2": "#cfe3f5", "HfO2": "#f6d58e", "Al2O3": "#f2c6a0", "hBN": "#c8e6c9", "WSe2": "#7fcdc3",
                 "SiC": "#d6d6d6", "vacuum": "#ffffff"}
SEGMENT_COLORS = {"graphene": "#111111", "SEG": "#7b1fa2", "QFSG": "#e65100"}
METAL_COLOR = "#c9a227"


def visual_triangles(gmsh, model, h_min: float | None = None, h_max: float = 25.0) -> dict[str, np.ndarray]:
    """Triangles (M, 3, 2) per region from a temporary gmsh mesh of the 2D model."""
    gmsh.model.setCurrent(model.model_name)
    thin = min([l.thickness for l in model.stack] + [l.thickness for l in model.substrate])
    h_min = h_min or max(0.25, 0.35 * thin)
    curves = [c for c, r in model.curve2d.items() if r["level"] is not None or r["kind"] == "electrode"]
    f = gmsh.model.mesh.field
    d = f.add("Distance")
    f.setNumbers(d, "CurvesList", curves)
    f.setNumber(d, "Sampling", 400)
    t = f.add("Threshold")
    f.setNumber(t, "InField", d)
    f.setNumber(t, "SizeMin", h_min)
    f.setNumber(t, "SizeMax", h_max)
    f.setNumber(t, "DistMin", 1.0)
    f.setNumber(t, "DistMax", 120.0)
    f.setAsBackgroundMesh(t)
    for k, v in (("Mesh.MeshSizeExtendFromBoundary", 0), ("Mesh.MeshSizeFromPoints", 0),
                 ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.Algorithm", 5)):
        gmsh.option.setNumber(k, v)
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    X = np.zeros((int(tags.max()) + 1, 2))
    X[tags.astype(int)] = xyz.reshape(-1, 3)[:, :2]
    out: dict[str, list] = {}
    for s, r in model.surf2d.items():
        types, _, nodes = gmsh.model.mesh.getElements(2, s)
        for ty, nd in zip(types, nodes):
            if ty == 2:
                out.setdefault(r["region"], []).append(X[nd.astype(int).reshape(-1, 3)])
    gmsh.model.mesh.clear()
    f.remove(t)
    f.remove(d)
    return {k: np.concatenate(v) for k, v in out.items()}


def metal_polygons(model) -> dict[str, np.ndarray]:
    b, p, tpl, f = model.builder, model.profile, model.template, model.builder.f
    out = {}
    key = f"U{len(model.stack) - 1}"
    xs = np.linspace(f["gate_start"], f["gate_end"], 400)
    P = p.offset(xs, np.full(xs.size, model.levels[key].zeta))
    out["gate"] = np.vstack([P, [[P[-1, 0], b.z_gate_top], [P[0, 0], b.z_gate_top]]])
    for c in (c for c in tpl.contacts if c.kind != "line"):
        xa, xb = ((f["contact_S_start"], f["contact_S_end"]) if c.terminal == "S"
                  else (f["contact_D_start"], f["contact_D_end"]))
        xs = np.linspace(xa, xb, 200)
        P = p.point(xs)
        zt = float(P[:, 1].max()) + c.height
        out[f"{c.terminal}_walls"] = np.vstack([P, [[xb, zt], [xa, zt]]])
    return out


def draw(gmsh, model, ax, tris, xlim=None, zlim=None, labels: bool = True, normals: int = 0) -> None:
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Polygon

    mats = {r["name"]: r["material"] for r in model.data["regions"]}
    for reg, T in tris.items():
        ax.add_collection(PolyCollection(T, facecolors=REGION_COLORS.get(mats[reg], "#eeeeee"), edgecolors="none",
                                         antialiased=False, zorder=1))
    for nm, P in metal_polygons(model).items():
        ax.add_patch(Polygon(P, closed=True, facecolor=METAL_COLOR, edgecolor="none", hatch="//", alpha=0.85,
                             zorder=1))
    seg_mat = {s.name: s.material for s in model.template.segments}
    for c, r in model.curve2d.items():
        a, e = gmsh.model.getParametrizationBounds(1, c)
        Q = np.array(gmsh.model.getValue(1, c, np.linspace(a[0], e[0], 600))).reshape(-1, 3)
        k = r["kind"]
        if k == "gamma":
            ax.plot(Q[:, 0], Q[:, 1], color=SEGMENT_COLORS.get(seg_mat[r["name"]], "k"), lw=2.2, zorder=5)
        elif k == "footprint":
            ax.plot(Q[:, 0], Q[:, 1], color=SEGMENT_COLORS.get(model.template.footprint_material, "k"), lw=2.2,
                    ls=(0, (1, 1)), zorder=5)
        elif k == "charge":
            ax.plot(Q[:, 0], Q[:, 1], color="#d81b60", lw=1.8, ls="--", zorder=6)
        elif k == "electrode":
            ax.plot(Q[:, 0], Q[:, 1], color="#b71c1c", lw=1.4, zorder=4)
        elif k == "boundary":
            st = {"back": ("#1565c0", "-", 2.0)}.get(r["name"], ("#777777", ":", 1.0))
            ax.plot(Q[:, 0], Q[:, 1], color=st[0], ls=st[1], lw=st[2], zorder=4)
        else:
            ax.plot(Q[:, 0], Q[:, 1], color="#555555", lw=0.5, zorder=3)
    if normals:
        p = model.profile
        a, b = model.template.sheet_range
        xs = np.linspace(a, b, normals)
        P, n = p.point(xs), p.normal(xs)
        ax.quiver(P[:, 0], P[:, 1], n[:, 0], n[:, 1], color="#2e7d32", scale=18, width=0.004, zorder=7)
    if labels:
        tpl = model.template
        for s in tpl.segments:
            xm = 0.5 * (tpl.x_of(s.start) + tpl.x_of(s.end))
            if xlim is None or xlim[0] < xm < xlim[1]:
                zm = float(model.profile.z(np.array([xm]))[0])
                ax.annotate(f"{s.name} ({s.material})", (xm, zm), xytext=(0, -14), textcoords="offset points",
                            ha="center", fontsize=7, zorder=8)
    box = model.data["box"]
    ax.set_xlim(xlim or box["x"])
    ax.set_ylim(zlim or box["z"])
    ax.set_aspect("equal")
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("z [nm]")


def legend_handles(model):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    h = [Patch(facecolor=REGION_COLORS.get(r["material"], "#eee"), edgecolor="#999",
               label=f"{r['name']} (id {r['id']})") for r in model.data["regions"]]
    h.append(Patch(facecolor=METAL_COLOR, hatch="//", label="metal (not meshed)"))
    mats = sorted({s.material for s in model.template.segments})
    h += [Line2D([], [], color=SEGMENT_COLORS.get(m, "k"), lw=2.2, label=f"Gamma: {m} (id 21)") for m in mats]
    if any(r["kind"] == "footprint" for r in model.curve2d.values()):
        h.append(Line2D([], [], color="k", lw=2.2, ls=(0, (1, 1)), label="Gamma footprint (Robin)"))
    if any(r["kind"] == "charge" for r in model.curve2d.values()):
        h.append(Line2D([], [], color="#d81b60", lw=1.8, ls="--", label="charge sheet (id 22)"))
    h += [Line2D([], [], color="#b71c1c", lw=1.4, label="electrode G/S/D (11/13/14)"),
          Line2D([], [], color="#1565c0", lw=2.0, label="back electrode B (12)"),
          Line2D([], [], color="#777", ls=":", label="Neumann top/lateral (18/19)")]
    return h
