"""gmsh driver (2D/1D pipeline; DEV-009: gmsh only, no TetGen / MMG).

2D/1D:
1. Gamma node distribution xi_i from the size function (``sizing.gamma_size``); every conformal level (Gamma, stack
   tops, conformal substrate layers, TOS) gets the nodes of its xi range: transfinite curves whose nodes are moved
   after the 1D meshing to the exact offset points Gamma(xi_i) + zeta n(xi_i).
2. Conformal shell: every offset strip is a transfinite surface (corners = strip corners, end faces with the
   element-layer count of MR-4), triangulated with a consistent diagonal; its interior rows are the straight
   segments between matched nodes, i.e. exact normals of Gamma.
3. Remainder (bottom substrate layer, air): gmsh Frontal-Delaunay with the shell boundary nodes fixed and a
   background size field h = min(h_gamma + g d, h_cap) (d = distance to Gamma, the shell and the electrodes,
   h_cap = h_back below Gamma, h_top above; MR-5).
4. Extraction into the solver's MeshModel (nm = L0) with region / boundary / interface ids of geometry.json, the
   analytic layer-normal field per cell (MR-10) and the Gamma vertex table (order, xi, s, segment, material).

3D/2D (y-invariant devices, MR-8): the 2D mesh is extruded with the solver's conforming prism split
(``extrude_y``); side walls are tagged y_min / y_max.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from graphen_dd.meshmodel.builtin import extrude_y
from graphen_dd.meshmodel.model import MeshModel

from graphen_dd_workflow.geometry.occ import BOUNDARY_IDS, CHARGE_ID0, GAMMA_ID

from .sizing import MeshSpec, gamma_size, nodes_on


@dataclass
class MeshResult:
    mesh: MeshModel
    geometry: object                       # GeometryModel
    spec: MeshSpec
    gamma: dict                            # Gamma vertex table (polyline order)
    stats: dict = field(default_factory=dict)
    xi_size: tuple = ()                    # (xs, h) samples of the Gamma size function
    node_tags: np.ndarray | None = None    # gmsh node tag of every MeshModel vertex (2D)


def _snap(v: float, ref: np.ndarray, tol: float = 1e-5) -> float:
    i = int(np.argmin(np.abs(ref - v)))
    return float(ref[i]) if abs(ref[i] - v) < tol else float(v)


def mesh_2d(geom, spec: MeshSpec | None = None) -> MeshResult:
    """Mesh a live 2D GeometryModel (its gmsh model must be current / alive)."""
    import gmsh

    spec = spec or MeshSpec()
    if geom.dim != 2:
        raise ValueError("mesh_2d needs a 2D geometry")
    t0 = time.perf_counter()
    gmsh.model.setCurrent(geom.model_name)
    gmsh.model.mesh.clear()
    b = geom.builder
    xs, hs = gamma_size(geom, spec)
    ws = np.sqrt(1.0 + geom.profile.dz(xs) ** 2)          # ds/dxi: spacing h is an arc length on Gamma
    split = b.split
    # --- 1. level curves: transfinite with the xi nodes of their range
    targets: dict[int, tuple[str, np.ndarray]] = {}
    for c, r in geom.curve2d.items():
        if r["level"] is None:
            continue
        xa, xb = _snap(r["xi"][0], split), _snap(r["xi"][1], split)
        nod = nodes_on(xs, hs, xa, xb, ws)
        targets[c] = (r["level"], nod)
        gmsh.model.mesh.setTransfiniteCurve(c, int(nod.size))
    # --- 2. conformal strips
    conformal = {l.name: l for l in geom.stack} | {l.name: l for l in geom.substrate[1:]}
    strips = []
    for s, r in geom.surf2d.items():
        if r["region"] not in conformal:
            continue
        lay = conformal[r["region"]]
        n_el = spec.layer_count(lay.name, lay.thickness)
        bnd = [abs(t) for _, t in gmsh.model.getBoundary([(2, s)], oriented=False)]
        ends = [c for c in bnd if geom.curve2d[c]["level"] is None]
        if len(ends) != 2:
            raise NotImplementedError(f"strip '{r['region']}' (surface {s}) has {len(ends)} end faces; embedded "
                                      "charge-sheet curves inside a conformal layer are not supported")
        corners = []
        for c in ends:
            gmsh.model.mesh.setTransfiniteCurve(c, n_el + 1)
            corners += [abs(t) for _, t in gmsh.model.getBoundary([(1, c)], oriented=False)]
        gmsh.model.mesh.setTransfiniteSurface(s, "Left", corners)
        strips.append((s, r["region"], n_el))
    # --- 3. background size field for the remainder
    f = gmsh.model.mesh.field
    shell_curves = [c for c, r in geom.curve2d.items() if r["level"] is not None or r["kind"] == "electrode"]
    d = f.add("Distance")
    f.setNumbers(d, "CurvesList", shell_curves)
    f.setNumber(d, "Sampling", 2000)
    g1 = f.add("MathEval")
    f.setString(g1, "F", f"{spec.h_gamma} + {spec.bulk_grading}*F{d}")
    g2 = f.add("Box")                                      # h_back below Gamma level, h_top above
    bx, bz = geom.data["box"]["x"], geom.data["box"]["z"]
    # gmsh edges exceed the target size by up to ~25 %: aim at 0.75 of the MR-5 limits
    for k, v in (("VIn", 0.75 * spec.h_back), ("VOut", 0.75 * spec.h_top), ("XMin", bx[0] - 1),
                 ("XMax", bx[1] + 1),
                 ("YMin", bz[0] - 1), ("YMax", 0.0)):
        f.setNumber(g2, k, v)
    fm = f.add("Min")
    f.setNumbers(fm, "FieldsList", [g1, g2])
    f.setAsBackgroundMesh(fm)
    for k, v in (("Mesh.MeshSizeExtendFromBoundary", 1), ("Mesh.MeshSizeFromPoints", 0),
                 ("Mesh.MeshSizeFromCurvature", 0), ("Mesh.Algorithm", spec.algorithm2d),
                 ("Mesh.MeshSizeMax", max(spec.h_back, spec.h_top)), ("Mesh.MeshSizeMin", 0.0)):
        gmsh.option.setNumber(k, v)
    gmsh.model.mesh.generate(1)
    # --- exact node positions on the levels
    p = geom.profile
    for c, (key, nod) in targets.items():
        tags, coord, par = gmsh.model.mesh.getNodes(1, c, includeBoundary=False, returnParametricCoord=True)
        if tags.size != nod.size - 2:
            raise RuntimeError(f"curve {c}: {tags.size} interior nodes, expected {nod.size - 2}")
        if tags.size == 0:
            continue
        order = np.argsort(par)
        umin = gmsh.model.getParametrizationBounds(1, c)[0][0]
        Ps = np.array(gmsh.model.getValue(1, c, [umin]))[:2]        # curve point at the smallest parameter
        xi_s, _ = b.foot(Ps[None, :])
        inner = nod[1:-1] if abs(xi_s[0] - nod[0]) < abs(xi_s[0] - nod[-1]) else nod[1:-1][::-1]
        P = p.offset(inner, np.full(inner.size, geom.levels[key].zeta))
        X3 = np.column_stack([P, np.zeros(inner.size)])
        u = np.asarray(gmsh.model.getParametrization(1, c, X3.ravel().tolist()))
        for tg, xyz, uu in zip(tags[order], X3, u):
            gmsh.model.mesh.setNode(int(tg), xyz.tolist(), [float(uu)])
    gmsh.model.mesh.generate(2)
    t_mesh = time.perf_counter() - t0
    mesh, ntags = extract_2d(gmsh, geom)
    gam = gamma_table(mesh, geom, gmsh, ntags)
    f.remove(fm)
    for fld in (g2, g1, d):
        f.remove(fld)
    return MeshResult(mesh, geom, spec, gam, {"t_mesh_s": t_mesh, "strips": strips, "n_vertices": mesh.n_vertices,
                                              "n_cells": mesh.n_cells}, (xs, hs), ntags)


def extract_2d(gmsh, geom) -> tuple[MeshModel, np.ndarray]:
    rec = geom.data
    tags, coord, _ = gmsh.model.mesh.getNodes()
    tags = tags.astype(np.int64)
    X3 = coord.reshape(-1, 3)
    cells, creg = [], []
    rid = {r["name"]: r["id"] for r in rec["regions"]}
    for s, r in geom.surf2d.items():
        types, _, nodes = gmsh.model.mesh.getElements(2, s)
        for ty, nd in zip(types, nodes):
            if ty != 2:
                raise RuntimeError(f"surface {s}: element type {ty} (triangles expected)")
            tri = nd.astype(np.int64).reshape(-1, 3)
            cells.append(tri)
            creg.append(np.full(tri.shape[0], rid[r["region"]]))
    cells = np.concatenate(cells)
    used = np.unique(cells)
    # include nodes of tagged lines and points only if they are used by cells (all are)
    loc = np.full(int(tags.max()) + 1, -1, np.int64)
    loc[used] = np.arange(used.size)
    pos = np.full(int(tags.max()) + 1, -1, np.int64)
    pos[tags] = np.arange(tags.size)
    X = X3[pos[used], :2].copy()
    C = loc[cells]
    P = X[C]
    area = 0.5 * ((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                  - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
    neg = area < 0
    C[neg] = C[neg][:, [1, 0, 2]]
    bf, bid, itf, iid = [], [], [], []
    sheet_ids = {cs.name: CHARGE_ID0 + k for k, cs in enumerate(geom.builder._own_curve_sheets())}
    for c, r in geom.curve2d.items():
        types, _, nodes = gmsh.model.mesh.getElements(1, c)
        if not len(types):
            continue
        lines = loc[np.concatenate([nd.astype(np.int64).reshape(-1, 2) for ty, nd in zip(types, nodes) if ty == 1])]
        if r["kind"] in ("electrode", "boundary"):
            bf.append(lines)
            bid.append(np.full(lines.shape[0], BOUNDARY_IDS[r["name"]]))
        elif r["kind"] in ("gamma", "footprint"):
            itf.append(lines)
            iid.append(np.full(lines.shape[0], GAMMA_ID))
        elif r["kind"] == "charge":
            itf.append(lines)
            iid.append(np.full(lines.shape[0], sheet_ids[r["name"]]))
    tagd = {"cell_regions": {r["id"]: r["name"] for r in rec["regions"]},
            "region_material": {r["name"]: r["material"] for r in rec["regions"]},
            "facet_boundaries": {b["id"]: b["name"] for b in rec["boundaries"]},
            "facet_interfaces": {i["id"]: i["name"] for i in rec["interfaces"]},
            "source": {"geometry": rec["device"], "mesher": "gmsh", "dim": 2}}
    m = MeshModel(dim=2, X=X, cells=C.astype(np.int32), cell_region=np.concatenate(creg).astype(np.int16),
                  boundary_facets=np.concatenate(bf).astype(np.int32), boundary_id=np.concatenate(bid).astype(np.int16),
                  interface_facets=np.concatenate(itf).astype(np.int32),
                  interface_id=np.concatenate(iid).astype(np.int16), tags=tagd)
    m.cell_normal = cell_normals(geom, X[C].mean(axis=1))
    return m, used


def cell_normals(geom, centroids: np.ndarray) -> np.ndarray:
    """Analytic layer normal n(xi) at the foot point of every cell centroid (MR-10; exact in the conformal shell)."""
    xi, _ = geom.builder.foot(centroids)
    return geom.profile.normal(xi)


def gamma_table(mesh: MeshModel, geom, gmsh=None, ntags=None) -> dict:
    """Gamma vertices in polyline order: global ids, xi, z, s, segment index / name, material index, footprints,
    contact-line vertices."""
    tpl = geom.template
    order = mesh.interface_polyline("gamma")
    xi, d = geom.builder.foot(mesh.X[order])
    if xi[0] > xi[-1]:
        raise RuntimeError("Gamma polyline must start at the source end")
    s = geom.profile.arc_length(xi, a=tpl.sheet_range[0])
    mats = []
    for sg in tpl.segments:
        if sg.material not in mats:
            mats.append(sg.material)
    if tpl.footprint_material not in mats and any(c.kind == "top" for c in tpl.contacts):
        mats.append(tpl.footprint_material)
    seg = np.full(xi.size, "", dtype=object)
    for sg in tpl.segments:
        m = (xi >= tpl.x_of(sg.start) - 1e-6) & (xi <= tpl.x_of(sg.end) + 1e-6) & (seg == "")
        seg[m] = sg.name
    f = tpl.features
    foot = {}
    for c in tpl.contacts:
        if c.kind != "top":
            continue
        xa, xb = ((f["contact_S_start"], f["contact_S_end"]) if c.terminal == "S"
                  else (f["contact_D_start"], f["contact_D_end"]))
        m = (xi >= xa - 1e-6) & (xi <= xb + 1e-6)
        foot[c.terminal] = np.nonzero(m)[0]
        seg[m & (seg == "")] = f"footprint_{c.terminal}"
    segmat = {sg.name: sg.material for sg in tpl.segments}
    segmat.update({f"footprint_{t}": tpl.footprint_material for t in ("S", "D")})
    mat_v = np.array([mats.index(segmat[nm]) for nm in seg], dtype=np.int16)
    line = {}
    for c in tpl.contacts:
        x = f["contact_S_end"] if c.terminal == "S" else f["contact_D_start"]
        line[c.terminal] = int(np.argmin(np.abs(xi - x)))
    return {"order": order, "xi": xi, "dist": d, "s": s, "segment": seg, "materials": mats, "mat_v": mat_v,
            "footprints": foot, "contact_line": line}


def extrude(res: MeshResult, h_y: float | None = None, W: float | None = None) -> MeshResult:
    """3D/2D mesh of a y-invariant device by conforming extrusion of the 2D mesh (MR-8); y walls y_min / y_max."""
    W = W if W is not None else res.geometry.template.W
    h_y = h_y or res.spec.h_y
    ny = max(1, int(math.ceil(W / h_y - 1e-9)))
    m3 = extrude_y(res.mesh, np.linspace(0.0, W, ny + 1))
    bid = m3.boundary_id.copy()
    bid[m3.boundary_id == 15] = BOUNDARY_IDS["y_min"]
    bid[m3.boundary_id == 16] = BOUNDARY_IDS["y_max"]
    tags = dict(m3.tags)
    fb = {k: v for k, v in res.mesh.tags["facet_boundaries"].items()}
    fb.update({BOUNDARY_IDS["y_min"]: "y_min", BOUNDARY_IDS["y_max"]: "y_max"})
    tags["facet_boundaries"] = fb
    tags["source"] = dict(tags["source"], dim=3, extruded=True)
    m3.boundary_id = bid
    m3.tags = tags
    return MeshResult(m3, res.geometry, res.spec, res.gamma, dict(res.stats, n_y=ny, W=W), res.xi_size)
