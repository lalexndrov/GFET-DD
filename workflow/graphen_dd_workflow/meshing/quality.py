"""Mesh-requirement checks (MR-1 ... MR-10) and the MeshQualityReport."""

from __future__ import annotations

import math

import numpy as np

from graphen_dd.meshmodel.sheet import SheetGraph


def _facet_keys(F: np.ndarray) -> np.ndarray:
    return np.sort(F, axis=1)


def cell_facets(cells: np.ndarray) -> np.ndarray:
    d = cells.shape[1]
    idx = [[j for j in range(d) if j != i] for i in range(d)]
    return np.concatenate([cells[:, ix] for ix in idx])


def facet_cell_counts(mesh, F: np.ndarray) -> np.ndarray:
    """Number of cells containing each facet of F."""
    allf = _facet_keys(cell_facets(mesh.cells.astype(np.int64)))
    u, cnt = np.unique(allf, axis=0, return_counts=True)
    key = _facet_keys(F.astype(np.int64))
    # lexicographic search
    view = lambda a: np.ascontiguousarray(a).view([("", a.dtype)] * a.shape[1]).ravel()  # noqa: E731
    uv, kv = view(u), view(key)
    pos = np.searchsorted(uv, kv)
    pos = np.clip(pos, 0, len(uv) - 1)
    hit = uv[pos] == kv
    return np.where(hit, cnt[pos], 0)


def mr1(mesh, res) -> dict:
    """MR-1: Gamma and every Gamma_c are unions of mesh facets; interior Gamma facets are shared by 2 cells, Gamma
    facets on the domain boundary (footprints under top contacts) by 1."""
    out = {}
    for iid, name in mesh.tags["facet_interfaces"].items():
        F = mesh.interface_facets[mesh.interface_id == iid]
        c = facet_cell_counts(mesh, F)
        out[name] = {"facets": int(F.shape[0]), "in_0_cells": int(np.sum(c == 0)), "in_1_cell": int(np.sum(c == 1)),
                     "in_2_cells": int(np.sum(c == 2))}
    allf = _facet_keys(cell_facets(mesh.cells.astype(np.int64)))
    u, cnt = np.unique(allf, axis=0, return_counts=True)
    ext = u[cnt == 1]
    tagged = np.concatenate([_facet_keys(mesh.boundary_facets.astype(np.int64)),
                             _facet_keys(mesh.interface_facets.astype(np.int64))])
    tv = {tuple(r) for r in tagged.tolist()}
    untagged = sum(1 for r in ext.tolist() if tuple(r) not in tv)
    bad_count = int(np.sum(cnt > 2))
    return {"interfaces": out, "exterior_facets": int(ext.shape[0]), "untagged_exterior_facets": int(untagged),
            "non_manifold_facets": bad_count}


def mr2(mesh) -> dict:
    """MR-2: surface Delaunay on Gamma (3D) - number of edges with negative transmissibility (2D: trivially 0)."""
    g = SheetGraph.from_mesh_interface(mesh)
    return {"negative_T_edges": len(g.check()["negative_T_edges"]), "n_edges": g.n_edges}


def mr3(res) -> dict:
    """MR-3: Gamma spacing near feature points, in the sheet, on bends (h <= R/10)."""
    geom, spec, g = res.geometry, res.spec, res.gamma
    X = res.mesh.X[g["order"]] if res.mesh.dim == 2 else None
    xi = g["xi"]
    h = np.linalg.norm(np.diff(X, axis=0), axis=1)
    xm = 0.5 * (xi[1:] + xi[:-1])
    feats = np.array(list(geom.data["feature_points"]) + [geom.template.x_of(s.start) for s in geom.template.segments])
    near = np.min(np.abs(xm[:, None] - feats[None, :]), axis=1) <= spec.fine_radius - spec.h_gamma
    k = np.abs(geom.profile.curvature(xm))
    bend = k > 0
    return {"h_max_near_features": float(h[near].max()), "h_max_sheet": float(h.max()),
            "h_over_R_max": float(np.max(h[bend] * k[bend])) if bend.any() else 0.0, "n_gamma_edges": int(h.size)}


def mr4(res) -> dict:
    """MR-4: element layers per conformal layer = number of distinct offset rows - 1 (counted from the signed
    distances of the layer's vertices to Gamma)."""
    geom, mesh = res.geometry, res.mesh
    b = geom.builder
    out = {}
    layers = [(l, True) for l in geom.stack] + [(l, False) for l in geom.substrate[1:]]
    for l, _ in layers:
        rid = mesh.region_id(l.name)
        v = np.unique(mesh.cells[mesh.cell_region == rid])
        X = mesh.X[v] if mesh.dim == 2 else mesh.X[v][:, [0, 2]]
        _, d = b.foot(X)
        rows = np.unique(np.round(d, 6))
        out[l.name] = {"thickness": l.thickness, "element_layers": int(rows.size - 1)}
    return out


def mr5(res) -> dict:
    """MR-5: largest edge of the substrate cells touching the back plane and of the air cells at the box top."""
    m = res.mesh
    zb, zt = res.geometry.data["box"]["z"]
    zc = 1 if m.dim == 2 else 2
    P = m.X[m.cells]
    L = np.max(np.linalg.norm(P[:, :, None, :] - P[:, None, :, :], axis=-1).reshape(len(P), -1), axis=1)
    zmin, zmax = P[:, :, zc].min(axis=1), P[:, :, zc].max(axis=1)
    return {"h_max_back": float(L[np.abs(zmin - zb) < 1e-6].max()),
            "h_max_top": float(L[np.abs(zmax - zt) < 1e-6].max())}


def mr6(mesh) -> dict:
    """MR-6: simplices only; 2D: minimum angle and aspect ratio (longest edge / shortest altitude * sqrt(3)/2)
    per region; 3D: minimum dihedral angle."""
    P = mesh.X[mesh.cells]
    out = {}
    if mesh.dim == 2:
        a = np.linalg.norm(P[:, 1] - P[:, 2], axis=1)
        b = np.linalg.norm(P[:, 2] - P[:, 0], axis=1)
        c = np.linalg.norm(P[:, 0] - P[:, 1], axis=1)
        A = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                         - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
        ang = np.degrees(np.arccos(np.clip(np.stack([(b * b + c * c - a * a) / (2 * b * c),
                                                     (a * a + c * c - b * b) / (2 * a * c),
                                                     (a * a + b * b - c * c) / (2 * a * b)], 1), -1, 1)))
        lmax = np.max(np.stack([a, b, c], 1), axis=1)
        asp = lmax * lmax / (2 * A) * math.sqrt(3) / 2
        for rid, name in mesh.tags["cell_regions"].items():
            sel = mesh.cell_region == rid
            if sel.any():
                out[name] = {"min_angle_deg": float(ang[sel].min()), "max_aspect": float(asp[sel].max()),
                             "n_cells": int(sel.sum()), "positive": bool(np.all(A[sel] > 0))}
        out["all"] = {"min_angle_deg": float(ang.min()), "max_aspect": float(asp.max())}
    else:
        from itertools import combinations

        dmin = np.full(len(P), 180.0)
        for i, j in combinations(range(4), 2):
            k, l = [q for q in range(4) if q not in (i, j)]
            e = P[:, j] - P[:, i]
            e /= np.linalg.norm(e, axis=1)[:, None]
            u = P[:, k] - P[:, i]
            v = P[:, l] - P[:, i]
            u -= np.sum(u * e, 1)[:, None] * e
            v -= np.sum(v * e, 1)[:, None] * e
            cosd = np.sum(u * v, 1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
            dmin = np.minimum(dmin, np.degrees(np.arccos(np.clip(cosd, -1, 1))))
        out["all"] = {"min_dihedral_deg": float(dmin.min())}
    return out


def mr10(res) -> dict:
    """MR-10: every cell of a conformal layer lies between its offset levels (no cell straddles two layers) and its
    exported normal equals the analytic offset-surface normal."""
    geom, mesh = res.geometry, res.mesh
    b = geom.builder
    worst = 0.0
    zeta = {}
    z = 0.0
    for l in geom.stack:
        zeta[l.name] = (z, z + l.thickness)
        z += l.thickness
    z = 0.0
    for l in reversed(geom.substrate[1:]):
        zeta[l.name] = (z - l.thickness, z)
        z -= l.thickness
    straddle = 0
    for name, (lo, hi) in zeta.items():
        rid = mesh.region_id(name)
        C = mesh.cells[mesh.cell_region == rid]
        X = mesh.X[C].reshape(-1, mesh.dim)
        X2 = X if mesh.dim == 2 else X[:, [0, 2]]
        _, d = b.foot(X2)
        d = d.reshape(len(C), -1)
        straddle += int(np.sum((d.min(axis=1) < lo - 1e-6) | (d.max(axis=1) > hi + 1e-6)))
        P2 = X2.reshape(len(C), -1, 2)
        if mesh.dim == 3:              # extruded tet: centroid of its generator triangle (the 3 distinct (x, z) points)
            dup = np.zeros((len(C), 2))
            for i in range(4):
                for j in range(i + 1, 4):
                    same = np.all(np.abs(P2[:, i] - P2[:, j]) < 1e-12, axis=1)
                    dup[same] = P2[same, i]
            cen = (P2.sum(axis=1) - dup) / 3.0
        else:
            cen = P2.mean(axis=1)
        xi, _ = b.foot(cen)
        n_exact = geom.profile.normal(xi)
        cn = mesh.cell_normal[mesh.cell_region == rid]
        cn2 = cn if mesh.dim == 2 else cn[:, [0, 2]]
        worst = max(worst, float(np.max(np.linalg.norm(cn2 - n_exact, axis=1))))
    return {"straddling_cells": straddle, "normal_max_dev": worst}


def report(res) -> dict:
    m = res.mesh
    rep = {"counts": {"vertices": m.n_vertices, "cells": m.n_cells, "gamma_vertices": int(res.gamma["order"].size)},
           "MR-1": mr1(m, res), "MR-4": mr4(res), "MR-5": mr5(res), "MR-6": mr6(m), "MR-10": mr10(res)}
    if m.dim == 2:
        rep["MR-3"] = mr3(res)
    rep["MR-2"] = mr2(m)
    return rep
