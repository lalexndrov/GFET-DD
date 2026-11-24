"""Verification of built geometries (step 14).

* analytic region measures: conformal strips by the Steiner formula A = dzeta S - (zeta_hi^2 - zeta_lo^2)/2 dtheta
  (S arc length of Gamma over the strip, dtheta the change of the tangent angle), regions under / over an offset
  curve by Gauss-Legendre quadrature of the parametric area integral with x_zeta'(xi) = 1 - zeta kappa(xi),
  air = box - everything else
* representation error: distance of OCC curve (2D) / face (3D) samples to the exact offset level, minus zeta
* arc lengths of the Gamma segments against the exact arc length
* topological conformity: Gamma / charge-sheet / internal entities shared by two regions, footprints, electrodes
  and box boundaries by one
* 3D: region volumes = W x 2D areas, cross sections y = W/2 (OCC solid-plane intersection on a re-imported copy) =
  2D areas, Gamma face areas = W x lengths
* .brep round trip: every entity of geometry.json is found again (tag, centroid, measure)
"""

from __future__ import annotations

import math

import numpy as np

_XG, _WG = np.polynomial.legendre.leggauss(8)


def _quad(f, a: float, b: float, breakpoints=(), h: float = 0.5) -> float:
    pts = np.unique([a, b] + [p for p in breakpoints if a < p < b])
    tot = 0.0
    for p0, p1 in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil((p1 - p0) / h)))
        e = np.linspace(p0, p1, n + 1)
        mid, half = 0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] - e[:-1])
        q = mid[:, None] + half[:, None] * _XG[None, :]
        tot += float(np.sum(_WG[None, :] * f(q) * half[:, None]))
    return tot


def green_area(gmsh, tag: int, axes=(0, 1), h: float = 0.05) -> float:
    """Area of a planar OCC face by Green's theorem, A = |sum over oriented boundary curves of int x dz|, with
    8-point Gauss-Legendre on parameter panels of arc length <= h per curve (independent of the OCC mass integration,
    which is only ~1e-6 accurate on faces bounded by splines or section curves)."""
    i, j = axes
    tot = 0.0
    for _, c in gmsh.model.getBoundary([(2, tag)], oriented=True):
        a, b = gmsh.model.getParametrizationBounds(1, abs(c))
        panels = max(64, int(math.ceil(gmsh.model.occ.getMass(1, abs(c)) / h)))
        e = np.linspace(a[0], b[0], panels + 1)
        mid, half = 0.5 * (e[1:] + e[:-1]), 0.5 * (e[1:] - e[:-1])
        u = (mid[:, None] + half[:, None] * _XG[None, :]).ravel()
        X = np.array(gmsh.model.getValue(1, abs(c), u)).reshape(-1, 3)
        D = np.array(gmsh.model.getDerivative(1, abs(c), u)).reshape(-1, 3)
        w = (np.tile(_WG, panels) * np.repeat(half, _XG.size))
        tot += math.copysign(1.0, c) * float(np.sum(w * X[:, i] * D[:, j]))
    return abs(tot)


def _arc(p, a, b) -> float:
    return float(p.arc_length(np.array([a, b]), a=a)[-1])


def _theta(p, x) -> float:
    return math.atan(float(p.dz(np.array([x]))[0]))


def strip_area(p, zlo: float, zhi: float, a: float, b: float) -> float:
    return (zhi - zlo) * _arc(p, a, b) - 0.5 * (zhi ** 2 - zlo ** 2) * (_theta(p, b) - _theta(p, a))


def under_curve_area(p, zeta: float, a: float, b: float, z_ref: float) -> float:
    """int (z_zeta(xi) - z_ref) x_zeta'(xi) dxi (signed area between the offset curve and z = z_ref)."""
    def f(x):
        d = p.dz(x)
        z = p.z(x) + zeta / np.sqrt(1.0 + d * d)
        return (z - z_ref) * (1.0 - zeta * p.curvature(x))
    return _quad(f, a, b, p.breakpoints)


def analytic_areas(model) -> dict[str, float]:
    b = model.builder
    tpl, p, L, f = model.template, model.profile, model.levels, b.f
    bl, br = b.box_x
    out: dict[str, float] = {}
    upper = "L0"
    for j, l in enumerate(reversed(b.substrate[1:])):
        out[l.name] = strip_area(p, L[f"B{j}"].zeta, L[upper].zeta, bl, br)
        upper = f"B{j}"
    out[b.substrate[0].name] = under_curve_area(p, L[upper].zeta, bl, br, b.z_back)
    lower = "L0"
    for i, l in enumerate(b.stack):
        xa, xb = tpl.extent_range(l.extent)
        out[l.name] = strip_area(p, L[lower].zeta, L[f"U{i}"].zeta, xa, xb)
        lower = f"U{i}"
    metals = {"gate": -under_curve_area(p, L[lower].zeta, f["gate_start"], f["gate_end"], b.z_gate_top)}
    for c in tpl.contacts:
        if c.kind == "line":
            continue
        xa, xb = ((f["contact_S_start"], f["contact_S_end"]) if c.terminal == "S"
                  else (f["contact_D_start"], f["contact_D_end"]))
        xs = np.linspace(xa, xb, 2001)
        ztop = float(np.max(p.z(xs))) + c.height
        metals[f"{c.terminal}_walls"] = -under_curve_area(p, 0.0, xa, xb, ztop)
    box = (br - bl) * (b.z_top - b.z_back)
    out["air"] = box - sum(out.values()) - sum(metals.values())
    return {"regions": out, "metals": metals, "box": box}


def area_errors(model, gmsh=None) -> dict:
    """OCC region areas vs. the analytic ones (with gmsh given and a 2D model: Green areas of the OCC faces)."""
    ref = analytic_areas(model)
    got: dict[str, float] = {}
    for s, r in model.surf2d.items():
        a = green_area(gmsh, s) if (gmsh is not None and model.dim == 2) else r["area"]
        got[r["region"]] = got.get(r["region"], 0.0) + a
    ms = model.checks["measures_2d"]
    metal_got = {}
    for s, nm in ms["metal"].items():
        metal_got[nm] = metal_got.get(nm, 0.0) + ms["surfaces"][s]
    rel = {k: abs(got[k] - v) / v for k, v in ref["regions"].items()}
    rel_m = {k: abs(metal_got[k] - v) / v for k, v in ref["metals"].items()}
    total = sum(ms["surfaces"].values())
    return {"analytic": ref, "occ": got, "occ_metals": metal_got, "rel": rel, "rel_metals": rel_m,
            "max_rel": max(list(rel.values()) + list(rel_m.values())), "box_rel": abs(total - ref["box"]) / ref["box"]}


def representation_errors(gmsh, model, n: int = 401) -> dict[str, float]:
    """Max |signed distance to Gamma - zeta| over samples of every curve lying on a level (2D model)."""
    b = model.builder
    out: dict[str, float] = {}
    for c, r in model.curve2d.items():
        key = r["level"]
        if key is None:
            continue
        a, e = gmsh.model.getParametrizationBounds(1, c)
        X = np.array(gmsh.model.getValue(1, c, np.linspace(a[0], e[0], n))).reshape(-1, 3)
        Q = X[:, :2] if model.dim == 2 else X[:, [0, 2]]
        _, d = b.foot(Q)
        out[key] = max(out.get(key, 0.0), float(np.max(np.abs(d - model.levels[key].zeta))))
    return out


def face_representation_errors(gmsh, model, n: int = 41) -> dict[str, float]:
    """3D: max deviation of samples of every level face (parametric grid) from the exact extruded offset surface."""
    b = model.builder
    out: dict[str, float] = {}
    W = model.template.W
    for s, r in model.checks["faces3d"].items():
        if r.get("from") is None:
            continue
        key = model.curve2d[r["from"]]["level"]
        if key is None:
            continue
        lo, hi = gmsh.model.getParametrizationBounds(2, s)
        U, V = np.meshgrid(np.linspace(lo[0], hi[0], n), np.linspace(lo[1], hi[1], 5), indexing="ij")
        X = np.array(gmsh.model.getValue(2, s, np.stack([U.ravel(), V.ravel()], 1).ravel())).reshape(-1, 3)
        _, d = b.foot(X[:, [0, 2]])
        err = float(np.max(np.abs(d - model.levels[key].zeta)))
        err = max(err, float(max(0.0, -X[:, 1].min(), X[:, 1].max() - W)))
        out[key] = max(out.get(key, 0.0), err)
    return out


def segment_lengths(model) -> dict:
    tpl, p = model.template, model.profile
    out = {}
    worst = 0.0
    for s in tpl.segments:
        a, e = tpl.x_of(s.start), tpl.x_of(s.end)
        exact = _arc(p, a, e)
        occ = sum(r["length"] for r in model.curve2d.values() if r.get("kind") == "gamma" and r["name"] == s.name)
        out[s.name] = {"exact": exact, "occ": occ, "rel": abs(occ - exact) / exact}
        worst = max(worst, out[s.name]["rel"])
    out["max_rel"] = worst
    return out


EXPECTED_ADJ = {"gamma": 2, "charge": 2, "internal": 2, "footprint": 1, "electrode": 1, "boundary": 1}


def conformity(model) -> dict:
    ents = model.checks["faces3d"] if model.dim == 3 else model.curve2d
    bad = [(t, r["kind"], r["name"], r["n_adjacent"]) for t, r in ents.items()
           if r["n_adjacent"] != EXPECTED_ADJ[r["kind"]]]
    counts: dict[str, int] = {}
    for r in ents.values():
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    n_air = sum(1 for r in model.surf2d.values() if r["region"] == "air")
    return {"violations": bad, "counts": counts, "n_air_pieces": n_air}


def volume_errors(model) -> dict:
    W = model.template.W
    area: dict[str, float] = {}
    for r in model.surf2d.values():
        area[r["region"]] = area.get(r["region"], 0.0) + r["area"]
    vol: dict[str, float] = {}
    for r in model.checks["vols3d"].values():
        vol[r["region"]] = vol.get(r["region"], 0.0) + r["volume"]
    rel = {k: abs(vol[k] - W * area[k]) / (W * area[k]) for k in area}
    gam = [(r["area"], model.curve2d[r["from"]]["length"]) for r in model.checks["faces3d"].values()
           if r["kind"] in ("gamma", "footprint", "charge")]
    rel_f = max(abs(a - W * l) / (W * l) for a, l in gam)
    return {"rel": rel, "max_rel": max(rel.values()), "gamma_face_max_rel": rel_f}


def cross_sections(gmsh, model, brep_path) -> dict:
    """Intersect every volume of a re-imported copy with the plane y = W/2; compare with the 2D region areas."""
    W = model.template.W
    cur = gmsh.model.getCurrent()
    gmsh.model.add("xsec_check")
    occ = gmsh.model.occ
    try:
        occ.importShapes(str(brep_path))
        occ.synchronize()
        vols = model.checks["vols3d"]
        bl, br = model.builder.box_x
        z0, z1 = model.builder.z_back, model.builder.z_top
        area: dict[str, float] = {}
        for _, v in gmsh.model.getEntities(3):
            c = occ.getCenterOfMass(3, v)
            m = occ.getMass(3, v)
            reg = [r["region"] for r in vols.values()
                   if abs(r["volume"] - m) <= 1e-5 * m and np.allclose(r["centroid"], c, atol=1e-3)]
            if len(reg) != 1:
                raise RuntimeError(f"re-imported volume {v} not identified")
            pl = occ.addRectangle(bl - 10, z0 - 10, 0.0, br - bl + 20, z1 - z0 + 20)
            occ.rotate([(2, pl)], 0, 0, 0, 1, 0, 0, math.pi / 2)
            occ.translate([(2, pl)], 0, 0.5 * W, 0)
            res, _ = occ.intersect([(3, v)], [(2, pl)], removeObject=False, removeTool=True)
            occ.synchronize()
            a = sum(green_area(gmsh, t, axes=(0, 2)) for d, t in res if d == 2)
            area[reg[0]] = area.get(reg[0], 0.0) + a
        ref = analytic_areas(model)["regions"]
        rel = {k: abs(area.get(k, 0.0) - v) / v for k, v in ref.items()}
        return {"section": area, "area_2d": ref, "rel": rel, "max_rel": max(rel.values())}
    finally:
        gmsh.model.remove()
        gmsh.model.setCurrent(cur)


def brep_roundtrip(gmsh, model, brep_path, rec: dict) -> dict:
    cur = gmsh.model.getCurrent()
    gmsh.model.add("roundtrip_check")
    occ = gmsh.model.occ
    try:
        occ.importShapes(str(brep_path))
        occ.synchronize()
        n_tag, n_match, n_tot = 0, 0, 0
        for d, rows in rec["entities"].items():
            d = int(d)
            have = {t: (np.array(occ.getCenterOfMass(d, t)), occ.getMass(d, t)) for _, t in gmsh.model.getEntities(d)}
            for row in rows:
                n_tot += 1
                c, m = np.array(row["centroid"]), row["measure"]
                ok = lambda cm: np.allclose(cm[0], c, atol=1e-6) and abs(cm[1] - m) <= 1e-9 * max(m, 1.0)  # noqa
                if row["tag"] in have and ok(have[row["tag"]]):
                    n_tag += 1
                    n_match += 1
                elif any(ok(v) for v in have.values()):
                    n_match += 1
        return {"entities": n_tot, "tags_preserved": n_tag, "matched": n_match}
    finally:
        gmsh.model.remove()
        gmsh.model.setCurrent(cur)
