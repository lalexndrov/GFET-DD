"""Export of a built geometry (contract C-2): geometry.brep, geometry.json, gamma_samples.csv.

geometry.json additionally lists every OCC entity of the top two dimensions with its centroid and measure
(``entities``), so that M2 can re-identify entities after re-importing the .brep even if the importer renumbers them
(the round trip is verified in the step-14 report).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def _clean(obj):
    """JSON-safe copy: numpy scalars -> Python, inf/nan -> None, int dict keys -> str."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isinf(v) or math.isnan(v)) else v
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def entity_table(gmsh, dim: int) -> dict:
    occ = gmsh.model.occ
    out = {}
    for d in (dim, dim - 1):
        rows = []
        for _, t in gmsh.model.getEntities(d):
            rows.append({"tag": int(t), "centroid": list(occ.getCenterOfMass(d, t)), "measure": occ.getMass(d, t)})
        out[str(d)] = rows
    return out


def gamma_samples(model, h: float | None = None) -> dict[str, np.ndarray]:
    """Gamma samples over the sheet range: x, z, s, n, kappa, inclination, segment (for the analytic normal field)."""
    tpl, p = model.template, model.profile
    a, b = tpl.sheet_range
    if h is None:
        h = min(0.5, model.data["curve"].get("sample_spacing", 0.5))
    xs = np.unique(np.concatenate([np.linspace(a, b, int(math.ceil((b - a) / h)) + 1),
                                   [q for q in p.breakpoints if a < q < b],
                                   list(model.data["feature_points"])]))
    xs = xs[(xs >= a) & (xs <= b)]
    n = p.normal(xs)
    seg = np.full(xs.size, "", dtype=object)
    for s in tpl.segments:
        m = (xs >= tpl.x_of(s.start)) & (xs <= tpl.x_of(s.end)) & (seg == "")
        seg[m] = s.name
    for c in tpl.contacts:
        f = tpl.features
        xa, xb = ((f["contact_S_start"], f["contact_S_end"]) if c.terminal == "S"
                  else (f["contact_D_start"], f["contact_D_end"]))
        seg[(xs >= xa) & (xs <= xb) & (seg == "")] = f"footprint_{c.terminal}"
    return {"x_nm": xs, "z_nm": p.z(xs), "s_nm": p.arc_length(xs, a=a), "nx": n[:, 0], "nz": n[:, 1],
            "kappa_per_nm": p.curvature(xs), "inclination_deg": np.degrees(np.arctan(np.abs(p.dz(xs)))),
            "segment": seg}


def write_geometry(gmsh, model, out_dir: str | Path, provenance: dict | None = None) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gmsh.model.setCurrent(model.model_name)
    brep = out / "geometry.brep"
    gmsh.write(str(brep))
    rec = dict(model.data)
    rec["entities"] = entity_table(gmsh, model.dim)
    rec["files"] = dict(rec["files"], brep_sha256=hashlib.sha256(brep.read_bytes()).hexdigest())
    if provenance:
        rec["provenance"] = provenance
    js = out / "geometry.json"
    js.write_bytes((json.dumps(_clean(rec), indent=1) + "\n").encode("utf-8"))
    cols = gamma_samples(model)
    cs = out / "gamma_samples.csv"
    with cs.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(list(cols))
        for i in range(cols["x_nm"].size):
            w.writerow([repr(float(cols[k][i])) if k != "segment" else cols[k][i] for k in cols])
    return {"brep": brep, "json": js, "samples": cs}


def comparable(rec: dict) -> dict:
    """geometry.json content without volatile fields (provenance, file hashes) for golden comparisons."""
    r = {k: v for k, v in rec.items() if k not in ("provenance",)}
    r["files"] = {k: v for k, v in r.get("files", {}).items() if not k.endswith("sha256")}
    return r


def compare(a, b, rtol: float = 1e-7, atol: float = 1e-7, path: str = "") -> list[str]:
    """Differences between two JSON trees (numbers with tolerances)."""
    diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: missing on one side")
            else:
                diffs += compare(a[k], b[k], rtol, atol, f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diffs += compare(x, y, rtol, atol, f"{path}[{i}]")
    elif isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) \
            or not isinstance(b, (int, float)):
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")
    elif abs(a - b) > atol + rtol * max(abs(a), abs(b)):
        diffs.append(f"{path}: {a!r} != {b!r}")
    return diffs
