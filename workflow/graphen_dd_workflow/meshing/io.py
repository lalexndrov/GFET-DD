"""Mesh files (contract C-3): mesh.xdmf (+ .h5, meshio), tags.json, gamma.csv; reader back into the solver's MeshModel.

mesh.xdmf holds the points (nm) and the bulk simplices with cell data ``tag`` (region id) and ``layer_normal``
(MR-10); facets.xdmf holds the same points and one block of facets with ``tag`` (boundary or interface id) and
``kind`` (0 boundary, 1 interface).  tags.json carries the C-3 dictionaries plus the Gamma vertex
table reference and the mesh statistics.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from graphen_dd.meshmodel.model import MeshModel

CELL = {2: ("triangle", "line"), 3: ("tetra", "triangle")}


def write_mesh(res, out_dir: str | Path, extra: dict | None = None) -> dict[str, Path]:
    import meshio

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = res.mesh
    vol, fac = CELL[m.dim]
    pts = m.X if m.dim == 3 else np.column_stack([m.X, np.zeros(m.n_vertices)])
    nrm = m.cell_normal if m.cell_normal is not None else np.zeros((m.n_cells, m.dim))
    nrm3 = nrm if m.dim == 3 else np.column_stack([nrm, np.zeros(m.n_cells)])
    xdmf = out / "mesh.xdmf"
    meshio.write(str(xdmf), meshio.Mesh(pts, [(vol, m.cells.astype(np.int64))],
                                        cell_data={"tag": [m.cell_region.astype(np.int32)], "layer_normal": [nrm3]}))
    F = np.concatenate([m.boundary_facets, m.interface_facets]).astype(np.int64)
    ftag = np.concatenate([m.boundary_id, m.interface_id]).astype(np.int32)
    kind = np.concatenate([np.zeros(len(m.boundary_facets)), np.ones(len(m.interface_facets))]).astype(np.int32)
    meshio.write(str(out / "facets.xdmf"), meshio.Mesh(pts, [(fac, F)], cell_data={"tag": [ftag], "kind": [kind]}))
    tags = {"schema": "graphen_dd.tags/1", "dim": m.dim, "units": "nm",
            "cell_regions": {str(k): v for k, v in m.tags["cell_regions"].items()},
            "region_material": m.tags["region_material"],
            "facet_boundaries": {str(k): v for k, v in m.tags["facet_boundaries"].items()},
            "facet_interfaces": {str(k): v for k, v in m.tags["facet_interfaces"].items()},
            "segments_of_interface": {"21": {s["id"]: s["name"] for s in
                                             res.geometry.data["interfaces"][0]["segments"]}},
            "files": {"cells": "mesh.xdmf", "facets": "facets.xdmf"},
            "gamma_table": "gamma.csv", "source": m.tags.get("source", {}),
            "stats": {k: v for k, v in res.stats.items() if isinstance(v, (int, float, str))}}
    if "extruded" in m.tags:
        tags["extruded"] = m.tags["extruded"]
    g = res.gamma
    tags["gamma_meta"] = {"materials": list(g["materials"]),
                          "footprints": {k: [int(i) for i in v] for k, v in g["footprints"].items()},
                          "contact_line": {k: int(v) for k, v in g["contact_line"].items()}}
    if extra:
        tags.update(extra)
    tj = out / "tags.json"
    tj.write_bytes((json.dumps(tags, indent=1) + "\n").encode("utf-8"))
    gc = out / "gamma.csv"
    g = res.gamma
    with gc.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["vertex", "xi_nm", "s_nm", "segment", "material_index"])
        for i in range(g["order"].size):
            w.writerow([int(g["order"][i]), repr(float(g["xi"][i])), repr(float(g["s"][i])), g["segment"][i],
                        int(g["mat_v"][i])])
    return {"xdmf": xdmf, "facets": out / "facets.xdmf", "tags": tj, "gamma": gc}


def read_mesh(out_dir: str | Path) -> MeshModel:
    import meshio

    out = Path(out_dir)
    tags = json.loads((out / "tags.json").read_text(encoding="utf-8"))
    dim = int(tags["dim"])
    mm = meshio.read(str(out / "mesh.xdmf"))
    ff = meshio.read(str(out / "facets.xdmf"))
    nrm = np.asarray(mm.cell_data["layer_normal"][0])
    F = ff.cells[0].data.astype(np.int32)
    ftag = np.asarray(ff.cell_data["tag"][0]).astype(np.int16)
    fk = np.asarray(ff.cell_data["kind"][0])
    X = np.asarray(mm.points)[:, :dim] if dim == 3 else np.asarray(mm.points)[:, :2]
    ti = {"cell_regions": {int(k): v for k, v in tags["cell_regions"].items()},
          "region_material": tags["region_material"],
          "facet_boundaries": {int(k): v for k, v in tags["facet_boundaries"].items()},
          "facet_interfaces": {int(k): v for k, v in tags["facet_interfaces"].items()},
          "source": tags.get("source", {})}
    if "extruded" in tags:
        ti["extruded"] = tags["extruded"]
    return MeshModel(dim=dim, X=X.copy(), cells=mm.cells[0].data.astype(np.int32),
                     cell_region=np.asarray(mm.cell_data["tag"][0]).astype(np.int16),
                     boundary_facets=F[fk == 0], boundary_id=ftag[fk == 0], interface_facets=F[fk == 1],
                     interface_id=ftag[fk == 1], tags=ti,
                     cell_normal=nrm[:, :dim] if dim == 3 else nrm[:, :2])


class LoadedMesh:
    """Mesh read back from C-3 files with the Gamma table and the geometry record (what the runner needs)."""

    def __init__(self, mesh, gamma: dict, geometry: dict | None, tags: dict):
        self.mesh, self.gamma, self.geometry, self.tags = mesh, gamma, geometry, tags


def load_mesh(out_dir: str | Path, geometry_json: str | Path | None = None) -> LoadedMesh:
    out = Path(out_dir)
    m = read_mesh(out)
    tags = json.loads((out / "tags.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((out / "gamma.csv").open(encoding="utf-8")))
    meta = tags["gamma_meta"]
    gamma = {"order": np.array([int(r["vertex"]) for r in rows], np.int64),
             "xi": np.array([float(r["xi_nm"]) for r in rows]), "s": np.array([float(r["s_nm"]) for r in rows]),
             "segment": np.array([r["segment"] for r in rows], dtype=object),
             "mat_v": np.array([int(r["material_index"]) for r in rows], np.int16),
             "materials": meta["materials"],
             "footprints": {k: np.array(v, np.int64) for k, v in meta["footprints"].items()},
             "contact_line": meta["contact_line"]}
    geo = json.loads(Path(geometry_json).read_text(encoding="utf-8")) if geometry_json else None
    return LoadedMesh(m, gamma, geo, tags)
