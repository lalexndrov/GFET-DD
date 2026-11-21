"""Built-in structured meshes for the core phase (TDD 13.1 item 5).

A rectangle x in [x_0, x_N] (given node coordinates), z from the bottom of the first layer to the top of the
last one, built from horizontal layers so that every stack interface is a node row.  The transport sheet Gamma
is the node row at z = 0 (top of layer ``gamma_below``), optionally restricted to an x-range.  Each quad is
split along the (i, j)-(i+1, j+1) diagonal into two counter-clockwise triangles.  Region overrides paint
rectangular sub-regions (e.g. metal gate/contact pads) by cell centroid.  Boundary facet tags: 'bottom', 'top',
'left', 'right'; interface tag: 'gamma'.  All lengths in L0 units.

The curved mapping (step 11) and the y-extrusion to tetrahedra (step 13) extend this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from graphen_dd.meshmodel.model import MeshModel

BOUNDARY_IDS = {"bottom": 11, "top": 12, "left": 13, "right": 14}
GAMMA_ID = 21


@dataclass(frozen=True)
class Layer:
    """Horizontal layer: name (= region name), material, thickness [L0], number of cells, grading.

    grading = (largest cell)/(smallest cell) >= 1; the smallest cells sit at the side facing Gamma.
    """

    name: str
    material: str
    thickness: float
    n_cells: int
    grading: float = 1.0


@dataclass(frozen=True)
class RegionOverride:
    """Rectangle [x0, x1] x [z0, z1] re-assigned to region ``name`` (material ``material``) by cell centroid."""

    name: str
    material: str
    x_range: tuple[float, float]
    z_range: tuple[float, float]


def _layer_nodes(t: float, n: int, grading: float, fine_at_top: bool) -> np.ndarray:
    """Node offsets 0..t of one layer with geometric grading (n cells)."""
    if n < 1:
        raise ValueError("a layer needs at least one cell")
    if grading == 1.0 or n == 1:
        w = np.ones(n)
    else:
        r = grading ** (1.0 / (n - 1))
        w = r ** np.arange(n)                      # growing sizes
        if fine_at_top:
            w = w[::-1]
    return np.concatenate([[0.0], np.cumsum(w) / w.sum() * t])


def layered_mesh_2d(x, layers: list[Layer], gamma_below: int, sheet_x_range=None,
                    overrides: list[RegionOverride] = (), extra_interfaces=()) -> MeshModel:
    """Structured triangular mesh of a layer stack with Gamma at z = 0 (top of layer index ``gamma_below``).

    extra_interfaces: (name, z, list of (x0, x1) ranges) -> interface facets on the node row at height z (charge
    sheets such as 'gamma_TOS'; the row must exist, i.e. z must be a layer boundary).
    """
    x = np.asarray(x, dtype=float)
    if np.any(np.diff(x) <= 0):
        raise ValueError("x nodes must be strictly increasing")
    # z rows: layers below Gamma are graded fine at their top, layers above fine at their bottom
    z_below = sum(L.thickness for L in layers[:gamma_below + 1])
    z = [np.array([-z_below])]
    layer_of_cellrow = []
    for i, L in enumerate(layers):
        loc = _layer_nodes(L.thickness, L.n_cells, L.grading, fine_at_top=i <= gamma_below)
        z.append(z[-1][-1] + loc[1:])
        layer_of_cellrow += [i] * L.n_cells
    z = np.concatenate(z)
    j_gamma = int(sum(L.n_cells for L in layers[:gamma_below + 1]))
    z[j_gamma] = 0.0                              # remove round-off of the cumulative sum
    nx, nz = x.size, z.size
    X = np.stack(np.meshgrid(x, z, indexing="xy"), axis=-1).reshape(-1, 2)    # vertex id = j*nx + i

    def vid(i, j):
        return j * nx + i

    I, Jr = np.meshgrid(np.arange(nx - 1), np.arange(nz - 1), indexing="xy")
    I, Jr = I.ravel(), Jr.ravel()
    a, b, c, d = vid(I, Jr), vid(I + 1, Jr), vid(I + 1, Jr + 1), vid(I, Jr + 1)
    cells = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.int32)
    cell_layer = np.concatenate([np.asarray(layer_of_cellrow)[Jr]] * 2)
    # regions: one per layer name, then overrides
    names = []
    for L in layers:
        if L.name not in names:
            names.append(L.name)
    region_material = {L.name: L.material for L in layers}
    for o in overrides:
        if o.name not in names:
            names.append(o.name)
        region_material[o.name] = o.material
    rid = {n: k + 1 for k, n in enumerate(names)}
    cell_region = np.array([rid[layers[k].name] for k in cell_layer], dtype=np.int16)
    cen = X[cells].mean(axis=1)
    for o in overrides:
        m = ((cen[:, 0] > o.x_range[0]) & (cen[:, 0] < o.x_range[1]) &
             (cen[:, 1] > o.z_range[0]) & (cen[:, 1] < o.z_range[1]))
        cell_region[m] = rid[o.name]
    # boundary facets
    ii = np.arange(nx - 1)
    jj = np.arange(nz - 1)
    bf = {"bottom": np.stack([vid(ii, 0), vid(ii + 1, 0)], 1),
          "top": np.stack([vid(ii, nz - 1), vid(ii + 1, nz - 1)], 1),
          "left": np.stack([vid(0, jj), vid(0, jj + 1)], 1),
          "right": np.stack([vid(nx - 1, jj), vid(nx - 1, jj + 1)], 1)}
    boundary_facets = np.concatenate(list(bf.values())).astype(np.int32)
    boundary_id = np.concatenate([np.full(len(v), BOUNDARY_IDS[k]) for k, v in bf.items()]).astype(np.int16)
    # Gamma facets
    gx = np.stack([vid(ii, j_gamma), vid(ii + 1, j_gamma)], 1)
    if sheet_x_range is not None:
        xm = 0.5 * (x[ii] + x[ii + 1])
        gx = gx[(xm > sheet_x_range[0]) & (xm < sheet_x_range[1])]
    if_facets, if_ids, if_tags = [gx], [np.full(len(gx), GAMMA_ID)], {GAMMA_ID: "gamma"}
    for k, (name, zr, ranges) in enumerate(extra_interfaces):
        j = int(np.argmin(np.abs(z - zr)))
        if abs(z[j] - zr) > 1e-9 * max(1.0, abs(zr)):
            raise ValueError(f"interface '{name}': no node row at z = {zr}")
        f = np.stack([vid(ii, j), vid(ii + 1, j)], 1)
        xm = 0.5 * (x[ii] + x[ii + 1])
        keep = np.zeros(len(ii), dtype=bool)
        for x0, x1 in ranges:
            keep |= (xm > x0) & (xm < x1)
        if_facets.append(f[keep])
        if_ids.append(np.full(int(keep.sum()), GAMMA_ID + 1 + k))
        if_tags[GAMMA_ID + 1 + k] = name
    tags = {"cell_regions": {v: k for k, v in rid.items()}, "region_material": region_material,
            "facet_boundaries": {v: k for k, v in BOUNDARY_IDS.items()}, "facet_interfaces": if_tags,
            "structured": {"nx": nx, "nz": nz, "j_gamma": j_gamma, "x": x.tolist(), "z": z.tolist()}}
    return MeshModel(dim=2, X=X, cells=cells, cell_region=cell_region, boundary_facets=boundary_facets,
                     boundary_id=boundary_id, interface_facets=np.concatenate(if_facets).astype(np.int32),
                     interface_id=np.concatenate(if_ids).astype(np.int16), tags=tags)


# --- y-extrusion to tetrahedra (step 13) ---------------------------------------------------------------------------
SIDE_IDS = {"front": 15, "back": 16}


def extrude_y(mesh2d: MeshModel, y) -> MeshModel:
    """Extrude a 2D (x, z) mesh along y (node planes ``y``) into a conforming tetrahedral mesh (TDD 13.2 step 13).

    3D vertex id = j * N2 + v (plane j, 2D vertex v); coordinates (x, y, z).  Every prism (a < b < c by 2D id, bottom
    plane j, top plane j + 1) is split into (a, b, c, c'), (a, b, b', c'), (a, a', b', c'): each quadrilateral face
    (p < q) is then cut along p - q' in both neighbouring prisms, so the mesh is conforming without coordination.
    Tags: regions as in 2D; boundary facets = 2D boundary edges x planes (split like the prism faces) plus the side
    walls 'front' (y = y_0) and 'back' (y = y_end) (Neumann in the y-invariant equivalence test, TDD 4.9 EQ-1);
    interface facets = 2D interface edges x planes.  X_ref and cell_normal of a mapped 2D mesh are extended with y.
    """
    y = np.asarray(y, dtype=float)
    if mesh2d.dim != 2 or y.size < 2 or np.any(np.diff(y) <= 0):
        raise ValueError("extrude_y needs a 2D mesh and increasing y planes")
    N2, ny = mesh2d.n_vertices, y.size

    def lift(X2):
        return np.concatenate([np.column_stack([X2[:, 0], np.full(N2, yj), X2[:, 1]]) for yj in y])
    X = lift(mesh2d.X)
    t = np.sort(mesh2d.cells.astype(np.int64), axis=1)
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    cells, region = [], []
    for j in range(ny - 1):
        o0, o1 = j * N2, (j + 1) * N2
        cells += [np.stack([a + o0, b + o0, c + o0, c + o1], 1), np.stack([a + o0, b + o0, b + o1, c + o1], 1),
                  np.stack([a + o0, a + o1, b + o1, c + o1], 1)]
        region += [mesh2d.cell_region] * 3
    cells = np.concatenate(cells)
    region = np.concatenate(region)
    P = X[cells]
    vol = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), P[:, 3] - P[:, 0])
    neg = vol < 0
    cells[neg] = cells[neg][:, [1, 0, 2, 3]]

    def quads(e2):
        """Edges (E, 2) x planes -> triangles split along p - q' (p < q)."""
        e = np.sort(e2.astype(np.int64), axis=1)
        out = []
        for j in range(ny - 1):
            o0, o1 = j * N2, (j + 1) * N2
            out += [np.stack([e[:, 0] + o0, e[:, 1] + o0, e[:, 1] + o1], 1),
                    np.stack([e[:, 0] + o0, e[:, 1] + o1, e[:, 0] + o1], 1)]
        return np.concatenate(out), 2 * (ny - 1)

    bf, rep = quads(mesh2d.boundary_facets)
    bid = np.tile(np.repeat(mesh2d.boundary_id, 1), rep)
    tri2 = mesh2d.cells.astype(np.int64)
    side = np.concatenate([tri2, tri2 + (ny - 1) * N2])
    sid = np.concatenate([np.full(len(tri2), SIDE_IDS["front"]), np.full(len(tri2), SIDE_IDS["back"])])
    iff, rep_i = quads(mesh2d.interface_facets) if len(mesh2d.interface_facets) else (np.empty((0, 3), np.int64), 0)
    iid = np.tile(mesh2d.interface_id, rep_i) if rep_i else np.empty(0, np.int16)
    tags = dict(mesh2d.tags)
    tags["facet_boundaries"] = {**mesh2d.tags["facet_boundaries"], **{v: k for k, v in SIDE_IDS.items()}}
    tags["extruded"] = {"y": y.tolist(), "n2": N2}
    Xr = lift(mesh2d.X_ref) if mesh2d.X_ref is not None else None
    cn = None
    if mesh2d.cell_normal is not None:
        n2 = np.column_stack([mesh2d.cell_normal[:, 0], np.zeros(mesh2d.n_cells), mesh2d.cell_normal[:, 1]])
        cn = np.concatenate([n2] * (3 * (ny - 1)))
    return MeshModel(dim=3, X=X, cells=cells.astype(np.int32), cell_region=region.astype(np.int16),
                     boundary_facets=np.concatenate([bf, side]).astype(np.int32),
                     boundary_id=np.concatenate([bid, sid]).astype(np.int16), interface_facets=iff.astype(np.int32),
                     interface_id=iid.astype(np.int16), tags=tags, X_ref=Xr, cell_normal=cn)
