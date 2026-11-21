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
