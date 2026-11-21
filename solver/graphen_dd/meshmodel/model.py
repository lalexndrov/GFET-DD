"""Neutral in-memory mesh model (TDD 7.3, contract C-4).

Coordinates are scaled (units of L0).  Mapped (curved) built-in meshes also carry their logical coordinates
``X_ref`` (region overrides and x-ranges refer to them) and the analytic layer-normal field ``cell_normal`` (MR-10).
Tags follow TDD Appendix C.3:

    tags = {"cell_regions": {id: name}, "region_material": {name: material},
            "facet_boundaries": {id: name}, "facet_interfaces": {id: name}}
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MeshModel:
    dim: int
    X: np.ndarray                      # (N, dim) vertex coordinates [L0]
    cells: np.ndarray                  # (M, dim+1) int32 simplices
    cell_region: np.ndarray            # (M,) int16 region id
    boundary_facets: np.ndarray        # (B, dim) int32
    boundary_id: np.ndarray            # (B,) int16
    interface_facets: np.ndarray       # (F, dim) int32
    interface_id: np.ndarray           # (F,) int16
    tags: dict = field(default_factory=dict)
    X_ref: np.ndarray | None = None    # (N, dim) logical (unmapped) coordinates of mapped built-in meshes [L0]
    cell_normal: np.ndarray | None = None   # (M, dim) unit layer normal m(x) per cell (MR-10); None = not exported

    @property
    def n_vertices(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.cells.shape[0])

    # --- tag lookups -----------------------------------------------------------------
    def _id_of(self, table: str, name: str) -> int:
        for k, v in self.tags[table].items():
            if v == name:
                return int(k)
        raise KeyError(f"'{name}' not in tags['{table}']")

    def region_id(self, name: str) -> int:
        return self._id_of("cell_regions", name)

    def region_name(self, rid: int) -> str:
        return self.tags["cell_regions"][int(rid)]

    def material_of_region(self, name: str) -> str:
        return self.tags["region_material"][name]

    def cell_materials(self) -> np.ndarray:
        """(M,) array of material names per cell."""
        names = {rid: self.material_of_region(n) for rid, n in self.tags["cell_regions"].items()}
        return np.array([names[int(r)] for r in self.cell_region], dtype=object)

    def vertices_of_regions(self, names) -> np.ndarray:
        names = [names] if isinstance(names, str) else list(names)
        ids = [self.region_id(n) for n in names]
        return np.unique(self.cells[np.isin(self.cell_region, ids)])

    def vertices_of_boundary(self, name: str) -> np.ndarray:
        return np.unique(self.boundary_facets[self.boundary_id == self._id_of("facet_boundaries", name)])

    def interface_polyline(self, name: str) -> np.ndarray:
        """Ordered vertex ids of a 2D interface curve (chained facets, starting at the end with the smallest x)."""
        if self.dim != 2:
            raise ValueError("interface_polyline is for 2D meshes")
        f = self.interface_facets[self.interface_id == self._id_of("facet_interfaces", name)]
        if f.size == 0:
            raise ValueError(f"interface '{name}' has no facets")
        adj: dict[int, list[int]] = {}
        for a, b in f.tolist():
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        ends = [v for v, nb in adj.items() if len(nb) == 1]
        if len(ends) != 2 or any(len(nb) > 2 for nb in adj.values()):
            raise ValueError(f"interface '{name}' is not a simple open curve")
        start = min(ends, key=lambda v: (self.X[v, 0], self.X[v, 1]))
        order, prev = [start], -1
        while len(order) < len(adj):
            nxt = [v for v in adj[order[-1]] if v != prev][0]
            prev = order[-1]
            order.append(nxt)
        return np.array(order, dtype=np.int32)
