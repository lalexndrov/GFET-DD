"""Transport-sheet graph (TDD 5.11.2): the dimension-agnostic data of Gamma used by the core.

A ``SheetGraph`` is a weighted vertex-edge graph.  2D/1D: Gamma is a polyline, T_kl = 1/h_kl, sigma_kl = 1,
|omega_k| = half-edge sums (everything per unit width).  3D/2D (step 13): Gamma is a triangulated surface with
cotangent transmissibilities and mixed Voronoi areas.  All lengths are scaled (units of L0).

Geometry and tags only; the material-dependent arrays (band constants, statistics prefactors) are bound by
``graphen_dd.core.sheet_dd.SheetDD``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SheetGraph:
    """Weighted graph of one transport sheet.  Array units: lengths in L0, areas in L0^(d-1)."""

    dim: int                        # dimension of the device (2: polyline sheet, 3: surface sheet)
    X: np.ndarray                   # (N, dim) vertex coordinates [L0]
    verts: np.ndarray               # (N,) int32 global bulk vertex id of each sheet vertex
    edges: np.ndarray               # (E, 2) int32 local vertex pairs (k, l), k < l
    h: np.ndarray                   # (E,) edge length [L0]
    T: np.ndarray                   # (E,) transmissibility sigma/h [L0^(d-3)]: 1/h (2D/1D), cot weight (3D/2D)
    sigma: np.ndarray               # (E,) dual facet measure [L0^(d-2)]: 1 (2D/1D)
    area: np.ndarray                # (N,) dual cell measure |omega_k| [L0^(d-1)]
    normal: np.ndarray              # (N, dim) unit normal, + side = gate side
    mat_v: np.ndarray               # (N,) int16 sheet material id per vertex
    seg_e: np.ndarray               # (E,) int16 segment id per edge
    kind_e: np.ndarray              # (E,) int8 edge kernel: 0 = degenerate SG, 1 = TE/TFE heterojunction
    bverts: np.ndarray              # (Nb,) int32 boundary vertices of Gamma
    bweight: np.ndarray             # (Nb,) contact weight: 1 (2D/1D) or dual boundary length (3D/2D)
    s: np.ndarray | None = None     # (N,) arc length [L0] (2D/1D, post-processing)
    n_global: int = 0               # number of bulk vertices N_Omega (size of g2l)
    g2l: np.ndarray = field(default=None, repr=False)   # (n_global,) int32 local id or -1

    def __post_init__(self) -> None:
        if self.n_global <= 0:
            self.n_global = int(self.verts.max()) + 1 if self.verts.size else 0
        if self.g2l is None:
            self.g2l = np.full(self.n_global, -1, dtype=np.int32)
            self.g2l[self.verts] = np.arange(self.verts.size, dtype=np.int32)

    @property
    def n_vertices(self) -> int:
        return int(self.verts.size)

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])

    @property
    def heterojunction_edges(self) -> np.ndarray:
        """Indices of edges joining two different sheet materials."""
        k, l = self.edges.T
        return np.nonzero(self.mat_v[k] != self.mat_v[l])[0]

    @classmethod
    def from_polyline(cls, X, verts=None, n_global: int = 0, mat_v=None, seg_e=None, up=None) -> "SheetGraph":
        """Build the 2D/1D sheet graph of an ordered polyline.

        X      (N, 2) vertex coordinates ordered along the curve [L0]
        verts  (N,) global bulk vertex ids (default 0..N-1)
        mat_v  (N,) material ids (default 0);  seg_e (N-1,) segment ids (default 0)
        up     reference direction for the normal orientation (default +z, i.e. (0, 1)), one vector or one per
               vertex (N, 2) (closed-around geometries such as a circular sheet): the normal is the tangent rotated
               by 90 degrees and flipped to have a positive component along ``up`` (gate side, TDD 4.1 convention).
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != 2 or X.shape[0] < 2:
            raise ValueError("X must have shape (N >= 2, 2)")
        N = X.shape[0]
        verts = np.arange(N, dtype=np.int32) if verts is None else np.asarray(verts, dtype=np.int32)
        edges = np.stack([np.arange(N - 1), np.arange(1, N)], axis=1).astype(np.int32)
        d = np.diff(X, axis=0)
        h = np.hypot(d[:, 0], d[:, 1])
        if np.any(h <= 0.0):
            raise ValueError("coincident polyline vertices")
        area = np.zeros(N)
        np.add.at(area, edges[:, 0], 0.5 * h)
        np.add.at(area, edges[:, 1], 0.5 * h)
        # vertex tangents: average of adjacent unit edge tangents
        t_e = d / h[:, None]
        t_v = np.zeros((N, 2))
        np.add.at(t_v, edges[:, 0], t_e)
        np.add.at(t_v, edges[:, 1], t_e)
        t_v /= np.linalg.norm(t_v, axis=1)[:, None]
        nrm = np.stack([-t_v[:, 1], t_v[:, 0]], axis=1)          # tangent rotated by +90 degrees
        up = np.array([0.0, 1.0]) if up is None else np.asarray(up, dtype=float)
        flip = (np.sum(nrm * up, axis=-1) if up.ndim == 2 else nrm @ up) < 0.0
        nrm[flip] *= -1.0
        s = np.concatenate([[0.0], np.cumsum(h)])
        return cls(dim=2, X=X, verts=verts, edges=edges, h=h, T=1.0 / h, sigma=np.ones(N - 1), area=area,
                   normal=nrm,
                   mat_v=np.zeros(N, np.int16) if mat_v is None else np.asarray(mat_v, np.int16),
                   seg_e=np.zeros(N - 1, np.int16) if seg_e is None else np.asarray(seg_e, np.int16),
                   kind_e=np.zeros(N - 1, np.int8),
                   bverts=np.array([0, N - 1], np.int32), bweight=np.ones(2), s=s, n_global=n_global)

    @classmethod
    def from_mesh_interface(cls, mesh, name: str = "gamma", mat_v=None, seg_e=None, up=None) -> "SheetGraph":
        """2D/1D sheet graph of a tagged interface curve of a MeshModel (vertices shared with the bulk)."""
        order = mesh.interface_polyline(name)
        return cls.from_polyline(mesh.X[order], verts=order, n_global=mesh.n_vertices, mat_v=mat_v, seg_e=seg_e,
                                 up=up)

    def check(self) -> dict:
        """Quality report (TDD MR-2): negative transmissibilities, measures, conservation of length/area."""
        return {"n_vertices": self.n_vertices, "n_edges": self.n_edges,
                "negative_T_edges": np.nonzero(self.T < 0.0)[0].tolist(),
                "total_area": float(self.area.sum()), "min_h": float(self.h.min()), "max_h": float(self.h.max())}
