"""Transport-sheet graph (TDD 5.11.2): the dimension-agnostic data of Gamma used by the core.

A ``SheetGraph`` is a weighted vertex-edge graph.  2D/1D: Gamma is a polyline, T_kl = 1/h_kl, sigma_kl = 1,
|omega_k| = half-edge sums (everything per unit width).  3D/2D (step 13): Gamma is a triangulated surface with
cotangent transmissibilities and mixed Voronoi areas.  All lengths are scaled (units of L0).

Geometry and tags only; the material-dependent arrays (band constants, statistics prefactors) are bound by
``graphen_dd.core.sheet_dd.SheetDD``.  3D/2D sheets are built by ``from_triangulation`` (step 13).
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
    bweight: np.ndarray             # (Nb,) 1 (2D/1D) or dual boundary length (3D/2D); contacts use line_weights()
    s: np.ndarray | None = None     # (N,) arc length [L0] (2D/1D, post-processing)
    tris: np.ndarray | None = None  # (F, 3) local triangles (3D/2D; footprints, plots)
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
    def from_triangulation(cls, X, tris, verts=None, n_global: int = 0, mat_v=None, up=None,
                           renumber: bool = True) -> "SheetGraph":
        """Build the 3D/2D sheet graph of a triangulated surface (TDD 5.11.1-5.11.2).

        X (N, 3) vertex coordinates, tris (F, 3) local triangles, verts (N,) global bulk ids.  Edges are the unique
        triangle edges with cotangent transmissibilities T_kl = (cot alpha + cot beta)/2 (one term on boundary edges)
        and dual facet lengths sigma_kl = T_kl h_kl; |omega_k| are mixed Voronoi areas; normals are area-weighted and
        oriented along ``up`` (default +z).  Boundary vertices carry the dual boundary length (half of the adjacent
        boundary edges) as line-contact weight.  renumber: RCM order of the surface graph (banded Gamma blocks).
        Negative T_kl (non-Delaunay edges, MR-2) are kept and reported by ``check()``.
        """
        from scipy.sparse.csgraph import reverse_cuthill_mckee

        from graphen_dd.meshmodel import kernels3d as k3

        X = np.asarray(X, float)
        tris = np.asarray(tris, np.int64)
        N = X.shape[0]
        verts = np.arange(N, dtype=np.int32) if verts is None else np.asarray(verts, np.int32)
        mat_v = np.zeros(N, np.int16) if mat_v is None else np.asarray(mat_v, np.int16)
        if renumber:
            import scipy.sparse as sp

            e0, _ = k3.unique_edges(tris)
            A = sp.csr_matrix((np.ones(2 * len(e0)), (np.r_[e0[:, 0], e0[:, 1]], np.r_[e0[:, 1], e0[:, 0]])),
                              shape=(N, N))
            perm = np.asarray(reverse_cuthill_mckee(A, symmetric_mode=True), np.int64)
            inv = np.empty(N, np.int64)
            inv[perm] = np.arange(N)
            X, verts, mat_v, tris = X[perm], verts[perm], mat_v[perm], inv[tris]
            if up is not None and np.ndim(up) == 2:                 # per-vertex reference directions
                up = np.asarray(up, float)[perm]
        edges, tri_edge = k3.unique_edges(tris)
        h = np.linalg.norm(X[edges[:, 1]] - X[edges[:, 0]], axis=1)
        T = k3.cot_weights(X, tris, edges, tri_edge)
        area = k3.mixed_areas(X, tris)
        nrm = k3.vertex_normals(X, tris, np.array([0.0, 0.0, 1.0]) if up is None else up)
        be = k3.boundary_edges(tris)
        bw = np.zeros(N)
        if be.size:
            lb = np.linalg.norm(X[be[:, 1]] - X[be[:, 0]], axis=1)
            np.add.at(bw, be[:, 0], 0.5 * lb)
            np.add.at(bw, be[:, 1], 0.5 * lb)
        bverts = np.unique(be).astype(np.int32)
        E = edges.shape[0]
        return cls(dim=3, X=X, verts=verts, edges=edges.astype(np.int32), h=h, T=T, sigma=T * h, area=area,
                   normal=nrm, mat_v=mat_v, seg_e=np.zeros(E, np.int16), kind_e=np.zeros(E, np.int8),
                   bverts=bverts, bweight=bw[bverts], tris=tris.astype(np.int32), n_global=n_global)

    @classmethod
    def from_mesh_interface(cls, mesh, name: str = "gamma", mat_v=None, seg_e=None, up=None) -> "SheetGraph":
        """Sheet graph of a tagged interface of a MeshModel (vertices shared with the bulk): ordered polyline in 2D,
        triangulated surface in 3D (mat_v then refers to the surface vertices in increasing global id order)."""
        if mesh.dim == 3:
            f = mesh.interface_facets[mesh.interface_id == mesh._id_of("facet_interfaces", name)]
            gv, loc = np.unique(f, return_inverse=True)
            return cls.from_triangulation(mesh.X[gv], loc.reshape(f.shape), verts=gv, n_global=mesh.n_vertices,
                                          mat_v=mat_v, up=up)
        order = mesh.interface_polyline(name)
        return cls.from_polyline(mesh.X[order], verts=order, n_global=mesh.n_vertices, mat_v=mat_v, seg_e=seg_e,
                                 up=up)

    def line_weights(self, vertices) -> np.ndarray:
        """Contact weights of a line contact: 1 per end vertex in 2D/1D; in 3D/2D the dual length along the contact
        line, i.e. half of every sheet edge with both end points in ``vertices`` (sheet-end lines: boundary edges;
        interior lines such as the inner edge of a top-contact footprint: interior edges along the line; edges along
        the side walls do not count)."""
        v = np.asarray(vertices, np.int64)
        if self.dim == 2:
            return np.ones(v.size)
        be = np.asarray(self.edges, np.int64)
        inside = np.zeros(self.n_vertices, bool)
        inside[v] = True
        be = be[inside[be[:, 0]] & inside[be[:, 1]]]
        w = np.zeros(self.n_vertices)
        lb = np.linalg.norm(self.X[be[:, 1]] - self.X[be[:, 0]], axis=1)
        np.add.at(w, be[:, 0], 0.5 * lb)
        np.add.at(w, be[:, 1], 0.5 * lb)
        return w[v]

    def boundary_line(self, side: str, axis: int = 0, tol: float = 1e-9) -> np.ndarray:
        """Boundary vertices at the minimum ('min') or maximum ('max') coordinate along ``axis`` (sheet ends in
        2D/1D: one vertex; contact lines in 3D/2D)."""
        xb = self.X[self.bverts, axis]
        ref = xb.min() if side == "min" else xb.max()
        return self.bverts[np.abs(xb - ref) <= tol * max(1.0, abs(ref))]

    def check(self) -> dict:
        """Quality report (TDD MR-2): negative transmissibilities, measures, conservation of length/area."""
        return {"n_vertices": self.n_vertices, "n_edges": self.n_edges,
                "negative_T_edges": np.nonzero(self.T < -1e-12 * np.abs(self.T).max())[0].tolist(),
                "total_area": float(self.area.sum()), "min_h": float(self.h.min()), "max_h": float(self.h.max())}
