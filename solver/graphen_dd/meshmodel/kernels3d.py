"""3D geometric kernels (TDD 7.3, 5.11.1-5.11.2): P1 tetrahedra and triangulated transport surfaces.

Bulk: tetrahedron volumes, barycentric gradients and the tensor-permittivity stiffness matrix (scaled: lengths in L0,
relative permittivities, so K^ has the unit L0 and the Poisson row scale is eps0 U_T L0, core/scaling.py).

Surface (Gamma as a triangle mesh embedded in 3D, same API in spirit as the 2D polyline measures):

* ``cot_weights``     T_kl = (cot alpha_kl + cot beta_kl)/2 per edge (one term on boundary edges), dual facet
                       length sigma_kl = T_kl h_kl (MR-2: T_kl >= 0 iff the edge is (locally) Delaunay)
* ``mixed_areas``     mixed Voronoi areas (Meyer, Desbrun, Schroeder, Barr, VisMath 2002): Voronoi area in
                       non-obtuse triangles, area/2 to the obtuse vertex and area/4 to the others otherwise; they sum
                       to the surface area
* ``vertex_normals``  area-weighted triangle normals, oriented by a reference direction
* ``delaunay_flip``   intrinsic-free (extrinsic) edge flips of non-Delaunay interior edges for surface meshes before
                       volume meshing (TDD 7.2 pipeline 3D/2D step 2)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


# --- bulk P1 tetrahedra -----------------------------------------------------------------------------------------
def tet_gradients(X: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed volumes (M,) and barycentric gradients (M, 4, 3)."""
    P = X[cells]                                         # (M, 4, 3)
    D = P[:, 1:, :] - P[:, :1, :]                        # (M, 3, 3) rows e1, e2, e3
    det = np.linalg.det(D)
    Dinv = np.linalg.inv(D)                              # columns: gradients of lambda_1..3
    G = np.empty((cells.shape[0], 4, 3))
    G[:, 1:, :] = np.transpose(Dinv, (0, 2, 1))
    G[:, 0, :] = -G[:, 1:, :].sum(axis=1)
    return det / 6.0, G


def element_stiffness(X: np.ndarray, cells: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """K_e = V G eps G^T, shape (M, 4, 4); eps is (M, 3, 3) or (M,)."""
    V, G = tet_gradients(X, cells)
    if np.any(V <= 0.0):
        raise ValueError("tetrahedra must be positively oriented")
    eps = np.asarray(eps, dtype=float)
    if eps.ndim == 1:
        eps = eps[:, None, None] * np.eye(3)[None]
    return V[:, None, None] * np.einsum("mia,mab,mjb->mij", G, eps, G)


def assemble_stiffness(X: np.ndarray, cells: np.ndarray, eps: np.ndarray) -> sp.csr_array:
    Ke = element_stiffness(X, cells, eps)
    r = np.repeat(cells, 4, axis=1).ravel()
    c = np.tile(cells, (1, 4)).ravel()
    N = X.shape[0]
    K = sp.coo_array((Ke.ravel(), (r, c)), shape=(N, N)).tocsr()
    K.sum_duplicates()
    K.sort_indices()
    return K


def lumped_vertex_volumes(X: np.ndarray, cells: np.ndarray) -> np.ndarray:
    V, _ = tet_gradients(X, cells)
    out = np.zeros(X.shape[0])
    for j in range(4):
        np.add.at(out, cells[:, j], V / 4.0)
    return out


# --- surface triangle meshes ----------------------------------------------------------------------------------------
def unique_edges(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(edges (E, 2) with k < l, sorted; tri_edge (F, 3): edge index opposite to local vertex j)."""
    tris = np.asarray(tris, np.int64)
    e = np.concatenate([tris[:, [1, 2]], tris[:, [2, 0]], tris[:, [0, 1]]])       # edge opposite vertex 0, 1, 2
    e = np.sort(e, axis=1)
    edges, inv = np.unique(e, axis=0, return_inverse=True)
    F = tris.shape[0]
    return edges, inv.reshape(3, F).T


def triangle_geometry(X: np.ndarray, tris: np.ndarray):
    """Areas (F,), unnormalised normals (F, 3) and cotangents of the three corner angles (F, 3)."""
    P = X[tris]
    cots = np.empty((tris.shape[0], 3))
    for j in range(3):
        a = P[:, (j + 1) % 3] - P[:, j]
        b = P[:, (j + 2) % 3] - P[:, j]
        cr = np.linalg.norm(np.cross(a, b), axis=1)
        cots[:, j] = np.einsum("ij,ij->i", a, b) / cr
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    return 0.5 * np.linalg.norm(n, axis=1), n, cots


def cot_weights(X: np.ndarray, tris: np.ndarray, edges=None, tri_edge=None) -> np.ndarray:
    """T_kl = sum over adjacent triangles of cot(angle opposite to the edge)/2."""
    if edges is None:
        edges, tri_edge = unique_edges(tris)
    _, _, cots = triangle_geometry(X, tris)
    T = np.zeros(edges.shape[0])
    for j in range(3):
        np.add.at(T, tri_edge[:, j], 0.5 * cots[:, j])
    return T


def mixed_areas(X: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Mixed Voronoi vertex areas (Meyer et al. 2002)."""
    A, _, cots = triangle_geometry(X, tris)
    P = X[tris]
    out = np.zeros(X.shape[0])
    obtuse = cots < 0.0                                   # cot < 0 <=> angle > 90 deg
    any_obt = obtuse.any(axis=1)
    for j in range(3):
        k, l = (j + 1) % 3, (j + 2) % 3
        # Voronoi part of vertex j: (|e_jk|^2 cot(angle at l) + |e_jl|^2 cot(angle at k)) / 8
        ejk2 = np.sum((P[:, k] - P[:, j]) ** 2, axis=1)
        ejl2 = np.sum((P[:, l] - P[:, j]) ** 2, axis=1)
        vor = (ejk2 * cots[:, l] + ejl2 * cots[:, k]) / 8.0
        val = np.where(any_obt, np.where(obtuse[:, j], 0.5 * A, 0.25 * A), vor)
        np.add.at(out, tris[:, j], val)
    return out


def vertex_normals(X: np.ndarray, tris: np.ndarray, up=None) -> np.ndarray:
    """Area-weighted unit vertex normals; flipped to a positive component along ``up`` (one vector or (N, 3))."""
    _, n, _ = triangle_geometry(X, tris)
    if up is not None:
        # orient every triangle before the accumulation: surfaces assembled from independently wound facets (e.g.
        # extruded polylines, whose quads follow the 2D vertex numbering) would otherwise cancel at shared vertices
        upa = np.asarray(up, float)
        ut = upa[tris].mean(axis=1) if upa.ndim == 2 else upa
        n = n * np.where(np.sum(n * ut, axis=-1) < 0, -1.0, 1.0)[:, None]
    out = np.zeros((X.shape[0], 3))
    for j in range(3):
        np.add.at(out, tris[:, j], n)                    # |n| = 2 A: area weighting
    nrm = np.linalg.norm(out, axis=1)
    out[nrm > 0] /= nrm[nrm > 0, None]
    if up is not None:
        up = np.asarray(up, float)
        d = np.sum(out * up, axis=-1) if up.ndim == 2 else out @ up
        out[d < 0] *= -1.0
    return out


def boundary_edges(tris: np.ndarray) -> np.ndarray:
    edges, tri_edge = unique_edges(tris)
    cnt = np.bincount(tri_edge.ravel(), minlength=edges.shape[0])
    return edges[cnt == 1]


def delaunay_flip(X: np.ndarray, tris: np.ndarray, max_sweeps: int = 50) -> tuple[np.ndarray, int]:
    """Flip interior edges with alpha + beta > pi (cot alpha + cot beta < 0) until none is left (extrinsic flips;
    valid for nearly flat neighbourhoods, e.g. before volume meshing).  Returns (new triangles, number of flips)."""
    tris = np.array(tris, np.int64)
    n_flips = 0
    for _ in range(max_sweeps):
        edges, tri_edge = unique_edges(tris)
        _, _, cots = triangle_geometry(X, tris)
        T = np.zeros(edges.shape[0])
        adj = [[] for _ in range(edges.shape[0])]
        for f in range(tris.shape[0]):
            for j in range(3):
                e = tri_edge[f, j]
                T[e] += 0.5 * cots[f, j]
                adj[e].append((f, j))
        bad = [e for e in np.argsort(T) if T[e] < -1e-12 and len(adj[e]) == 2]
        if not bad:
            return tris, n_flips
        touched = set()
        for e in bad:
            (f1, j1), (f2, j2) = adj[e]
            if f1 in touched or f2 in touched:
                continue
            a, b = edges[e]
            c, d = tris[f1, j1], tris[f2, j2]                # vertices opposite to the edge
            t1 = tris[f1]
            # keep the orientation of f1: (c, a, b) cyclic order in f1 -> new (c, a, d) and (c, d, b)
            i = int(np.nonzero(t1 == c)[0][0])
            nxt = t1[(i + 1) % 3]
            p, q = (a, b) if nxt == a else (b, a)
            tris[f1] = [c, p, d]
            tris[f2] = [c, d, q]
            touched.update((f1, f2))
            n_flips += 1
    return tris, n_flips
