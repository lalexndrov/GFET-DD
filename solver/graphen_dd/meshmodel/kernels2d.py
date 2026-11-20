"""2D geometric kernels: P1 triangle gradients and the tensor-permittivity stiffness matrix (TDD 5.2, 7.3).

Scaled units: coordinates in L0, permittivities relative (eps_r), so that the assembled matrix is the scaled
Poisson operator K^ of ``graphen_dd.core.scaling`` (dimensionless in 2D, per unit width).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def triangle_gradients(X: np.ndarray, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed areas (M,) and barycentric gradients (M, 3, 2) of P1 triangles."""
    p0, p1, p2 = X[cells[:, 0]], X[cells[:, 1]], X[cells[:, 2]]
    d1, d2 = p1 - p0, p2 - p0
    area2 = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    G = np.empty((cells.shape[0], 3, 2))
    for i, (j, k) in enumerate(((1, 2), (2, 0), (0, 1))):
        pj, pk = X[cells[:, j]], X[cells[:, k]]
        G[:, i, 0] = (pj[:, 1] - pk[:, 1]) / area2
        G[:, i, 1] = (pk[:, 0] - pj[:, 0]) / area2
    return 0.5 * area2, G


def element_stiffness(X: np.ndarray, cells: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Element matrices K_e = A G eps G^T, shape (M, 3, 3); eps is (M, 2, 2) (or (M,) for isotropic)."""
    A, G = triangle_gradients(X, cells)
    if np.any(A <= 0.0):
        raise ValueError("triangles must be counter-clockwise with positive area")
    eps = np.asarray(eps, dtype=float)
    if eps.ndim == 1:
        eps = eps[:, None, None] * np.eye(2)[None]
    return A[:, None, None] * np.einsum("mia,mab,mjb->mij", G, eps, G)


def assemble_stiffness(X: np.ndarray, cells: np.ndarray, eps: np.ndarray) -> sp.csr_array:
    """Global P1 stiffness matrix (canonical CSR).  Built once per mesh (COO here is not on the Newton path)."""
    Ke = element_stiffness(X, cells, eps)
    r = np.repeat(cells, 3, axis=1).ravel()
    c = np.tile(cells, (1, 3)).ravel()
    N = X.shape[0]
    K = sp.coo_array((Ke.ravel(), (r, c)), shape=(N, N)).tocsr()
    K.sum_duplicates()
    K.sort_indices()
    return K


def lumped_vertex_areas(X: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Dual (lumped) vertex areas, A/3 per incident triangle (for bulk charges)."""
    A, _ = triangle_gradients(X, cells)
    out = np.zeros(X.shape[0])
    for j in range(3):
        np.add.at(out, cells[:, j], A / 3.0)
    return out
