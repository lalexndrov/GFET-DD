"""Analytic test surfaces for the 3D/2D sheet kernels (TDD 13.2 step 13: T-8 MMS, surface measures, MR-2 checks).

* ``icosphere(R, level)``           subdivided icosahedron projected to the sphere (closed, nearly uniform)
* ``cylinder(R, length, n_theta, n_y)``  structured lateral surface (open at y = 0 and y = length)
* ``rectangle_grid(Lx, Ly, nx, ny)``    planar right-triangle grid (diagonal split)
* ``equilateral_grid(nx, ny, h)``       planar equilateral triangles
* ``surface_operator(graph)``           FV operator (L u)_k = sum_l T_kl (u_k - u_l) of a SheetGraph (Laplace-Beltrami
                                        approximation  -Delta_Gamma u ~ (L u)_k / |omega_k|)
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp


def icosphere(R: float = 1.0, level: int = 0) -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + 5 ** 0.5) / 2.0
    X = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
                  [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    X /= np.linalg.norm(X, axis=1)[:, None]
    for _ in range(level):
        cache = {}
        pts = list(X)

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = 0.5 * (pts[i] + pts[j])
                pts.append(m / np.linalg.norm(m))
                cache[key] = len(pts) - 1
            return cache[key]
        nf = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        X, F = np.array(pts), np.array(nf)
    return R * X, F


def cylinder(R: float, length: float, n_theta: int, n_y: int) -> tuple[np.ndarray, np.ndarray]:
    th = np.linspace(0.0, 2 * math.pi, n_theta + 1)[:-1]
    y = np.linspace(0.0, length, n_y + 1)
    TH, Y = np.meshgrid(th, y, indexing="ij")                    # vertex = i * (n_y + 1) + j
    X = np.stack([R * np.cos(TH).ravel(), Y.ravel(), R * np.sin(TH).ravel()], axis=1)

    def vid(i, j):
        return (i % n_theta) * (n_y + 1) + j
    I, J = np.meshgrid(np.arange(n_theta), np.arange(n_y), indexing="ij")
    I, J = I.ravel(), J.ravel()
    a, b, c, d = vid(I, J), vid(I + 1, J), vid(I + 1, J + 1), vid(I, J + 1)
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return X, F


def rectangle_grid(Lx: float, Ly: float, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.linspace(0, Lx, nx + 1), np.linspace(0, Ly, ny + 1)
    XX, YY = np.meshgrid(x, y, indexing="ij")
    X = np.stack([XX.ravel(), YY.ravel(), np.zeros(XX.size)], axis=1)
    I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    I, J = I.ravel(), J.ravel()

    def vid(i, j):
        return i * (ny + 1) + j
    a, b, c, d = vid(I, J), vid(I + 1, J), vid(I + 1, J + 1), vid(I, J + 1)
    return X, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def equilateral_grid(nx: int, ny: int, h: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    pts, idx = [], {}
    for j in range(ny + 1):
        for i in range(nx + 1):
            idx[(i, j)] = len(pts)
            pts.append([h * (i + 0.5 * (j % 2)), h * j * math.sqrt(3) / 2, 0.0])
    F = []
    for j in range(ny):
        for i in range(nx):
            if j % 2 == 0:
                F += [[idx[i, j], idx[i + 1, j], idx[i, j + 1]], [idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]]]
            else:
                F += [[idx[i, j], idx[i + 1, j + 1], idx[i, j + 1]]]
                F += [[idx[i, j], idx[i + 1, j], idx[i + 1, j + 1]]]
    return np.array(pts), np.array(F)


def surface_operator(graph) -> sp.csr_array:
    """(L u)_k = sum_l T_kl (u_k - u_l) in the local numbering of the SheetGraph."""
    k, l = graph.edges[:, 0], graph.edges[:, 1]
    N = graph.n_vertices
    W = sp.coo_array((np.r_[graph.T, graph.T], (np.r_[k, l], np.r_[l, k])), shape=(N, N)).tocsr()
    return (sp.diags_array(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()
