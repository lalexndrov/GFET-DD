"""Electrostatic field post-processing on 2D P1 meshes (TDD 7.9, 13.2 step 11).

* ``cell_fields``: piecewise-constant E = -grad psi and D = eps0 eps_r E per triangle
* ``local_gate_capacitance``: local gate capacitance per unit Gamma area C(s) from the electrode reactions of a
  linear Laplace problem with Gamma held as a metallic Dirichlet sheet (TDD 3.8 local C_ox extraction)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from graphen_dd.constants import EPS0
from graphen_dd.meshmodel.kernels2d import triangle_gradients


def cell_fields(mesh, psi: np.ndarray, eps_cells: np.ndarray, scaling) -> tuple[np.ndarray, np.ndarray]:
    """(E [V/m], D [C/m^2]) per cell, shape (M, 2), from the scaled potential psi (units of U_T)."""
    _, G = triangle_gradients(mesh.X, mesh.cells)
    grad = np.einsum("mia,mi->ma", G, psi[mesh.cells])                 # [U_T / L0]
    E = -grad * scaling.U_T / scaling.L0
    eps = np.asarray(eps_cells, float)
    D = EPS0 * (np.einsum("mab,mb->ma", eps, E) if eps.ndim == 3 else eps[:, None] * E)
    return E, D


def vertex_average(mesh, cell_values: np.ndarray) -> np.ndarray:
    """Area-weighted average of per-cell values at the vertices (for plotting only)."""
    A, _ = triangle_gradients(mesh.X, mesh.cells)
    v = np.asarray(cell_values, float)
    shape = (mesh.n_vertices,) + v.shape[1:]
    num, den = np.zeros(shape), np.zeros(mesh.n_vertices)
    for j in range(3):
        np.add.at(num, mesh.cells[:, j], A.reshape((-1,) + (1,) * (v.ndim - 1)) * v)
        np.add.at(den, mesh.cells[:, j], A)
    return num / den.reshape((-1,) + (1,) * (v.ndim - 1))


def solve_dirichlet(K: sp.csr_array, fixed: dict[str, tuple[np.ndarray, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Linear Laplace problem K psi = 0 with Dirichlet sets {name: (vertices, value)} (Neumann elsewhere).

    Returns psi and the reaction r = K psi (non-zero on the Dirichlet vertices only)."""
    n = K.shape[0]
    psi = np.zeros(n)
    fx = []
    for v, val in fixed.values():
        v = np.asarray(v, np.int64)
        psi[v] = val
        fx.append(v)
    fx = np.unique(np.concatenate(fx))
    free = np.setdiff1d(np.arange(n), fx)
    Kc = sp.csc_array(K)
    psi[free] = spla.spsolve(Kc[free][:, free], -(Kc[free][:, fx] @ psi[fx]))
    return psi, K @ psi


def local_gate_capacitance(K: sp.csr_array, graph, gate_vertices, others: dict[str, np.ndarray] | None = None,
                           scaling=None) -> np.ndarray:
    """C(s) per unit Gamma area [F/m^2] at every sheet vertex: Gamma at 0, gate at 1 (scaled), other electrodes at 0.

    The reaction of a Gamma vertex is its induced charge (eps0 U_T times the scaled reaction, per unit width); with
    every other electrode grounded only the gate side contributes.  Divided by the dual measure |omega_k| L0 it is
    the local charge density per unit sheet area, consistent with the P1 flux (variationally conservative)."""
    fixed = {"gamma": (graph.verts, 0.0), "gate": (np.asarray(gate_vertices), 1.0)}
    for k, v in (others or {}).items():
        fixed[k] = (np.asarray(v), 0.0)
    _, r = solve_dirichlet(K, fixed)
    return -EPS0 * r[graph.verts] / (graph.area * scaling.L0)
