"""Orientation field and rotated permittivity tensors per cell (TDD 4.2, 7.3 OrientationField, PS 3.4).

eps(x) = eps_inplane (I - m m^T) + eps_normal m m^T, with m the unit layer normal of the cell:

* isotropic              : scalar eps (m irrelevant)
* fixed                  : m = crystal axis of the material (2D: the (x, z) components of the 3D axis)
* follow_offset_surface  : m = normal of the transport sheet at the nearest Gamma vertex (TDD 7.3 fallback
                           "nearest-Gamma-normal interpolation"; the analytic offset-surface normal of curved
                           templates is added in step 11)
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from graphen_dd.meshmodel.model import MeshModel
from graphen_dd.physics.materials import Dielectric, dielectric


def uniaxial_tensor(eps_normal: float, eps_inplane: float, m: np.ndarray) -> np.ndarray:
    """(M, d, d) tensors for unit normals m (M, d)."""
    m = np.asarray(m, dtype=float)
    d = m.shape[1]
    mm = np.einsum("ma,mb->mab", m, m)
    return eps_inplane * (np.eye(d)[None] - mm) + eps_normal * mm


def cell_permittivity(mesh: MeshModel, dielectrics: dict[str, Dielectric] | None = None,
                      sheet_X: np.ndarray | None = None, sheet_normal: np.ndarray | None = None) -> np.ndarray:
    """Relative permittivity tensor of every cell, shape (M, dim, dim).

    dielectrics: optional per-material overrides (default: materials.yaml).  sheet_X / sheet_normal are the
    Gamma vertex coordinates and normals used by 'follow_offset_surface' (planar +z if not given).
    """
    d = mesh.dim
    mats = mesh.cell_materials()
    cen = mesh.X[mesh.cells].mean(axis=1)
    eps = np.zeros((mesh.n_cells, d, d))
    tree = cKDTree(sheet_X) if sheet_X is not None else None
    for name in np.unique(mats):
        sel = mats == name
        die = (dielectrics or {}).get(name) or dielectric(name)
        n = int(sel.sum())
        if die.isotropic or die.orientation == "isotropic":
            if not die.isotropic:
                raise ValueError(f"anisotropic material '{name}' needs an orientation")
            eps[sel] = die.eps_normal * np.eye(d)
            continue
        if die.orientation == "fixed":
            ax = np.asarray(die.axis, dtype=float)
            ax2 = ax[[0, 2]] if d == 2 else ax
            m = np.tile(ax2 / np.linalg.norm(ax2), (n, 1))
        elif die.orientation == "follow_offset_surface":
            if tree is None:
                m = np.tile(np.eye(d)[-1], (n, 1))
            else:
                _, idx = tree.query(cen[sel])
                m = sheet_normal[idx]
        else:
            raise ValueError(f"unknown orientation '{die.orientation}'")
        eps[sel] = uniaxial_tensor(die.eps_normal, die.eps_inplane, m)
    return eps
