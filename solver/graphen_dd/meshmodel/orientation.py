"""Orientation field and rotated permittivity tensors per cell (TDD 4.2, 7.3 OrientationField, PS 3.4).

eps(x) = eps_inplane (I - m m^T) + eps_normal m m^T, with m the unit layer normal of the cell:

* isotropic              : scalar eps (m irrelevant)
* fixed                  : m = crystal axis of the material (2D: the (x, z) components of the 3D axis)
* follow_offset_surface  : m = analytic layer normal of the cell exported by the mesh (``MeshModel.cell_normal``:
                           offset-surface normal of the conformal shell, radial direction of polar meshes); fallback
                           without an exported field: normal of the nearest Gamma vertex (TDD 7.3 nearest-Gamma-normal
                           interpolation)
* follow_membrane        : like follow_offset_surface (D3 membrane mode: the substrate axes follow the bend; the
                           exported field is the normal of the mapped layer rows); planar +z without an exported field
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
    Gamma vertex coordinates and normals of the 'follow_offset_surface' fallback for meshes without an exported
    layer-normal field (planar +z if not given).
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
        elif die.orientation in ("follow_offset_surface", "follow_membrane"):
            if mesh.cell_normal is not None:
                m = mesh.cell_normal[sel]
            elif tree is None or die.orientation == "follow_membrane":
                m = np.tile(np.eye(d)[-1], (n, 1))
            else:
                _, idx = tree.query(cen[sel])
                m = sheet_normal[idx]
        else:
            raise ValueError(f"unknown orientation '{die.orientation}'")
        eps[sel] = uniaxial_tensor(die.eps_normal, die.eps_inplane, m)
    return eps
