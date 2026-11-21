"""Bulk Poisson operator and electrostatic boundary conditions (TDD 4.2, 5.2, 5.11.7).

Scaled Poisson row (TDD 4.11, core/scaling.py):

    F_psi = K^ psi^ - lam |w^| sigma^ + sum_Robin w_R (psi^ - psi^_m)

* K^: P1 stiffness assembled with the per-cell relative permittivity tensors on the scaled mesh (built once).
* Electrodes (Dirichlet): psi = V + (Phi0 - Phi_m)/e  ->  scaled  psi^_D = V^ + (Phi0 - Phi_m)/kT.
  The pre-replacement residual of an electrode row is its *reaction*: the lumped electrode charge
  Q_i = eps0 U_T L0^(d-2) * r_i  (2D: per unit width, C/m).
* Robin (thin-layer gap, TDD 4.8): F_psi,k += w_k (psi_k - psi_m) with w_k = |w_k| C_gap L0/eps0 (scaled);
  the metal-side charge is w_k (psi_m - psi_k).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from graphen_dd.constants import EPS0, PHI0_EV, Q_E
from graphen_dd.core.scaling import Scaling
from graphen_dd.meshmodel.kernels2d import assemble_stiffness
from graphen_dd.meshmodel.model import MeshModel


@dataclass(frozen=True)
class Electrode:
    """Dirichlet electrode: terminal name, global vertex ids, work function Phi_m [J] (default Phi0)."""

    terminal: str
    vertices: tuple[int, ...]
    work_function: float = PHI0_EV * Q_E

    def psi_scaled(self, V_scaled: float, scaling: Scaling, Phi0: float = PHI0_EV * Q_E) -> float:
        return V_scaled + (Phi0 - self.work_function) / scaling.kT


@dataclass(frozen=True)
class RobinGap:
    """Thin-layer (lumped gap) coupling of vertices to a metal: weights w_k = |w_k| C_gap L0 / eps0 (scaled)."""

    terminal: str
    vertices: tuple[int, ...]
    weights: tuple[float, ...]
    work_function: float = PHI0_EV * Q_E

    @staticmethod
    def weight(dual_measure: np.ndarray, C_gap: float, scaling: Scaling) -> np.ndarray:
        """Scaled weights from the dual measures |w_k| [L0^(d-1)] and C_gap [F/m^2]."""
        return np.asarray(dual_measure) * C_gap * scaling.L0 / EPS0


def stiffness(mesh: MeshModel, eps_cells: np.ndarray) -> sp.csr_array:
    """Scaled P1 stiffness matrix K^: triangles (2D, per unit width) or tetrahedra (3D, unit L0)."""
    if mesh.dim == 3:
        from graphen_dd.meshmodel.kernels3d import assemble_stiffness as assemble3d

        return assemble3d(mesh.X, mesh.cells, eps_cells)
    return assemble_stiffness(mesh.X, mesh.cells, eps_cells)


def charge_scale(scaling: Scaling, dim: int) -> float:
    """Factor converting a scaled Poisson-row reaction into charge [C/m in 2D (per width), C in 3D]."""
    return scaling.poisson_row_scale(dim)
