"""Transport-sheet material: statistics + band alignment (TDD 4.1, 4.5)."""

from __future__ import annotations

from dataclasses import dataclass

from graphen_dd.constants import PHI0_EV, Q_E
from graphen_dd.physics.statistics import SheetStatistics


@dataclass
class SheetMaterial:
    """One sheet material (graphene, SEG, QFSG, ...).

    chi : electron affinity [J], i.e. the distance from the local vacuum level to the electron band reference
          E_c of the DOS (graphene: Dirac point, chi = 4.5 eV; SEG: conduction-band edge).
    The gap E_g = E_c - E_v is taken from the DOS of the statistics.
    """

    name: str
    stats: SheetStatistics
    chi: float

    @property
    def E_g(self) -> float:
        return float(self.stats.dos.E_g)

    def band_constants(self, kT: float, Phi0: float = PHI0_EV * Q_E) -> tuple[float, float]:
        """(c_n, c_p) of TDD 4.1: eta_n = psi - phi_n + c_n, eta_p = phi_p - psi + c_p (scaled by U_T)."""
        return (self.chi - Phi0) / kT, (Phi0 - self.chi - self.E_g) / kT
