"""Non-dimensionalisation of the coupled Poisson / sheet drift-diffusion system (TDD 4.11).

Scaled variables (hats) are defined by

    x = L0 x^,  psi = U_T psi^,  phi = U_T phi^,  n = N0 n^,  mu = mu0 mu^,  sigma = e N0 sigma^.

Residual rows are scaled so that the dimension of the device (2D/1D or 3D/2D) does not appear
in the scaled equations:

* Poisson row (scale  eps0 U_T L0^(d-2)):        K^ psi^ - lam |omega^| sigma^ = 0,
  with the scaled Poisson coefficient lam = e N0 L0 / (eps0 U_T).
  K^ is the P1 stiffness assembled with relative permittivities on the scaled mesh.
* Continuity rows (scale I0 / L0^(3-d)):          sum_l F^_kl - |omega^| R^ - ... = 0,
  edge flux F^_kl = T^_kl mu^_kl [n^_l B(d) - n^_k B(-d)],
  with I0 = e mu0 N0 U_T  [A]   (3D/2D: flux through a dual facet), and
       J0 = I0 / L0        [A/m] (2D/1D: current per unit width).

Derived scales of secondary quantities follow from these two choices (see properties).
"""

from __future__ import annotations

from dataclasses import dataclass

from graphen_dd.constants import EPS0, K_B, Q_E, T_DEFAULT


@dataclass(frozen=True)
class Scaling:
    """Scale factors of the dimensionless system.  All attributes are SI.

    Attributes
    ----------
    T   : lattice temperature [K] (global, isothermal solver)
    L0  : length scale [m] (default 1 nm)
    N0  : sheet-density scale [m^-2] (default 1e12 cm^-2 = 1e16 m^-2)
    mu0 : mobility scale [m^2/(V s)] (default 1000 cm^2/(V s))
    """

    T: float = T_DEFAULT
    L0: float = 1.0e-9
    N0: float = 1.0e16
    mu0: float = 0.1  # ASSUMPTION: mu0 = 1000 cm^2/(V s) (TDD 4.11 leaves mu0 unspecified)

    # --- primary scales ---------------------------------------------------------------
    @property
    def U_T(self) -> float:
        """Thermal voltage = potential scale [V]."""
        return K_B * self.T / Q_E

    @property
    def kT(self) -> float:
        """Thermal energy [J]."""
        return K_B * self.T

    @property
    def lam(self) -> float:
        """Scaled Poisson coefficient lam = e N0 L0 / (eps0 U_T) [-]."""
        return Q_E * self.N0 * self.L0 / (EPS0 * self.U_T)

    @property
    def I0(self) -> float:
        """Current scale of a 3D/2D edge flux, e mu0 N0 U_T [A]."""
        return Q_E * self.mu0 * self.N0 * self.U_T

    @property
    def J0(self) -> float:
        """Sheet-current scale of a 2D/1D edge flux (per unit width), I0 / L0 [A/m]."""
        return self.I0 / self.L0

    def flux_scale(self, dim: int) -> float:
        """Scale of an edge flux / continuity-row residual: J0 [A/m] for dim = 2, I0 [A] for dim = 3."""
        if dim == 2:
            return self.J0
        if dim == 3:
            return self.I0
        raise ValueError("dim must be 2 or 3")

    def poisson_row_scale(self, dim: int) -> float:
        """Scale of a Poisson-row residual: eps0 U_T L0^(dim-2) [C/m for dim = 2, C for dim = 3]."""
        return EPS0 * self.U_T * self.L0 ** (dim - 2)

    # --- derived scales -----------------------------------------------------------------
    @property
    def sigma0(self) -> float:
        """Sheet-charge scale e N0 [C/m^2]."""
        return Q_E * self.N0

    @property
    def C0(self) -> float:
        """Capacitance-per-area scale of sheet quantities, e N0 / U_T [F/m^2] (C_q^ = C_q / C0)."""
        return Q_E * self.N0 / self.U_T

    @property
    def R0(self) -> float:
        """Sheet recombination-rate scale mu0 N0 U_T / L0^2 [m^-2 s^-1]."""
        return self.mu0 * self.N0 * self.U_T / self.L0 ** 2

    @property
    def t0(self) -> float:
        """Time scale L0^2 / (mu0 U_T) [s] (e.g. tau_r^ = tau_r / t0)."""
        return self.L0 ** 2 / (self.mu0 * self.U_T)

    @property
    def g_area0(self) -> float:
        """Distributed contact conductance-per-area scale J0 / (L0 U_T) [S/m^2]."""
        return self.J0 / (self.L0 * self.U_T)

    @property
    def g_line0(self) -> float:
        """Line-contact conductance-per-width scale J0 / U_T [S/m]."""
        return self.J0 / self.U_T

    def summary(self) -> dict[str, float]:
        """All scale factors as a flat dict (SI), for provenance and dofmap.json."""
        return {
            "T_K": self.T, "L0_m": self.L0, "N0_m-2": self.N0, "mu0_m2/Vs": self.mu0,
            "U_T_V": self.U_T, "lam": self.lam, "I0_A": self.I0, "J0_A/m": self.J0,
            "sigma0_C/m2": self.sigma0, "C0_F/m2": self.C0, "R0_m-2s-1": self.R0, "t0_s": self.t0,
            "g_area0_S/m2": self.g_area0, "g_line0_S/m": self.g_line0,
        }
