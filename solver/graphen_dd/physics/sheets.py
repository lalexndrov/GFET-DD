"""Charge sheets: fixed charge, polarization charge, discrete traps, amphoteric D_it, TOS band (TDD 4.2, 4.5).

A charge sheet lives on a set of bulk vertices (Gamma itself or an offset interface such as Gamma_TOS) with dual
measures |w| and contributes  F_psi,i -= lam |w_i| sigma_i  to the Poisson rows.  Occupied-state charges depend on
one reference variable per vertex,

    x = (E_ref - E_F) / kT = a - psi^ + phi^_F          (all scaled by U_T),

where E_F = -e phi_F is the quasi-Fermi level of the projected Gamma vertex ('p' default, or 'n') and E_ref the
energy origin of the state distribution:
    * 'midgap' of the local sheet material (D_it, discrete traps on Gamma):  a = c_p + E_g/(2kT)  for phi_p,
      a = -c_n - E_g/(2kT) for phi_n  (c_n, c_p of SheetMaterial.band_constants);
    * 'vacuum' depth D below the local vacuum level E_vac = Phi0 - e psi (TOS, adsorbates):  a = (Phi0 - D)/kT.

A ``LevelDistribution`` is a set of energy nodes eps_j (relative to E_ref) with densities w_j, a charge type
(acceptor -1 / donor +1) and a degeneracy g_j:
    acceptor:  sigma_j = -w_j / (1 + g_j exp(eps_j/kT + x))       (TDD: -e N / (1 + g exp((E_t - E_F)/kT)))
    donor:     sigma_j = +w_j / (1 + g_j exp(-eps_j/kT - x))
Continuous distributions are integrated with composite Gauss-Legendre panels (width <= kT/4 at 300 K).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import expit

from graphen_dd.constants import K_B, PHI0_EV, Q_E

EV = Q_E
CM2 = 1e4


@dataclass
class LevelDistribution:
    """Energy nodes eps [J] relative to E_ref, densities w [m^-2], kind (-1 acceptor, +1 donor), degeneracy g."""

    eps: np.ndarray
    w: np.ndarray
    kind: np.ndarray
    g: np.ndarray
    label: str = ""

    def __post_init__(self):
        self.eps = np.atleast_1d(np.asarray(self.eps, float))
        n = self.eps.size
        self.w = np.broadcast_to(np.asarray(self.w, float), (n,)).copy()
        self.kind = np.broadcast_to(np.asarray(self.kind, float), (n,)).copy()
        self.g = np.broadcast_to(np.asarray(self.g, float), (n,)).copy()

    def __add__(self, other: "LevelDistribution") -> "LevelDistribution":
        return LevelDistribution(np.concatenate([self.eps, other.eps]), np.concatenate([self.w, other.w]),
                                 np.concatenate([self.kind, other.kind]), np.concatenate([self.g, other.g]),
                                 f"{self.label}+{other.label}")

    @property
    def total(self) -> float:
        return float(self.w.sum())

    def charge(self, x: np.ndarray, kT: float, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
        """(sigma, d sigma / dx) [m^-2, units of e] at reference variables x (any shape)."""
        x = np.asarray(x, float)
        flat = x.ravel()
        s = np.empty_like(flat)
        ds = np.empty_like(flat)
        e = self.eps / kT
        lng = np.log(self.g)
        acc = self.kind < 0
        for i in range(0, flat.size, chunk):
            xx = flat[i:i + chunk, None]
            # acceptor: f = 1/(1 + exp(z)), z = e + x + ln g ; donor: 1/(1 + exp(z')), z' = -e - x + ln g
            z = np.where(acc, e + xx + lng, -e - xx + lng)
            f = expit(-z)                                       # 1/(1+e^z), accurate in both tails
            df = -f * (1.0 - f)                                 # d f / d z
            sgn = np.where(acc, -1.0, 1.0)                      # charge sign
            dz = np.where(acc, 1.0, -1.0)                       # d z / dx
            s[i:i + chunk] = (sgn * self.w * f).sum(axis=1)
            ds[i:i + chunk] = (sgn * self.w * df * dz).sum(axis=1)
        return s.reshape(x.shape), ds.reshape(x.shape)

    # --- constructors -----------------------------------------------------------------------------------------
    @classmethod
    def discrete(cls, N_cm2: float, E_t: float, kind: str = "acceptor", g: float = 1.0) -> "LevelDistribution":
        """Single level E_t [J] relative to E_ref with density N [cm^-2]."""
        return cls(np.array([E_t]), N_cm2 * CM2, -1 if kind == "acceptor" else 1, g, f"{kind} {N_cm2:.2e} cm^-2")

    @classmethod
    def continuous(cls, density, E0: float, E1: float, kind, panel: float = 0.25 * K_B * 300.0,
                   order: int = 4, label: str = "") -> "LevelDistribution":
        """Integrate density(E) [m^-2 J^-1] on [E0, E1] (J, relative to E_ref); kind: str or callable(E) -> +-1."""
        n_pan = max(1, int(np.ceil((E1 - E0) / panel)))
        xg, wg = np.polynomial.legendre.leggauss(order)
        edges = np.linspace(E0, E1, n_pan + 1)
        a, b = edges[:-1, None], edges[1:, None]
        E = (0.5 * (b - a) * xg + 0.5 * (a + b)).ravel()
        W = (0.5 * (b - a) * wg).ravel() * np.asarray(density(E), float)
        k = kind(E) if callable(kind) else np.full(E.size, -1.0 if kind == "acceptor" else 1.0)
        keep = W > 0
        return cls(E[keep], W[keep], np.asarray(k, float)[keep], 1.0, label)

    @classmethod
    def gaussian(cls, N_cm2: float, center: float, width: float, kind: str = "acceptor",
                 n_sigma: float = 6.0) -> "LevelDistribution":
        """Gaussian band (center, standard deviation width [J]) with total density N [cm^-2] (TOS, TDD 4.5)."""
        N = N_cm2 * CM2
        dens = lambda E: N / (np.sqrt(2 * np.pi) * width) * np.exp(-0.5 * ((E - center) / width) ** 2)
        d = cls.continuous(dens, center - n_sigma * width, center + n_sigma * width, kind,
                           label=f"gaussian {kind} {N_cm2:.2e} cm^-2")
        d.w *= N / d.w.sum()                    # exact total despite the truncated tails
        return d

    @classmethod
    def amphoteric_dit(cls, E_g: float, shape: str = "uniform", n_tr_cm2: float | None = None,
                       D_it: float | None = None, E_cnl: float = 0.0, width: float = 0.1 * EV,
                       E_tail: float = 0.05 * EV, table=None) -> "LevelDistribution":
        """Amphoteric D_it over the gap [-E_g/2, E_g/2] (relative to midgap): acceptor-like above E_CNL, donor-like
        below (TDD 4.5).  Shapes: 'uniform' (D_it = n_tr/E_g), 'gaussian_midgap' (center E_CNL, std width),
        'band_tails' (exponential from both edges, decay E_tail), 'table' ((E [J] rel. midgap, D [m^-2 J^-1]) arrays).
        Give either the total n_tr [cm^-2] or the peak/uniform D_it [eV^-1 cm^-2]."""
        lo, hi = -0.5 * E_g, 0.5 * E_g
        if shape == "uniform":
            base = lambda E: np.ones_like(E)
        elif shape == "gaussian_midgap":
            base = lambda E: np.exp(-0.5 * ((E - E_cnl) / width) ** 2)
        elif shape == "band_tails":
            base = lambda E: np.exp(-(hi - E) / E_tail) + np.exp(-(E - lo) / E_tail)
        elif shape == "table":
            Et, Dt = (np.asarray(a, float) for a in table)
            base = lambda E: np.interp(E, Et, Dt, left=0.0, right=0.0)
        else:
            raise ValueError(shape)
        kind = lambda E: np.where(E >= E_cnl, -1.0, 1.0)
        d = cls.continuous(base, lo, hi, kind, label=f"D_it {shape}")
        if n_tr_cm2 is not None:
            d.w *= n_tr_cm2 * CM2 / d.w.sum()
        elif D_it is not None:
            peak = float(np.max(base(np.linspace(lo, hi, 2001))))
            d.w *= D_it * CM2 / EV / peak
        else:
            raise ValueError("give n_tr_cm2 or D_it")
        return d


@dataclass
class ChargeSheet:
    """Sheet charge on bulk vertices ``vertices`` (global ids) with scaled dual measures ``weights``.

    Either fixed (sigma_fixed [C/m^2], scalar or per vertex) or occupancy-dependent (distribution + per-vertex
    constant a + projection ``proj`` onto local Gamma vertex ids whose quasi-Fermi potential ``fermi`` is used).
    """

    name: str
    vertices: np.ndarray
    weights: np.ndarray
    proj: np.ndarray | None = None
    a: np.ndarray | None = None
    fermi: str = "p"
    distribution: LevelDistribution | None = None
    sigma_fixed: np.ndarray | float = 0.0
    frozen: np.ndarray | None = None              # v1: occupancy charge frozen at a reference solution [scaled]
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, np.int64)
        self.weights = np.asarray(self.weights, float)
        if self.proj is not None:
            self.proj = np.asarray(self.proj, np.int64)

    @property
    def dynamic(self) -> bool:
        return self.distribution is not None and self.frozen is None

    def evaluate(self, psi_v: np.ndarray, phi_ref: np.ndarray | None, scaling) -> tuple[np.ndarray, np.ndarray]:
        """(sigma^, d sigma^/dx) on the sheet vertices in units of e N0; d/dpsi = -d/dx, d/dphi_F = +d/dx."""
        sig = np.broadcast_to(np.asarray(self.sigma_fixed, float) / scaling.sigma0, self.vertices.shape).copy()
        ds = np.zeros(self.vertices.size)
        if self.distribution is not None:
            if self.frozen is not None:
                sig += self.frozen
            else:
                x = self.a - psi_v + phi_ref
                s, d = self.distribution.charge(x, scaling.kT)
                sig += s / scaling.N0
                ds = d / scaling.N0
        return sig, ds

    def freeze(self, psi: np.ndarray, phin: np.ndarray, phip: np.ndarray, scaling) -> "ChargeSheet":
        """v1 variant: occupancy charge of the current solution, held fixed afterwards (TDD 4.5)."""
        phi = (phip if self.fermi == "p" else phin)[self.proj]
        s, _ = self.distribution.charge(self.a - psi[self.vertices] + phi, scaling.kT)
        out = ChargeSheet(self.name + " (frozen)", self.vertices, self.weights, self.proj, self.a, self.fermi,
                          self.distribution, self.sigma_fixed, s / scaling.N0, dict(self.meta))
        return out

    def total_charge(self, psi_v, phi_ref, scaling) -> float:
        """Integrated sheet charge [C/m in 2D/1D]."""
        sig, _ = self.evaluate(psi_v, phi_ref, scaling)
        return float(np.sum(self.weights * sig)) * scaling.sigma0 * scaling.L0


# --- builders ----------------------------------------------------------------------------------------------------
def _gamma_measure(sheet, mask):
    g = sheet.graph
    loc = np.arange(g.n_vertices) if mask is None else np.nonzero(np.asarray(mask))[0]
    return loc, g.verts[loc].astype(np.int64), g.area[loc]


def fixed_on_gamma(sheet, sigma_C_m2, name: str = "fixed", mask=None) -> ChargeSheet:
    """Fixed sheet charge [C/m^2] on Gamma (oxide charge, SiC polarization sigma_pol, ...)."""
    loc, gv, w = _gamma_measure(sheet, mask)
    return ChargeSheet(name, gv, w, proj=loc, sigma_fixed=sigma_C_m2)


def states_on_gamma(sheet, distribution: LevelDistribution, name: str = "traps", reference: str = "midgap",
                    fermi: str = "p", depth: float | None = None, mask=None, Phi0: float = PHI0_EV * Q_E) -> ChargeSheet:
    """Occupancy-dependent states on Gamma: reference 'midgap' (D_it, discrete traps) or 'vacuum' (depth [J] below
    the local vacuum level, e.g. TOS in direct contact)."""
    loc, gv, w = _gamma_measure(sheet, mask)
    kT = sheet.scaling.kT
    if reference == "midgap":
        Eg = np.array([sheet.materials[m].E_g for m in sheet.graph.mat_v[loc]])
        a = (sheet.c_p[loc] + 0.5 * Eg / kT) if fermi == "p" else (-sheet.c_n[loc] - 0.5 * Eg / kT)
    elif reference == "vacuum":
        a = np.full(loc.size, (Phi0 - depth) / kT)
    else:
        raise ValueError(reference)
    return ChargeSheet(name, gv, w, proj=loc, a=a, fermi=fermi, distribution=distribution)


def offset_interface(mesh, interface: str, sheet, distribution: LevelDistribution | None = None, depth: float = 0.0,
                     sigma_C_m2: float = 0.0, fermi: str = "p", name: str | None = None,
                     Phi0: float = PHI0_EV * Q_E) -> ChargeSheet:
    """Charge sheet on a mesh interface off Gamma (e.g. 'gamma_TOS'): dual measures from the interface facets,
    projection onto the nearest Gamma vertex (normal projection for a polyline), states referenced to the local
    vacuum level (depth [J])."""
    from scipy.spatial import cKDTree

    f = mesh.interface_facets[mesh.interface_id == mesh._id_of("facet_interfaces", interface)]
    vv, inv = np.unique(f.ravel(), return_inverse=True)
    if mesh.dim == 3:                                    # mixed Voronoi areas of the interface triangles
        from graphen_dd.meshmodel.kernels3d import mixed_areas

        w = mixed_areas(mesh.X[vv], inv.reshape(f.shape))
    else:
        L = np.linalg.norm(mesh.X[f[:, 1]] - mesh.X[f[:, 0]], axis=1)
        w = np.bincount(inv, np.repeat(0.5 * L, 2), vv.size)
    g = sheet.graph
    _, proj = cKDTree(g.X).query(mesh.X[vv])
    a = np.full(vv.size, (Phi0 - depth) / sheet.scaling.kT) if distribution is not None else None
    return ChargeSheet(name or interface, vv, w, proj=proj, a=a, fermi=fermi, distribution=distribution,
                       sigma_fixed=sigma_C_m2, meta={"interface": interface})
