"""Curved transport sheets for the built-in meshes (TDD 3.8, 7.1 curved-sheet construction, 13.1 item 5, PS 3.4).

Profiles z_Gamma(x) (lengths in L0) with exact derivatives:

* ``Flat``                       z = 0
* ``Sin2Bend(A, L_bend, x0)``    z = A sin^2(pi (x - x0)/L_bend) on [x0, x0 + L_bend] (one bump), 0 elsewhere
* ``ArcTrain(R, theta0, n_hills, x0)``  tangent-continuous chain of circular arcs of radius R and half-angle theta0:
  half valley, hill, valley, ..., hill, half valley (constant |curvature| 1/R on every arc; flat outside)
* ``ProfileSum(*profiles)``      sum of non-overlapping bends

The curved mesh is the planar layered mesh (``builtin.layered_mesh_2d``) in logical coordinates (xi, zeta) mapped by

    shell  (z_lo <= zeta <= z_hi):  P = Gamma(xi) + zeta n(xi)          (exact offset rows, n the unit normal)
    above  (zeta > z_hi):           P = (xi, zeta) + w(zeta) [Gamma(xi) + z_hi n(xi) - (xi, z_hi)], w: 1 -> 0 at top
    below  (zeta < z_lo):           likewise with z_lo, w: 1 -> 0 at the bottom

so that every conformal layer of the gate stack is a set of exact offset rows of Gamma, the box top and bottom stay
flat, and cell connectivity, regions, boundary and interface tags are those of the planar mesh (overrides and x-ranges
are given in logical coordinates).  The layer-normal field m(x) per cell (MR-10) is the analytic offset-surface
normal n(xi_c) in the shell and the normal of the mapped row through the cell centroid elsewhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from graphen_dd.meshmodel.builtin import BOUNDARY_IDS, GAMMA_ID, Layer, RegionOverride, layered_mesh_2d
from graphen_dd.meshmodel.model import MeshModel

_XG8, _WG8 = np.polynomial.legendre.leggauss(8)


# --- profiles -------------------------------------------------------------------------------------------------------
class Profile:
    """Base class: z(x), z'(x), z''(x) (vectorized), breakpoints (where z'' may jump), support (x range)."""

    def z(self, x):
        raise NotImplementedError

    def dz(self, x):
        raise NotImplementedError

    def d2z(self, x):
        raise NotImplementedError

    @property
    def breakpoints(self) -> tuple[float, ...]:
        return ()

    # --- derived geometry ------------------------------------------------------------------------------------------
    def point(self, x):
        x = np.asarray(x, float)
        return np.stack([x, self.z(x)], axis=-1)

    def normal(self, x):
        """Unit normal (-z', 1)/sqrt(1 + z'^2) (pointing to +z, gate side)."""
        d = self.dz(np.asarray(x, float))
        s = np.sqrt(1.0 + d * d)
        return np.stack([-d / s, 1.0 / s], axis=-1)

    def offset(self, x, d):
        """Exact offset point at distance d along the normal: x - d z'/sqrt(1+z'^2), z + d/sqrt(1+z'^2)."""
        return self.point(x) + np.asarray(d, float)[..., None] * self.normal(x)

    def curvature(self, x):
        """Signed curvature z''/(1 + z'^2)^(3/2) (negative on a hill)."""
        d = self.dz(np.asarray(x, float))
        return self.d2z(x) / (1.0 + d * d) ** 1.5

    def _panels(self, a: float, b: float, h: float = 0.5) -> np.ndarray:
        pts = [a, b] + [p for p in self.breakpoints if a < p < b]
        pts = np.unique(pts)
        out = [pts[0]]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            n = max(1, int(math.ceil((p1 - p0) / h)))
            out += list(np.linspace(p0, p1, n + 1)[1:])
        return np.asarray(out)

    def arc_length(self, x, a: float | None = None) -> np.ndarray:
        """Arc length s(x) = int_a^x sqrt(1 + z'^2) dx (a = min(x)) with 8-point Gauss-Legendre per 0.5-L0 panel
        (panel edges at the breakpoints, so the integrand is smooth on every panel)."""
        x = np.atleast_1d(np.asarray(x, float))
        a = float(x.min()) if a is None else float(a)
        P = self._panels(a, float(x.max()))
        mid, half = 0.5 * (P[1:] + P[:-1]), 0.5 * (P[1:] - P[:-1])
        q = mid[:, None] + half[:, None] * _XG8[None, :]
        seg = np.sum(_WG8[None, :] * np.sqrt(1.0 + self.dz(q) ** 2), axis=1) * half
        S = np.concatenate([[0.0], np.cumsum(seg)])
        j = np.clip(np.searchsorted(P, x, side="right") - 1, 0, P.size - 2)
        m2, h2 = 0.5 * (x + P[j]), 0.5 * (x - P[j])
        q2 = m2[:, None] + h2[:, None] * _XG8[None, :]
        return S[j] + np.sum(_WG8[None, :] * np.sqrt(1.0 + self.dz(q2) ** 2), axis=1) * h2

    def x_of_arc_length(self, s, a: float, tol: float = 1e-13) -> np.ndarray:
        """Inverse of arc_length(., a) by Newton iterations (ds/dx = sqrt(1 + z'^2) >= 1)."""
        s = np.asarray(s, float)
        x = a + s.copy()
        for _ in range(60):
            r = self.arc_length(np.concatenate([[a], x]), a)[1:] - s
            x = x - r / np.sqrt(1.0 + self.dz(x) ** 2)
            if np.max(np.abs(r)) < tol * max(1.0, float(np.max(np.abs(s)))):
                break
        return x

    def geometry_report(self, a: float, b: float, n: int = 20001) -> dict:
        """Exact minimum radius of curvature and maximum slope on [a, b] (dense sampling + bounded refinement)."""
        from scipy.optimize import minimize_scalar

        xs = np.unique(np.concatenate([np.linspace(a, b, n), [p for p in self.breakpoints if a <= p <= b]]))
        k = np.abs(self.curvature(xs))
        i = int(np.argmax(k))
        lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, xs.size - 1)]
        kmax = float(k[i])
        if hi > lo:
            r = minimize_scalar(lambda t: -abs(float(self.curvature(np.array([t]))[0])), bounds=(lo, hi),
                                method="bounded", options={"xatol": 1e-10})
            kmax = max(kmax, -float(r.fun))
        sl = np.abs(self.dz(xs))
        return {"R_min": (1.0 / kmax) if kmax > 0 else math.inf, "x_R_min": float(xs[i]),
                "max_slope": float(sl.max()), "max_angle_deg": float(np.degrees(np.arctan(sl.max())))}


@dataclass(frozen=True)
class Flat(Profile):
    def z(self, x):
        return np.zeros_like(np.asarray(x, float))

    def dz(self, x):
        return np.zeros_like(np.asarray(x, float))

    def d2z(self, x):
        return np.zeros_like(np.asarray(x, float))


@dataclass(frozen=True)
class Sin2Bend(Profile):
    """One bump z = A sin^2(pi (x - x0)/L_bend) on [x0, x0 + L_bend] (A < 0: a dip)."""

    A: float
    L_bend: float
    x0: float

    def _arg(self, x):
        x = np.asarray(x, float)
        inside = (x > self.x0) & (x < self.x0 + self.L_bend)
        return inside, 2.0 * math.pi * (x - self.x0) / self.L_bend

    def z(self, x):
        m, t = self._arg(x)
        return np.where(m, 0.5 * self.A * (1.0 - np.cos(t)), 0.0)

    def dz(self, x):
        m, t = self._arg(x)
        return np.where(m, math.pi * self.A / self.L_bend * np.sin(t), 0.0)

    def d2z(self, x):
        m, t = self._arg(x)
        return np.where(m, 2.0 * math.pi ** 2 * self.A / self.L_bend ** 2 * np.cos(t), 0.0)

    @property
    def breakpoints(self):
        return (self.x0, self.x0 + self.L_bend)


class ArcTrain(Profile):
    """Tangent-continuous circular arcs of radius R, half-angle theta0 [rad]: half valley, (hill, valley) x n_hills
    with the last valley halved; starts flat at x0.  Amplitude 2 R (1 - cos theta0), total width 2 n_hills * 2 R sin
    theta0."""

    def __init__(self, R: float, theta0: float, n_hills: int, x0: float):
        if not 0.0 < theta0 < 0.5 * math.pi:
            raise ValueError("theta0 must be in (0, pi/2)")
        self.R, self.theta0, self.n_hills, self.x0 = float(R), float(theta0), int(n_hills), float(x0)
        w = R * math.sin(theta0)
        c = R * math.cos(theta0)
        arcs = []                                  # (xa, xb, xc, zc, s)  z = zc + s sqrt(R^2 - (x - xc)^2)
        xa, za = x0, 0.0
        arcs.append((xa, xa + w, xa, R, -1.0))      # half valley (bottom at x0)
        xa, za = xa + w, R - c
        for i in range(self.n_hills):
            arcs.append((xa, xa + 2 * w, xa + w, za - c, 1.0))       # hill
            xa += 2 * w
            if i < self.n_hills - 1:
                arcs.append((xa, xa + 2 * w, xa + w, za + c, -1.0))  # valley
                xa += 2 * w
        arcs.append((xa, xa + w, xa + w, za + c, -1.0))             # half valley (bottom at its end)
        self.arcs = arcs
        self.x1 = xa + w
        self.hills = [a[2] for a in arcs if a[4] > 0]
        self.valleys = [a[2] for a in arcs[1:-1] if a[4] < 0]

    def __repr__(self):
        return (f"ArcTrain(R={self.R:g}, theta0={math.degrees(self.theta0):g} deg, n_hills={self.n_hills}, "
                f"x0={self.x0:g})")

    def _eval(self, x, order):
        x = np.asarray(x, float)
        out = np.zeros_like(x)
        R2 = self.R ** 2
        for xa, xb, xc, zc, s in self.arcs:
            m = (x >= xa) & (x <= xb)
            if not np.any(m):
                continue
            u = x[m] - xc
            r = np.sqrt(np.maximum(R2 - u * u, 0.0))
            if order == 0:
                out[m] = zc + s * r
            elif order == 1:
                out[m] = -s * u / r
            else:
                out[m] = -s * R2 / r ** 3
        return out

    def z(self, x):
        return self._eval(x, 0)

    def dz(self, x):
        return self._eval(x, 1)

    def d2z(self, x):
        return self._eval(x, 2)

    @property
    def breakpoints(self):
        return tuple(sorted({a[0] for a in self.arcs} | {a[1] for a in self.arcs}))


class ProfileSum(Profile):
    def __init__(self, *profiles: Profile):
        self.profiles = profiles

    def __repr__(self):
        return " + ".join(repr(p) for p in self.profiles)

    def z(self, x):
        return sum(p.z(x) for p in self.profiles)

    def dz(self, x):
        return sum(p.dz(x) for p in self.profiles)

    def d2z(self, x):
        return sum(p.d2z(x) for p in self.profiles)

    @property
    def breakpoints(self):
        return tuple(sorted(set().union(*[set(p.breakpoints) for p in self.profiles])))


def coaxial_cox_ratio(R: float, t: float, side: str) -> float:
    """Local gate capacitance of a conformal shell / planar eps/t (TDD 3.8): hill (gate outside) t/(R ln(1 + t/R)),
    valley (gate inside) t/(R ln(R/(R - t)))."""
    if side == "hill":
        return t / (R * math.log1p(t / R))
    if side == "valley":
        return t / (R * math.log(R / (R - t)))
    raise ValueError(side)


# --- validity checks (TDD 7.1) --------------------------------------------------------------------------------------
class CurvatureError(ValueError):
    pass


def validate_profile(profile: Profile, a: float, b: float, t_shell: float, R_allowed: float = 50.0,
                     margin: float = 2.0, max_slope: float = math.tan(math.radians(60.0))) -> dict:
    """R_min(exact) >= max(R_allowed, t_shell + margin), max slope <= tan 60 deg; raises CurvatureError otherwise."""
    rep = profile.geometry_report(a, b)
    need = max(R_allowed, t_shell + margin)
    rep["R_required"] = need
    if rep["R_min"] < need * (1.0 - 1e-9):
        raise CurvatureError(f"R_min = {rep['R_min']:.3f} < required {need:.3f} (TDD 3.8)")
    if rep["max_slope"] > max_slope * (1.0 + 1e-12):
        raise CurvatureError(f"max slope {rep['max_slope']:.3f} > {max_slope:.3f}")
    return rep


# --- mapped layered mesh ----------------------------------------------------------------------------------------------
def curved_layered_mesh_2d(x, layers: list[Layer], gamma_below: int, profile: Profile, conformal=None,
                           sheet_x_range=None, overrides: list[RegionOverride] = (), extra_interfaces=(),
                           validate: bool = True, R_allowed: float = 50.0) -> MeshModel:
    """Layered mesh (``layered_mesh_2d`` arguments, logical coordinates) mapped onto a curved Gamma.

    conformal: names of the layers forming the conformal shell (contiguous, adjacent to Gamma); default: the layers
    directly above Gamma up to the first 'vacuum' layer.  The profile must be flat (z' = 0) at both lateral ends.
    """
    x = np.asarray(x, float)
    ref = layered_mesh_2d(x, layers, gamma_below, sheet_x_range, overrides, extra_interfaces)
    tops = np.cumsum([L.thickness for L in layers]) - sum(L.thickness for L in layers[:gamma_below + 1])
    bots = tops - np.array([L.thickness for L in layers])
    if conformal is None:
        conformal = []
        for L in layers[gamma_below + 1:]:
            if L.material == "vacuum":
                break
            conformal.append(L.name)
    idx = sorted(i for i, L in enumerate(layers) if L.name in set(conformal))
    if idx and (idx != list(range(idx[0], idx[-1] + 1)) or not (idx[0] <= gamma_below + 1 <= idx[-1] + 1)):
        raise ValueError("conformal layers must be contiguous and adjacent to Gamma")
    z_lo = float(min(0.0, bots[idx[0]])) if idx else 0.0
    z_hi = float(max(0.0, tops[idx[-1]])) if idx else 0.0
    z_bot, z_top = float(bots[0]), float(tops[-1])
    if abs(float(profile.dz(np.array([x[0]]))[0])) > 1e-12 or abs(float(profile.dz(np.array([x[-1]]))[0])) > 1e-12:
        raise ValueError("the profile must be flat at the lateral boundaries")
    rep = validate_profile(profile, x[0], x[-1], max(z_hi, -z_lo), R_allowed) if validate else \
        profile.geometry_report(x[0], x[-1])

    def mapping(xi, ze):
        P = np.stack([xi, ze], axis=-1).astype(float)
        sh = (ze >= z_lo - 1e-12) & (ze <= z_hi + 1e-12)
        P[sh] = profile.offset(xi[sh], ze[sh])
        for sel, zb, zend in ((ze > z_hi + 1e-12, z_hi, z_top), (ze < z_lo - 1e-12, z_lo, z_bot)):
            if np.any(sel):
                w = (zend - ze[sel]) / (zend - zb)
                zz = np.full(int(sel.sum()), zb)
                Dp = profile.offset(xi[sel], zz) - np.stack([xi[sel], zz], -1)
                P[sel] += w[:, None] * Dp
        return P, sh

    Xr = ref.X
    X, _ = mapping(Xr[:, 0], Xr[:, 1])
    # layer normals per cell
    cr = Xr[ref.cells].mean(axis=1)
    _, in_shell = mapping(cr[:, 0], cr[:, 1])
    nrm = np.empty((ref.n_cells, 2))
    nrm[in_shell] = profile.normal(cr[in_shell, 0])
    out = ~in_shell
    if np.any(out):
        dxi = 1e-6 * max(1.0, float(x[-1] - x[0]))
        Pp, _ = mapping(cr[out, 0] + dxi, cr[out, 1])
        Pm, _ = mapping(cr[out, 0] - dxi, cr[out, 1])
        t = Pp - Pm
        t /= np.linalg.norm(t, axis=1)[:, None]
        nrm[out] = np.stack([-t[:, 1], t[:, 0]], axis=1)
    # positive orientation of every mapped triangle (no fold-over of offset rows)
    p0, p1, p2 = (X[ref.cells[:, j]] for j in range(3))
    a2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    if np.any(a2 <= 0.0):
        raise CurvatureError(f"{int(np.sum(a2 <= 0))} mapped triangles are inverted (offset rows fold over)")
    tags = dict(ref.tags)
    tags["curved"] = {"profile": repr(profile), "shell": [z_lo, z_hi], "conformal": list(conformal), **rep}
    return MeshModel(dim=2, X=X, cells=ref.cells, cell_region=ref.cell_region, boundary_facets=ref.boundary_facets,
                     boundary_id=ref.boundary_id, interface_facets=ref.interface_facets, interface_id=ref.interface_id,
                     tags=tags, X_ref=Xr.copy(), cell_normal=nrm)


def mesh_2d(x, layers, gamma_below, profile: Profile | None = None, **kw) -> MeshModel:
    """Planar layered mesh (profile None) or its curved mapping."""
    if profile is None:
        kw.pop("conformal", None)
        kw.pop("validate", None)
        kw.pop("R_allowed", None)
        return layered_mesh_2d(x, layers, gamma_below, **kw)
    return curved_layered_mesh_2d(x, layers, gamma_below, profile, **kw)


# --- polar (annulus) mesh -------------------------------------------------------------------------------------------
def annulus_mesh(r, n_theta: int, theta_range: tuple[float, float] | None = None, regions=(("ring", "SiO2"),),
                 interfaces: tuple[tuple[str, float], ...] = ()) -> MeshModel:
    """Structured polar mesh of a full annulus (theta_range None) or an annular sector.

    r        : increasing radii of the node circles [L0]
    regions  : (name, material, r0, r1) radial bands (cells assigned by centroid radius); a 2-tuple covers all
    interfaces: (name, radius) -> interface facets on that node circle (e.g. a charged sheet 'gamma')
    Boundary tags: 'inner', 'outer' and, for a sector, 'side0' (theta_0) and 'side1' (theta_1).  cell_normal is the
    radial unit vector at the cell centroid (layer normal of radially oriented uniaxial dielectrics).
    """
    r = np.asarray(r, float)
    nr = r.size
    full = theta_range is None
    if full:
        th = np.linspace(0.0, 2.0 * math.pi, n_theta + 1)[:-1]
        nt_nodes, nt_cells = n_theta, n_theta
    else:
        th = np.linspace(theta_range[0], theta_range[1], n_theta + 1)
        nt_nodes, nt_cells = n_theta + 1, n_theta
    R, TH = np.meshgrid(r, th, indexing="ij")                       # vertex id = i * nt_nodes + j
    X = np.stack([(R * np.cos(TH)).ravel(), (R * np.sin(TH)).ravel()], axis=1)

    def vid(i, j):
        return i * nt_nodes + (j % nt_nodes)

    I, J = np.meshgrid(np.arange(nr - 1), np.arange(nt_cells), indexing="ij")
    I, J = I.ravel(), J.ravel()
    a, b, c, d = vid(I, J), vid(I + 1, J), vid(I + 1, J + 1), vid(I, J + 1)
    cells = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.int32)
    p0, p1, p2 = (X[cells[:, k]] for k in range(3))
    a2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    flip = a2 < 0
    cells[flip] = cells[flip][:, [0, 2, 1]]
    cen = X[cells].mean(axis=1)
    rc = np.hypot(cen[:, 0], cen[:, 1])
    names, mats = [], {}
    cell_region = np.zeros(cells.shape[0], np.int16)
    for k, reg in enumerate(regions):
        name, mat = reg[0], reg[1]
        r0, r1 = (reg[2], reg[3]) if len(reg) > 2 else (-math.inf, math.inf)
        if name not in names:
            names.append(name)
        mats[name] = mat
        cell_region[(rc > r0) & (rc < r1)] = names.index(name) + 1
    if np.any(cell_region == 0):
        raise ValueError("regions do not cover the annulus")
    jj = np.arange(nt_cells)
    bf = {"inner": np.stack([vid(0, jj), vid(0, jj + 1)], 1),
          "outer": np.stack([vid(nr - 1, jj), vid(nr - 1, jj + 1)], 1)}
    bid = {"inner": 15, "outer": 16}
    if not full:
        ii = np.arange(nr - 1)
        bf["side0"] = np.stack([vid(ii, 0), vid(ii + 1, 0)], 1)
        bf["side1"] = np.stack([vid(ii, n_theta), vid(ii + 1, n_theta)], 1)
        bid.update({"side0": 17, "side1": 18})
    boundary_facets = np.concatenate(list(bf.values())).astype(np.int32)
    boundary_id = np.concatenate([np.full(len(v), bid[k]) for k, v in bf.items()]).astype(np.int16)
    if_f, if_i, if_t = [], [], {}
    for k, (name, rad) in enumerate(interfaces):
        i = int(np.argmin(np.abs(r - rad)))
        if abs(r[i] - rad) > 1e-9 * max(1.0, rad):
            raise ValueError(f"interface '{name}': no node circle at r = {rad}")
        if_f.append(np.stack([vid(i, jj), vid(i, jj + 1)], 1))
        if_i.append(np.full(nt_cells, GAMMA_ID + k))
        if_t[GAMMA_ID + k] = name
    tags = {"cell_regions": {k + 1: n for k, n in enumerate(names)}, "region_material": mats,
            "facet_boundaries": {v: k for k, v in bid.items()}, "facet_interfaces": if_t,
            "polar": {"r": r.tolist(), "n_theta": n_theta, "theta_range": None if full else list(theta_range)}}
    return MeshModel(dim=2, X=X, cells=cells, cell_region=cell_region, boundary_facets=boundary_facets,
                     boundary_id=boundary_id,
                     interface_facets=(np.concatenate(if_f) if if_f else np.empty((0, 2))).astype(np.int32),
                     interface_id=(np.concatenate(if_i) if if_i else np.empty(0)).astype(np.int16), tags=tags,
                     cell_normal=cen / rc[:, None])


__all__ = ["Profile", "Flat", "Sin2Bend", "ArcTrain", "ProfileSum", "coaxial_cox_ratio", "CurvatureError",
           "validate_profile", "curved_layered_mesh_2d", "mesh_2d", "annulus_mesh", "BOUNDARY_IDS"]
