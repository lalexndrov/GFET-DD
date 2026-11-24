"""Curved-sheet construction and validity checks .

Profiles are the exact-derivative profiles of the solver (``graphen_dd.meshmodel.curved``: Sin2Bend, ArcTrain,
ProfileSum) plus two template-only profiles defined here:

* ``StepBend(h, R, x0)``  S-shaped substrate step of height h (h < 0: step down) made of a valley arc and a hill arc of
                          radius R, tangent-continuous, flat on both sides (the "step-conformal" profile)
* ``TableProfile(x, z)``  user table, C2 cubic spline with zero end slopes (flat continuation outside the table)

Offset surfaces: P(xi, zeta) = Gamma(xi) + zeta n(xi), n = (-z', 1)/sqrt(1 + z'^2) (exact, ``Profile.offset``).

Validity: R_min(exact) >= max(R_allowed, t_conformal + 2 nm), max slope <= tan 60 deg, flat at the box ends,
no self-intersection of Gamma and of every offset curve (sweep-line segment intersection test on dense samples).
"""

from __future__ import annotations

import math

import numpy as np

from graphen_dd.meshmodel.curved import (ArcTrain, CurvatureError, Flat, Profile, ProfileSum, Sin2Bend,
                                         validate_profile)


class StepBend(Profile):
    def __init__(self, h: float, R: float, x0: float):
        if R <= 0 or abs(h) >= 2 * R:
            raise CurvatureError(f"step of height {h} needs R > |h|/2 (R = {R})")
        self.h, self.R, self.x0 = float(h), float(R), float(x0)
        self.theta0 = math.acos(1.0 - abs(h) / (2.0 * R))
        self.w = R * math.sin(self.theta0)
        self.x1 = x0 + 2 * self.w
        s = 1.0 if h > 0 else -1.0
        # z = zc + s_arc sqrt(R^2 - (x - xc)^2); first arc concave towards the step direction
        self.arcs = [(x0, x0 + self.w, x0, s * R, -s), (x0 + self.w, self.x1, self.x1, h - s * R, s)]

    def __repr__(self):
        return f"StepBend(h={self.h:g}, R={self.R:g}, x0={self.x0:g})"

    def _eval(self, x, order):
        x = np.asarray(x, float)
        out = np.zeros_like(x)
        if order == 0:
            out = np.where(x >= self.x1, self.h, 0.0)
        R2 = self.R ** 2
        for xa, xb, xc, zc, s in self.arcs:
            m = (x >= xa) & (x <= xb)
            if not np.any(m):
                continue
            u = x[m] - xc
            r = np.sqrt(np.maximum(R2 - u * u, 0.0))
            out[m] = zc + s * r if order == 0 else (-s * u / r if order == 1 else -s * R2 / r ** 3)
        return out

    def z(self, x):
        return self._eval(x, 0)

    def dz(self, x):
        return self._eval(x, 1)

    def d2z(self, x):
        return self._eval(x, 2)

    @property
    def breakpoints(self):
        return (self.x0, self.x0 + self.w, self.x1)


class TableProfile(Profile):
    def __init__(self, x, z, x0: float = 0.0):
        from scipy.interpolate import CubicSpline

        x = np.asarray(x, float) + x0
        z = np.asarray(z, float)
        if x.size < 4 or np.any(np.diff(x) <= 0):
            raise CurvatureError("profile table needs >= 4 strictly increasing x values")
        if abs(z[0]) > 1e-12 or abs(z[-1]) > 1e-12:
            raise CurvatureError("profile table must start and end at z = 0 (flat continuation)")
        self.xa, self.xb = float(x[0]), float(x[-1])
        self.cs = CubicSpline(x, z, bc_type=((1, 0.0), (1, 0.0)))
        self._knots = tuple(float(v) for v in x)

    def __repr__(self):
        return f"TableProfile({len(self._knots)} points on [{self.xa:g}, {self.xb:g}])"

    def _eval(self, x, nu):
        x = np.asarray(x, float)
        inside = (x > self.xa) & (x < self.xb)
        return np.where(inside, self.cs(np.clip(x, self.xa, self.xb), nu), 0.0)

    def z(self, x):
        return self._eval(x, 0)

    def dz(self, x):
        return self._eval(x, 1)

    def d2z(self, x):
        return self._eval(x, 2)

    @property
    def breakpoints(self):
        return self._knots


def bend_profile(tpl, bend) -> tuple[Profile, dict]:
    """Solver/template profile of one Bend and its descriptive record."""
    xc = tpl.x_of(bend.center)
    if bend.profile == "sin2":
        p = Sin2Bend(bend.A, bend.L_bend, xc - 0.5 * bend.L_bend)
        rec = {"profile": "sin2", "A": bend.A, "L_bend": bend.L_bend, "x0": p.x0,
               "R_min_formula": (bend.L_bend ** 2 / (2 * math.pi ** 2 * abs(bend.A))) if bend.A else math.inf}
    elif bend.profile == "arc":
        th = math.radians(bend.theta0_deg)
        width = 4 * bend.n_hills * bend.R * math.sin(th)
        p = ArcTrain(bend.R, th, bend.n_hills, xc - 0.5 * width)
        rec = {"profile": "arc", "R": bend.R, "theta0_deg": bend.theta0_deg, "n_hills": bend.n_hills, "x0": p.x0,
               "A": 2 * bend.R * (1 - math.cos(th)), "width": width, "R_min_formula": bend.R}
    elif bend.profile == "step":
        w = 2 * bend.R * math.sin(math.acos(1.0 - abs(bend.h) / (2.0 * bend.R)))
        p = StepBend(bend.h, bend.R, xc - 0.5 * w)
        rec = {"profile": "step", "h": bend.h, "R": bend.R, "x0": p.x0, "width": w, "R_min_formula": bend.R}
    elif bend.profile == "table":
        xs, zs = zip(*bend.table)
        x0 = xc - 0.5 * (xs[-1] - xs[0]) - xs[0]
        p = TableProfile(xs, zs, x0)
        rec = {"profile": "table", "n_points": len(xs), "x0": p.xa, "R_min_formula": None}
    else:
        raise CurvatureError(f"unknown bend profile '{bend.profile}'")
    return p, rec


def template_profile(tpl) -> tuple[Profile, list[dict]]:
    if not tpl.bends:
        return Flat(), []
    parts = [bend_profile(tpl, b) for b in tpl.bends]
    profs = [p for p, _ in parts]
    return (profs[0] if len(profs) == 1 else ProfileSum(*profs)), [r for _, r in parts]


# --- self-intersection (sweep line) -----------------------------------------------------------------------------------
def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(p1, p2, q1, q2) -> bool:
    d1, d2 = _orient(q1, q2, p1), _orient(q1, q2, p2)
    d3, d4 = _orient(p1, p2, q1), _orient(p1, p2, q2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def polyline_self_intersections(P: np.ndarray) -> list[tuple[int, int]]:
    """Proper crossings between non-adjacent segments of an open polyline (sweep over x with an active list;
    O(n log n + n k) for k overlapping x-extents)."""
    P = np.asarray(P, float)
    n = P.shape[0] - 1
    lo = np.minimum(P[:-1, 0], P[1:, 0])
    hi = np.maximum(P[:-1, 0], P[1:, 0])
    order = np.argsort(lo, kind="stable")
    active: list[int] = []
    hits = []
    for i in order:
        active = [j for j in active if hi[j] >= lo[i]]
        for j in active:
            if abs(i - j) <= 1:
                continue
            if _segments_cross(P[i], P[i + 1], P[j], P[j + 1]):
                hits.append((min(i, j), max(i, j)))
        active.append(i)
    return hits


def offset_polyline(profile: Profile, a: float, b: float, zeta: float, h: float = 0.25) -> np.ndarray:
    n = max(2, int(math.ceil((b - a) / h)) + 1)
    xs = np.unique(np.concatenate([np.linspace(a, b, n), [p for p in profile.breakpoints if a < p < b]]))
    return profile.offset(xs, np.full(xs.size, zeta))


def check_curvature(tpl, profile: Profile, zetas: list[tuple[float, float, float]], t_above: float,
                    t_below: float) -> dict:
    """Validity report; raises CurvatureError on a violation.

    zetas: (zeta, x_a, x_b) of every conformal boundary (Gamma: zeta = 0)."""
    f = tpl.features
    a, b = f["box_left"], f["box_right"]
    for x in (a, b):
        if abs(float(profile.dz(np.array([x]))[0])) > 1e-12 or abs(float(profile.d2z(np.array([x]))[0])) > 1e-12:
            raise CurvatureError(f"Gamma must be flat (zero slope and curvature) at the box end x = {x}")
    t_shell = max(t_above, t_below)
    if isinstance(profile, Flat):
        rep = {"R_min": math.inf, "x_R_min": None, "max_slope": 0.0, "max_angle_deg": 0.0,
               "R_required": max(tpl.R_allowed, t_shell + 2.0)}
    else:
        rep = validate_profile(profile, a, b, t_shell, R_allowed=tpl.R_allowed)
    crossings = {}
    for zeta, xa, xb in zetas:
        P = offset_polyline(profile, xa, xb, zeta)
        hits = polyline_self_intersections(P)
        crossings[f"{zeta:.6g}"] = len(hits)
        if hits:
            raise CurvatureError(f"offset curve zeta = {zeta} self-intersects ({len(hits)} crossings)")
    # signed criterion: zeta * kappa < 1 on every conformal boundary (no focal point inside the shell)
    xs = np.linspace(a, b, 20001)
    kap = profile.curvature(xs)
    worst = max([float(np.max(z * kap)) for z, _, _ in zetas] + [0.0])
    rep.update({"t_conformal_above": t_above, "t_conformal_below": t_below, "max_zeta_kappa": worst,
                "self_intersections": crossings})
    return rep


def inclined_ranges(profile: Profile, a: float, b: float, theta_c_deg: float, n: int = 20001) -> list[list[float]]:
    """x ranges where the inclination of Gamma exceeds theta_c (D3 facet mode; the re-labelling is done by M3)."""
    xs = np.linspace(a, b, n)
    th = np.degrees(np.arctan(np.abs(profile.dz(xs))))
    m = th > theta_c_deg
    out = []
    i = 0
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            out.append([float(xs[i]), float(xs[j])])
            i = j + 1
        else:
            i += 1
    return out
