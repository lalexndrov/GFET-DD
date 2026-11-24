"""gmsh-OpenCASCADE builder of the unified template (contract C-2).

Construction (2D in the gmsh x-y plane with device coordinates (x, z); 3D in the gmsh x-z plane, extruded along y):

1. Conformal *levels*: Gamma / substrate top (zeta = 0, whole box), the tops of the gate-stack layers (zeta > 0, over
   the layer extents) and the bottoms of the conformal substrate layers (zeta < 0, whole box).  Every level is split at
   the split points (features, profile breakpoints, layer-extent and charge-sheet ends); each piece is a straight line
   where Gamma is flat and otherwise an OCC C2 spline through exact offset points with exact unit tangents at every
   sample (``samples_per_bend`` per bend; max. deviation ~1e-8 nm for 400 samples, see the step-14 report).
2. Bottom-up surfaces from *shared* curve entities: layer strips (offset strips with normal end faces), the bottom
   substrate layer (flat back plane), metal blocks (gate on the stack top with vertical walls, contact pads / edge
   blocks).  Vertical walls include every level point lying on them, so that coincident end faces share curves.
3. ``occ.fragment`` of the bounding box with all surfaces (and embedded charge-sheet curves) makes all interfaces
   shared; the air region is the part of the box covered by no other surface.  Metal surfaces are then removed (their
   boundaries stay as electrode boundaries).
4. Classification of every curve (geometric: foot point on an exact offset level + adjacency) into Gamma segments /
   footprints, charge sheets, electrodes, box boundaries and internal interfaces; physical groups with the C-2 ids.
5. 3D: extrusion of all surfaces by W along y (shared faces preserved), volumes and faces matched to their 2D
   generators by centroid and measure; y = 0 / y = W faces are tagged y_min / y_max (Neumann).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from graphen_dd.physics.materials import dielectric

from .curvature import check_curvature, inclined_ranges, template_profile
from .stacks import check_extents, resolve_gate_stack, resolve_substrate

REGION_ID0 = 1
BOUNDARY_IDS = {"gate": 11, "back": 12, "S_walls": 13, "D_walls": 14, "y_min": 16, "y_max": 17, "top": 18,
                "lateral": 19}
GAMMA_ID = 21
CHARGE_ID0 = 22
CONTACT_LINE_IDS = {"S": 31, "D": 32}
SCHEMA = "graphen_dd.geometry/1"
# 3D entity <-> 2D generator matching: OCC mass integration of curved (spline) solids is accurate to ~1e-6 relative
MATCH_RTOL, MATCH_ATOL = 1e-5, 1e-3


@contextmanager
def gmsh_session(verbose: bool = False):
    """Initialise gmsh if needed (non-interruptible: no signal handler, usable from pytest workers)."""
    import gmsh

    started = not gmsh.isInitialized()
    if started:
        gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    try:
        yield gmsh
    finally:
        if started:
            gmsh.finalize()


@dataclass
class Level:
    key: str
    zeta: float
    xa: float
    xb: float


@dataclass
class GeometryModel:
    """Result of a build: the C-2 record plus the in-memory description used by checks, plots and M2."""

    template: object
    dim: int
    model_name: str
    data: dict
    profile: object
    levels: dict[str, Level]
    stack: list
    substrate: list
    checks: dict = field(default_factory=dict)
    surf2d: dict = field(default_factory=dict)        # 2D generator surfaces: tag -> {region, centroid, area}
    curve2d: dict = field(default_factory=dict)       # 2D generator curves: tag -> {kind, name, centroid, length}
    builder: object = None


class GeometryBuilder:
    def __init__(self, tpl, dim: int = 2, samples_per_bend: int = 400, name: str | None = None):
        if dim not in (2, 3):
            raise ValueError("dim must be 2 or 3")
        self.tpl, self.dim = tpl, dim
        self.name = name or f"{tpl.device}_{dim}d"
        self.profile, self.bend_records = template_profile(tpl)
        self.stack, self.eot_report = resolve_gate_stack(tpl.gate_stack, tpl.EOT)
        check_extents(tpl, self.stack)
        self.substrate = resolve_substrate(tpl.substrate)
        f = tpl.features
        self.f = f
        self.box_x = (f["box_left"], f["box_right"])
        # characteristic bend width -> sample spacing of spline pieces
        widths = [r.get("L_bend") or r.get("width") or 0.0 for r in self.bend_records]
        widths = [w for w in widths if w > 0] or [250.0]
        self.h_sample = min(widths) / samples_per_bend
        # --- levels
        L: dict[str, Level] = {"L0": Level("L0", 0.0, *self.box_x)}
        z = 0.0
        for i, l in enumerate(self.stack):
            z += l.thickness
            L[f"U{i}"] = Level(f"U{i}", z, *tpl.extent_range(l.extent))
        zb = 0.0
        for j, l in enumerate(reversed(self.substrate[1:])):     # conformal substrate layers, top-most first
            zb -= l.thickness
            L[f"B{j}"] = Level(f"B{j}", zb, *self.box_x)
        self.t_above = z
        self.t_below = -zb
        self.z_back = -sum(l.thickness for l in self.substrate)
        # charge sheets: coincident with Gamma, with a level, or embedded (own level)
        self.sheet_levels: dict[str, str | None] = {}
        for k, cs in enumerate(tpl.charge_sheets):
            if abs(cs.offset) < 1e-12:
                self.sheet_levels[cs.name] = None
                continue
            match = [key for key, lv in L.items() if abs(lv.zeta - cs.offset) < 1e-9]
            if match:
                self.sheet_levels[cs.name] = match[0]
            else:
                key = f"C{k}"
                rngs = tpl.charge_sheet_ranges(cs)
                L[key] = Level(key, cs.offset, min(a for a, _ in rngs), max(b for _, b in rngs))
                self.sheet_levels[cs.name] = key
        self.levels = L
        # --- curvature validity
        self.curv_report = check_curvature(tpl, self.profile, [(lv.zeta, lv.xa, lv.xb) for lv in L.values()],
                                           self.t_above, self.t_below)
        zmin_gamma = float(np.min(self.profile.z(np.linspace(*self.box_x, 20001))))
        if zmin_gamma - self.t_below <= self.z_back + 1.0:
            raise ValueError("the bend dips through the bottom substrate layer")
        # split points
        sp = {v for k, v in f.items() if k != "gate_center"}
        sp |= {p for p in self.profile.breakpoints if self.box_x[0] < p < self.box_x[1]}
        for lv in L.values():
            sp |= {lv.xa, lv.xb}
        for cs in tpl.charge_sheets:
            for a, b in tpl.charge_sheet_ranges(cs):
                sp |= {a, b}
        self.split = np.array(sorted(sp))
        self._pt: dict = {}
        self._curve: dict = {}
        self._line: dict = {}
        self.curve_level: dict[int, tuple[str, float, float]] = {}

    # --- coordinates --------------------------------------------------------------------------------------------------
    def g(self, x: float, z: float) -> tuple[float, float, float]:
        return (x, z, 0.0) if self.dim == 2 else (x, 0.0, z)

    def level_point(self, key: str, xi: float) -> np.ndarray:
        return self.profile.offset(np.array([xi]), np.array([self.levels[key].zeta]))[0]

    # --- entity registries --------------------------------------------------------------------------------------------
    def _point(self, occ, x: float, z: float) -> int:
        k = (round(x, 9), round(z, 9))
        if k not in self._pt:
            self._pt[k] = occ.addPoint(*self.g(x, z))
        return self._pt[k]

    def _segment(self, occ, a: int, b: int) -> int:
        k = (min(a, b), max(a, b))
        if k not in self._line:
            self._line[k] = occ.addLine(a, b)
        return self._line[k]

    def _piece(self, occ, key: str, xa: float, xb: float) -> int:
        k = (key, round(xa, 9), round(xb, 9))
        if k in self._curve:
            return self._curve[k]
        zeta = self.levels[key].zeta
        n = max(8, int(math.ceil((xb - xa) / self.h_sample)))
        xs = np.linspace(xa, xb, n + 1)
        dz = self.profile.dz(xs)
        P = self.profile.offset(xs, np.full(xs.size, zeta))
        pa, pb = self._point(occ, *P[0]), self._point(occ, *P[-1])
        if np.max(np.abs(dz)) == 0.0 and np.max(np.abs(self.profile.d2z(xs))) == 0.0:
            tag = self._segment(occ, pa, pb)
        else:
            inner = [occ.addPoint(*self.g(*p)) for p in P[1:-1]]
            t = np.stack([np.ones_like(dz), dz], axis=1) / np.sqrt(1.0 + dz * dz)[:, None]
            tang = np.array([self.g(*v) for v in t]).ravel().tolist()
            tag = occ.addSpline([pa] + inner + [pb], tangents=tang)
            occ.remove([(0, p) for p in inner])
        self._curve[k] = tag
        self.curve_level[tag] = (key, xa, xb)
        return tag

    def pieces(self, occ, key: str, xa: float, xb: float) -> list[int]:
        s = self.split[(self.split > xa + 1e-9) & (self.split < xb - 1e-9)]
        xs = np.concatenate([[xa], s, [xb]])
        return [self._piece(occ, key, a, b) for a, b in zip(xs[:-1], xs[1:])]

    def _vertical(self, occ, x: float, z0: float, z1: float) -> list[int]:
        """Vertical polyline x = const from z0 to z1 through every registered point lying on it."""
        lo, hi = min(z0, z1), max(z0, z1)
        zs = {z0, z1} | {kz for (kx, kz) in self._pt if abs(kx - x) < 1e-9 and lo + 1e-9 < kz < hi - 1e-9}
        zs = sorted(zs, reverse=z1 < z0)
        pts = [self._point(occ, x, z) for z in zs]
        return [self._segment(occ, a, b) for a, b in zip(pts[:-1], pts[1:])]

    def _end_face(self, occ, lo: str, hi: str, xi: float) -> list[int]:
        """Normal end face of a strip at xi from level lo to level hi (through intermediate level points)."""
        # ASSUMPTION: A-1403 layer end faces along the normal of Gamma, metal walls vertical
        Pa, Pb = self.level_point(lo, xi), self.level_point(hi, xi)
        if abs(Pa[0] - Pb[0]) < 1e-9:                             # flat: vertical, may be shared with walls
            return self._vertical(occ, float(Pa[0]), float(Pa[1]), float(Pb[1]))
        return [self._segment(occ, self._point(occ, *Pa), self._point(occ, *Pb))]

    def _surface(self, occ, curves: list[int]) -> int:
        return occ.addPlaneSurface([occ.addCurveLoop(curves)])

    # --- build --------------------------------------------------------------------------------------------------------
    def _strip(self, occ, lo: str, hi: str, xa: float, xb: float) -> int:
        bottom = self.pieces(occ, lo, xa, xb)
        right = self._end_face(occ, lo, hi, xb)
        top = self.pieces(occ, hi, xa, xb)[::-1]
        left = self._end_face(occ, hi, lo, xa)
        return self._surface(occ, bottom + right + top + left)

    def _block_on(self, occ, key: str, xa: float, xb: float, height: float) -> tuple[int, float]:
        """Metal block on level ``key`` over [xa, xb] with vertical walls and a flat top at max z + height."""
        bottom = self.pieces(occ, key, xa, xb)
        Pa, Pb = self.level_point(key, xa), self.level_point(key, xb)
        xs = np.linspace(xa, xb, 2001)
        ztop = float(np.max(self.profile.offset(xs, np.full(xs.size, self.levels[key].zeta))[:, 1])) + height
        right = self._vertical(occ, float(Pb[0]), float(Pb[1]), ztop)
        top = [self._segment(occ, self._point(occ, float(Pb[0]), ztop), self._point(occ, float(Pa[0]), ztop))]
        left = self._vertical(occ, float(Pa[0]), ztop, float(Pa[1]))
        return self._surface(occ, bottom + right + top + left), ztop

    def build(self) -> GeometryModel:
        import gmsh

        tpl, f = self.tpl, self.f
        if self.name in gmsh.model.list():
            gmsh.model.setCurrent(self.name)
            gmsh.model.remove()
        gmsh.model.add(self.name)
        occ = gmsh.model.occ
        tools: list[tuple[int, str, str]] = []        # (surface tag, region/metal name, kind)
        # ordering of point creation: all level end points first so that vertical walls find them
        for key, lv in self.levels.items():
            for xi in self.split[(self.split >= lv.xa - 1e-9) & (self.split <= lv.xb + 1e-9)]:
                self._point(occ, *self.level_point(key, float(xi)))
        # substrate: conformal layers (top-most first) and the bottom layer
        upper = "L0"
        for j, l in enumerate(reversed(self.substrate[1:])):
            s = self._strip(occ, f"B{j}", upper, *self.box_x)
            tools.append((s, l.name, "dielectric"))
            upper = f"B{j}"
        bl, br = self.box_x
        p0, p1 = self._point(occ, bl, self.z_back), self._point(occ, br, self.z_back)
        Pl, Pr = self.level_point(upper, bl), self.level_point(upper, br)
        bot = [self._segment(occ, p0, p1)] + self._vertical(occ, br, self.z_back, float(Pr[1]))
        bot += self.pieces(occ, upper, bl, br)[::-1] + self._vertical(occ, bl, float(Pl[1]), self.z_back)
        tools.append((self._surface(occ, bot), self.substrate[0].name, "dielectric"))
        # gate stack strips
        lower = "L0"
        for i, l in enumerate(self.stack):
            xa, xb = tpl.extent_range(l.extent)
            tools.append((self._strip(occ, lower, f"U{i}", xa, xb), l.name, "dielectric"))
            lower = f"U{i}"
        # metals
        top_key = lower
        g0, g1 = f["gate_start"], f["gate_end"]
        sg, z_gate_top = self._block_on(occ, top_key, g0, g1, tpl.t_gate_metal)
        tools.append((sg, "gate", "metal"))
        z_contact_top = -math.inf
        for c in tpl.contacts:
            if c.kind == "line":
                continue
            xa, xb = ((f["contact_S_start"], f["contact_S_end"]) if c.terminal == "S"
                      else (f["contact_D_start"], f["contact_D_end"]))
            sc, zt = self._block_on(occ, "L0", xa, xb, c.height)
            tools.append((sc, f"{c.terminal}_walls", "metal"))
            z_contact_top = max(z_contact_top, zt)
        z_top = max(z_gate_top, z_contact_top) + tpl.t_air
        if any(c.kind not in ("top", "edge", "line") for c in tpl.contacts):
            raise ValueError("contact kind must be top, edge or line")
        self.z_top, self.z_gate_top = z_top, z_gate_top
        # embedded charge-sheet curves (offset not on a level)
        emb = []
        for cs in tpl.charge_sheets:
            key = self.sheet_levels[cs.name]
            if key is not None and key.startswith("C"):
                for a, b in tpl.charge_sheet_ranges(cs):
                    emb += [(1, t) for t in self.pieces(occ, key, a, b)]
        # bounding box from shared entities: back plane and the lateral sides through all level points
        q0, q1 = self._point(occ, bl, self.z_back), self._point(occ, br, self.z_back)
        q2, q3 = self._point(occ, br, z_top), self._point(occ, bl, z_top)
        box = self._surface(occ, [self._segment(occ, q0, q1)] + self._vertical(occ, br, self.z_back, z_top)
                            + [self._segment(occ, q2, q3)] + self._vertical(occ, bl, z_top, self.z_back))
        occ.synchronize()
        # --- fragment
        out, omap = occ.fragment([(2, box)], [(2, t) for t, _, _ in tools] + emb)
        occ.synchronize()
        surf_region: dict[int, tuple[str, str]] = {}
        for (t, nm, kind), m in zip(tools, omap[1:1 + len(tools)]):
            for d, s in m:
                if d == 2:
                    surf_region[s] = (nm, kind)
        for d, s in omap[0]:
            if d == 2 and s not in surf_region:
                surf_region[s] = ("air", "dielectric")
        all_surf = [t for _, t in gmsh.model.getEntities(2)]
        if set(all_surf) != set(surf_region):
            raise RuntimeError("fragment produced unclassified surfaces")
        measures_all = {s: occ.getMass(2, s) for s in all_surf}
        curves = self._classify_curves(gmsh, surf_region)
        # remove metals (keep their boundaries)
        metals = [s for s, (_, k) in surf_region.items() if k == "metal"]
        occ.remove([(2, s) for s in metals])
        occ.synchronize()
        regions = {s: r for s, (r, k) in surf_region.items() if k != "metal"}
        model = GeometryModel(tpl, self.dim, self.name, {}, self.profile, self.levels, self.stack, self.substrate)
        model.builder = self
        model.surf2d = {s: {"region": regions[s], "centroid": self._centroid2(occ, 2, s), "area": measures_all[s]}
                        for s in regions}
        model.curve2d = curves
        model.checks["measures_2d"] = {"surfaces": {s: measures_all[s] for s in all_surf},
                                       "metal": {s: surf_region[s][0] for s in metals}}
        if self.dim == 3:
            self._extrude(gmsh, model)
        else:
            self._physical_groups_2d(gmsh, model)
        model.data = self._record(gmsh, model)
        return model

    # --- classification ----------------------------------------------------------------------------------------------
    def _centroid2(self, occ, dim: int, tag: int) -> list[float]:
        c = occ.getCenterOfMass(dim, tag)
        return [c[0], c[1]] if self.dim == 2 else [c[0], c[2]]

    def _samples(self, gmsh, c: int, n: int = 9) -> np.ndarray:
        a, b = gmsh.model.getParametrizationBounds(1, c)
        u = np.linspace(a[0], b[0], n)
        X = np.array(gmsh.model.getValue(1, c, u)).reshape(-1, 3)
        return X[:, :2] if self.dim == 2 else X[:, [0, 2]]

    def foot(self, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Foot points xi and signed normal distances of points Q (N, 2) to the exact Gamma."""
        p = self.profile
        xi = Q[:, 0].copy()
        for _ in range(40):
            d1, d2 = p.dz(xi), p.d2z(xi)
            R = Q - p.point(xi)
            fval = R[:, 0] + R[:, 1] * d1
            df = -(1.0 + d1 * d1) + R[:, 1] * d2
            step = fval / df
            xi = np.clip(xi - step, *self.box_x)
            if np.max(np.abs(step)) < 1e-13:
                break
        return xi, np.sum((Q - p.point(xi)) * p.normal(xi), axis=1)

    def _on_level(self, Q: np.ndarray, tol: float = 1e-5) -> tuple[str | None, np.ndarray]:
        xi, d = self.foot(Q)
        for key, lv in self.levels.items():
            if np.all(np.abs(d - lv.zeta) < tol) and xi.min() >= lv.xa - 1e-6 and xi.max() <= lv.xb + 1e-6:
                return key, xi
        return None, xi

    def _classify_curves(self, gmsh, surf_region) -> dict:
        tpl, f = self.tpl, self.f
        ga, gb = tpl.sheet_range
        out = {}
        for _, c in gmsh.model.getEntities(1):
            Q = self._samples(gmsh, c)
            up = [int(s) for s in gmsh.model.getAdjacencies(1, c)[0]]
            metal = [surf_region[s][0] for s in up if surf_region[s][1] == "metal"]
            diel = [s for s in up if surf_region[s][1] != "metal"]
            key, xi = self._on_level(Q)
            xm = float(np.median(xi))
            rec = {"centroid": self._centroid2(gmsh.model.occ, 1, c), "length": gmsh.model.occ.getMass(1, c),
                   "n_adjacent": len(diel), "level": key, "xi": [float(xi.min()), float(xi.max())]}
            if key == "L0" and xi.min() >= ga - 1e-6 and xi.max() <= gb + 1e-6:
                if metal:
                    term = metal[0].split("_")[0]
                    rec.update(kind="footprint", name=f"footprint_{term}", terminal=term)
                else:
                    seg = [s.name for s in tpl.segments if tpl.x_of(s.start) - 1e-6 <= xm <= tpl.x_of(s.end) + 1e-6]
                    if not seg:
                        raise RuntimeError(f"Gamma piece at x = {xm} is in no segment")
                    rec.update(kind="gamma", name=seg[0])
            elif metal:
                rec.update(kind="electrode", name=metal[0], terminal="G" if metal[0] == "gate" else metal[0][0])
            else:
                sheets = [cs.name for cs in tpl.charge_sheets if self.sheet_levels[cs.name] == key and key
                          and any(a - 1e-6 <= xi.min() and xi.max() <= b + 1e-6
                                  for a, b in tpl.charge_sheet_ranges(cs))]
                if sheets:
                    rec.update(kind="charge", name=sheets[0])
                elif len(diel) == 1:
                    if np.all(np.abs(Q[:, 1] - self.z_back) < 1e-6):
                        rec.update(kind="boundary", name="back")
                    elif np.all(np.abs(Q[:, 1] - self.z_top) < 1e-6):
                        rec.update(kind="boundary", name="top")
                    elif any(np.all(np.abs(Q[:, 0] - xb) < 1e-6) for xb in self.box_x):
                        rec.update(kind="boundary", name="lateral")
                    else:
                        raise RuntimeError(f"untagged exterior curve {c} at {rec['centroid']}")
                else:
                    rec.update(kind="internal", name="internal")
            out[int(c)] = rec
        return out

    def _contact_points_2d(self, gmsh, model) -> dict[str, list[int]]:
        """Gamma end points at the metal (edge contacts) or the inner footprint edge (top contacts)."""
        f = self.f
        out = {}
        for c in self.tpl.contacts:
            x = f["contact_S_end"] if c.terminal == "S" else f["contact_D_start"]
            P = self.level_point("L0", x)
            tags = [t for _, t in gmsh.model.getEntities(0)
                    if np.allclose(self._pt_coords(gmsh, t), P, atol=1e-6)]
            out[c.terminal] = tags
        return out

    def _pt_coords(self, gmsh, t: int) -> np.ndarray:
        X = np.array(gmsh.model.getValue(0, t, []))
        return X[:2] if self.dim == 2 else X[[0, 2]]

    # --- physical groups --------------------------------------------------------------------------------------------
    def region_order(self) -> list[tuple[str, str]]:
        regs = [(l.name, l.material) for l in self.substrate] + [(l.name, l.material) for l in self.stack]
        return regs + [("air", "vacuum")]

    def _physical_groups_2d(self, gmsh, model) -> None:
        pg = gmsh.model.addPhysicalGroup
        groups = {"regions": {}, "boundaries": {}, "interfaces": {}, "contact_lines": {}}
        for i, (nm, _) in enumerate(self.region_order()):
            ents = sorted(s for s, r in model.surf2d.items() if r["region"] == nm)
            groups["regions"][nm] = (REGION_ID0 + i, ents)
            pg(2, ents, REGION_ID0 + i, nm)
        for nm, gid in BOUNDARY_IDS.items():
            ents = sorted(c for c, r in model.curve2d.items()
                          if r["kind"] in ("electrode", "boundary") and r["name"] == nm)
            if ents:
                groups["boundaries"][nm] = (gid, ents)
                pg(1, ents, gid, nm)
        gam = sorted(c for c, r in model.curve2d.items() if r["kind"] in ("gamma", "footprint"))
        groups["interfaces"]["gamma"] = (GAMMA_ID, gam)
        pg(1, gam, GAMMA_ID, "gamma")
        for k, cs in enumerate(self._own_curve_sheets()):
            ents = sorted(c for c, r in model.curve2d.items() if r["kind"] == "charge" and r["name"] == cs.name)
            groups["interfaces"][f"gamma_{cs.name}"] = (CHARGE_ID0 + k, ents)
            pg(1, ents, CHARGE_ID0 + k, f"gamma_{cs.name}")
        for term, tags in self._contact_points_2d(gmsh, model).items():
            groups["contact_lines"][term] = (CONTACT_LINE_IDS[term], tags)
            pg(0, tags, CONTACT_LINE_IDS[term], f"contact_line_{term}")
        model.checks["groups"] = groups

    def _own_curve_sheets(self):
        return [cs for cs in self.tpl.charge_sheets if self.sheet_levels[cs.name] is not None]

    # --- 3D -----------------------------------------------------------------------------------------------------------
    def _extrude(self, gmsh, model) -> None:
        occ = gmsh.model.occ
        W = self.tpl.W
        surfs = sorted(model.surf2d)
        contact_pts = self._contact_points_2d(gmsh, model)
        contact_xz = {t: self._pt_coords(gmsh, tags[0]) for t, tags in contact_pts.items() if tags}
        occ.extrude([(2, s) for s in surfs], 0.0, W, 0.0)
        occ.synchronize()
        vols = {}
        for _, v in gmsh.model.getEntities(3):
            c = occ.getCenterOfMass(3, v)
            m = occ.getMass(3, v)
            best = [s for s in surfs if abs(model.surf2d[s]["area"] * W - m) <= MATCH_RTOL * m
                    and np.allclose(model.surf2d[s]["centroid"], [c[0], c[2]], atol=MATCH_ATOL)]
            if len(best) != 1 or abs(c[1] - 0.5 * W) > MATCH_ATOL:
                raise RuntimeError(f"volume {v} not matched to one 2D surface ({best})")
            vols[v] = {"region": model.surf2d[best[0]]["region"], "from": best[0], "volume": m,
                       "centroid": [c[0], c[1], c[2]]}
        faces = {}
        for _, s in gmsh.model.getEntities(2):
            c = occ.getCenterOfMass(2, s)
            a = occ.getMass(2, s)
            up = [int(v) for v in gmsh.model.getAdjacencies(2, s)[0]]
            if abs(c[1]) < 1e-9 or abs(c[1] - W) < 1e-9:
                faces[s] = {"kind": "boundary", "name": "y_min" if abs(c[1]) < 1e-9 else "y_max", "area": a,
                            "n_adjacent": len(up), "centroid": [c[0], c[1], c[2]]}
                continue
            best = [k for k, r in model.curve2d.items() if abs(r["length"] * W - a) <= MATCH_RTOL * max(a, 1e-12)
                    and np.allclose(r["centroid"], [c[0], c[2]], atol=MATCH_ATOL)]
            if len(best) != 1:
                raise RuntimeError(f"face {s} not matched to one 2D curve ({best})")
            r = model.curve2d[best[0]]
            faces[s] = {k: r[k] for k in ("kind", "name") if k in r} | {"terminal": r.get("terminal"),
                                                                         "from": best[0], "area": a,
                                                                         "n_adjacent": len(up),
                                                                         "centroid": [c[0], c[1], c[2]]}
        lines = {}
        for term, (x, z) in contact_xz.items():
            tags = []
            for _, l in gmsh.model.getEntities(1):
                lo = np.array(gmsh.model.getBoundingBox(1, l))
                if np.allclose(lo[[0, 2]], [x, z], atol=1e-6) and np.allclose(lo[[3, 5]], [x, z], atol=1e-6) \
                        and abs(lo[4] - lo[1] - W) < 1e-6:
                    tags.append(int(l))
            lines[term] = tags
        model.checks["vols3d"] = vols
        model.checks["faces3d"] = faces
        pg = gmsh.model.addPhysicalGroup
        groups = {"regions": {}, "boundaries": {}, "interfaces": {}, "contact_lines": {}}
        for i, (nm, _) in enumerate(self.region_order()):
            ents = sorted(v for v, r in vols.items() if r["region"] == nm)
            groups["regions"][nm] = (REGION_ID0 + i, ents)
            pg(3, ents, REGION_ID0 + i, nm)
        for nm, gid in BOUNDARY_IDS.items():
            ents = sorted(s for s, r in faces.items() if r["kind"] in ("electrode", "boundary") and r["name"] == nm)
            if ents:
                groups["boundaries"][nm] = (gid, ents)
                pg(2, ents, gid, nm)
        gam = sorted(s for s, r in faces.items() if r["kind"] in ("gamma", "footprint"))
        groups["interfaces"]["gamma"] = (GAMMA_ID, gam)
        pg(2, gam, GAMMA_ID, "gamma")
        for k, cs in enumerate(self._own_curve_sheets()):
            ents = sorted(s for s, r in faces.items() if r["kind"] == "charge" and r["name"] == cs.name)
            groups["interfaces"][f"gamma_{cs.name}"] = (CHARGE_ID0 + k, ents)
            pg(2, ents, CHARGE_ID0 + k, f"gamma_{cs.name}")
        for term, tags in lines.items():
            groups["contact_lines"][term] = (CONTACT_LINE_IDS[term], tags)
            pg(1, tags, CONTACT_LINE_IDS[term], f"contact_line_{term}")
        model.checks["groups"] = groups

    # --- C-2 record ---------------------------------------------------------------------------------------------------
    def orientation_of(self, material: str) -> dict:
        over = dict(self.tpl.orientation)
        if material in over:
            spec = over[material]
        elif material == "SiC":
            spec = "follow_membrane" if self.tpl.curvature_mode == "membrane" else "fixed"
        else:
            spec = dielectric(material).orientation
        rec = {"spec": spec}
        if spec == "fixed":
            ax = list(dielectric(material).axis)
            rec["axis"] = ax if self.dim == 3 else [ax[0], ax[2]]
        elif spec in ("follow_offset_surface", "follow_membrane"):
            rec["field"] = "gamma_normal"              # analytic offset-surface normal n(xi), gamma_samples.csv
        return rec

    def _record(self, gmsh, model) -> dict:
        tpl, f = self.tpl, self.f
        groups = model.checks["groups"]
        dimc = self.dim
        meas = (lambda t: gmsh.model.occ.getMass(dimc, t))
        mats = dict(self.region_order())
        regions = []
        for nm, (gid, ents) in groups["regions"].items():
            regions.append({"id": gid, "name": nm, "material": mats[nm], "orientation": self.orientation_of(mats[nm]),
                            "entities": ents, "measure": float(sum(meas(t) for t in ents))})
        bkind = {"gate": ("electrode", "G"), "S_walls": ("electrode", "S"), "D_walls": ("electrode", "D"),
                 "back": ("electrode", "B") if tpl.back_boundary == "dirichlet" else ("neumann", None),
                 "top": ("neumann", None), "lateral": ("neumann", None), "y_min": ("neumann", None),
                 "y_max": ("neumann", None)}
        boundaries = []
        for nm, (gid, ents) in groups["boundaries"].items():
            k, term = bkind[nm]
            rec = {"id": gid, "name": nm, "kind": k, "entities": ents}
            if term:
                rec["terminal"] = term
            boundaries.append(rec)
        ents_of = model.checks["faces3d"] if self.dim == 3 else model.curve2d
        s_of = lambda x: float(self.profile.arc_length(np.array([x]), a=tpl.sheet_range[0])[0])  # noqa: E731
        segs = []
        for k, s in enumerate(tpl.segments):
            a, b = tpl.x_of(s.start), tpl.x_of(s.end)
            segs.append({"id": k + 1, "name": s.name, "material": s.material, "x": [a, b], "s": [s_of(a), s_of(b)],
                         "entities": sorted(t for t, r in ents_of.items() if r.get("kind") == "gamma"
                                            and r.get("name") == s.name)})
        fps = []
        contacts = []
        for c in tpl.contacts:
            xa, xb = ((f["contact_S_start"], f["contact_S_end"]) if c.terminal == "S"
                      else (f["contact_D_start"], f["contact_D_end"]))
            if c.kind == "top":
                fps.append({"terminal": c.terminal, "material": tpl.footprint_material, "x": [xa, xb],
                            "entities": sorted(t for t, r in ents_of.items() if r.get("kind") == "footprint"
                                               and r.get("terminal") == c.terminal)})
            gid, tags = groups["contact_lines"][c.terminal]
            contacts.append({"terminal": c.terminal, "kind": c.kind, "metal": c.metal, "height": c.height,
                             "x": [xa, xb], "line_x": f["contact_S_end"] if c.terminal == "S" else f["contact_D_start"],
                             "line_group": gid, "line_entities": tags})
        gid, gam = groups["interfaces"]["gamma"]
        interfaces = [{"id": GAMMA_ID, "name": "gamma", "kind": "transport", "entities": gam,
                       "x": list(tpl.sheet_range), "segments": segs, "footprints": fps, "contacts": contacts}]
        sheets = []
        for cs in tpl.charge_sheets:
            key = self.sheet_levels[cs.name]
            rec = {"name": cs.name, "kind": cs.kind, "parent": GAMMA_ID, "offset": cs.offset, "ranges": list(cs.ranges),
                   "x": [list(r) for r in tpl.charge_sheet_ranges(cs)], "params": dict(cs.params),
                   "coincident_with_gamma": key is None}
            if key is not None:
                nm = f"gamma_{cs.name}"
                gid, ents = groups["interfaces"][nm]
                interfaces.append({"id": gid, "name": nm, "kind": "charge", "parent": GAMMA_ID, "offset": cs.offset,
                                   "x": rec["x"], "entities": ents})
                rec["interface_id"] = gid
            sheets.append(rec)
        stack = []
        z = 0.0
        for i, l in enumerate(self.stack):
            stack.append({"name": l.name, "material": l.material, "thickness": l.thickness, "extent": l.extent,
                          "x": list(tpl.extent_range(l.extent)), "zeta": [z, z + l.thickness], "conformal": True,
                          "derived_from_EOT": l.derived, "eps_normal": l.eps_normal, "eps_inplane": l.eps_inplane,
                          "eps_override": l.eps_override})
            z += l.thickness
        sub = []
        z = 0.0
        for j, l in enumerate(reversed(self.substrate)):
            bottom_flat = j == len(self.substrate) - 1
            sub.append({"name": l.name, "material": l.material, "thickness": l.thickness,
                        "zeta": [None if bottom_flat else z - l.thickness, z], "conformal": not bottom_flat,
                        "flat_bottom_z": self.z_back if bottom_flat else None,
                        "eps_normal": l.eps_normal, "eps_inplane": l.eps_inplane})
            z -= l.thickness
        xs = np.linspace(*tpl.sheet_range, 20001)
        th = np.degrees(np.arctan(np.abs(self.profile.dz(xs))))
        kap = self.profile.curvature(xs)
        feature_points = sorted({f[k] for k in ("contact_S_start", "contact_S_end", "gate_start", "gate_end",
                                                "contact_D_start", "contact_D_end")})
        extrema = []
        if np.any(kap != 0):                     # bend extrema: local maxima of |kappa| and hill/valley tops
            k = np.abs(kap)
            extrema = [float(xs[i]) for i in np.nonzero((k[1:-1] > k[:-2]) & (k[1:-1] >= k[2:]))[0] + 1]
            d = self.profile.dz(xs)
            extrema += [float(xs[i]) for i in np.nonzero((d[:-1] > 0) & (d[1:] <= 0) | (d[:-1] < 0) & (d[1:] >= 0))[0]]
        rec = {
            "schema": SCHEMA, "dimension": self.dim, "units": "nm", "source": "template", "device": tpl.device,
            "coordinates": "(x, z)" if self.dim == 2 else "(x, y, z)",
            "template": {"L_g": tpl.L_g, "L_acc_S": tpl.L_acc_S, "L_acc_D": tpl.L_acc_D, "L_c": tpl.L_c,
                         "W": tpl.W, "margin": tpl.margin, "t_air": tpl.t_air, "t_gate_metal": tpl.t_gate_metal,
                         "back_boundary": tpl.back_boundary},
            "features": f, "box": {"x": list(self.box_x), "z": [self.z_back, self.z_top],
                                   **({"y": [0.0, tpl.W]} if self.dim == 3 else {})},
            "gate": {"x": [f["gate_start"], f["gate_end"]], "z_top": self.z_gate_top},
            "stack": {"gate_stack": stack, "substrate": sub, "EOT": self.eot_report},
            "regions": regions, "boundaries": boundaries, "interfaces": interfaces, "charge_sheets": sheets,
            "curve": {"profile": repr(self.profile), "bends": self.bend_records, "samples": "gamma_samples.csv",
                      **{k: self.curv_report[k] for k in ("R_min", "x_R_min", "max_slope", "max_angle_deg",
                                                          "R_required", "max_zeta_kappa", "self_intersections")},
                      "arc_length": s_of(tpl.sheet_range[1]), "curvature_extrema_x": sorted(set(extrema))},
            "curvature_mode": {"mode": tpl.curvature_mode, "theta_c_deg": tpl.theta_c_deg,
                               "dtheta_deg": tpl.dtheta_deg, "max_inclination_deg": float(th.max()),
                               "inclined_ranges": inclined_ranges(self.profile, *tpl.sheet_range, tpl.theta_c_deg)},
            "feature_points": feature_points, "size_hints": dict(tpl.size_hints),
            "files": {"brep": "geometry.brep", "samples": "gamma_samples.csv"},
        }
        return rec
