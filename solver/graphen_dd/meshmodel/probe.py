"""Normal-distance environment probe (TDD 4.6, 7.3 EnvironmentProbe, PS 3.2).

For a point x on Gamma with unit normal n (gate side = +n), rays x + t s n (s = +1 'above', s = -1 'below'),
0 < t <= d_max, are clipped against every candidate triangle of the bulk mesh (Cyrus-Beck clipping of a segment by a
convex polygon), giving the ordered layer stack along each side: (region, material, entry distance, thickness).  The
probe stops at the first electrode (a metal region or a boundary facet whose vertices belong to an electrode) and
also reports crossings of charge-sheet interfaces (e.g. 'gamma_TOS').  Distances are in mesh units (L0 = nm).

2D meshes clip rays against triangles, 3D meshes against tetrahedra (four face planes); electrode / charge-sheet
facets are segments (2D) or triangles (3D, Moeller-Trumbore).

``scattering_environment`` turns a probe result into the ScatteringEnvironment of the split mobility model
(physics/split_mobility.py) using a rule table for charged-impurity planes:

    ("gamma", material)        -> plane at d = 0 when the first layer on a side is `material`
    (material_a, material_b)   -> plane at the a/b interface met along the ray
    ("interface", name)        -> plane at a crossed charge-sheet interface
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from graphen_dd.meshmodel.model import MeshModel
from graphen_dd.physics.materials import dielectric, load_database

DEFAULT_IMPURITY_RULES = {
    ("gamma", "SiO2"): "SiO2_graphene",
    ("gamma", "HfO2"): "HfO2_graphene_D1",
    ("WSe2", "HfO2"): "HfO2_on_WSe2_D2",
    ("gamma", "hBN"): "hBN",
    ("gamma", "Al2O3"): "AlOx_defective",
    ("interface", "gamma_TOS"): "TOS",
}


@dataclass
class LayerHit:
    region: str
    material: str
    entry: float
    thickness: float


@dataclass
class SideProbe:
    layers: list[LayerHit] = field(default_factory=list)
    electrode: tuple[str, float] | None = None          # (terminal, distance)
    interfaces: list[tuple[str, float]] = field(default_factory=list)

    @property
    def contact_material(self) -> str:
        return self.layers[0].material if self.layers and self.layers[0].entry < 1e-9 else "vacuum"


@dataclass
class ProbeResult:
    point: np.ndarray
    normal: np.ndarray
    above: SideProbe
    below: SideProbe


class EnvironmentProbe:
    """Ray-casting probe on a 2D (triangles) or 3D (tetrahedra) MeshModel."""

    def __init__(self, mesh: MeshModel, electrodes: dict[str, np.ndarray] | None = None, d_max: float = 10.0,
                 interfaces: tuple[str, ...] = ()):
        self.mesh, self.d_max = mesh, float(d_max)
        self.dim = mesh.dim
        self.T = mesh.X[mesh.cells]                                    # (M, dim + 1, dim)
        self.lo, self.hi = self.T.min(axis=1), self.T.max(axis=1)
        self.region_names = np.array([mesh.region_name(r) for r in mesh.cell_region], dtype=object)
        self.materials = mesh.cell_materials()
        self.electrodes = {k: set(np.asarray(v).tolist()) for k, v in (electrodes or {}).items()}
        # region -> terminal for metal regions whose vertices are electrode vertices
        self.region_terminal = {}
        for rid, name in mesh.tags["cell_regions"].items():
            if mesh.material_of_region(name) == "metal":
                vs = set(mesh.vertices_of_regions(name).tolist())
                for term, ev in self.electrodes.items():
                    if vs and vs <= ev:
                        self.region_terminal[name] = term
        bf = mesh.boundary_facets
        self.el_facets = [(term, mesh.X[bf[i]]) for i in range(len(bf)) for term, ev in self.electrodes.items()
                          if all(int(v) in ev for v in bf[i])]
        self.if_facets = []
        for name in interfaces:
            iid = mesh._id_of("facet_interfaces", name)
            for f in mesh.interface_facets[mesh.interface_id == iid]:
                self.if_facets.append((name, mesh.X[f]))

    # --- geometry -----------------------------------------------------------------------------------
    def _clip(self, p: np.ndarray, s: np.ndarray, L: float):
        """Intervals [t0, t1] of the segment p + t s (0 <= t <= L) inside candidate triangles."""
        q = p + L * s
        bl, bh = np.minimum(p, q) - 1e-12, np.maximum(p, q) + 1e-12
        cand = np.nonzero(np.all(self.hi >= bl, axis=1) & np.all(self.lo <= bh, axis=1))[0]
        T = self.T[cand]
        t0 = np.zeros(cand.size)
        t1 = np.full(cand.size, L)
        for a, nrm in self._faces(T):
            num = np.einsum("ij,ij->i", nrm, a - p)                 # n.(a - p)
            den = np.einsum("ij,j->i", nrm, s)                      # n.s
            with np.errstate(divide="ignore", invalid="ignore"):
                t = num / den
            ent = den < -1e-15                                       # entering
            ext = den > 1e-15                                        # exiting
            par = ~(ent | ext)
            t0 = np.where(ent, np.maximum(t0, t), t0)
            t1 = np.where(ext, np.minimum(t1, t), t1)
            outside = par & (num < -1e-12)                          # parallel and outside this face
            t1 = np.where(outside, -1.0, t1)
        ok = t1 - t0 > 1e-9 * max(L, 1.0)
        order = np.argsort(t0[ok])
        return cand[ok][order], t0[ok][order], t1[ok][order]

    def _faces(self, T):
        """[(point on face, outward normal)] of the cells T (M, dim + 1, dim): triangle edges (CCW) or tet faces."""
        out = []
        if self.dim == 2:
            for j in range(3):
                a, b = T[:, j], T[:, (j + 1) % 3]
                e = b - a
                out.append((a, np.stack([e[:, 1], -e[:, 0]], axis=1)))
            return out
        for j in range(4):
            idx = [i for i in range(4) if i != j]
            a, b, c = T[:, idx[0]], T[:, idx[1]], T[:, idx[2]]
            n = np.cross(b - a, c - a)
            flip = np.einsum("ij,ij->i", n, T[:, j] - a) > 0         # point away from the opposite vertex
            n[flip] *= -1.0
            out.append((a, n))
        return out

    def _seg_hit(self, p, s, L, seg):
        """Ray parameter t of the intersection with a facet (segment (2, 2) or triangle (3, 3)), or None."""
        if self.dim == 3:
            return self._tri_hit(p, s, L, seg)
        a, b = seg
        e = b - a
        den = s[0] * (-e[1]) - s[1] * (-e[0])
        if abs(den) < 1e-15:
            return None
        rhs = a - p
        t = (rhs[0] * (-e[1]) - rhs[1] * (-e[0])) / den
        u = (s[0] * rhs[1] - s[1] * rhs[0]) / den
        if 1e-9 < t <= L + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
            return float(t)
        return None

    @staticmethod
    def _tri_hit(p, s, L, tri):
        """Moeller-Trumbore ray / triangle intersection."""
        a, b, c = tri
        e1, e2 = b - a, c - a
        h = np.cross(s, e2)
        det = float(e1 @ h)
        if abs(det) < 1e-15:
            return None
        f = 1.0 / det
        q = p - a
        u = f * float(q @ h)
        qe = np.cross(q, e1)
        v = f * float(s @ qe)
        t = f * float(e2 @ qe)
        if 1e-9 < t <= L + 1e-9 and u >= -1e-9 and v >= -1e-9 and u + v <= 1 + 1e-9:
            return t
        return None

    def _side(self, p, s) -> SideProbe:
        L = self.d_max
        cells, t0, t1 = self._clip(p, s, L)
        out = SideProbe()
        layers: list[LayerHit] = []
        end = 0.0
        for c, a, b in zip(cells, t0, t1):
            reg, mat = self.region_names[c], self.materials[c]
            if reg in self.region_terminal:
                out.electrode = (self.region_terminal[reg], float(a))
                break
            # a ray running along mesh edges lies in two triangles: merge/trim overlapping intervals
            if b <= end + 1e-9:
                continue
            a = max(a, end)
            if layers and layers[-1].region == reg and a - end < 1e-6:
                layers[-1].thickness = float(b - layers[-1].entry)
            else:
                layers.append(LayerHit(reg, mat, float(a), float(b - a)))
            end = b
        reach = out.electrode[1] if out.electrode else (layers[-1].entry + layers[-1].thickness if layers else 0.0)
        if out.electrode is None and reach < L - 1e-6:
            for term, seg in self.el_facets:
                t = self._seg_hit(p, s, L, seg)
                if t is not None and abs(t - reach) < 1e-6:
                    out.electrode = (term, t)
                    break
        out.layers = layers
        for name, seg in self.if_facets:
            t = self._seg_hit(p, s, L, seg)
            if t is not None and t <= reach + 1e-9:
                if not any(n == name and abs(t - tt) < 1e-6 for n, tt in out.interfaces):   # shared facet vertex
                    out.interfaces.append((name, t))
        out.interfaces.sort(key=lambda x: x[1])
        return out

    def probe(self, point, normal) -> ProbeResult:
        p, n = np.asarray(point, float), np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        return ProbeResult(p, n, self._side(p, n), self._side(p, -n))

    def probe_vertices(self, graph) -> list[ProbeResult]:
        return [self.probe(graph.X[k], graph.normal[k]) for k in range(graph.n_vertices)]

    def probe_edges(self, graph) -> list[ProbeResult]:
        """Probe at edge midpoints with the edge normal oriented like the vertex normals (gate side); in 3D the
        normalised mean of the two vertex normals."""
        out = []
        if graph.dim == 3:
            for k, l in graph.edges:
                n = graph.normal[k] + graph.normal[l]
                out.append(self.probe(0.5 * (graph.X[k] + graph.X[l]), n / np.linalg.norm(n)))
            return out
        for k, l in graph.edges:
            t = graph.X[l] - graph.X[k]
            nrm = np.array([-t[1], t[0]]) / np.linalg.norm(t)
            if nrm @ (graph.normal[k] + graph.normal[l]) < 0:
                nrm = -nrm
            out.append(self.probe(0.5 * (graph.X[k] + graph.X[l]), nrm))
        return out


# --- probe -> scattering environment -------------------------------------------------------------------------
def _kappa(material: str) -> float:
    d = dielectric(material)
    return math.sqrt(d.eps_normal * d.eps_inplane)


def scattering_environment(res: ProbeResult, rules: dict | None = None, phases: dict | None = None,
                           L0: float = 1e-9, include_polar: bool = True, include_impurities: bool = True,
                           remote_phonon_mobility: bool = True):
    """ScatteringEnvironment of the split mobility model from one probe result (distances converted to m).

    include_polar: SO modes of polar dielectrics within reach (for v_sat); remote_phonon_mobility: also add their
    remote-phonon scattering to the low-field Matthiessen sum (False for a constant mu0 with saturation only).
    """
    from graphen_dd.physics.split_mobility import ScatteringEnvironment, so_coupling

    rules = DEFAULT_IMPURITY_RULES if rules is None else rules
    db = load_database()
    kappa = 0.5 * (_kappa(res.above.contact_material) + _kappa(res.below.contact_material))
    dens, dist = [], []
    mu0, rpd, en, wt, sod = [], [], [], [], []
    for side in (res.above, res.below):
        prev = "gamma"
        if include_impurities:
            for lay in side.layers:
                plane = rules.get((prev, lay.material))
                if plane is not None and prev != lay.material:
                    dens.append(db["impurity_planes"][plane]["density_cm2"] * 1e4)
                    dist.append(lay.entry * L0)
                prev = lay.material
            for name, t in side.interfaces:
                plane = rules.get(("interface", name))
                if plane is not None:
                    dens.append(db["impurity_planes"][plane]["density_cm2"] * 1e4)
                    dist.append(t * L0)
        if include_polar:
            seen = set()
            for lay in side.layers:
                if lay.material in db["remote_phonons"] and lay.material not in seen:
                    seen.add(lay.material)
                    rp = db["remote_phonons"][lay.material]
                    if remote_phonon_mobility:
                        mu0.append(rp["mu_rp0_cm2"] * 1e-4)
                        rpd.append(lay.entry * L0)
                    modes = rp["so_modes_meV"]
                    if isinstance(modes, dict):
                        modes = modes[(phases or {}).get(lay.material, rp.get("default_phase"))]
                    g = so_coupling(rp["eps0"], rp["eps_inf"])
                    for m in modes:
                        en.append(m * 1e-3 * 1.602176634e-19)
                        wt.append(g * m)
                        sod.append(lay.entry * L0)
    a = np.asarray
    return ScatteringEnvironment(kappa, a(dens, float), a(dist, float), a(mu0, float), a(rpd, float), a(en, float),
                                 a(wt, float), a(sod, float))
