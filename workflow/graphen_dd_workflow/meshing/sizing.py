"""Mesh size specification and the node distribution on Gamma (MR-3 / MR-4 / MR-5 / MR-8).

The Gamma size function h(xi) (xi = foot-point abscissa of the curved sheet) is the minimum of

* h_gamma in the sheet range (channel, access, footprints; MR-3: <= 5 nm, deck default 2 nm),
* h_fine within +-fine_radius of every feature point (gate edges, contact edges, segment junctions; MR-3: 1-2 nm),
* curv_frac / |kappa(xi)| on bends (MR-3: h <= R/10),
* h_margin outside the sheet (substrate surface in the lateral margins and under edge-contact blocks),
* an optional adaptivity size map h_map(xi) (MR-9),

made Lipschitz-continuous with slope ``grading`` (|dh/dxi| <= grading, i.e. a geometric growth factor ~1 + grading
between neighbouring edges).  Every conformal level of the shell uses the same xi nodes, so the shell rows are exact
offsets Gamma(xi_i) + zeta n(xi_i) (2D/1D pipeline, step 2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class MeshSpec:
    h_gamma: float = 2.0                 # Gamma spacing in the sheet range [nm]
    h_fine: float = 1.0                  # near feature points
    fine_radius: float = 30.0
    curv_frac: float = 0.1               # h <= curv_frac * R (MR-3)
    h_margin: float = 20.0               # Gamma level outside the sheet range
    grading: float = 0.2                 # Lipschitz slope of h(xi)
    min_layers: int = 3                  # element layers per conformal layer (MR-4)
    min_layers_thin: int = 2             # ... for layers thinner than thin_t (2 nm WSe2)
    thin_t: float = 2.5
    h_layer: float | None = None         # optional max element thickness in the shell (default: h_gamma)
    layers: dict = field(default_factory=dict)   # per-layer-name override of the element-layer count
    h_back: float = 50.0                 # MR-5: substrate size at the back plane
    h_top: float = 100.0                 # MR-5: air size at the top of the box
    bulk_grading: float = 0.3            # growth of the bulk size with the distance from the shell
    extra_features: tuple = ()           # additional feature abscissae
    size_map: object = None              # callable h_map(xi) or (xi, h) samples (adaptivity)
    h_y: float = 25.0                    # 3D extruded: spacing along y (MR-8: 20-50 nm)
    algorithm2d: int = 6                 # gmsh Frontal-Delaunay for the unstructured remainder

    def layer_count(self, name: str, thickness: float) -> int:
        if name in self.layers:
            return int(self.layers[name])
        nmin = self.min_layers_thin if thickness < self.thin_t else self.min_layers
        hl = self.h_layer or self.h_gamma
        return max(nmin, int(math.ceil(thickness / hl - 1e-9)))


def _map_values(size_map, xs):
    if size_map is None:
        return np.full(xs.size, np.inf)
    if callable(size_map):
        return np.asarray(size_map(xs), float)
    xm, hm = size_map
    return np.interp(xs, np.asarray(xm, float), np.asarray(hm, float))


def gamma_size(model, spec: MeshSpec, dx: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Samples (xi, h(xi)) over the whole box width."""
    tpl, p = model.template, model.profile
    a, b = model.builder.box_x
    xs = np.linspace(a, b, int(math.ceil((b - a) / dx)) + 1)
    sa, sb = tpl.sheet_range
    h = np.where((xs >= sa - 1e-9) & (xs <= sb + 1e-9), spec.h_gamma, spec.h_margin)
    feats = list(model.data["feature_points"]) + [tpl.x_of(s.start) for s in tpl.segments] + list(spec.extra_features)
    for fx in feats:
        h = np.where(np.abs(xs - fx) <= spec.fine_radius, np.minimum(h, spec.h_fine), h)
    k = np.abs(p.curvature(xs))
    h = np.where(k > 0, np.minimum(h, spec.curv_frac / np.maximum(k, 1e-300)), h)
    h = np.minimum(h, _map_values(spec.size_map, xs))
    # Lipschitz smoothing: h(x) = min_y h0(y) + g |x - y|  (two sweeps)
    g = spec.grading * dx
    for i in range(1, h.size):
        h[i] = min(h[i], h[i - 1] + g)
    for i in range(h.size - 2, -1, -1):
        h[i] = min(h[i], h[i + 1] + g)
    return xs, h


def nodes_on(xs: np.ndarray, h: np.ndarray, a: float, b: float, w: np.ndarray | None = None) -> np.ndarray:
    """Nodes on [a, b] equidistributed in the metric N(xi) = int w / h dxi (both ends included); w = ds/dxi =
    sqrt(1 + z'^2) makes h an arc length on Gamma (MR-3 is stated for edge lengths)."""
    m = (xs >= a - 1e-12) & (xs <= b + 1e-12)
    xx = np.unique(np.concatenate([[a], xs[m], [b]]))
    hh = np.interp(xx, xs, h) / (np.interp(xx, xs, w) if w is not None else 1.0)
    N = np.concatenate([[0.0], np.cumsum(0.5 * (1 / hh[1:] + 1 / hh[:-1]) * np.diff(xx))])
    n = max(1, int(math.ceil(N[-1] - 1e-9)))
    t = np.linspace(0.0, N[-1], n + 1)
    out = np.interp(t, N, xx)
    out[0], out[-1] = a, b
    return out
