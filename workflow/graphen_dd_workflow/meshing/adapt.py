"""Adaptivity loop (MR-9; DEV-009: gmsh regeneration instead of MMG metric adaptation).

Per cycle: solve -> per-edge indicator on Gamma -> new Gamma size map -> regenerate the geometry's mesh (same
template, ``MeshSpec.size_map``) -> transfer the solution (P1 interpolation of psi on the old triangulation, linear
interpolation of phi_n / phi_p along xi) -> Newton from the transferred state.

Indicator (scaled, U_T units): eta_kl = |d psi| + |d phi_n| + |d phi_p| + |d ln n| + |d ln p| over the edge; the new
edge size is h_kl * clip(tol / eta_kl, 1/2, 2), bounded by [h_min, h_max] (graded by the Lipschitz smoothing of
``sizing.gamma_size``).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np


def transfer_state(old, u_old: np.ndarray, new) -> np.ndarray:
    """old / new: (MeshResult, Structure).  Returns the state vector of ``new`` interpolated from ``u_old``."""
    import matplotlib.tri as mtri
    from scipy.spatial import cKDTree

    (r0, s0), (r1, s1) = old, new
    d0, d1 = s0.asm.dofmap, s1.asm.dofmap
    psi0 = u_old[d0.slice("psi")]
    m0, m1 = r0.mesh, r1.mesh
    tri = mtri.Triangulation(m0.X[:, 0], m0.X[:, 1], m0.cells)
    f = mtri.LinearTriInterpolator(tri, psi0)
    psi1 = np.asarray(f(m1.X[:, 0], m1.X[:, 1]).filled(np.nan))
    bad = ~np.isfinite(psi1)
    if bad.any():                                                   # boundary round-off: nearest old vertex
        _, j = cKDTree(m0.X).query(m1.X[bad])
        psi1[bad] = psi0[j]
    u1 = np.zeros(d1.n)
    u1[d1.slice("psi")] = psi1
    xi0, xi1 = r0.gamma["xi"], r1.gamma["xi"]
    for fld in ("phin", "phip"):
        u1[d1.slice(fld)] = np.interp(xi1, xi0, u_old[d0.slice(fld)])
    return u1


def gamma_indicator(res, struct, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xi midpoints, edge lengths h, indicator eta) of the Gamma edges."""
    a = struct.asm
    d = a.dofmap
    g = struct.sheet.graph
    psi = u[d.slice("psi")][g.verts]
    pn, pp = u[d.slice("phin")], u[d.slice("phip")]
    a.residual_jacobian(u, False)
    st = a.last["eval"].state
    k, l = g.edges[:, 0], g.edges[:, 1]
    eta = (np.abs(psi[l] - psi[k]) + np.abs(pn[l] - pn[k]) + np.abs(pp[l] - pp[k])
           + np.abs(np.log(st.n[l] / st.n[k])) + np.abs(np.log(st.p[l] / st.p[k])))
    xi = res.gamma["xi"]
    return 0.5 * (xi[k] + xi[l]), g.h, eta


def new_size_map(xm, h, eta, tol: float, h_min: float, h_max: float):
    hn = np.clip(h * np.clip(tol / np.maximum(eta, 1e-300), 0.5, 2.0), h_min, h_max)
    o = np.argsort(xm)
    return xm[o], hn[o]


def adapt_loop(mesh_fn, build_fn, solve_fn, spec0, cycles: int = 4, tol: float = 0.5, h_min: float = 0.5,
               h_max: float = 20.0) -> list[dict]:
    """mesh_fn(spec) -> MeshResult; build_fn(res) -> Structure; solve_fn(struct, u0 or None) -> (u, info dict).

    Returns per cycle: N_Gamma, N, quantity of interest (info['qoi']), Newton iterations from the transferred state,
    the size map used."""
    out = []
    spec = spec0
    prev = None                                     # ((MeshResult, Structure), state) of the previous cycle
    for c in range(cycles + 1):
        res = mesh_fn(spec)
        st = build_fn(res)
        u0 = transfer_state(prev[0], prev[1], (res, st)) if prev else None
        u, info = solve_fn(st, u0)
        xm, h, eta = gamma_indicator(res, st, u)
        out.append({"cycle": c, "n_gamma": int(res.gamma["order"].size), "n": int(res.mesh.n_vertices),
                    "xi": res.gamma["xi"].copy(), "h": h.copy(), "xm": xm, "eta": eta, "eta_max": float(eta.max()),
                    **info})
        prev = ((res, st), u)
        xs, hs = new_size_map(xm, h, eta, tol, h_min, h_max)
        spec = replace(spec, size_map=(xs, hs), h_gamma=h_max, h_fine=h_max, extra_features=())
    return out
