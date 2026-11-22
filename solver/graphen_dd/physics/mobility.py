"""Edge mobility models (TDD 4.6, 7.4): constant model (step 3) and the split 2D/3D
environment-aware model with high-field saturation evaluated per edge (step 8).

Interface (scaled units, mobility in units of mu0):

    model.edge(state, graph, phin, phip) -> (mu_n, dmu_n, mu_p, dmu_p)
        mu_*  : (E,) edge mobilities
        dmu_* : None (state independent) or (E, 6) derivatives w.r.t.
                (psi_k, psi_l, phi_k, phi_l, phi'_k, phi'_l) of the same carrier's edge (A-0202)
    model.vertex(graph) -> (mu_n_v, mu_p_v)   (N,) vertex mobilities used by contact conductance shares
    model.couples_carriers : bool  (True if mu depends on the other carrier -> extra Jacobian entries)
"""

from __future__ import annotations

import numpy as np


class ConstantMobility:
    """Constant (per edge) electron and hole mobilities, scaled by mu0."""

    couples_carriers = False

    def __init__(self, mu_n, mu_p):
        self.mu_n = mu_n
        self.mu_p = mu_p

    def edge(self, state, graph, phin=None, phip=None):
        E = graph.n_edges
        return (np.broadcast_to(np.asarray(self.mu_n, dtype=float), (E,)).copy(), None,
                np.broadcast_to(np.asarray(self.mu_p, dtype=float), (E,)).copy(), None)

    def vertex(self, graph):
        """Vertex mobility = mean of the incident edge mobilities (ASSUMPTION A-0301)."""
        E, N = graph.n_edges, graph.n_vertices
        out = []
        for mu in (self.mu_n, self.mu_p):
            mu_e = np.broadcast_to(np.asarray(mu, dtype=float), (E,))
            acc = np.zeros(N)
            cnt = np.zeros(N)
            for j in (0, 1):
                np.add.at(acc, graph.edges[:, j], mu_e)
                np.add.at(cnt, graph.edges[:, j], 1.0)
            out.append(acc / np.maximum(cnt, 1.0))
        return out[0], out[1]


class SplitEdgeMobility:
    """Split 2D/3D mobility with high-field saturation evaluated per Gamma edge (TDD 4.6, 5.11.6; step 8).

    transports : SheetTransport per sheet material id (physics/split_mobility.py)
    edge_envs  : ScatteringEnvironment per edge (from the normal-distance probe at the edge midpoints)
    ballistic  : if True, the ballistic term uses the length of the edge's segment, TDD 4.6 item 4: ``L_seg_m`` (per
                 edge, m) if given, else in 2D/1D the length of the contiguous run of polyline edges with the same
                 seg_e id (step 21: non-contiguous runs with equal ids are separate segments), in 3D/2D the total
                 length of the edges with that id (pass L_seg_m for extruded devices)
    Each carrier uses its own edge density n_bar = (n_k + n_l)/2 and driving force F = sqrt((dphi/h)^2 + F_min^2)
    with a mesh-independent F_min (default 1e-3 U_T / 1 um = 25.9 V/m; DEV-010: the TDD 5.11.6 value 1e-3 U_T/h grows
    as 1/h and saturates the velocity artificially on fine meshes); the mobility does not depend on the other carrier
    (couples_carriers = False).
    vsat_free  : optional bool mask per edge: edges evaluated at the low-field mobility (driving force F_min, no
                 velocity saturation), e.g. the few nm next to an edge contact, where the metal pins the sheet potential
                 and the depleted strip is crossed quasi-ballistically (step 21, A-2106: drift with v_sat there caps
                 the current at e n(contact) v_sat on the last edge and does not converge under mesh refinement)
    """

    couples_carriers = False

    def __init__(self, graph, transports, edge_envs, scaling, ballistic: bool = False,
                 vertex_density_cm2: float = 1e12, F_min_V_m: float | None = None, L_seg_m=None,
                 vsat_free=None):
        from dataclasses import replace

        from graphen_dd.physics.split_mobility import low_field_mobility

        self.scaling = scaling
        # DEV-010: driving-force floor in V/m, independent of the edge length
        self.F_min_V_m = 1e-3 * scaling.U_T / 1e-6 if F_min_V_m is None else float(F_min_V_m)
        E = graph.n_edges
        self.vsat_free = None if vsat_free is None else np.asarray(vsat_free, bool)
        if self.vsat_free is not None and self.vsat_free.shape != (E,):
            raise ValueError("vsat_free needs one flag per edge")
        if len(edge_envs) != E:
            raise ValueError("one ScatteringEnvironment per edge is required")
        L_seg = np.zeros(E)
        if ballistic and L_seg_m is not None:
            L_seg = np.asarray(L_seg_m, float).copy()
            if L_seg.shape != (E,):
                raise ValueError("L_seg_m needs one length per edge")
        elif ballistic and graph.dim == 2:
            # polyline edges are ordered: runs of consecutive edges with the same id
            brk = np.concatenate([[0], np.nonzero(np.diff(graph.seg_e))[0] + 1, [E]])
            for a, b in zip(brk[:-1], brk[1:]):
                L_seg[a:b] = graph.h[a:b].sum() * scaling.L0
        elif ballistic:
            for sid in np.unique(graph.seg_e):
                m = graph.seg_e == sid
                L_seg[m] = graph.h[m].sum() * scaling.L0
        mat_e = graph.mat_v[graph.edges[:, 0]]
        groups: dict = {}
        for e in range(E):
            env = edge_envs[e]
            key = (int(mat_e[e]), round(float(L_seg[e]), 15), round(env.kappa_env, 12),
                   tuple(np.round(env.imp_density, 3)), tuple(np.round(env.imp_distance, 15)),
                   tuple(np.round(env.rp_mu0, 9)), tuple(np.round(env.rp_distance, 15)),
                   tuple(np.round(env.so_energy, 30)), tuple(np.round(env.so_weight, 12)),
                   tuple(np.round(env.so_distance, 15)))
            groups.setdefault(key, []).append(e)
        self.groups = []
        for key, idx in groups.items():
            tr = transports[key[0]]
            if ballistic:
                tr = replace(tr, L_ballistic=key[1])
            self.groups.append((np.asarray(idx), tr, edge_envs[idx[0]]))
        # vertex mobility for contact conductance shares (A-0802): low-field mu at a reference density
        mu_e = np.zeros(E)
        for idx, tr, env in self.groups:
            mu_e[idx] = low_field_mobility(np.full(idx.size, vertex_density_cm2 * 1e4), tr, env)[0] / scaling.mu0
        acc, cnt = np.zeros(graph.n_vertices), np.zeros(graph.n_vertices)
        for j in (0, 1):
            np.add.at(acc, graph.edges[:, j], mu_e)
            np.add.at(cnt, graph.edges[:, j], 1.0)
        self._mu_v = acc / np.maximum(cnt, 1.0)

    def vertex(self, graph):
        return self._mu_v, self._mu_v

    def _carrier(self, dens, ddens, phi, graph, sgn):
        from graphen_dd.physics.split_mobility import field_mobility

        sc = self.scaling
        k, l = graph.edges[:, 0], graph.edges[:, 1]
        h = graph.h
        nbar = 0.5 * (dens[k] + dens[l])
        dphi = phi[l] - phi[k]
        Fmin = self.F_min_V_m * sc.L0 / sc.U_T                 # scaled (U_T / L0)
        F = np.sqrt((dphi / h) ** 2 + Fmin ** 2)
        dF_ddphi = dphi / h ** 2 / F
        if self.vsat_free is not None:
            F = np.where(self.vsat_free, Fmin, F)
            dF_ddphi = np.where(self.vsat_free, 0.0, dF_ddphi)
        mu = np.empty(graph.n_edges)
        dmu_dn = np.empty(graph.n_edges)
        dmu_dF = np.empty(graph.n_edges)
        for idx, tr, env in self.groups:
            m, dn, dF, _ = field_mobility(nbar[idx] * sc.N0, F[idx] * sc.U_T / sc.L0, tr, env)
            mu[idx], dmu_dn[idx], dmu_dF[idx] = m, dn, dF
        mu_h = mu / sc.mu0
        a = dmu_dn * sc.N0 / sc.mu0                      # d mu^ / d n^
        b = dmu_dF * (sc.U_T / sc.L0) / sc.mu0           # d mu^ / d F^
        dmu = np.zeros((graph.n_edges, 6))
        dmu[:, 0] = a * 0.5 * sgn * ddens[k]
        dmu[:, 1] = a * 0.5 * sgn * ddens[l]
        dmu[:, 2] = -a * 0.5 * sgn * ddens[k] - b * dF_ddphi
        dmu[:, 3] = -a * 0.5 * sgn * ddens[l] + b * dF_ddphi
        return mu_h, dmu

    def edge(self, state, graph, phin=None, phip=None):
        mu_n, dmu_n = self._carrier(state.n, state.dn, phin, graph, 1.0)
        mu_p, dmu_p = self._carrier(state.p, state.dp, phip, graph, -1.0)
        return mu_n, dmu_n, mu_p, dmu_p
