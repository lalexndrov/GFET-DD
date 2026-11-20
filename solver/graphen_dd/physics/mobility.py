"""Edge mobility models (TDD 4.6, 7.4).  Step 3 provides the constant model; the split 2D/3D
environment-aware model and high-field saturation follow in step 7.

Interface (scaled units, mobility in units of mu0):

    model.edge(state, graph) -> (mu_n, dmu_n, mu_p, dmu_p)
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

    def edge(self, state, graph):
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
