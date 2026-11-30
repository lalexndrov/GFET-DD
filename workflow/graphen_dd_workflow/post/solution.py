"""Solution-based post-processing of runner results (currents, cuts, R_acc, R_C, C_q).

``RunView(results.h5)`` rebuilds the structure of a run from the cached mesh and the stored deck (no re-simulation);
``state(entry, combo, k)`` returns a stored bias point.  On Gamma (2D/1D):

* cut quantities vs arc length: psi, phi_n, phi_p [V], n, p [cm^-2], E_F - E_ref = U_T eta_n [eV] (E_ref the Dirac
  point / conduction-band edge), C_q [F/m^2], edge currents J_n, J_p [A/m] and conductances;
* the conductivity-weighted quasi-Fermi potential phi_F = (sigma_n phi_n + sigma_p phi_p)/(sigma_n + sigma_p);
* R_acc W of an access segment: local integral int ds / (e (n mu_n + p mu_p)) and the drop of phi_F over the segment
  divided by J = I_D / W;
* R_C W = (V_contact - phi_F at the contact line) / J (contact model only, A-1603);
* virtual 4-point probe: sheet resistance from the phi_F difference of two Gamma points inside a segment;
* C_q = e^2 (dn/d eta_n + dp/d eta_p) / kT at a Gamma vertex;
* band diagram along the sheet [eV], on the common energy scale E = -q x (potential), where E = 0 is the Fermi level
  of a terminal at 0 V: band edges E_c, E_v (gapless sheet: both equal the Dirac point; band shifts included), the
  mid-gap point E_D = (E_c + E_v)/2 (the Dirac point of a gapped Dirac sheet), quasi-Fermi levels E_Fn = -q phi_n,
  E_Fp = -q phi_p.  The band edges follow the electrostatics, the quasi-Fermi levels give the occupation of the
  conduction band (E_Fn) and of the valence band (E_Fp); both are defined out of equilibrium.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from graphen_dd.constants import Q_E
from graphen_dd.post.currents import edge_currents, terminal_quantities


def band_energies(phin, phip, eta_n, eta_p, U_T: float) -> dict[str, np.ndarray]:
    """Band diagram on Gamma [eV] from scaled quasi-Fermi potentials and reduced energies.

    eta_n = (E_Fn - E_c)/kT and eta_p = (E_v - E_Fp)/kT with E_Fn = -kT phi_n, E_Fp = -kT phi_p (scaled), so
    E_c = -kT (phi_n + eta_n) and E_v = kT (eta_p - phi_p); the band constants and band shifts enter through eta.
    """
    E_c = -(phin + eta_n) * U_T
    E_v = (eta_p - phip) * U_T
    return {"E_c_eV": E_c, "E_v_eV": E_v, "E_D_eV": 0.5 * (E_c + E_v), "E_Fn_eV": -phin * U_T, "E_Fp_eV": -phip * U_T}


class RunView:
    def __init__(self, results: str | Path):
        import h5py

        from graphen_dd_workflow.build import build_structure
        from graphen_dd_workflow.deck import deck_of_results
        from graphen_dd_workflow.meshing.io import load_mesh
        from graphen_dd_workflow.runner import Runner, geometry_key, mesh_key

        self.path = Path(results)
        with h5py.File(self.path, "r") as f:
            self.deck = deck_of_results(f.attrs["deck"])
            self.W_m = float(f.attrs["W_m"])
        workdir = self.path.resolve().parents[2]
        r = Runner(workdir)
        gk = geometry_key(self.deck, r.codes)
        mk = mesh_key(self.deck, gk, r.codes)
        self.mesh_dir = workdir / "cache" / "mesh" / mk[:16]
        self.lm = load_mesh(self.mesh_dir, workdir / "cache" / "geometry" / gk[:16] / "geometry.json")
        self.st = build_structure(self.deck, self.lm)
        self.sc = self.st.scaling

    # --- data access ------------------------------------------------------------------------------------------------
    def state(self, entry: str, combo: int, k: int) -> tuple[np.ndarray, dict]:
        import h5py

        with h5py.File(self.path, "r") as f:
            g = f[f"{entry}/{combo:02d}/p{k:04d}"]
            u = g["u"][...]
            Vs = json.loads(g.attrs["V_scaled"])
            V = json.loads(g.attrs["V"])
        self.st.asm.V.update(Vs)
        return u, V

    def iv(self, entry: str, combo: int = 0) -> tuple[list[str], np.ndarray]:
        import h5py

        with h5py.File(self.path, "r") as f:
            ds = f[f"{entry}/{combo:02d}/iv"]
            return json.loads(ds.attrs["columns"]), ds[...]

    def charges(self, entry: str, combo: int = 0) -> list[dict]:
        import h5py

        out = []
        with h5py.File(self.path, "r") as f:
            g = f[f"{entry}/{combo:02d}"]
            for pn in sorted(k for k in g if k.startswith("p")):
                out.append(json.loads(g[pn].attrs["charges"]))
        return out

    # --- Gamma cut ----------------------------------------------------------------------------------------------------
    def gamma_profile(self, u: np.ndarray) -> dict:
        a, sc = self.st.asm, self.sc
        sh = self.st.sheet
        g = sh.graph
        d = a.dofmap
        psi = u[d.slice("psi")][g.verts]
        pn, pp = u[d.slice("phin")], u[d.slice("phip")]
        a.residual_jacobian(u, False)
        st = a.last["eval"].state
        k, l = g.edges[:, 0], g.edges[:, 1]
        mn, _, mp, _ = sh.mobility.edge(st, g, pn, pp)
        mu_n, mu_p = np.asarray(mn, float) * sc.mu0, np.asarray(mp, float) * sc.mu0
        n_m2, p_m2 = st.n * sc.N0, st.p * sc.N0
        # edge conductivities with the logarithmic mean of the vertex densities (exponential profiles)
        lm = lambda x: np.where(np.abs(x[l] - x[k]) > 1e-12 * x[k],                     # noqa: E731
                                (x[l] - x[k]) / np.log(np.maximum(x[l], 1e-300) / np.maximum(x[k], 1e-300)),
                                x[k])
        sig_n, sig_p = Q_E * lm(n_m2) * mu_n, Q_E * lm(p_m2) * mu_p
        ec = edge_currents(a, u, 1.0)
        sv_n = np.zeros(g.n_vertices)
        sv_p = np.zeros(g.n_vertices)
        np.add.at(sv_n, k, 0.5 * sig_n)
        np.add.at(sv_n, l, 0.5 * sig_n)
        np.add.at(sv_p, k, 0.5 * sig_p)
        np.add.at(sv_p, l, 0.5 * sig_p)
        sv = sv_n + sv_p
        with np.errstate(invalid="ignore", divide="ignore"):
            phiF = np.where(sv > 0, (sv_n * pn + sv_p * pp) / sv, 0.5 * (pn + pp)) * sc.U_T     # empty sheet: mean
        return {"s": g.s.copy(), "x": g.X[:, 0].copy(), "z": g.X[:, 1].copy(), "psi": psi * sc.U_T,
                "phi_n": pn * sc.U_T, "phi_p": pp * sc.U_T, "phi_F": phiF, "n_cm2": n_m2 * 1e-4, "p_cm2": p_m2 * 1e-4,
                "EF_minus_Eref_eV": st.eta_n * sc.U_T, "C_q": Q_E * sc.N0 * (st.dn + st.dp) / sc.U_T,
                **band_energies(pn, pp, st.eta_n, st.eta_p, sc.U_T),
                "segment": np.asarray(self.lm.gamma["segment"]), "edge_h": g.h.copy(), "sigma_edge": sig_n + sig_p,
                "J_n": ec["n"], "J_p": ec["p"], "J": ec["total"], "edges": g.edges.copy()}

    def drain_current(self, u) -> float:
        """I_D per unit width [A/m] (positive into the drain)."""
        return terminal_quantities(self.st.asm, u, self.W_m)["current"]["D"] / self.W_m

    # --- extraction ---------------------------------------------------------------------------------------------------
    def segment_s(self, segment: str) -> tuple[float, float]:
        """Arc-length range of a Gamma segment (geometry record; s = 0 at the start of Gamma)."""
        seg = [x for x in self.lm.geometry["interfaces"][0]["segments"] if x["name"] == segment][0]
        return float(seg["s"][0]), float(seg["s"][1])

    def access_resistance(self, u, segment: str) -> dict:
        pr = self.gamma_profile(u)
        sa, sb = self.segment_s(segment)
        sm = 0.5 * (pr["s"][pr["edges"][:, 0]] + pr["s"][pr["edges"][:, 1]])
        e = np.nonzero((sm > sa) & (sm < sb))[0]
        local = float(np.sum(pr["edge_h"][e] * 1e-9 / pr["sigma_edge"][e]))                    # ohm m
        J = abs(float(np.mean(pr["J"][e])))                                                     # A/m
        fa, fb = np.interp([sa, sb], pr["s"], pr["phi_F"])
        return {"local_ohm_um": local * 1e6, "drop_ohm_um": float(abs(fb - fa)) / J * 1e6, "J_A_m": J,
                "length_nm": sb - sa}

    def contact_resistance(self, u, V: dict, terminal: str) -> float:
        pr = self.gamma_profile(u)
        k = int(self.lm.gamma["contact_line"][terminal])
        J = abs(self.drain_current(u))
        return abs(V[terminal] - pr["phi_F"][k]) / J * 1e6                                    # ohm um

    def virtual_probe(self, u, segment: str, fractions=(0.3, 0.7)) -> dict:
        pr = self.gamma_profile(u)
        sa, sb = self.segment_s(segment)
        s1, s2 = sa + fractions[0] * (sb - sa), sa + fractions[1] * (sb - sa)
        f1, f2 = np.interp([s1, s2], pr["s"], pr["phi_F"])
        J = abs(self.drain_current(u))
        R4 = abs(f2 - f1) / J / ((s2 - s1) * 1e-9)                                             # ohm / sq
        e = np.nonzero((0.5 * (pr["s"][pr["edges"][:, 0]] + pr["s"][pr["edges"][:, 1]]) > s1)
                       & (0.5 * (pr["s"][pr["edges"][:, 0]] + pr["s"][pr["edges"][:, 1]]) < s2))[0]
        Rloc = float(np.sum(pr["edge_h"][e] / pr["sigma_edge"][e]) / np.sum(pr["edge_h"][e]))
        return {"R_sh_4pt": R4, "R_sh_local": Rloc, "s": [float(s1), float(s2)]}

    def quantum_capacitance(self, u, where: str = "channel_center") -> float:
        pr = self.gamma_profile(u)
        if where == "channel_center":
            sa, sb = self.segment_s("channel")
            k = int(np.argmin(np.abs(pr["s"] - 0.5 * (sa + sb))))
        else:
            k = int(where)
        return float(pr["C_q"][k])
