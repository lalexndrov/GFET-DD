"""Deck + mesh -> solver structure (physics binding of the runner).

Supported in step 16 (the benchmark steps 19-21 extend the list; anything else raises ``NotSupported`` with the
step that adds it):

* statistics S1 (clean Dirac cone), S1b / S1p (puddle model from n0, A-0105), S2 (gapped parabolic: E_g, m*, chi);
* effective layer permittivities (eps / C_e, isotropic, per material);
* mobility 'constant' per environment (edge value: harmonic mean of the two vertex environments); with v_sat
  'dorgan' / 'constant' or mobility 'split_2d3d' in any environment: SplitEdgeMobility with the per-edge
  scattering environment of the normal-distance probe (step 8);
* recombination none / R1 (tau_r) / R2 (SRH, tau = tau_n);
* junctions between segments of different sheet material: 'sg' | 'te' | 'tfe' (deck ``junctions.default``);
* charge sheets: fixed on Gamma (``sigma`` [e cm^-2] or ``calibrate_to_p``: polarization doping), TOS Gaussian
  acceptor band on its offset interface (occupancy from the projected graphene hole quasi-Fermi level), amphoteric
  D_it on gapped segments (uniform / gaussian_midgap / band_tails; n_tr);
* contacts: lumped_line / ideal at the contact line, distributed_ohmic footprint (Robin gap d_gap / eps_gap);
* electrodes: back plane (Dirichlet or Neumann), gate boundary, contact pads / edge blocks (S_walls / D_walls).
  Owner decision (step 15/16): metal walls and pad tops are Dirichlet psi electrodes *except* their vertices on Gamma -
  the sheet couples to the metal only through the contact model.  # ASSUMPTION: A-1603
"""

from __future__ import annotations

import numpy as np

from graphen_dd.constants import EPS0, PHI0_EV, Q_E, T_DEFAULT
from graphen_dd.core.assembler import CoupledAssembler
from graphen_dd.core.poisson import Electrode, stiffness
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.devtools.cases import Structure, graphene, seg
from graphen_dd.meshmodel.orientation import cell_permittivity
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.physics.contacts import EdgeContact, FootprintContact
from graphen_dd.physics.materials import dielectric
from graphen_dd.physics.mobility import ConstantMobility
from graphen_dd.physics.recombination import FermiLevelRelaxation, srh_for_material
from graphen_dd.physics.sheets import fixed_on_gamma


class NotSupported(NotImplementedError):
    pass


def sheet_material(env, T: float = T_DEFAULT):
    """Sheet material of one environment at the deck temperature T [K]."""
    if env.statistics == "S1":
        return graphene("S1", T=T)
    if env.statistics in ("S1b", "S1p"):
        n0 = env.n0 if env.n0 is not None else 5e11
        try:
            return graphene("S1p", n0, T=T)
        except ValueError:
            # ASSUMPTION: A-2004 n0 below the thermal density 2 n_i (graphene on hBN, sigma_p = 25 meV is a T = 0
            # estimate): the thermal carriers dominate the puddle floor -> clean Dirac cone S1 (as in step 9).
            # The test uses n0 at 300 K (A-0106), so the choice does not depend on the deck temperature.
            return graphene("S1", T=T)
    if env.statistics == "none":
        return empty_sheet_material(T)
    if env.statistics == "S2":
        return seg(chi_eV=env.chi if env.chi is not None else 4.3, E_g_eV=env.E_g if env.E_g is not None else 0.6,
                   m_eff=env.m_eff if env.m_eff is not None else 0.25, T=T)
    raise NotSupported(f"statistics '{env.statistics}' (S3 tabulated DOS) is wired in step 20")


EMPTY_SHEET_GAP_EV = 10.0


def empty_sheet_material(T: float = T_DEFAULT):
    """Sheet without carriers (statistics 'none').  The statistics work with ln F, so an exactly empty band is not
    representable; the empty sheet is a parabolic two-band sheet with a 10 eV gap centred on Phi0.
    # ASSUMPTION: A-2201 for |psi - phi| <= 3 V the band edges stay >= 2 eV from the Fermi level: n, p < 1e-21 cm^-2
    # (no screening).  Used only in electrostatics mode (solver.mode: poisson), where the undefined quasi-Fermi
    # potentials of an empty sheet are not solved for."""
    return seg(chi_eV=PHI0_EV - 0.5 * EMPTY_SHEET_GAP_EV, E_g_eV=EMPTY_SHEET_GAP_EV, m_eff=0.25, T=T)


def _check_supported(deck) -> None:
    for name, env in deck.sheet.environments.items():
        if env.recombination.model == "R3":
            raise NotSupported(f"environment '{name}': R3 is wired in step 20")
        if env.vsat.model == "meric" and env.statistics == "S2":
            raise NotSupported(f"environment '{name}': the Meric v_sat form needs a Dirac band (not S2)")
        split = env.vsat.model != "none" or env.mobility.model != "constant"
        if split and (env.mobility.mu_n or 0.0) != (env.mobility.mu_p or 0.0):
            raise NotSupported(f"environment '{name}': the split model has one mobility for both carriers")
    for cs in deck.charge_sheets:
        if cs.kind == "fixed" and cs.sigma is None and cs.calibrate_to_p is None:
            raise NotSupported(f"fixed charge sheet '{cs.name}' needs sigma or calibrate_to_p")
        if cs.kind == "acceptor_gaussian" and (cs.offset == 0.0 or None in (cs.N, cs.E, cs.width)):
            raise NotSupported(f"acceptor_gaussian sheet '{cs.name}' needs an offset > 0 and N, E, width")
        if cs.kind == "amphoteric_table" and (cs.offset != 0.0 or cs.n_tr is None):
            raise NotSupported(f"amphoteric sheet '{cs.name}' must lie on Gamma and give n_tr")
    for t in ("S", "D"):
        if getattr(deck.contacts, t).model == "schottky_2d":
            raise NotSupported("schottky_2d contacts are wired in step 20")


def uses_split(deck) -> bool:
    return any(e.vsat.model != "none" or e.mobility.model == "split_2d3d" for e in deck.sheet.environments.values())


def sheet_transport(env, stats: str, T: float = T_DEFAULT):
    """SheetTransport of the split model for one environment: constant mu -> mu_int with rho_LA off;
    split_2d3d -> database rho_LA / mu_int with impurity and remote-phonon terms from the probe; v_sat none ->
    constant 1e30 m/s, dorgan -> environment SO modes x prefactor, meric -> v_F (hbar_omega / E_F - offset) x
    prefactor (DEV-011), constant -> v_sat.  T [K] enters only through the thermal energy of the Dorgan v_sat.
    # ASSUMPTION: A-1605 the mobility and v_sat parameters (rho_LA, remote-phonon mu_rp0, mu_int, mu_imp_ref, v_sat
    # prefactors) are the 300 K database / calibration values at every temperature; valid for small departures from
    # 300 K (250-400 K), the deck warns outside this range"""
    from graphen_dd.physics.split_mobility import SheetTransport

    name = "SEG" if stats == "S2" else "graphene"
    kw = {"T": float(T)}
    if name == "graphene":
        # ASSUMPTION: A-2005 the density floor n~ = sqrt(n^2 + n0^2) of the Dorgan v_sat keeps the database value
        # (5e11 cm^-2, above the Dorgan validity threshold Omega^2 / (4 pi hbar^2 v_F^2) of the SO modes), not the
        # puddle n0 of the statistics (7e10 on hBN would make the formula undefined for the minority carrier)
        kw.update(alpha=env.vsat.alpha, beta=env.vsat.beta,
                  vsat_prefactor=env.vsat.prefactor,
                  omega_rule="min_energy" if env.vsat.rule == "lowest" else "weighted")
    if env.mobility.model == "constant":
        kw.update(rho_LA=None, mu_int=(env.mobility.mu_n or 1000.0) * 1e-4)
    elif env.mobility.rho_LA is not None:
        kw["rho_LA"] = env.mobility.rho_LA
    if env.vsat.model == "none":
        kw["vsat_const"] = 1e30
    elif env.vsat.model == "constant":
        kw["vsat_const"] = (env.vsat.v_sat or 1e7) * 1e-2
    elif env.vsat.model == "meric":
        kw.update(vsat_model="meric", vsat_offset=env.vsat.offset)
        if env.vsat.hbar_omega is not None:
            kw["vsat_hw"] = env.vsat.hbar_omega * Q_E
    return SheetTransport.from_database(name, **kw)


def vertex_envs(deck, gamma) -> tuple[list[str], np.ndarray]:
    """Environment names and the environment index of every Gamma vertex (polyline order)."""
    envs = list(deck.sheet.environments)
    seg_env = {s.name: s.env for s in deck.sheet.segments}
    fp = deck.sheet.footprint_env or deck.sheet.segments[0].env
    seg_env.update({"footprint_S": fp, "footprint_D": deck.sheet.footprint_env or deck.sheet.segments[-1].env})
    idx = np.array([envs.index(seg_env[s]) for s in gamma["segment"]], dtype=np.int16)
    return envs, idx


FACET_ENV = "facet_graphene"


def gamma_slope(res) -> np.ndarray:
    """dz/dx of Gamma at its vertices (polyline order; exact profile nodes, central differences)."""
    X = res.mesh.X[np.asarray(res.gamma["order"])]
    x, z = X[:, 0], X[:, -1]
    return np.gradient(z, x)


def curvature_relabel(deck, res, envs: list[str], ev: np.ndarray):
    """D3 facet mode: Gamma vertices of gapped (S2) environments whose inclination exceeds
    theta_c become zero-gap graphene (environment curvature_mode.env or a synthesized one).  Returns (deck, envs, ev,
    collapsed mask in polyline order)."""
    cm = deck.curvature_mode
    mode = cm if isinstance(cm, str) else cm.mode
    if mode != "facet":
        return deck, envs, ev, np.zeros(ev.size, bool)
    th_c = 10.0 if isinstance(cm, str) else cm.theta_c
    theta = np.degrees(np.arctan(np.abs(gamma_slope(res))))
    gapped = np.array([deck.sheet.environments[envs[i]].statistics == "S2" for i in ev])
    # ASSUMPTION: A-2101 sharp switch at theta > theta_c (the transition width dtheta is not used: a smooth E_g(s)
    # would make the collapsed region a graded gap instead of a heterojunction at the facet boundary)
    mask = gapped & (theta > th_c)
    if not mask.any():
        return deck, envs, ev, mask
    name = None if isinstance(cm, str) else cm.env
    if name is None:
        # ASSUMPTION: A-2102 collapsed facets: undoped disordered graphene (S1b, n0 = 5e11 cm^-2), mobility and v_sat
        # of the host SEG environment, R1 with tau_r = 1 ps (doping of collapsed facets unknown: no QFSG-like doping)
        host = deck.sheet.environments[envs[int(ev[mask][0])]]
        env = host.model_copy(update={"statistics": "S1b", "n0": 5e11, "E_g": None, "chi": None, "m_eff": None,
                                      "recombination": host.recombination.model_copy(
                                          update={"model": "R1", "tau_r": 1e-12})})
        name = FACET_ENV
        sheet = deck.sheet.model_copy(update={"environments": {**deck.sheet.environments, name: env}})
        deck = deck.model_copy(update={"sheet": sheet})
    if name not in envs:
        envs = envs + [name]
    ev = ev.copy()
    ev[mask] = envs.index(name)
    return deck, envs, ev, mask


def strain_shifts(deck, res, envs: list[str], ev: np.ndarray):
    """Strain hook: eps_xx = min(f_adh (sqrt(1 + z'^2) - 1), eps_max) per Gamma vertex (polyline order);
    returns (eps, dE_c, dE_v) [-, J, J] or None when the hook is off."""
    st = deck.strain
    if st.f_adh == 0.0 or (st.g_s == 0.0 and st.a_g == 0.0):
        return None
    sl = gamma_slope(res)
    eps = np.minimum(st.f_adh * (np.sqrt(1.0 + sl ** 2) - 1.0), st.eps_max)
    gapped = np.array([deck.sheet.environments[envs[i]].statistics == "S2" for i in ev])
    # Dirac sheets: both band edges follow the Dirac point (g_s eps); gapped sheets: E_g + a_g eps, midgap fixed
    # ASSUMPTION: A-2103 the SEG gap change is symmetric about midgap (only a_g is known)
    dEc = np.where(gapped, 0.5 * st.a_g * eps, st.g_s * eps) * Q_E
    dEv = np.where(gapped, -0.5 * st.a_g * eps, st.g_s * eps) * Q_E
    return eps, dEc, dEv


def ballistic_lengths(res, ev: np.ndarray, g, pos=None) -> np.ndarray:
    """Per-edge ballistic segment length [m]: arc length of the contiguous run of Gamma polyline
    edges with the same environment that contains the edge's generator (3D/2D: the 2D polyline of the extrusion;
    edges along y take the run of their vertex)."""
    X = res.mesh.X[np.asarray(res.gamma["order"])]
    h2 = np.linalg.norm(np.diff(X[:, [0, -1]], axis=0), axis=1)
    se = np.asarray(ev[:-1])
    brk = np.concatenate([[0], np.nonzero(np.diff(se))[0] + 1, [se.size]])
    run = np.zeros(se.size)
    for a, b in zip(brk[:-1], brk[1:]):
        run[a:b] = h2[a:b].sum()
    if pos is None:
        return run * 1e-9
    n2 = res.mesh.tags["extruded"]["n2"]
    i, j = pos[g.verts[g.edges[:, 0]] % n2], pos[g.verts[g.edges[:, 1]] % n2]
    e2 = np.minimum(np.minimum(i, j), se.size - 1)
    return run[e2] * 1e-9


def contact_line_vertices(res, g, t: str) -> tuple[int, ...]:
    """Sheet vertices of the contact line of terminal t (2D: one vertex; 3D/2D: the extruded line)."""
    if res.mesh.dim == 2:
        return (int(res.gamma["contact_line"][t]),)
    xi_line = res.geometry["interfaces"][0]["contacts"][0 if t == "S" else 1]["line_x"]
    return tuple(int(v) for v in np.nonzero(np.abs(g.X[:, 0] - xi_line) < 1e-6)[0])


def vsat_free_edges(deck, res, g):
    """Edges without velocity saturation (A-2106): edge midpoints within contacts.X.vsat_free_length of the line of an
    edge contact (2D: distance to the contact vertex; 3D/2D: x distance to the y-extruded line).  None if empty."""
    mid = 0.5 * (g.X[g.edges[:, 0]] + g.X[g.edges[:, 1]])
    out = np.zeros(g.n_edges, bool)
    for t in ("S", "D"):
        c = getattr(deck.contacts, t)
        if c.geometry != "edge" or c.model not in ("lumped_line", "ideal") or c.vsat_free_length <= 0:
            continue
        v = np.asarray(contact_line_vertices(res, g, t))
        if res.mesh.dim == 2:
            d = np.min(np.linalg.norm(mid[:, None, :] - g.X[v][None, :, :], axis=-1), axis=1)
        else:
            d = np.abs(mid[:, 0] - g.X[v[0], 0])
        out |= d < c.vsat_free_length
    return out if out.any() else None


def build_structure(deck, res, scaling: Scaling | None = None) -> Structure:
    """res: MeshResult or LoadedMesh (mesh, gamma table, geometry record).  scaling: default Scaling at the deck
    temperature; a given scaling must have T = deck.temperature."""
    T = float(deck.temperature)
    if scaling is None:
        scaling = Scaling(T=T)
    elif abs(scaling.T - T) > 1e-9:
        raise ValueError(f"scaling.T = {scaling.T:g} K differs from the deck temperature {T:g} K")
    _check_supported(deck)
    mesh = res.mesh
    envs, ev = vertex_envs(deck, res.gamma)
    deck, envs, ev, collapsed = curvature_relabel(deck, res, envs, ev)
    strain = strain_shifts(deck, res, envs, ev)
    mats = [sheet_material(deck.sheet.environments[e], T) for e in envs]
    seg_mat = {s.env: s.material for s in deck.sheet.segments}
    if collapsed.any():
        seg_mat.setdefault(envs[int(ev[collapsed][0])], "graphene")
    if mesh.dim == 3:
        n2 = mesh.tags["extruded"]["n2"]
        gid = np.unique(mesh.interface_facets[mesh.interface_id == mesh._id_of("facet_interfaces", "gamma")])
        pos = np.full(n2, -1, np.int64)
        pos[res.gamma["order"]] = np.arange(res.gamma["order"].size)
        mat_v = ev[pos[gid % n2]]
    else:
        mat_v = ev
    g = SheetGraph.from_mesh_interface(mesh, mat_v=mat_v, seg_e=np.asarray(mat_v[:-1], np.int16)
                                       if mesh.dim == 2 else None)     # ballistic segments: same-environment runs
    # mobility per edge (harmonic mean of the environment values)
    mu_n_env = np.array([deck.sheet.environments[e].mobility.mu_n or 1000.0 for e in envs]) * 1e-4 / scaling.mu0
    mu_p_env = np.array([deck.sheet.environments[e].mobility.mu_p or 1000.0 for e in envs]) * 1e-4 / scaling.mu0
    k, l = g.edges[:, 0], g.edges[:, 1]
    mk, ml = g.mat_v[k], g.mat_v[l]
    hm = lambda a: 2.0 * a[mk] * a[ml] / (a[mk] + a[ml])          # noqa: E731
    mobility = ConstantMobility(hm(mu_n_env), hm(mu_p_env))
    if uses_split(deck):
        from graphen_dd.meshmodel.probe import EnvironmentProbe, scattering_environment
        from graphen_dd.physics.mobility import SplitEdgeMobility

        el_probe = {"G": mesh.vertices_of_boundary("gate")}
        if "back" in mesh.tags["facet_boundaries"].values():
            el_probe["B"] = mesh.vertices_of_boundary("back")
        ifn = tuple(n for n in mesh.tags["facet_interfaces"].values() if n != "gamma")
        probe = EnvironmentProbe(mesh, el_probe, 10.0, interfaces=ifn)
        res_e = probe.probe_edges(g)
        split_env = [deck.sheet.environments[e].mobility.model == "split_2d3d" for e in envs]
        probe_envs = [scattering_environment(r, include_impurities=split_env[int(g.mat_v[k])],
                                             remote_phonon_mobility=split_env[int(g.mat_v[k])])
                      for r, (k, _) in zip(res_e, g.edges)]
        trans = [sheet_transport(deck.sheet.environments[e], deck.sheet.environments[e].statistics, T)
                 for e in envs]
        ball = any(deck.sheet.environments[e].mobility.ballistic for e in envs)
        L_seg = ballistic_lengths(res, ev, g, None if mesh.dim == 2 else pos) if ball else None
        mobility = SplitEdgeMobility(g, trans, probe_envs, scaling, ballistic=ball, L_seg_m=L_seg,
                                     vsat_free=vsat_free_edges(deck, res, g))
    rec = {}
    for i, e in enumerate(envs):
        r = deck.sheet.environments[e].recombination
        if r.model == "R1":
            rec[i] = FermiLevelRelaxation((r.tau_r or 1e-12) / scaling.t0)
        elif r.model == "R2":
            rec[i] = srh_for_material(mats[i], scaling, r.tau_n or 1e-9)
    junc = {}
    for i, a in enumerate(envs):
        for j, b in enumerate(envs):
            if i < j and seg_mat.get(a, "graphene") != seg_mat.get(b, "graphene"):
                gap = [deck.sheet.environments[e].statistics == "S2" for e in (a, b)]
                # collapsed facets next to another gapless sheet (QFSG): no band offset -> effective-potential SG
                junc[(i, j)] = deck.junctions.default if (any(gap) or FACET_ENV not in (a, b)) else "sg"
    # contacts
    contacts = []
    for t in ("S", "D"):
        c = getattr(deck.contacts, t)
        if c.model in ("lumped_line", "ideal"):
            kind = "lumped" if c.model == "lumped_line" else "ideal"
            rcw = (c.R_C_W or 0.0) * 1e-6 if kind == "lumped" else 0.0              # ohm*um -> ohm*m
            verts = contact_line_vertices(res, g, t)
            contacts.append(EdgeContact(t, verts, kind, rcw))
        elif c.model == "distributed_ohmic":
            if mesh.dim != 2:
                raise NotSupported("3D footprints in the runner come with step 20")
            fp = tuple(int(v) for v in res.gamma["footprints"][t])
            cg = (c.eps_gap or 1.0) * EPS0 / ((c.d_gap or 0.3) * 1e-9)
            contacts.append(FootprintContact(t, fp, "ohmic", rho_c=c.rho_c * 1e-4, C_gap=cg))
    sh = SheetDD(g, mats, mobility, contacts, scaling, recombination=rec or None, junctions=junc)
    if strain is not None:
        vmap = slice(None) if mesh.dim == 2 else pos[g.verts % n2]
        sh.apply_band_shifts(strain[1][vmap], strain[2][vmap])
    # electrodes (A-1603: no Dirichlet on Gamma vertices)
    on_gamma = np.zeros(mesh.n_vertices, bool)
    on_gamma[g.verts] = True
    names = set(mesh.tags["facet_boundaries"].values())

    def verts_of(name):
        v = mesh.vertices_of_boundary(name)
        return tuple(int(x) for x in v[~on_gamma[v]])
    bb = deck.template.back_boundary
    wf_b = PHI0_EV if bb.work_function == "Phi0" else float(bb.work_function)
    el = []
    if bb.type == "dirichlet":
        el.append(Electrode("B", verts_of("back"), wf_b * Q_E))
    el.append(Electrode("G", verts_of("gate"), deck.gate_work_function_eV() * Q_E))
    for t in ("S", "D"):
        if f"{t}_walls" in names:
            c = getattr(deck.contacts, t)
            wf = PHI0_EV if c.work_function in ("Phi0", "neutral") else float(c.work_function)
            el.append(Electrode(t, verts_of(f"{t}_walls"), wf * Q_E))
    charges = []
    for cs in deck.charge_sheets:
        mask = np.isin(np.asarray(res.gamma["segment"]), cs.ranges)
        if cs.kind == "amphoteric_table":
            mask &= ~collapsed                                  # D_it of the SEG interface only (facet mode)
        if mesh.dim == 3:
            mask = mask[pos[g.verts % n2]]                      # surface vertices in SheetGraph order
        charges.append(charge_sheet(deck, cs, sh, mesh, mask, envs, mats))
    V0 = {"G": 0.0, "S": 0.0, "D": 0.0}
    if bb.type == "dirichlet":
        V0["B"] = 0.0
    eps = cell_permittivity(mesh, _overrides(deck, mesh))
    K = stiffness(mesh, eps)
    asm = CoupledAssembler(K, sh, el, V0, scaling=scaling, dim=mesh.dim, charges=charges)
    neutral = {t: getattr(deck.contacts, t).neutral_ref_length for t in ("S", "D")
               if getattr(deck.contacts, t).work_function == "neutral" and f"{t}_walls" in names}
    if neutral:
        el = neutral_contact_electrodes(
            asm, res, g, neutral, lambda e: CoupledAssembler(K, sh, e, V0, scaling=scaling, dim=mesh.dim,
                                                             charges=charges))
        asm = CoupledAssembler(K, sh, el, V0, scaling=scaling, dim=mesh.dim, charges=charges)
    return Structure(mesh, sh, asm, eps, scaling)


def neutral_contact_electrodes(asm, res, g, ref_nm: dict, make_asm, tol: float = 1e-5, max_it: int = 40):
    """Charge-neutral ohmic edge contacts (A-2107), the analogue of the silicon-TCAD ohmic boundary condition
    psi = V + psi_bi: the wall work function of each terminal in ``ref_nm`` is chosen so that its Dirichlet value equals
    the equilibrium sheet potential at ``ref_nm[t]`` from the contact line, i.e. the metal neither dopes nor depletes
    the sheet (the contact physics is entirely in R_C).  Fixed point on equilibrium Poisson solves (the wall value
    feeds back on the reference potential only weakly); returns the updated electrode list."""
    from dataclasses import replace

    from graphen_dd.core.assembler import EquilibriumPoisson
    from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve

    ref = {}
    for t, d_ref in ref_nm.items():
        X0 = g.X[contact_line_vertices(res, g, t)[0]]
        d = np.linalg.norm(g.X - X0, axis=1) if res.mesh.dim == 2 else np.abs(g.X[:, 0] - X0[0])
        dev = np.abs(d - d_ref)
        ref[t] = np.flatnonzero(dev <= dev.min() + 1e-9)
    a, el, u, hist = asm, list(asm.electrodes), None, {t: [] for t in ref}
    for _ in range(max_it):
        eq = EquilibriumPoisson(a, 0.0)
        r = newton_solve(eq, eq.initial_guess() if u is None else eq.prepare(u), NewtonPolicy())
        if not r.converged:
            raise RuntimeError("equilibrium Poisson of the neutral-contact calibration did not converge")
        u = np.asarray(r.u)
        psi = u[g.verts]
        cur = {e.terminal: e.psi_scaled(0.0, a.scaling, a.Phi0) for e in el if e.terminal in ref}
        res_t = {t: float(np.mean(psi[v])) - cur[t] for t, v in ref.items()}         # f(w) = psi_ref(w) - w
        if max(abs(f) for f in res_t.values()) < tol:
            return el
        new = {}
        for t in ref:
            hist[t].append((cur[t], res_t[t]))
            if len(hist[t]) >= 2 and hist[t][-1][1] != hist[t][-2][1]:            # secant (S and D decouple)
                (w0, f0), (w1, f1) = hist[t][-2], hist[t][-1]
                new[t] = w1 - f1 * (w1 - w0) / (f1 - f0)
            else:
                new[t] = cur[t] + res_t[t]                                       # first step: fixed point
        el = [replace(e, work_function=a.Phi0 - new[e.terminal] * a.scaling.kT) if e.terminal in ref else e
              for e in el]
        a = make_asm(el)
    raise RuntimeError("neutral-contact calibration did not converge")


def calibrate_fixed_sheet(deck, cs, mat, env) -> tuple[float, dict]:
    """Fixed sheet charge [C/m^2] giving the hole density p_target at zero bias in a laterally uniform, ungated
    1D stack (back plane at Phi0 through the substrate layers, open above; QFSG polarization doping):
    sigma = C_b psi - e (p - n) with psi from p(psi) = p_target at phi = 0.  # ASSUMPTION: A-2002"""
    from scipy.optimize import brentq

    from graphen_dd.constants import K_B
    from graphen_dd_workflow.geometry.stacks import resolve_substrate

    kT = K_B * deck.temperature
    UT = kT / Q_E
    st = mat.stats
    target = cs.calibrate_to_p * 1e4
    eta_p = brentq(lambda e: st.p.N_ref * float(st.p.F(e)) - target, -60.0, 400.0, xtol=1e-13)
    c_p = (PHI0_EV * Q_E - mat.chi - mat.E_g) / kT
    psi = UT * (c_p - eta_p)                                   # V, phi_p = 0
    eta_n = psi / UT + (mat.chi - PHI0_EV * Q_E) / kT
    n = st.n.N_ref * float(st.n.F(eta_n))
    sub = resolve_substrate(deck.to_template().substrate)
    Cb = 1.0 / sum(l.thickness * 1e-9 / (EPS0 * l.eps_normal) for l in sub)
    sigma = Cb * psi - Q_E * (target - n)
    return sigma, {"psi_V": psi, "p_cm2": target * 1e-4, "n_cm2": n * 1e-4, "C_back_F_m2": Cb,
                   "sigma_e_cm2": sigma / Q_E * 1e-4}


def charge_sheet(deck, cs, sh, mesh, mask, envs, mats):
    EV = Q_E                                            # J per eV
    from graphen_dd.physics.sheets import LevelDistribution, offset_interface, states_on_gamma

    if cs.kind == "fixed":
        if cs.sigma is not None:
            return fixed_on_gamma(sh, cs.sigma * 1e4 * Q_E, cs.name, mask=mask)
        env_name = [s.env for s in deck.sheet.segments if s.name == cs.ranges[0]][0]
        i = envs.index(env_name)
        sigma, _ = calibrate_fixed_sheet(deck, cs, mats[i], deck.sheet.environments[env_name])
        return fixed_on_gamma(sh, sigma, cs.name, mask=mask)
    if cs.kind == "acceptor_gaussian":
        dist = LevelDistribution.gaussian(cs.N, 0.0, cs.width * EV)
        return offset_interface(mesh, f"gamma_{cs.name}", sh, dist, depth=abs(cs.E) * EV, name=cs.name)
    # amphoteric D_it on Gamma (gap of the segment environment; graphene: 0 -> skipped by NotSupported)
    env_name = [s.env for s in deck.sheet.segments if s.name == cs.ranges[0]][0]
    mat = mats[envs.index(env_name)]
    if mat.E_g <= 0:
        raise NotSupported(f"D_it sheet '{cs.name}' on a gapless segment")
    shape = cs.shape or "uniform"
    kw = {"width": cs.width * EV} if (cs.width is not None and shape == "gaussian_midgap") else {}
    dist = LevelDistribution.amphoteric_dit(mat.E_g, shape, n_tr_cm2=cs.n_tr, **kw)
    return states_on_gamma(sh, dist, cs.name, reference="midgap", mask=mask)


def _overrides(deck, mesh):
    """Effective permittivities (layer eps / C_e: isotropic, per material) and orientation overrides of the deck."""
    from dataclasses import replace

    out = {}
    tpl = deck.to_template()
    eff = {}
    for l in tpl.gate_stack + tpl.substrate:
        if l.eps_override is not None:
            if l.material in eff and abs(eff[l.material] - l.eps_override) > 1e-12:
                raise NotSupported(f"two layers of {l.material} with different effective permittivities")
            eff[l.material] = l.eps_override
    for mat, e in eff.items():
        out[mat] = replace(dielectric(mat), eps_normal=e, eps_inplane=e)
    for mat, spec in deck.anisotropy.orientation.items():
        d = dielectric(mat)
        if spec != d.orientation and not (spec == "isotropic" and d.isotropic):
            out[mat] = (out.get(mat) or d).with_orientation(spec, d.axis)
    return out or None
