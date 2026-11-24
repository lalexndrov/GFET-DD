"""Step 15: re-run of the core verification problems of steps 3-13 on gmsh meshes ("results within the
same tolerances").  Every function builds its device from a geometry template, meshes it with M2 and evaluates the
acceptance quantity of the original step.
"""

from __future__ import annotations

import math

import numpy as np

from graphen_dd.constants import EPS0, Q_E
from graphen_dd.core.assembler import EquilibriumPoisson
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.core.sheet_problem import SheetOnlyProblem
from graphen_dd.devtools.cases import analytic_moscap_cgg, equilibrium_start, gated_sheet, graphene, seg
from graphen_dd.diagnostics.fingerprint import matrix_report
from graphen_dd.linsolve.api import make_solver
from graphen_dd.linsolve.schur import nonlinear_vertices
from graphen_dd.meshmodel.curved import coaxial_cox_ratio
from graphen_dd.meshmodel.orientation import cell_permittivity
from graphen_dd.meshmodel.probe import EnvironmentProbe
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve
from graphen_dd.physics.contacts import EdgeContact, FootprintContact
from graphen_dd.physics.mobility import ConstantMobility
from graphen_dd.post.currents import terminal_quantities
from graphen_dd.post.fields import local_gate_capacitance

from graphen_dd_workflow.geometry.occ import GeometryBuilder, gmsh_session
from graphen_dd_workflow.geometry.template import preset, with_bend
from graphen_dd_workflow.meshing import structures as ST
from graphen_dd_workflow.meshing.gmsh_driver import extrude, mesh_2d
from graphen_dd_workflow.meshing.sizing import MeshSpec

SC = Scaling()
UT = SC.U_T


def meshed(tpl, spec: MeshSpec | None = None):
    with gmsh_session():
        return mesh_2d(GeometryBuilder(tpl, 2).build(), spec)


def _gamma_X(res):
    return res.mesh.X[res.gamma["order"]]


# --- step 3: Ohm's law on a graded Gamma ------------------------------------------------------------------------------
def ohm_on_gamma(res, kind: str = "ideal", RCW: float = 5e-4, V: float = 0.1) -> dict:
    mat = graphene("S1")
    g = SheetGraph.from_polyline(_gamma_X(res))
    N = g.n_vertices
    rc = RCW if kind == "lumped" else 0.0
    sh = SheetDD(g, [mat], ConstantMobility(1.0, 1.0), [EdgeContact("S", (0,), kind, rc),
                                                        EdgeContact("D", (N - 1,), kind, rc)], SC)
    nh = mat.stats.n.N_ref / SC.N0 * float(mat.stats.n.F(5.0))
    ph = mat.stats.p.N_ref / SC.N0 * float(mat.stats.p.F(-5.0))
    L = float(g.s[-1])
    Vh = V / UT
    RC = SC.g_line0 * rc
    J = Vh / (L / (nh + ph) + 2 * RC)
    phi = J * RC + (Vh - 2 * J * RC) * g.s / L
    pr = SheetOnlyProblem(sh, phi + 5.0, {"S": 0.0, "D": Vh})
    r = newton_solve(pr, pr.initial_guess())
    I = pr.terminal_currents(r.u)
    I_phys = I["D"] * SC.J0 * 1e-6
    sig = Q_E * (nh + ph) * SC.N0 * SC.mu0
    I_ana = V / ((L * 1e-9) / sig / 1e-6 + 2 * rc / 1e-6)
    ev = pr.last_eval
    Jt = ev.Fn_e + ev.Fp_e
    return {"rel": abs(I_phys / I_ana - 1), "cons": abs(I["S"] + I["D"]) / abs(I["D"]),
            "edge_const": float(np.max(np.abs(Jt - Jt.mean())) / abs(Jt.mean())), "converged": r.converged,
            "h_min": float(g.h.min()), "h_max": float(g.h.max())}


# --- step 4: C_gg of the MOS capacitor, Gauss law, Jacobian vs FD --------------------------------------------------
def cgg_moscap(model: str = "S1", V=np.linspace(-1.0, 1.0, 21)) -> dict:
    res = meshed(ST.builtin_twin_moscap())
    mat = graphene(model)
    s = ST.moscap(res, mat, SC)
    eq = EquilibriumPoisson(s.asm, 0.0)
    qs = s.scaling.poisson_row_scale(2) / (100.0 * s.scaling.L0)
    psi = np.zeros(s.mesh.n_vertices)
    C = []
    for v in V:
        q = []
        for d in (1e-3, -1e-3):
            s.asm.V["G"] = (v + d) / UT
            r = newton_solve(eq, psi)
            psi = r.u
            q.append(eq.electrode_charges(psi)["G"] * qs)
        C.append((q[0] - q[1]) / 2e-3)
    C = np.array(C)
    ana = analytic_moscap_cgg(mat, V)[:, 2]
    return {"V": V, "C": C, "C_ana": ana, "max_rel": float(np.max(np.abs(C / ana - 1))), "n": res.mesh.n_vertices}


def gauss_law(res, V_G: float = 1.0) -> dict:
    s = ST.gfet(res, [graphene("S1p")])
    eq = EquilibriumPoisson(s.asm, 0.0)
    s.asm.V["G"] = V_G / UT
    r = newton_solve(eq, np.zeros(s.mesh.n_vertices))
    tq = s.asm.terminal_quantities(eq.full_state(r.u))
    return {"gauss": abs(tq["charge"]["G"] + tq["charge"]["B"] + tq["sheet_charge"]) / abs(tq["charge"]["G"]),
            "converged": r.converged, "iterations": r.iterations}


def jacobian_fd(res, n_cols: int = 120, seed: int = 2) -> dict:
    """Coupled Jacobian vs central FD on a random sample of columns (random state, lumped contacts)."""
    s = ST.gfet(res, [graphene("S1p")])
    a = s.asm
    rng = np.random.default_rng(seed)
    u = equilibrium_start(s)
    u = u + rng.uniform(-0.5, 0.5, u.size)
    a.V.update({"G": 0.3 / UT, "D": 0.2 / UT})
    F0, J = a.residual_jacobian(u)
    J = J.tocsc()
    free = np.setdiff1d(np.arange(u.size), a.dir_dofs)               # columns of non-Dirichlet unknowns
    cols = rng.choice(free, n_cols, replace=False)
    h = 1e-6
    worst = 0.0
    for c in cols:
        up, um = u.copy(), u.copy()
        up[c] += h
        um[c] -= h
        d = (a.residual_jacobian(up, False)[0] - a.residual_jacobian(um, False)[0]) / (2 * h)
        worst = max(worst, float(np.max(np.abs(d - J[:, [c]].toarray().ravel()))))
    Jpp = J[:s.mesh.n_vertices, :s.mesh.n_vertices]
    return {"fd": worst / float(np.max(np.abs(J.data))), "psi_block_asym": float(abs(Jpp - Jpp.T).max())}


# --- step 5: T-3, GFET vs built-in mesh, conservation, quadratic convergence ------------------------------------------
def t3_equilibrium(res, seed: int = 5) -> float:
    rng = np.random.default_rng(seed)
    s = ST.gfet(res, [graphene("S1p")], gate_wf=(4.5 + rng.uniform(-0.3, 0.3)) * Q_E,
                back_wf=(4.5 + rng.uniform(-0.3, 0.3)) * Q_E)
    s.asm.sigma_fixed = rng.uniform(-1.0, 1.0, s.sheet.graph.n_vertices)
    r = newton_solve(s.asm, equilibrium_start(s))
    s.asm.residual_jacobian(r.u, False)
    ev = s.asm.last["eval"]
    scale = np.max(s.sheet.graph.T) * float(np.max(ev.state.n + ev.state.p))
    return float(np.max(np.abs(np.concatenate([ev.Fn_e, ev.Fp_e])))) / scale


def gfet_vs_builtin(res, VG=(-0.5, 0.0, 0.5, 1.0), VDS: float = 0.1) -> dict:
    out = {}
    for k, s in (("gmsh", ST.gfet(res, [graphene("S1p")])), ("builtin", gated_sheet(graphene("S1p"),
                                                                                       contacts="lumped"))):
        a = s.asm
        u = ramp(a, equilibrium_start(s), {"D": VDS}, solver=make_solver("pardiso")).u
        I = []
        for v in VG:
            u = ramp(a, u, {"G": float(v)}, solver=make_solver("pardiso")).u
            I.append(terminal_quantities(a, u, 1e-6)["current"]["D"])
        out[k] = np.array(I)
        out[f"n_{k}"] = s.mesh.n_vertices
    out["VG"] = np.array(VG)
    out["max_rel"] = float(np.max(np.abs(out["gmsh"] / out["builtin"] - 1)))
    return out


def conservation_and_rate(res) -> dict:
    s = ST.gfet(res, [graphene("S1p")])
    a = s.asm
    u_eq = equilibrium_start(s)
    cons, q = [], None
    for vg in (-0.5, 0.0, 0.5):
        a.V.update({"G": 0.0, "D": 0.0})
        u = ramp(a, u_eq, {"G": vg}).u
        u = ramp(a, u, {"D": 1.0}).u
        tq = terminal_quantities(a, u, 1e-6)
        cons.append(abs(tq["current"]["S"] + tq["current"]["D"]) / abs(tq["current"]["D"]))
        if vg == 0.5:                                     # quadratic tail from a perturbed converged state
            u0 = u.copy()
            u0[: s.mesh.n_vertices] += 1.0                # psi shifted by 1 U_T
            r = newton_solve(a, u0, NewtonPolicy(tol_residual=1e-13, tol_update=1e-14, max_iter=30))
            nF = np.array([h["norm_F"] for h in r.history])
            nF = nF[nF > 1e3 * nF.min()]                  # drop the round-off floor
            q = float(np.log(nF[-1] / nF[-2]) / np.log(nF[-2] / nF[-3]))
    return {"cons": max(cons), "q": q}


# --- step 8 / 11: environment probe -----------------------------------------------------------------------------------
def probe_d2(res) -> dict:
    """T-14 on the gmsh D2 mesh: stack above / below Gamma and the TOS sheet along the Gamma normals."""
    mesh = res.mesh
    g = ST.sheet_graph(res)
    pr = EnvironmentProbe(mesh, {"G": mesh.vertices_of_boundary("gate"), "B": mesh.vertices_of_boundary("back")},
                          d_max=40.0, interfaces=("gamma_TOS",))
    xi = res.gamma["xi"]
    t_hf = [l.thickness for l in res.geometry.stack if l.name == "HfO2"][0]
    dev = {"wse2": 0.0, "hfo2": 0.0, "gate": 0.0, "tos": 0.0, "hbn": 0.0}
    tos_under_gate = 0
    for k in range(g.n_vertices):
        x = xi[k]
        if not (200 + 5 < x < 950 - 5) or abs(x - 450) < 5 or abs(x - 700) < 5:
            continue
        r = pr.probe(g.X[k], g.normal[k])
        L = r.above.layers
        dev["wse2"] = max(dev["wse2"], abs(L[0].thickness - 2.0) if L[0].material == "WSe2" else math.inf)
        dev["hbn"] = max(dev["hbn"], abs(r.below.layers[0].thickness - 25.0)
                         if r.below.layers[0].material == "hBN" else math.inf)
        tos = [d for nm, d in r.above.interfaces if nm == "gamma_TOS"]
        if 450 < x < 700:
            dev["hfo2"] = max(dev["hfo2"], abs(L[1].thickness - t_hf) if L[1].material == "HfO2" else math.inf)
            dev["gate"] = max(dev["gate"], abs(r.above.electrode[1] - 2.0 - t_hf) if r.above.electrode else math.inf)
            tos_under_gate += len(tos)
        else:
            dev["tos"] = max(dev["tos"], abs(tos[0] - 2.0) if tos else math.inf)
    dev["tos_under_gate"] = tos_under_gate
    return dev


def probe_curved(res, margin: float = 20.0) -> dict:
    """T-14 on the curved gmsh stack (A = 40 nm): HfO2 thickness and gate distance along the Gamma normals."""
    mesh = res.mesh
    g = ST.sheet_graph(res)
    pr = EnvironmentProbe(mesh, {"G": mesh.vertices_of_boundary("gate")}, d_max=40.0)
    t = res.geometry.stack[0].thickness
    f = res.geometry.template.features
    dt, de = 0.0, 0.0
    n = 0
    for k in range(g.n_vertices):
        if f["gate_start"] + margin < res.gamma["xi"][k] < f["gate_end"] - margin:
            r = pr.probe(g.X[k], g.normal[k])
            dt = max(dt, abs(r.above.layers[0].thickness - t))
            de = max(de, abs(r.above.electrode[1] - t) if r.above.electrode else math.inf)
            n += 1
    return {"thickness": dt, "gate": de, "n": n}


# --- step 9: TLM on gmsh footprints, lumped line contact --------------------------------------------------------------
def tlm_footprints(res, L_T: float = 200.0, V: float = 1e-3, mu_cm2: float = 1000.0, psi_hat: float = 10.0) -> dict:
    g = SheetGraph.from_polyline(_gamma_X(res))
    N = g.n_vertices
    mu = mu_cm2 * 1e-4 / SC.mu0
    fS = tuple(int(i) for i in res.gamma["footprints"]["S"])
    fD = tuple(int(i) for i in res.gamma["footprints"]["D"])
    mat = graphene("S1")
    sh0 = SheetDD(g, [mat], ConstantMobility(mu, mu), [], SC)
    st = sh0.state(np.array([psi_hat]), np.zeros(1), np.zeros(1))
    Rsh = 1.0 / (Q_E * (st.n[0] + st.p[0]) * SC.N0 * mu_cm2 * 1e-4)
    rho_c = Rsh * (L_T * 1e-9) ** 2
    sh = SheetDD(g, [mat], ConstantMobility(mu, mu),
                 [FootprintContact("S", fS, "ohmic", rho_c=rho_c, C_gap=None),
                  FootprintContact("D", fD, "ohmic", rho_c=rho_c, C_gap=None)], SC)
    pr = SheetOnlyProblem(sh, np.full(N, psi_hat), {"S": 0.5 * V / UT, "D": -0.5 * V / UT})
    r = newton_solve(pr, pr.initial_guess(), NewtonPolicy(max_iter=60, tol_residual=1e-8))
    J = pr.terminal_currents(r.u)["S"] * SC.J0
    L_c = float(g.s[fS[-1]] - g.s[fS[0]])
    L_ch = float(g.s[fD[0]] - g.s[fS[-1]])
    RCW = 0.5 * (V / J - Rsh * L_ch * 1e-9)
    exp = math.sqrt(rho_c * Rsh) / math.tanh(L_c / L_T)
    return {"RCW": RCW, "expected": exp, "rel": abs(RCW / exp - 1), "L_c": L_c, "L_ch": L_ch, "converged": r.converged}


# --- step 10: TE junctions on the gmsh D3 Gamma -----------------------------------------------------------------------
def te_on_gamma(res, dEV: float = 0.4, p_qfsg_cm2: float = 5e12, V=(-0.1, -0.03, 0.03, 0.1)) -> dict:
    from scipy.optimize import brentq

    from graphen_dd.devtools.steps.step10_hetero import te_chain_analytic, te_chain_current

    g = SheetGraph.from_polyline(_gamma_X(res), mat_v=res.gamma["mat_v"])
    N = g.n_vertices
    mats = [graphene("S1p"), seg(chi_eV=4.5 + dEV - 0.6)]
    sh = SheetDD(g, mats, ConstantMobility(1e3, 1e3), [EdgeContact("S", (0,), "ideal"),
                                                       EdgeContact("D", (N - 1,), "ideal")], SC,
                 junctions={(0, 1): "te"})
    st = mats[0].stats.p
    eta_q = brentq(lambda e: st.N_ref * float(st.eval(np.array([e]))[0][0]) / 1e4 - p_qfsg_cm2, -20.0, 40.0,
                   xtol=1e-12)
    psi = np.full(N, float(sh.c_p[0] - eta_q))
    num = np.array([te_chain_current(sh, psi, v) for v in V])
    ana = np.array([te_chain_analytic(sh, psi, v) for v in V])
    return {"max_rel": float(np.max(np.abs(num / ana - 1))), "n_junction_edges": int(np.sum(
        res.gamma["mat_v"][1:] != res.gamma["mat_v"][:-1]))}


# --- step 11: T-5 curved resistor, local C_ox of the arc train --------------------------------------------------------
def t5_curved(res, V_D: float = 0.5) -> dict:
    from graphen_dd.devtools.steps.step11_curved import resistor_current, sheet_resistor

    X = _gamma_X(res)
    shc = sheet_resistor(X, None, "ideal")
    S = float(res.gamma["s"][-1] - res.gamma["s"][0])
    Ic = resistor_current(shc, V_D, S)
    hk = shc.graph.h
    xs = np.concatenate([[0.0], np.cumsum(hk)])
    Is = resistor_current(sheet_resistor(np.stack([xs, np.zeros_like(xs)], 1), None, "ideal"), V_D, S)
    chord = float(np.sum(hk))
    return {"same_edges": abs(Ic / Is - 1), "chord_defect": (S - chord) / S, "h_max": float(hk.max())}


def local_cox(material: str = "HfO2") -> dict:
    tpl = ST.arc_train_shell(material)
    res = meshed(tpl, MeshSpec(h_gamma=0.5, h_fine=0.5, h_layer=1.5))
    mesh = res.mesh
    K = __import__("graphen_dd.core.poisson", fromlist=["stiffness"]).stiffness(mesh, cell_permittivity(mesh))
    g = ST.sheet_graph(res)
    from graphen_dd.physics.materials import dielectric

    t = res.geometry.stack[0].thickness
    C = local_gate_capacitance(K, g, mesh.vertices_of_boundary("gate"), {"B": mesh.vertices_of_boundary("back")}, SC)
    C = C / (dielectric(material).eps_normal * EPS0 / (t * 1e-9))
    prof = res.geometry.profile
    xi = res.gamma["xi"]
    hills = [h for h in prof.hills]
    hv = float(np.mean([C[int(np.argmin(np.abs(xi - h)))] for h in hills]))
    vv = float(C[int(np.argmin(np.abs(xi - prof.valleys[0])))])
    return {"hill": hv, "valley": vv, "hill_exp": coaxial_cox_ratio(50.0, t, "hill"),
            "valley_exp": coaxial_cox_ratio(50.0, t, "valley"), "xi": xi, "C": C}


# --- step 12: linear-solver backends on the gmsh Jacobian -------------------------------------------------------------
def backends(res) -> dict:
    s = ST.gfet(res, [graphene("S1p")])
    a = s.asm
    u = ramp(a, equilibrium_start(s), {"D": 0.5}).u
    u = ramp(a, u, {"G": 0.5}).u
    F, J = a.residual_jacobian(u)
    A = J.copy()
    b = -F
    ref = make_solver("superlu", refine_steps=2).setup(A).solve(b).x
    sv = nonlinear_vertices(a)
    cands = {"pardiso": make_solver("pardiso"), "fieldsplit_gs": make_solver("fieldsplit", dofmap=a.dofmap, tol=1e-13),
             "condensed_psi": make_solver("condensed", dofmap=a.dofmap, s_vertices=sv)}
    out = {}
    for k, solver in cands.items():
        r = solver.setup(A).solve(b)
        out[k] = {"rel_diff": float(np.linalg.norm(r.x - ref) / np.linalg.norm(ref)), "iterations": r.iterations}
    rep = matrix_report(A, a.dofmap, level="basic")
    out["fingerprint"] = rep
    return out


# --- step 13: T-7 on the extruded gmsh mesh ---------------------------------------------------------------------------
def t7_gmsh(res, W: float = 40.0, h_y: float = 20.0, VG=(0.0, 0.5, 1.0)) -> dict:
    out = {}
    for key, r in (("2d", res), ("3d", extrude(res, h_y=h_y, W=W))):
        s = ST.gfet(r, [graphene("S1p")], contacts="ideal")
        a = s.asm
        sv = make_solver("pardiso")
        u = ramp(a, equilibrium_start(s), {"D": 0.1}, solver=sv).u
        I, cons = [], 0.0
        Wm = 1e-6 if key == "2d" else W * 1e-9
        for v in VG:
            u = ramp(a, u, {"G": float(v)}, solver=sv).u
            q = terminal_quantities(a, u, Wm)
            I.append(q["current"]["D"] / Wm)
            cons = max(cons, q["conservation"])
        out[key] = np.array(I)
        out[f"cons_{key}"] = cons
        out[f"n_{key}"] = int(a.dofmap.n)
    out["max_rel"] = float(np.max(np.abs(out["3d"] / out["2d"] - 1)))
    return out
