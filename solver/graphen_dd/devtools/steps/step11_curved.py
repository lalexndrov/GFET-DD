"""Step 11 - curved Gamma in 2D/1D, conformal offsets, rotated tensors (TDD 13.2 step 11, T-5, T-6; PS 3.4).

Verification content: exact R_min and validity checks of the bend profiles (TDD 3.8 table); exact offset rows of the
mapped built-in mesh; T-5 curved sheet resistors (sin^2 ripple, circular arc) vs. straight resistors of equal
discrete and analytic arc length; T-6 charged circular sheet between coaxial electrodes (potential, induced charges,
order of convergence); coaxial capacitor with a radially oriented uniaxial dielectric; local gate capacitance of a
conformal shell at hills and valleys vs. the coaxial formula (isotropic HfO2 and rotated hBN); environment probe on a
curved gate stack (T-14); field crowding and a curvature-sweep preview of a curved GFET.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.constants import EPS0, PHI0_EV
from graphen_dd.core.assembler import CoupledAssembler, EquilibriumPoisson
from graphen_dd.core.poisson import Electrode, stiffness
from graphen_dd.core.scaling import Scaling
from graphen_dd.core.sheet_dd import SheetDD
from graphen_dd.core.sheet_problem import SheetOnlyProblem
from graphen_dd.devtools.cases import T_HFO2_D1, equilibrium_start, gated_sheet, graphene, seg
from graphen_dd.devtools.report import StepReport
from graphen_dd.meshmodel.builtin import Layer, layered_mesh_2d
from graphen_dd.meshmodel.curved import (ArcTrain, CurvatureError, Flat, ProfileSum, Sin2Bend, annulus_mesh,
                                         coaxial_cox_ratio, curved_layered_mesh_2d)
from graphen_dd.meshmodel.orientation import cell_permittivity
from graphen_dd.meshmodel.probe import EnvironmentProbe
from graphen_dd.meshmodel.sheet import SheetGraph
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.newton import newton_solve
from graphen_dd.parallel.mpi import is_root, parallel_map
from graphen_dd.physics.contacts import EdgeContact
from graphen_dd.physics.materials import dielectric
from graphen_dd.physics.mobility import ConstantMobility
from graphen_dd.physics.recombination import FermiLevelRelaxation
from graphen_dd.physics.sheets import fixed_on_gamma
from graphen_dd.post.currents import terminal_quantities
from graphen_dd.post.fields import cell_fields, local_gate_capacitance, solve_dirichlet, vertex_average

SC = Scaling()
W = 1e-6
TABLE_38 = {150: 28.0, 200: 51.0, 250: 79.0, 500: 317.0}       # TDD 3.8: R_min [nm] at A = 40 nm
T_SHELL = 17.6                                                  # nm (TDD 3.8 local C_ox case)


# --- T-5 curved resistors --------------------------------------------------------------------------------------------
def ripple_profile():
    """Three adjacent sin^2 bumps, A = 40 nm, L_bend = 250 nm (R_min = 79 nm) on a 950 nm sheet."""
    return ProfileSum(*[Sin2Bend(40.0, 250.0, x0) for x0 in (100.0, 350.0, 600.0)]), 0.0, 950.0


def curve_points(kind: str, h: float):
    """Polyline vertices uniform in arc length (spacing ~h) and the exact arc length of the curve."""
    if kind == "ripple":
        p, a, b = ripple_profile()
        S = float(p.arc_length(np.array([a, b]))[1])
        n = int(round(S / h))
        x = p.x_of_arc_length(np.linspace(0.0, S, n + 1), a)
        return p.point(x), S, None
    if kind == "arc":                                # semicircle R = 100 nm
        R = 100.0
        S = math.pi * R
        n = int(round(S / h))
        th = np.linspace(math.pi, 0.0, n + 1)
        X = np.stack([R * np.cos(th), R * np.sin(th)], axis=1)
        return X, S, X / R
    raise ValueError(kind)


def sheet_resistor(X, up=None, kind="ideal", R_CW=5e-4):
    g = SheetGraph.from_polyline(X, up=up)
    N = g.n_vertices
    rc = R_CW if kind == "lumped" else 0.0
    return SheetDD(g, [graphene("S1")], ConstantMobility(1.0, 1.0),
                   [EdgeContact("S", (0,), kind, rc), EdgeContact("D", (N - 1,), kind, rc)], SC)


def resistor_current(sh, V_D: float, L_total: float) -> float:
    """Drain current [A/m] of a sheet-only resistor with psi(s) = 5 + V_D s/L + 2 sin(2 pi s/L) (scaled; degenerate,
    non-uniform, following the bias)."""
    s = sh.graph.s
    V = V_D / SC.U_T
    psi = 5.0 + V * s / L_total + 2.0 * np.sin(2.0 * math.pi * s / L_total)
    pr = SheetOnlyProblem(sh, psi, {"S": 0.0, "D": V})
    r = newton_solve(pr, pr.initial_guess())
    if not r.converged:
        raise RuntimeError("sheet resistor did not converge")
    return pr.terminal_currents(r.u)["D"] * SC.J0


def t5_case(kind: str, h: float, contact: str = "ideal", V_D: float = 0.5):
    """(I_curved, I_straight same h_k, I_straight analytic length) [A/m]."""
    X, S, up = curve_points(kind, h)
    shc = sheet_resistor(X, up, contact)
    Ic = resistor_current(shc, V_D, S)
    hk = shc.graph.h
    xs = np.concatenate([[0.0], np.cumsum(hk)])
    Is = resistor_current(sheet_resistor(np.stack([xs, np.zeros_like(xs)], 1), None, contact), V_D, S)
    xa = np.linspace(0.0, S, hk.size + 1)
    Ia = resistor_current(sheet_resistor(np.stack([xa, np.zeros_like(xa)], 1), None, contact), V_D, S)
    return Ic, Is, Ia


# --- T-6 charged circular sheet ------------------------------------------------------------------------------------
T6 = {"a": 20.0, "b": 100.0, "r_s": 50.0, "sigma": 8.75e-4, "eps": 3.9}


def t6_analytic(r):
    a, b, rs, sig, eps = (T6[k] for k in ("a", "b", "r_s", "sigma", "eps"))
    ps = sig * rs * 1e-9 / (eps * EPS0) * math.log(rs / a) * math.log(b / rs) / math.log(b / a)
    psi = np.where(r < rs, ps * np.log(r / a) / math.log(rs / a), ps * np.log(b / r) / math.log(b / rs))
    Qa = -math.pi * eps * EPS0 * ps / math.log(rs / a)            # half annulus, C/m
    Qb = -math.pi * eps * EPS0 * ps / math.log(b / rs)
    return psi, ps, Qa, Qb


def t6_case(n: int):
    """Half annulus (Neumann symmetry sides), Gamma = semicircle r_s with a fixed charge, both electrodes at 0 V.
    The sheet is an insulator (E_g = 4 eV, midgap at Phi0) so that it carries only the fixed charge."""
    a, b, rs = T6["a"], T6["b"], T6["r_s"]
    t = np.linspace(0.0, 1.0, 2 * n + 1)
    r = np.concatenate([a * (rs / a) ** t[:-1], rs * (b / rs) ** t])
    m = annulus_mesh(r, 16 * n, (0.0, math.pi), regions=(("ring", "SiO2"),), interfaces=(("gamma", rs),))
    order = m.interface_polyline("gamma")
    g = SheetGraph.from_polyline(m.X[order], verts=order, n_global=m.n_vertices, up=m.X[order] / rs)
    K = stiffness(m, cell_permittivity(m))
    sh = SheetDD(g, [seg(PHI0_EV - 2.0, 4.0, 0.25)], ConstantMobility(1.0, 1.0), [], SC)
    asm = CoupledAssembler(K, sh, [Electrode("A", tuple(m.vertices_of_boundary("inner"))),
                                   Electrode("O", tuple(m.vertices_of_boundary("outer")))], {"A": 0.0, "O": 0.0},
                           scaling=SC, charges=[fixed_on_gamma(sh, T6["sigma"])])
    eq = EquilibriumPoisson(asm, 0.0)
    res = newton_solve(eq, eq.initial_guess(metallic_sheet=False))
    psi = res.u * SC.U_T
    rr = np.hypot(m.X[:, 0], m.X[:, 1])
    pe, ps, Qa, Qb = t6_analytic(rr)
    Q = eq.electrode_charges(res.u)
    f = SC.poisson_row_scale(2)
    return {"h": math.pi * rs / (16 * n), "err_inf": float(np.max(np.abs(psi - pe)) / ps), "dQa": Q["A"] * f / Qa - 1,
            "dQb": Q["O"] * f / Qb - 1, "converged": res.converged, "r": rr, "psi": psi, "psi_exact": pe}


# --- coaxial anisotropic capacitor -----------------------------------------------------------------------------------
def coax_capacitance(nr: int, nt: int, material: str = "hBN", orientation: str | None = None, a=20.0, b=100.0):
    """Capacitance per unit length / (2 pi eps0 eps_r / ln(b/a)) - 1 with eps_r the radial (layer-normal) value."""
    r = a * (b / a) ** np.linspace(0, 1, nr + 1)
    m = annulus_mesh(r, nt, regions=(("ring", material),))
    die = dielectric(material)
    over = {material: die.with_orientation("fixed", (1.0, 0.0, 0.0))} if orientation == "fixed_x" else None
    K = stiffness(m, cell_permittivity(m, over))
    _, re = solve_dirichlet(K, {"in": (m.vertices_of_boundary("inner"), 1.0),
                                "out": (m.vertices_of_boundary("outer"), 0.0)})
    C = float(re[m.vertices_of_boundary("inner")].sum())             # eps0 per unit length
    return C / (2 * math.pi * die.eps_normal / math.log(b / a)) - 1.0


# --- local gate capacitance of a conformal shell ---------------------------------------------------------------------
def shell_cox(profile, x_end: float, h_x: float = 0.5, n_ox: int = 12, material: str = "HfO2",
              orientation: str | None = None, t: float = T_SHELL):
    """Local C(s)/(eps_normal eps0/t) of a conformal shell (Gamma metallic at 0 V, stack top = gate)."""
    x = np.linspace(0.0, x_end, int(round(x_end / h_x)) + 1)
    mesh = curved_layered_mesh_2d(x, [Layer("substrate", "SiO2", 300.0, 30, 30.0), Layer("oxide", material, t, n_ox)],
                                  0, profile)
    die = dielectric(material)
    over = {material: die.with_orientation("fixed", (0.0, 0.0, 1.0))} if orientation == "fixed_z" else None
    K = stiffness(mesh, cell_permittivity(mesh, over))
    g = SheetGraph.from_mesh_interface(mesh)
    C = local_gate_capacitance(K, g, mesh.vertices_of_boundary("top"), {"B": mesh.vertices_of_boundary("bottom")}, SC)
    return mesh, g, C / (die.eps_normal * EPS0 / (t * 1e-9))


def arc_train():
    return ArcTrain(50.0, math.radians(50.0), 2, 60.0)


def local_coax_formula(profile, x):
    """Coaxial-shell ratio with the local radius of curvature (1 where flat)."""
    k = profile.curvature(x)
    out = np.ones_like(x)
    for i, kk in enumerate(k):
        if abs(kk) > 1e-9:
            out[i] = coaxial_cox_ratio(1.0 / abs(kk), T_SHELL, "hill" if kk < 0 else "valley")
    return out


# --- curved GFET ---------------------------------------------------------------------------------------------------
GFET = {"L_g": 250.0, "L_acc": 250.0, "L_c": 100.0, "t_air": 120.0, "n_ox": 6, "L_bend": 250.0, "V_DS": 0.1}


def curved_gfet(A: float, h_x: float = 5.0):
    x0 = GFET["L_c"] + GFET["L_acc"]
    prof = None if A == 0 else Sin2Bend(A, GFET["L_bend"], x0 + 0.5 * (GFET["L_g"] - GFET["L_bend"]))
    return gated_sheet(graphene("S1p"), L_g=GFET["L_g"], L_acc=GFET["L_acc"], L_c=GFET["L_c"], t_air=GFET["t_air"],
                       h_x=h_x, profile=prof, n_ox=GFET["n_ox"], recombination=FermiLevelRelaxation(1e-12 / SC.t0))


def gfet_sweep(A: float):
    s = curved_gfet(A)
    a, g = s.asm, s.sheet.graph
    Nw, N = a.K.shape[0], g.n_vertices
    u = ramp(a, equilibrium_start(s), {"D": GFET["V_DS"]}).u
    VG = np.round(np.linspace(-1.0, 1.0, 11), 6)
    I, keep = [], None
    for v in VG:
        u = ramp(a, u, {"G": float(v)}).u
        I.append(terminal_quantities(a, u, W)["current"]["D"])
        if v == 1.0:
            keep = u.copy()
    psi, phin, phip = keep[:Nw][g.verts], keep[Nw:Nw + N], keep[Nw + N:]
    st = s.sheet.state(psi, phin, phip)
    xr = (s.mesh.X_ref if s.mesh.X_ref is not None else s.mesh.X)[g.verts, 0]
    return {"A": A, "VG": VG, "I": np.array(I), "s": g.s.copy(), "x": xr, "n": np.asarray(st.n) * SC.N0 * 1e-4,
            "psi_all": keep[:Nw] if A == 40.0 else None, "L_arc": float(g.s[-1])}


def probe_curved(A: float = 40.0, margin: float = 20.0):
    """T-14 on the curved gate stack: HfO2 thickness and gate distance along the Gamma normals under the gate."""
    s = curved_gfet(A)
    mesh, g = s.mesh, s.sheet.graph
    gate = mesh.vertices_of_regions("gate")
    pr = EnvironmentProbe(mesh, {"G": gate}, d_max=40.0)
    xr = mesh.X_ref[g.verts, 0]
    x0 = GFET["L_c"] + GFET["L_acc"]
    sel = np.nonzero((xr > x0 + margin) & (xr < x0 + GFET["L_g"] - margin))[0]
    dt, de = [], []
    for k in sel:
        r = pr.probe(g.X[k], g.normal[k])
        dt.append(r.above.layers[0].thickness - T_HFO2_D1 if r.above.layers[0].material == "HfO2" else math.inf)
        de.append(r.above.electrode[1] - T_HFO2_D1 if r.above.electrode else math.inf)
    return float(np.max(np.abs(dt))), float(np.max(np.abs(de))), sel.size, s


# --- report ---------------------------------------------------------------------------------------------------------
def run() -> StepReport | None:
    rep = StepReport(
        11, "curved", title="Curved Gamma, conformal offsets, rotated tensors",
        purpose=("Curved transport sheet on the built-in mesh: analytic bend profiles with exact R_min/slope validity "
                 "checks, exact offset rows for the conformal gate stack, blended substrate/air rows, exported "
                 "analytic layer-normal field for rotated uniaxial permittivities, arc-length parametrization of Gamma "
                 "and local gate-capacitance extraction; verification against curved resistors, coaxial "
                 "electrostatics and the coaxial-shell capacitance law."))
    rep.add_input("profiles", "sin^2 bend z = A sin^2(pi (x - x0)/L_bend); ArcTrain R = 50 nm, theta0 = 50 deg "
                              "(constant |curvature|); validity R_min >= max(50 nm, t_shell + 2 nm), "
                              "slope <= tan 60 deg")
    rep.add_input("mesh mapping", "conformal layers: exact offsets Gamma + d n; other rows blended linearly to the "
                                  "flat box top/bottom; regions/x-ranges in logical coordinates")
    rep.add_input("dielectrics", "HfO2 16 (isotropic), hBN eps_normal 3.76 / eps_inplane 6.9 follow_offset_surface")

    # --- 1. geometry -------------------------------------------------------------------------------------------------
    worst = 0.0
    for L, R_tab in TABLE_38.items():
        R = Sin2Bend(40.0, L, 100.0).geometry_report(0.0, L + 200.0)["R_min"]
        worst = max(worst, abs(R - R_tab))
    rep.check("R_min(exact) of the sin^2 bend, A = 40 nm, L_bend = 150/200/250/500 nm vs TDD 3.8 table "
              "(28/51/79/317 nm, rounded)", 0.0, worst, tol=0.6, unit="nm", mode="max")
    try:
        curved_layered_mesh_2d(np.linspace(0, 400, 81), [Layer("s", "SiO2", 300, 10), Layer("o", "HfO2", 17.6, 4)], 0,
                               Sin2Bend(40.0, 150.0, 100.0))
        rejected = False
    except CurvatureError:
        rejected = True
    rep.check("profile with R_min = 28 nm < 50 nm is rejected", True, rejected, mode="bool")
    s = curved_gfet(40.0)
    m = s.mesh
    st_ = m.tags["structured"]
    nx, jg = st_["nx"], st_["j_gamma"]
    prof = Sin2Bend(40.0, GFET["L_bend"], GFET["L_c"] + GFET["L_acc"])
    x = np.asarray(st_["x"])
    dev = 0.0
    for j in range(jg, jg + GFET["n_ox"] + 1):
        d = st_["z"][j]
        dev = max(dev, float(np.max(np.abs(m.X[j * nx:(j + 1) * nx] - prof.offset(x, np.full(nx, d))))))
    rep.check("conformal oxide rows = exact offsets Gamma + d n(x) (curved GFET, A = 40 nm)", 0.0, dev, tol=1e-10,
              unit="nm", mode="max")
    flat = gated_sheet(graphene("S1p"), t_air=GFET["t_air"], n_ox=GFET["n_ox"])
    mf = curved_layered_mesh_2d(np.asarray(flat.mesh.tags["structured"]["x"]),
                                [Layer("substrate", "SiO2", 300.0, 24, 30.0), Layer("oxide", "HfO2", T_HFO2_D1, 6),
                                 Layer("air", "vacuum", GFET["t_air"], 8, 4.0)], 0, Flat())
    rep.check("flat profile maps onto the planar layered mesh", 0.0, float(np.max(np.abs(mf.X - flat.mesh.X))), tol=0.0,
              unit="nm", mode="max")
    hmax = float(s.sheet.graph.h.max())
    rep.check("Gamma resolution on the bend h_Gamma <= R_min/10 (MR-3)", m.tags["curved"]["R_min"] / 10, hmax,
              tol=m.tags["curved"]["R_min"] / 10, unit="nm", mode="max")
    _fig_mesh(rep, s)

    # --- 2. T-5 curved resistors --------------------------------------------------------------------------------------
    jobs = [("ripple", 0.25, "ideal"), ("ripple", 0.25, "lumped"), ("arc", 0.25, "ideal"), ("arc", 0.25, "lumped")]
    res5 = parallel_map(lambda j: t5_case(*j), jobs)
    for (kind, h, c), (Ic, Is, Ia) in zip(jobs, res5):
        rep.check(f"T-5 {kind} resistor ({c} contacts) = straight resistor with the same edge lengths", 0.0,
                  abs(Ic / Is - 1), tol=1e-12, mode="max", note=f"V_D = 0.5 V, psi(s) non-uniform, h = {h} nm")
        rep.check(f"T-5 {kind} resistor ({c} contacts) = straight resistor of equal analytic arc length", 0.0,
                  abs(Ic / Ia - 1), tol=1e-6, mode="max", note="chord vs. arc: O((h/R)^2)")
    ladder = [2.0, 1.0, 0.5, 0.25]
    lad = parallel_map(lambda h: t5_case("ripple", h)[::2], ladder)
    ed = np.array([abs(a / b - 1) for a, b in lad])
    order5 = float(np.polyfit(np.log(ladder), np.log(ed), 1)[0])
    rep.notes.append("T-5 ripple, curved vs. analytic arc length: |dI/I| = " +
                     ", ".join(f"{e:.2e} (h = {h} nm)" for h, e in zip(ladder, ed)) + f"; order {order5:.2f}")
    _fig_iv(rep)

    # --- 3. T-6 -------------------------------------------------------------------------------------------------------
    r6 = parallel_map(t6_case, [8, 16, 32])
    o6 = float(np.polyfit(np.log([r["h"] for r in r6]), np.log([r["err_inf"] for r in r6]), 1)[0])
    rep.check("T-6 charged semicircular sheet: psi L_inf error order", 2.0, o6, tol=0.1, mode="abs",
              note=", ".join(f"{r['err_inf']:.1e}" for r in r6) + " (relative to psi_sheet)")
    rep.check("T-6 induced charge on the inner / outer electrode vs analytic (finest mesh)", 0.0,
              max(abs(r6[-1]["dQa"]), abs(r6[-1]["dQb"])), tol=5e-3, mode="max",
              note=f"dQ_a = {r6[-1]['dQa']:.1e}, dQ_b = {r6[-1]['dQb']:.1e}")
    rep.check("T-6 Newton converged on all meshes", True, all(r["converged"] for r in r6), mode="bool")
    _fig_t6(rep, r6[-1])

    # --- 4. coaxial anisotropic capacitor -----------------------------------------------------------------------------
    cx = parallel_map(lambda a: coax_capacitance(*a), [(16, 128), (32, 256), (64, 512), (32, 256, "SiO2"),
                                                       (32, 256, "hBN", "fixed_x")])
    rep.check("coaxial capacitor, radially oriented hBN (eps_r = eps_normal = 3.76): C = 2 pi eps0 eps_r/ln(b/a)", 0.0,
              abs(cx[1]), tol=1e-3, mode="max",
              note=f"n_r x n_theta = 32 x 256; 16x128: {cx[0]:.1e}, 64x512: {cx[2]:.1e}")
    rep.check("coaxial capacitor, isotropic SiO2 reference", 0.0, abs(cx[3]), tol=1e-3, mode="max")
    rep.notes.append(f"Coaxial hBN with a fixed in-plane axis instead of the radial layer normal: C changes by "
                     f"{cx[4] * 100:+.1f} % (orientation matters at first order).")

    # --- 5. local C_ox at hill / valley -------------------------------------------------------------------------------
    at = arc_train()
    xe = at.x1 + 60.0
    cases = [("HfO2", None), ("hBN", None), ("hBN", "fixed_z")]
    loc = parallel_map(lambda c: shell_cox(at, xe, material=c[0], orientation=c[1])[1:], cases)
    ratios = {}
    for (mat, ori), (g, C) in zip(cases, loc):
        xg = g.X[:, 0]                       # Gamma row: physical x = logical x
        hill = [C[int(np.argmin(np.abs(xg - h)))] for h in at.hills]
        val = C[int(np.argmin(np.abs(xg - at.valleys[0])))]
        ratios[(mat, ori)] = (float(np.mean(hill)), float(val), g, C)
    for mat in ("HfO2", "hBN"):
        hv, vv, _, _ = ratios[(mat, None)]
        rep.check(f"local C_ox at a hill (R = 50 nm, t = 17.6 nm, {mat}) vs coaxial t/(R ln(1 + t/R))",
                  coaxial_cox_ratio(50.0, T_SHELL, "hill"), hv, tol=0.02, mode="rel")
        rep.check(f"local C_ox in a valley (R = 50 nm, t = 17.6 nm, {mat}) vs coaxial t/(R ln(R/(R - t)))",
                  coaxial_cox_ratio(50.0, T_SHELL, "valley"), vv, tol=0.02, mode="rel")
    hf, vf, _, Cf = ratios[("hBN", "fixed_z")]
    rep.notes.append(f"hBN shell with a fixed z axis instead of the offset-surface normal: C_ox/C_planar = {hf:.3f} "
                     f"(hill), {vf:.3f} (valley), up to {Cf.max():.3f} on the 50 deg slopes (rotated: "
                     f"{ratios[('hBN', None)][0]:.3f} / {ratios[('hBN', None)][1]:.3f}).")
    pS = Sin2Bend(40.0, 250.0, 100.0)
    _, gS, CS = shell_cox(pS, 450.0)
    ratios["sin2"] = (gS, CS, pS)
    _fig_cox(rep, at, ratios)

    # --- 6. T-14 on the curved stack ----------------------------------------------------------------------------------
    dt, de, nsel, _ = probe_curved()
    rep.check("T-14 curved stack (A = 40 nm): HfO2 thickness along the Gamma normal under the gate", 0.0, dt, tol=0.05,
              unit="nm", mode="max", note=f"{nsel} vertices, t_ox = {T_HFO2_D1:.3f} nm")
    rep.check("T-14 curved stack: gate electrode distance along the Gamma normal", 0.0, de, tol=0.05, unit="nm",
              mode="max")

    # --- 7. curved GFET: field crowding and curvature sweep ----------------------------------------------------------
    sw = parallel_map(gfet_sweep, [0.0, 20.0, 40.0])
    _fig_sweep(rep, sw)
    _fig_fields(rep, s, sw[-1]["psi_all"])
    i0 = int(np.argmin(np.abs(sw[0]["VG"] - 1.0)))
    rep.notes.append("Curved GFET (L_g = 250 nm, bend L_bend = 250 nm under the gate, V_DS = 0.1 V): arc length "
                     + ", ".join(f"{r['L_arc']:.1f} nm (A = {r['A']:g})" for r in sw) + "; I_D(V_G = 1 V) = "
                     + ", ".join(f"{r['I'][i0] * 1e6:.3f} uA" for r in sw) + ".")

    rep.assumptions += [
        "A-1101: rows outside the conformal shell (substrate, air) are blended linearly between the offset of the "
        "shell boundary and the flat box bottom/top; region overrides (gate block, pads) and x-ranges are logical "
        "coordinates, so the gate follows the stack top and its end faces follow mapped columns (normal to Gamma "
        "inside the shell) instead of being vertical.",
        "A-1102: the exported layer-normal field is the analytic offset-surface normal n(xi) in the shell and the "
        "normal of the mapped row elsewhere (used by follow_membrane, D3 membrane mode); 'fixed' axes are unchanged. "
        "Supersedes the nearest-Gamma-normal fallback of A-0404 for built-in meshes.",
        "A-1103: local C_ox(s) is defined with Gamma as a metallic sheet (C_q -> infinity) and every other electrode "
        "grounded; the vertex reaction divided by the polyline dual length gives the charge per unit sheet area.",
        "A-1104: Gamma vertices of the curved built-in mesh are uniform in the logical coordinate x (spacing "
        "h sqrt(1 + z'^2) along the arc); MR-3 (h <= R/10) is checked on the actual edge lengths.",
    ]
    rep.limitations += [
        "Strain hook (PS 3.4, optional; default f_adh = 0) and the D3 facet-mode relabelling are not implemented; both "
        "enter only through position-dependent band parameters and follow with the D3 deck (step 21).",
        "Only single-valued profiles z(x) on the built-in mesh; closed or overhanging sheets need the gmsh path "
        "(step 15).  The T-6 circle uses a polar mesh with a semicircular Gamma and Neumann symmetry sides.",
    ]
    rep.tests += ["tests/unit/test_curved.py"]
    if is_root():
        rep.finalize()
    return rep


# --- figures ---------------------------------------------------------------------------------------------------------
def _fig_mesh(rep, s):
    m, g = s.mesh, s.sheet.graph
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    for ax, (x0, x1, z0, z1) in zip(axs, ((300, 700, -40, 110), (440, 520, 15, 75))):
        sel = np.all((m.X[m.cells, 0] > x0 - 20) & (m.X[m.cells, 0] < x1 + 20) & (m.X[m.cells, 1] > z0 - 20)
                     & (m.X[m.cells, 1] < z1 + 20), axis=1)
        mats = m.cell_materials()[sel]
        col = {"SiO2": "#dfe7f3", "HfO2": "#f6e3c4", "vacuum": "#ffffff", "metal": "#bdbdbd"}
        from matplotlib.collections import PolyCollection
        pc = PolyCollection(m.X[m.cells[sel]], facecolors=[col.get(k, "w") for k in mats], edgecolors="0.55",
                            linewidths=0.2)
        ax.add_collection(pc)
        ax.plot(g.X[:, 0], g.X[:, 1], "r-", lw=1.4, label="Gamma")
        st_ = m.tags["structured"]
        nx, jg = st_["nx"], st_["j_gamma"]
        jt = jg + GFET["n_ox"]
        ax.plot(m.X[jt * nx:(jt + 1) * nx, 0], m.X[jt * nx:(jt + 1) * nx, 1], "b-", lw=1.0, label="offset row t_ox")
        ax.set_xlim(x0, x1)
        ax.set_ylim(z0, z1)
        ax.set_aspect("equal")
        ax.set_xlabel("x [nm]")
        ax.set_ylabel("z [nm]")
    axs[0].legend(fontsize=7, loc="upper left")
    axs[0].set_title("curved GFET, A = 40 nm, L_bend = 250 nm (grey: gate G; back plane B at z = -300 nm)", fontsize=8)
    axs[1].set_title("zoom: conformal HfO2 shell (6 offset rows)", fontsize=8)
    rep.save_figure(fig, "curved_mesh.png", "Mapped built-in mesh: Gamma (red) with the exact offset rows of the HfO2 "
                    "shell (blue: t_ox), blended SiO2/air rows and the conformal gate block.",
                    {"gamma_x": g.X[:, 0], "gamma_z": g.X[:, 1]})
    plt.close(fig)


def _fig_iv(rep):
    V = np.linspace(0.05, 1.0, 12)
    X, S, _ = curve_points("ripple", 0.5)
    shc = sheet_resistor(X)
    hk = shc.graph.h
    xa = np.linspace(0.0, S, hk.size + 1)
    sha = sheet_resistor(np.stack([xa, np.zeros_like(xa)], 1))
    Ic = np.array([resistor_current(shc, v, S) for v in V]) * W
    Ia = np.array([resistor_current(sha, v, S) for v in V]) * W
    fig, axs = plt.subplots(2, 1, figsize=(5.5, 5.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axs[0].plot(V, Ic * 1e3, "C0o", label="curved (3 x sin^2 ripple, A = 40 nm)")
    axs[0].plot(V, Ia * 1e3, "k-", lw=0.8, label="straight, same arc length")
    axs[0].set_ylabel("I_D [mA] (W = 1 um)")
    axs[0].legend(fontsize=7)
    axs[1].semilogy(V, np.abs(Ic / Ia - 1), "C0o-")
    axs[1].axhline(1e-6, color="r", ls="--", lw=0.8, label="T-5 tolerance 1e-6")
    axs[1].set_xlabel("V_D [V]")
    axs[1].set_ylabel("|I_curved/I_straight - 1|")
    axs[1].legend(fontsize=7)
    rep.save_figure(fig, "curved_vs_straight_IV.png", "T-5: sheet-only I-V of the curved ripple resistor vs. the "
                    "straight resistor of equal analytic arc length (psi(s) = 5 + V_D s/L + 2 sin(2 pi s/L) in U_T, "
                    "h = 0.5 nm).",
                    {"V_D": V, "I_curved": Ic, "I_straight": Ia})
    plt.close(fig)


def _fig_t6(rep, r):
    fig, axs = plt.subplots(2, 1, figsize=(5.5, 5.0), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    o = np.argsort(r["r"])
    axs[0].plot(r["r"][o], r["psi"][o] * 1e3, "C0.", ms=2, label="FEM (all vertices)")
    rr = np.linspace(T6["a"], T6["b"], 400)
    axs[0].plot(rr, t6_analytic(rr)[0] * 1e3, "k-", lw=0.8, label="analytic")
    axs[0].axvline(T6["r_s"], color="r", lw=0.6, ls=":")
    axs[0].set_ylabel("psi [mV]")
    axs[0].legend(fontsize=7)
    axs[1].plot(r["r"][o], (r["psi"] - r["psi_exact"])[o] * 1e3, "C0.", ms=2)
    axs[1].set_xlabel("r [nm]")
    axs[1].set_ylabel("error [mV]")
    rep.save_figure(fig, "t6_coaxial_sheet.png", "T-6: charged semicircular sheet (r_s = 50 nm, sigma = 8.75e-4 C/m^2, "
                    "SiO2) between grounded coaxial electrodes a = 20 nm, b = 100 nm.",
                    {"r": r["r"][o], "psi": r["psi"][o], "psi_exact": r["psi_exact"][o]})
    plt.close(fig)


def _fig_cox(rep, at, ratios):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
    ax = axs[0]
    cols = {}
    for (key, lab, c) in ((("HfO2", None), "HfO2 (isotropic)", "C0"),
                          (("hBN", None), "hBN, rotated (offset normal)", "C1"),
                          (("hBN", "fixed_z"), "hBN, fixed z axis", "C3")):
        hv, vv, g, C = ratios[key]
        ax.plot(g.s, C, "-", color=c, lw=1.0, label=lab)
        cols[f"C_{key[0]}_{key[1] or 'rot'}"] = C
    g = ratios[("HfO2", None)][2]
    ref = local_coax_formula(at, g.X[:, 0])          # coaxial law with the local curvature at each Gamma vertex
    ax.plot(g.s, ref, "k--", lw=0.8, label="coaxial law, local R")
    ax.set_xlabel("arc length s [nm]")
    ax.set_ylabel("C_ox(s) / (eps_n eps0 / t)")
    ax.set_title("ArcTrain R = 50 nm, theta0 = 50 deg, t = 17.6 nm", fontsize=8)
    ax.legend(fontsize=7)
    cols["s"] = g.s
    cols["coaxial"] = ref
    gS, CS, pS = ratios["sin2"]
    axs[1].plot(gS.s, CS, "C0-", lw=1.0, label="HfO2 shell, numeric")
    axs[1].plot(gS.s, local_coax_formula(pS, gS.X[:, 0]), "k--", lw=0.8, label="coaxial law, local R(s)")
    axs[1].set_xlabel("arc length s [nm]")
    axs[1].set_title("sin^2 bend A = 40 nm, L_bend = 250 nm (R_min = 79 nm)", fontsize=8)
    axs[1].legend(fontsize=7)
    rep.save_figure(fig, "local_cox_vs_s.png", "Local gate capacitance of a conformal shell (Gamma metallic, stack top "
                    "= gate) vs. the coaxial-shell law with the local radius of curvature.", cols)
    plt.close(fig)


def _fig_sweep(rep, sw):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
    cols = {"V_G": sw[0]["VG"]}
    for r, c in zip(sw, ("k", "C0", "C3")):
        axs[0].plot(r["VG"], r["I"] * 1e6, "o-", color=c, ms=3, label=f"A = {r['A']:g} nm (arc {r['L_arc']:.0f} nm)")
        axs[1].plot(r["x"], r["n"], "-", color=c, lw=1.0, label=f"A = {r['A']:g} nm")
        cols[f"I_A{r['A']:g}"] = r["I"]
    axs[0].set_xlabel("V_G [V]")
    axs[0].set_ylabel("I_D [uA] (W = 1 um, V_DS = 0.1 V)")
    axs[0].legend(fontsize=7)
    x0 = GFET["L_c"] + GFET["L_acc"]
    axs[1].set_xlim(x0 - 50, x0 + GFET["L_g"] + 50)
    axs[1].set_xlabel("logical x [nm]")
    axs[1].set_ylabel("n [cm^-2] at V_G = 1 V")
    axs[1].legend(fontsize=7)
    rep.save_figure(fig, "curvature_sweep_preview.png", "Curved GFET (graphene S1p, EOT 4.3 nm, R1 1 ps): transfer "
                    "curves and electron density under the gate for A = 0, 20, 40 nm (sin^2 bend under the gate).",
                    cols)
    plt.close(fig)


def _fig_fields(rep, s, psi):
    m = s.mesh
    E, D = cell_fields(m, psi, s.eps, SC)
    Emag = np.linalg.norm(E, axis=1)
    import matplotlib.tri as mtri
    tri = mtri.Triangulation(m.X[:, 0], m.X[:, 1], m.cells)
    fig, ax = plt.subplots(figsize=(9, 4.0))
    x0 = GFET["L_c"] + GFET["L_acc"]
    mask = (m.cell_materials() == "metal")
    tri.set_mask(mask)
    tc = ax.tripcolor(tri, facecolors=np.log10(np.maximum(Emag, 1e5)), cmap="viridis", vmin=6, vmax=9)
    plt.colorbar(tc, ax=ax, label="log10 |E| [V/m]")
    Dv = vertex_average(m, np.where(mask[:, None], 0.0, D))
    xs = np.linspace(x0 - 60, x0 + 120, 120)
    zs = np.linspace(-40, 90, 90)
    XX, ZZ = np.meshgrid(xs, zs)
    ix = mtri.LinearTriInterpolator(tri, Dv[:, 0])(XX, ZZ)
    iz = mtri.LinearTriInterpolator(tri, Dv[:, 1])(XX, ZZ)
    ax.streamplot(XX, ZZ, np.ma.filled(ix, np.nan), np.ma.filled(iz, np.nan), color="w", linewidth=0.5, density=1.2,
                  arrowsize=0.5)
    g = s.sheet.graph
    ax.plot(g.X[:, 0], g.X[:, 1], "r-", lw=1.0)
    ax.set_xlim(xs[0], xs[-1])
    ax.set_ylim(zs[0], zs[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("x [nm]")
    ax.set_ylabel("z [nm]")
    rep.save_figure(fig, "field_crowding.png", "|E| (log scale) and D-field lines at the source-side gate edge and the "
                    "start of the bend (A = 40 nm, V_G = 1 V, V_DS = 0.1 V); Gamma in red, gate masked.", None)
    plt.close(fig)


if __name__ == "__main__":
    run()
