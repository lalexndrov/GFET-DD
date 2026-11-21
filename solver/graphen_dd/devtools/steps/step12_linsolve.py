"""Step 12 - linear-solver service, static condensation, diagnostics (TDD 13.2 step 12, 7.7, 7.8, 8).

Verification content: backends (SuperLU, MKL PARDISO, FGMRES + psi|Gamma fieldsplit with AMG, static condensation,
refinement reuse) agree on saved Jacobians of three 2D samples; reuse policies (pattern, factorisation with
refinement, preconditioner) give the same Newton iterates with fewer analyses / factorisations / AMG builds;
condensed vs. full Newton over a bias sweep; MatrixReport fields and M-matrix detection on synthetic matrices; solver
advisor on the 2D samples; dump round trip and external solve; FGMRES iteration counts vs. h; fill-in per ordering;
Dirichlet-to-Neumann (capacitance) matrix of planar vs. curved Gamma.  PETSc is not used (DEV-008).
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

from graphen_dd.constants import EPS0
from graphen_dd.core.scaling import Scaling
from graphen_dd.devtools.cases import T_HFO2_D1, equilibrium_start, gated_sheet, graphene, qfsg_seg_fet
from graphen_dd.devtools.report import StepReport
from graphen_dd.diagnostics import dump as D
from graphen_dd.diagnostics.advisor import recommend
from graphen_dd.diagnostics.fillin import fill_table
from graphen_dd.diagnostics.fingerprint import is_m_matrix_candidate, matrix_report, to_json, to_markdown
from graphen_dd.diagnostics.hooks import HookBus
from graphen_dd.diagnostics.inspect import MatrixInspector
from graphen_dd.diagnostics.ordering import permutation
from graphen_dd.diagnostics.spy import spy_blocks
from graphen_dd.linsolve.api import ReusePolicy, make_solver
from graphen_dd.linsolve.reuse import ReuseRefinement
from graphen_dd.linsolve.schur import capacitance_matrix, nonlinear_vertices
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.parallel.mpi import is_root
from graphen_dd.physics.recombination import FermiLevelRelaxation
from graphen_dd.post.currents import terminal_quantities

SC = Scaling()
GOLDEN = Path(__file__).resolve().parents[3] / "tests" / "golden" / "step12"
SAMPLES = ("planar_gfet", "curved_gfet", "qfsg_seg_tfe")


# --- samples -------------------------------------------------------------------------------------------------------
def gfet(A: float = 0.0, h_x: float = 5.0):
    from graphen_dd.devtools.steps.step11_curved import curved_gfet

    if A:
        return curved_gfet(A, h_x)
    return gated_sheet(graphene("S1p"), t_air=120.0, h_x=h_x, n_ox=6, recombination=FermiLevelRelaxation(1e-12 / SC.t0))


def sample(name: str):
    """(structure, state u, Jacobian J, rhs b = -F) at a representative bias."""
    if name == "qfsg_seg_tfe":
        s = qfsg_seg_fet(h_x=5.0, h_junction=1.25, junction="tfe")
        u = ramp(s.asm, ramp(s.asm, equilibrium_start(s), {"G": -0.6}).u, {"D": -0.3}).u
    else:
        s = gfet(40.0 if name == "curved_gfet" else 0.0)
        u = ramp(s.asm, ramp(s.asm, equilibrium_start(s), {"D": 0.1}).u, {"G": 0.5}).u
        s.asm.V["G"] = 0.6 / SC.U_T                        # Jacobian of the first Newton step of the next bias point
        u = s.asm.prepare(u)
    F, J = s.asm.residual_jacobian(u)
    return s, u, sp.csr_array(J).copy(), -F


def save_samples() -> None:
    for name in SAMPLES:
        s, _, J, b = sample(name)
        D.dump(J, b, s.asm.dofmap, GOLDEN / name, formats=("npz",), meta={"sample": name})


def load_sample(name: str):
    return D.load(GOLDEN / name)


def dofmap_from_info(info):
    from graphen_dd.core.dofmap import DofMap

    bl = info["dofmap"]["blocks"]
    return DofMap.coupled(int(bl["psi"][1] - bl["psi"][0]), int(bl["phin"][1] - bl["phin"][0]))


def s_vertices_from_info(info, A):
    """Nonlinear psi vertices of a saved sample: rows of the psi block coupled to the Gamma fields."""
    dm = dofmap_from_info(info)
    P = slice(dm.offset("psi"), dm.offset("psi") + dm.size("psi"))
    C = sp.csr_array(A)[P][:, dm.offset("phin"):]
    return np.nonzero(np.diff(C.indptr))[0]


def compare_backends(name: str, tol_krylov: float = 1e-13) -> dict:
    A, b, info = load_sample(name)
    dm = dofmap_from_info(info)
    sv = s_vertices_from_info(info, A)
    ref = make_solver("superlu", refine_steps=2).setup(A).solve(b).x
    out = {"superlu_plain": {}}
    r0 = make_solver("superlu").setup(A).solve(b)
    out["superlu_plain"] = {"rel_diff": float(np.linalg.norm(r0.x - ref) / np.linalg.norm(ref)),
                            "residual": r0.residual, "iterations": 1, "time": r0.timings["setup"] + r0.timings["solve"]}
    cands = {"pardiso_amd": make_solver("pardiso", ordering="amd"), "pardiso_metis": make_solver("pardiso"),
             "fieldsplit_gs": make_solver("fieldsplit", dofmap=dm, tol=tol_krylov),
             "fieldsplit_schur": make_solver("fieldsplit", dofmap=dm, coupling="schur", tol=tol_krylov),
             "condensed_psi": make_solver("condensed", dofmap=dm, s_vertices=sv),
             "condensed_full": make_solver("condensed", dofmap=dm, s_vertices=sv, mode="full"),
             "pardiso+refinement": ReuseRefinement(make_solver("pardiso"))}
    for k, solver in cands.items():
        t0 = time.perf_counter()
        r = solver.setup(A).solve(b)
        out[k] = {"rel_diff": float(np.linalg.norm(r.x - ref) / np.linalg.norm(ref)), "residual": r.residual,
                  "iterations": r.iterations, "time": time.perf_counter() - t0}
    return out


# --- reuse policies and condensed sweep -----------------------------------------------------------------------------
def sweep(s, solver, VG=np.linspace(0.0, 1.0, 11), hooks=None):
    a = s.asm
    a.V["G"] = 0.0
    u = ramp(a, equilibrium_start(s), {"D": 0.1}).u
    I, states = [], []
    t0 = time.perf_counter()
    for v in VG:
        u = ramp(a, u, {"G": float(v)}, solver=solver, hooks=hooks).u
        I.append(terminal_quantities(a, u)["current"]["D"])
        states.append(u.copy())
    return np.array(I), states, time.perf_counter() - t0


def reuse_study() -> dict:
    s = gfet()
    a = s.asm
    out = {}
    base = make_solver("superlu")
    I0, st0, t_ref = sweep(s, base)
    cands = {"pardiso_pattern": make_solver("pardiso"), "pardiso_none": make_solver("pardiso", reuse=ReusePolicy.NONE),
             "pardiso_refinement": ReuseRefinement(make_solver("pardiso")),
             "fieldsplit_preconditioner": make_solver("fieldsplit", dofmap=a.dofmap, tol=1e-12),
             "fieldsplit_rebuild": make_solver("fieldsplit", dofmap=a.dofmap, tol=1e-12, reuse=ReusePolicy.NONE),
             "condensed": make_solver("condensed", dofmap=a.dofmap, s_vertices=nonlinear_vertices(a))}
    for k, solver in cands.items():
        I, st, t = sweep(s, solver)
        d = {"max_state_diff": float(max(np.max(np.abs(x - y)) for x, y in zip(st, st0))),
             "max_rel_current_diff": float(np.max(np.abs(I / I0 - 1))), "time_s": t}
        base_s = solver.base if isinstance(solver, ReuseRefinement) else solver
        for attr in ("n_analyses", "n_factorizations", "n_amg_builds", "n_bulk_factorizations",
                     "n_dense_factorizations", "n_reused"):
            for obj in (solver, base_s):
                if hasattr(obj, attr):
                    d[attr] = int(getattr(obj, attr))
        out[k] = d
    out["superlu_reference"] = {"time_s": t_ref, "n_factorizations": base.n_factorizations}
    return out


def condensation_cost(hx: float, nsub: int, nair: int) -> dict:
    """Per-Newton-iteration cost (setup + 2 solves) of PARDISO on the full system vs. the condensed solver."""
    from graphen_dd.core.assembler import CoupledAssembler
    from graphen_dd.core.poisson import Electrode, stiffness
    from graphen_dd.core.sheet_dd import SheetDD
    from graphen_dd.devtools.cases import Structure
    from graphen_dd.meshmodel.builtin import Layer, RegionOverride, layered_mesh_2d
    from graphen_dd.meshmodel.orientation import cell_permittivity
    from graphen_dd.meshmodel.sheet import SheetGraph
    from graphen_dd.physics.contacts import EdgeContact
    from graphen_dd.physics.mobility import ConstantMobility

    x = np.linspace(0, 950, int(round(950 / hx)) + 1)
    mesh = layered_mesh_2d(x, [Layer("substrate", "SiO2", 300, nsub, 30.0), Layer("oxide", "HfO2", T_HFO2_D1, 6),
                               Layer("air", "vacuum", 120, nair, 4.0)], 0,
                           overrides=[RegionOverride("gate", "metal", (350, 600), (T_HFO2_D1, T_HFO2_D1 + 60))])
    K = stiffness(mesh, cell_permittivity(mesh))
    g = SheetGraph.from_mesh_interface(mesh)
    N = g.n_vertices
    sh = SheetDD(g, [graphene("S1p")], ConstantMobility(1.0, 1.0), [EdgeContact("S", (0,)), EdgeContact("D", (N - 1,))],
                 SC, recombination=FermiLevelRelaxation(1e-12 / SC.t0))
    asm = CoupledAssembler(K, sh, [Electrode("B", tuple(mesh.vertices_of_boundary("bottom"))),
                                   Electrode("G", tuple(mesh.vertices_of_regions("gate")))],
                           {"G": 0.0, "B": 0.0, "S": 0.0, "D": 0.0}, scaling=SC)
    s = Structure(mesh, sh, asm, None, SC)
    u = equilibrium_start(s)
    F, J = asm.residual_jacobian(u)
    pl = make_solver("pardiso", check_residual=False)
    pl.setup(J)
    cs = make_solver("condensed", dofmap=asm.dofmap, s_vertices=nonlinear_vertices(asm), check_residual=False)
    t0 = time.perf_counter()
    cs.setup(J)
    t_once = time.perf_counter() - t0

    def per_iteration(solver):
        ts = []
        for _ in range(5):
            t1 = time.perf_counter()
            solver.setup(J)
            solver.solve(-F)
            solver.solve(-0.5 * F)
            ts.append(time.perf_counter() - t1)
        return float(np.median(ts))
    tp, tc = per_iteration(pl), per_iteration(cs)
    return {"N": int(J.shape[0]), "N_Gamma": N, "pardiso_ms": tp * 1e3, "condensed_ms": tc * 1e3,
            "speedup": tp / tc, "one_off_s": t_once}


def fgmres_vs_h() -> dict:
    out = {}
    for hx in (5.0, 2.5, 1.25):
        s = gfet(0.0, hx)
        a = s.asm
        u = ramp(a, ramp(a, equilibrium_start(s), {"D": 0.1}).u, {"G": 0.5}).u
        F, J = a.residual_jacobian(u)
        row = {"N": int(J.shape[0])}
        for amg in ("rs", "sa"):
            for coupling in ("multiplicative", "schur"):
                r = make_solver("fieldsplit", dofmap=a.dofmap, amg=amg, coupling=coupling, tol=1e-10).setup(J).solve(-F)
                row[f"{amg}_{coupling}"] = r.iterations
        out[hx] = row
    return out


# --- synthetic matrices -----------------------------------------------------------------------------------------------
def synthetic() -> dict:
    n = 50
    L = sp.diags_array([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], offsets=[-1, 0, 1]).tocsr()
    Lp = L.tolil()
    Lp[10, 11] = 0.5
    Lp = sp.csr_array(Lp)
    pe = 0.5                                                       # upwind convection-diffusion: M-matrix
    up = sp.diags_array([-(1 + pe) * np.ones(n - 1), (2 + pe) * np.ones(n), -np.ones(n - 1)],
                        offsets=[-1, 0, 1]).tocsr()
    pe = 4.0                                                       # central differences, Peclet 4: not a Z-matrix
    ce = sp.diags_array([-(1 + pe / 2) * np.ones(n - 1), 2 * np.ones(n), -(1 - pe / 2) * np.ones(n - 1)],
                        offsets=[-1, 0, 1]).tocsr()
    out = {}
    for k, M in (("laplacian", L), ("laplacian_positive_offdiag", Lp), ("upwind_convection", up),
                 ("central_convection_Pe4", ce)):
        rep = matrix_report(M, level="full", tag=k)
        out[k] = {"m_matrix": is_m_matrix_candidate(rep), "z_matrix": rep["sign"]["all"]["z_matrix"],
                  "symmetric": rep["symmetry"]["all"]["numeric"] == 0.0, "report": rep}
    return out


# --- run --------------------------------------------------------------------------------------------------------------
def run() -> StepReport | None:
    rep = StepReport(
        12, "linsolve", title="Linear-solver service, static condensation, diagnostics",
        purpose=("Windows-native linear-solver service behind one interface (SuperLU, MKL PARDISO with symbolic reuse, "
                 "FGMRES with a psi | Gamma fieldsplit preconditioner on pyamg, static condensation onto Gamma, "
                 "factorisation reuse with Krylov refinement), matrix fingerprints, fill-in per ordering, solver "
                 "advisor with data-driven rules, dumps for out-of-process solvers.  PETSc is not used (DEV-008)."))
    rep.add_input("samples", "planar GFET (graphene S1p, R1 1 ps, EOT 4.3 nm, V_G 0.5 -> 0.6 V, V_DS 0.1 V); curved "
                             "GFET (A = 40 nm, step 11); QFSG/SEG/QFSG TFE switch (step 10, V_G -0.6, V_D -0.3 V)")
    rep.add_input("libraries", "scipy 1.18 (SuperLU, LAPACK/OpenBLAS), pypardiso 0.4.7 + MKL 2026.2, pyamg 5.4.1, "
                               "threadpoolctl 3.8")
    if is_root():
        save_samples()

    # --- 1. backends on saved Jacobians ----------------------------------------------------------------------------
    worst, cmp_all = 0.0, {}
    for name in SAMPLES:
        cmp_all[name] = compare_backends(name)
        worst = max(worst, max(v["rel_diff"] for k, v in cmp_all[name].items() if k != "superlu_plain"))
    plain = {n: cmp_all[n]["superlu_plain"]["rel_diff"] for n in SAMPLES}
    rep.check("all backends agree with the refined SuperLU solution on the saved Jacobians (3 samples, 7 backends): "
              "||x - x_ref||/||x_ref||", 0.0, worst, tol=1e-10, mode="max",
              note="Krylov tolerance 1e-13; reference SuperLU + 2 refinement steps; plain SuperLU differs by " +
                   ", ".join(f"{v:.1e}" for v in plain.values()) + " (QFSG/SEG TFE: kappa_1 ~ 5e13)")
    rep.save_json("backend_comparison.json", cmp_all, "relative differences, residuals, iterations and times")

    # --- 2. reuse policies --------------------------------------------------------------------------------------------
    ru = reuse_study()
    rep.save_json("reuse_policies.json", ru, "bias sweep V_G = 0 ... 1 V (11 points) with every reuse policy")
    rep.check("PARDISO ReusePolicy.PATTERN: one symbolic analysis for the whole sweep", 1,
              ru["pardiso_pattern"]["n_analyses"], tol=0, mode="abs",
              note=f"{ru['pardiso_pattern']['n_factorizations']} numeric factorisations; NONE: "
                   f"{ru['pardiso_none']['n_analyses']} analyses")
    nset = ru["pardiso_pattern"]["n_factorizations"]
    rep.check(f"ReusePolicy.FACTORIZATION_WITH_REFINEMENT: numeric factorisations (of {nset} Newton setups) <= 3/4",
              nset, ru["pardiso_refinement"]["n_factorizations"], tol=0.75 * nset, mode="max",
              note=f"{ru['pardiso_refinement']['n_reused']} solves by FGMRES on the previous LU; analyses "
                   f"{ru['pardiso_refinement']['n_analyses']}")
    nb = ru["fieldsplit_rebuild"]["n_amg_builds"]
    rep.check(f"ReusePolicy.PRECONDITIONER: AMG hierarchy builds (of {nb} setups) <= 1/4", nb,
              ru["fieldsplit_preconditioner"]["n_amg_builds"], tol=0.25 * nb, mode="max")
    wd = max(v["max_state_diff"] for k, v in ru.items() if k != "superlu_reference")
    rep.check("all reuse policies reproduce the SuperLU sweep (max |u - u_ref|, scaled)", 0.0, wd, tol=1e-9, mode="max")
    rep.check("condensed vs. full Newton over the sweep: states identical", 0.0, ru["condensed"]["max_state_diff"],
              tol=1e-10, mode="max", note=f"currents: {ru['condensed']['max_rel_current_diff']:.1e} relative; "
                                          f"{ru['condensed']['n_bulk_factorizations']} bulk factorisation")
    cc = [condensation_cost(*a) for a in ((5, 24, 8), (2, 48, 24), (2, 120, 60), (1, 200, 100))]
    rep.save_json("condensation_cost.json", cc, "per-Newton-iteration cost, PARDISO full vs. condensed")
    rep.notes.append("Condensation speed-up per Newton iteration vs. PARDISO with pattern reuse: " + ", ".join(
        f"{c['speedup']:.2f}x (N = {c['N']}, N_Gamma = {c['N_Gamma']})" for c in cc) +
        "; TDD 5.12.6 expected 10-100x (DEV-008: PARDISO pattern reuse makes the full sparse system cheap).")

    # --- 3. fingerprints and advisor ----------------------------------------------------------------------------------
    syn = synthetic()
    ok = (syn["laplacian"]["m_matrix"] and not syn["laplacian_positive_offdiag"]["m_matrix"]
          and syn["upwind_convection"]["m_matrix"] and not syn["central_convection_Pe4"]["z_matrix"]
          and syn["laplacian"]["symmetric"] and not syn["upwind_convection"]["symmetric"])
    rep.check("MatrixReport: M-matrix / Z-matrix / symmetry detection on synthetic matrices (Laplacian, positive "
              "off-diagonal, upwind and central convection)", True, ok, mode="bool")
    spd = syn["laplacian"]["report"]["conditioning"]["spectrum"]
    lam = 2 - 2 * np.cos(np.pi * np.arange(1, 51) / 51)
    rep.check("MatrixReport spectrum of the 1D Laplacian (lambda_min, analytic 2 - 2 cos(pi/51))", float(lam.min()),
              spd["min_abs"], tol=1e-10, mode="rel")
    recs, reports = {}, {}
    for name in SAMPLES:
        s, u, J, b = sample(name)
        reports[name] = matrix_report(J, s.asm.dofmap, s.sheet.graph, s.asm.K, level="full", tag=name)
        recs[name] = recommend(reports[name], dim=2, A=J).to_dict()
    rep.save_json("fingerprint_example.json", json.loads(to_json(reports["planar_gfet"])),
                  "MatrixReport of the planar GFET Jacobian")
    rep.save_text("fingerprint_example.md", "\n".join(to_markdown(reports[n]) for n in SAMPLES),
                  "MatrixReports of the three samples")
    rep.save_json("advisor_recommendations.json", recs, "SolverAdvisor output for the three samples")
    okp = all(r["backend"] == "pardiso" and any(o["offer"] == "static_condensation" for o in r["offers"])
              for r in recs.values())
    rep.check("advisor on the 2D samples: direct PARDISO with pattern reuse, static condensation offered", True, okp,
              mode="bool", note="; ".join(f"{k}: ordering {v['options'].get('ordering')}, condensation x"
                                          f"{v['offers'][0].get('estimated_speedup', float('nan')):.2f}"
                                          for k, v in recs.items()))
    rp, rc = reports["planar_gfet"], reports["curved_gfet"]
    rep.check("psi block SPD and Gamma blocks Z-matrices (planar GFET)", True,
              bool(rp["conditioning"]["psi_block_symmetric_part"]["positive_definite"]
                   and rp["sign"]["phin"]["z_matrix"] and rp["sign"]["phip"]["z_matrix"]
                   and rp["sign"]["psi"]["z_matrix"]), mode="bool")
    rep.check("curved GFET: positive psi off-diagonals detected and reported by the advisor", True,
              bool(not rc["sign"]["psi"]["z_matrix"]
                   and any("psi block" in w for w in recs["curved_gfet"]["warnings"])),
              mode="bool", note=f"{rc['sign']['psi']['frac_same_sign_offdiag']:.3f} of the psi off-diagonals "
                                "(sheared cells of the mapped mesh)")
    bus = HookBus()
    s = gfet()
    insp = MatrixInspector(bus, s.asm.dofmap, s.sheet.graph, s.asm.K, level="basic")
    ramp(s.asm, equilibrium_start(s), {"G": 0.2}, hooks=bus)
    rep.check("MatrixInspector fingerprints the first Jacobian of a sweep (hook on_linear_solve_start)", 1,
              len(insp.reports), tol=0, mode="abs")

    # --- 4. dump round trip and external solve ------------------------------------------------------------------------
    A, b, info = load_sample("planar_gfet")
    with tempfile.TemporaryDirectory() as td:
        D.dump(A, b, dofmap_from_info(info), Path(td) / "sys", formats=("npz", "mtx"), meta=info)
        A2, b2, _ = D.load(Path(td) / "sys")
        (Path(td) / "sys.npz").unlink()
        A3, b3, _ = D.load(Path(td) / "sys")
        rt = max(abs(A2 - A).max(), np.abs(b2 - b).max(), abs(A3 - A).max(), np.abs(b3 - b).max())
        script = ("import sys, numpy as np, scipy.io, scipy.sparse.linalg as s; "
                  "A = scipy.io.mmread(sys.argv[1], spmatrix=False).tocsc(); "
                  "b = np.asarray(scipy.io.mmread(sys.argv[2], spmatrix=False)).ravel(); "
                  "np.save(sys.argv[3], s.spsolve(A, b))")
        x_ext = D.solve_external(A, b, [sys.executable, "-I", "-c", script, "{mtx}", "{rhs}", "{x}"], td)
    x_ref = make_solver("superlu").setup(A).solve(b).x
    rep.check("dump round trip (npz and MatrixMarket, 17 digits): max |difference|", 0.0, float(rt), tol=0.0,
              mode="max")
    rep.check("external solve (separate Python process on the MatrixMarket dump) vs. in-process SuperLU", 0.0,
              float(np.linalg.norm(x_ext - x_ref) / np.linalg.norm(x_ref)), tol=1e-12, mode="max")

    # --- 5. FGMRES iterations vs h ------------------------------------------------------------------------------------
    fh = fgmres_vs_h()
    its = [v["rs_multiplicative"] for v in fh.values()]
    rep.check("FGMRES + fieldsplit (Ruge-Stuben AMG, block Gauss-Seidel): iterations bounded under h -> h/4", 15,
              max(its), tol=15, mode="max",
              note="iterations " + " / ".join(map(str, its)) + " for h_x = 5 / 2.5 / 1.25 nm; smoothed "
              "aggregation: " + " / ".join(str(v["sa_multiplicative"]) for v in fh.values()))
    rep.save_json("fgmres_vs_h.json", {str(k): v for k, v in fh.items()}, "FGMRES iterations (tol 1e-10)")

    # --- figures / tables ---------------------------------------------------------------------------------------------
    _fig_spy(rep)
    _fig_fill(rep, reports)
    _fig_C(rep)
    _timings_md(rep, cmp_all, ru, cc, fh)

    rep.assumptions += [
        "A-1201: the psi-block AMG of the fieldsplit preconditioner is classical Ruge-Stuben (pyamg); smoothed "
        "aggregation needs 27 -> 109 FGMRES iterations for h_x = 5 -> 1.25 nm on the graded 2D meshes, Ruge-Stuben "
        "10 -> 12 (close to BoomerAMG named by the TDD).",
        "A-1202: threading: KMP_BLOCKTIME = 0 is set before MKL is loaded and dense LAPACK calls of order < 1000 run "
        "with one BLAS thread (threadpoolctl); otherwise the idle MKL OpenMP threads and OpenBLAS's one-thread-per-"
        "logical-CPU pool oversubscribe the cores (dense LU 476 x 476: 5 ms vs. 40-200 ms).",
        "A-1203: the condensation set S contains Gamma and the vertices of dynamic (occupancy) charge sheets; the bulk "
        "rows are linear, so after the first exact Newton step the first bulk solve is skipped when ||b_B|| <= "
        "1e-15 ||b||.",
        "A-1204: advisor rules are Python expressions in a project YAML file evaluated without builtins (not for "
        "untrusted rule files).",
    ]
    rep.limitations += [
        "No PETSc (owner decision, DEV-008): no distributed-memory solves, no MUMPS/hypre/PCFIELDSPLIT, no PETSc "
        "binary dumps; UMFPACK/KLU and pymetis have no Windows wheels for CPython 3.13 (METIS ordering via PARDISO).",
        "Static condensation is exact but only ~1-2x faster than PARDISO with pattern reuse in 2D (TDD 5.12.6 assumed "
        "10-100x); its main value is the DtN/capacitance matrix and bulk-heavy meshes.",
        "MPI ranks each start MKL/OpenBLAS thread pools; set MKL_NUM_THREADS / OPENBLAS_NUM_THREADS per rank for "
        "parallel sweeps.",
    ]
    rep.tests += ["tests/unit/test_linsolve.py"]
    if is_root():
        rep.finalize()
    return rep


def _fig_spy(rep):
    A, _, info = load_sample("planar_gfet")
    dm = dofmap_from_info(info)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, o, t in zip(axs, ("natural", "rcm", "mmd_at_plus_a"), ("natural (field-blocked)", "RCM", "AMD (A^T + A)")):
        p = permutation(A, o)
        spy_blocks(ax, A, dm if o == "natural" else None, None if o == "natural" else p, markersize=0.3,
                   title=t)
        ax.set_title(f"{t}: nnz = {A.nnz}", fontsize=8)
    rep.save_figure(fig, "spy_rcm_amd.png", "Planar GFET Jacobian (N = 7831): natural field-blocked ordering with the "
                    "psi | phi_n | phi_p blocks, reverse Cuthill-McKee and approximate minimum degree on A^T + A.",
                    None)
    plt.close(fig)


def _fig_fill(rep, reports):
    keys = ("natural", "rcm", "colamd", "mmd_at_plus_a", "pardiso_amd", "pardiso_metis")
    labels = ("natural", "RCM", "COLAMD", "AMD (SuperLU)", "AMD (PARDISO)", "METIS (PARDISO)")
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.25
    cols = {"ordering": list(labels)}
    for i, name in enumerate(SAMPLES):
        f = reports[name]["fill"]
        vals = [f[k]["nnz_LU"] if k in f else np.nan for k in keys]
        ax.bar(np.arange(len(keys)) + (i - 1) * w, vals, w, label=f"{name} (nnz(A) = {reports[name]['size']['nnz']})")
        cols[name] = vals
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(keys)), labels, fontsize=8)
    ax.set_ylabel("nnz(L + U)")
    ax.legend(fontsize=7)
    rep.save_figure(fig, "fillin_vs_ordering.png", "Fill-in of the LU factors per ordering (SuperLU numeric, PARDISO "
                    "symbolic phase 11) for the three samples.", cols)
    plt.close(fig)


def _fig_C(rep):
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    cols = {}
    x0 = 350.0
    for A_amp, c in ((0.0, "k"), (40.0, "C3")):
        s = gfet(A_amp)
        g = s.sheet.graph
        dirich = np.concatenate([np.asarray(e.vertices) for e in s.asm.electrodes])
        C = capacitance_matrix(s.asm.K, g.verts, dirich)
        Cloc = EPS0 * C.sum(axis=1) / (g.area * SC.L0) * 1e2       # uF/cm^2 (F/m^2 * 100)
        xr = (s.mesh.X_ref if s.mesh.X_ref is not None else s.mesh.X)[g.verts, 0]
        axs[2].plot(xr, Cloc, "-", color=c, label=f"A = {A_amp:g} nm")
        cols[f"C_local_A{A_amp:g}"] = Cloc
        cols[f"x_A{A_amp:g}"] = xr
        if A_amp:
            im = axs[1].imshow(np.log10(np.abs(C) + 1e-12), cmap="magma", vmin=-6, vmax=1.5)
            axs[1].set_title("curved, A = 40 nm: log10 |C_kl|", fontsize=8)
        else:
            axs[0].imshow(np.log10(np.abs(C) + 1e-12), cmap="magma", vmin=-6, vmax=1.5)
            axs[0].set_title("planar: log10 |C_kl| (scaled, eps0 units)", fontsize=8)
    plt.colorbar(im, ax=axs[1])
    for ax in axs[:2]:
        ax.set_xlabel("Gamma vertex l")
        ax.set_ylabel("Gamma vertex k")
    cox = 16 * EPS0 / (T_HFO2_D1 * 1e-9) * 1e2
    cb = 3.9 * EPS0 / 300e-9 * 1e2
    axs[2].axhline(cox + cb, color="C0", ls="--", lw=0.8, label="planar C_ox + C_back")
    axs[2].axvspan(x0, x0 + 250, color="0.9")
    axs[2].set_xlabel("logical x [nm]")
    axs[2].set_ylabel("row sum / |omega_k|  [uF/cm^2]")
    axs[2].legend(fontsize=7)
    rep.save_figure(fig, "C_matrix_image.png", "Dirichlet-to-Neumann (capacitance) matrix of the bulk on Gamma "
                    "(electrodes grounded): planar vs. curved GFET; row sums per dual length = local coupling to all "
                    "electrodes (gate region shaded).", cols)
    plt.close(fig)


def _timings_md(rep, cmp_all, ru, cc, fh):
    L = ["# Solver timings (development machine: 4 cores / 8 threads, Windows 11)", "",
         "## One solve on the saved Jacobians (setup + solve, s; relative difference to SuperLU + 2 refinement "
         "steps; iterations)", "",
         "| backend | " + " | ".join(SAMPLES) + " |", "|---|" + "---|" * len(SAMPLES)]
    for k in cmp_all[SAMPLES[0]]:
        L.append(f"| {k} | " + " | ".join(f"{cmp_all[n][k]['time']:.3f} s, {cmp_all[n][k]['rel_diff']:.1e}, "
                                          f"{cmp_all[n][k]['iterations']} it" for n in SAMPLES) + " |")
    L += ["", "## Bias sweep V_G = 0 ... 1 V (11 points, planar GFET N = 7831)", "",
          "| solver / policy | time [s] | analyses | factorisations | AMG builds | max state diff |",
          "|---|---|---|---|---|---|",
          f"| superlu (reference) | {ru['superlu_reference']['time_s']:.2f} | - | "
          f"{ru['superlu_reference']['n_factorizations']} | - | 0 |"]
    for k, v in ru.items():
        if k == "superlu_reference":
            continue
        nf = v.get("n_factorizations", v.get("n_dense_factorizations", "-"))
        L.append(f"| {k} | {v['time_s']:.2f} | {v.get('n_analyses', '-')} | {nf} | {v.get('n_amg_builds', '-')} | "
                 f"{v['max_state_diff']:.1e} |")
    L += ["", "## Per-Newton-iteration cost: PARDISO (pattern reuse) vs. static condensation", "",
          "| N | N_Gamma | PARDISO [ms] | condensed [ms] | speed-up | one-off bulk work [s] |",
          "|---|---|---|---|---|---|"]
    for c in cc:
        L.append(f"| {c['N']} | {c['N_Gamma']} | {c['pardiso_ms']:.1f} | {c['condensed_ms']:.1f} | "
                 f"{c['speedup']:.2f} | "
                 f"{c['one_off_s']:.2f} |")
    L += ["", "## FGMRES iterations (tol 1e-10) vs. h_x", "",
          "| h_x [nm] | N | RS + GS | RS + Schur | SA + GS | SA + Schur |",
          "|---|---|---|---|---|---|"]
    for h, v in fh.items():
        L.append(f"| {h} | {v['N']} | {v['rs_multiplicative']} | {v['rs_schur']} | {v['sa_multiplicative']} | "
                 f"{v['sa_schur']} |")
    rep.save_text("solver_timings.md", "\n".join(L) + "\n", "timings of backends, reuse policies, condensation, FGMRES")


if __name__ == "__main__":
    run()
