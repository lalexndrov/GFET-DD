"""Step 12: linear-solver service (SuperLU, PARDISO, FGMRES fieldsplit, static condensation, reuse policies),
matrix fingerprints, advisor, dumps."""

from __future__ import annotations

import copy
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from graphen_dd.constants import EPS0
from graphen_dd.devtools.cases import T_HFO2_D1, equilibrium_start
from graphen_dd.devtools.steps import step12_linsolve as S
from graphen_dd.diagnostics import dump as D
from graphen_dd.diagnostics.advisor import recommend
from graphen_dd.diagnostics.fingerprint import is_m_matrix_candidate, matrix_report, to_json, to_markdown
from graphen_dd.diagnostics.hooks import HookBus
from graphen_dd.diagnostics.inspect import MatrixInspector
from graphen_dd.linsolve.api import BlockExtractor, ReusePolicy, make_solver
from graphen_dd.linsolve.krylov import fgmres
from graphen_dd.linsolve.reuse import ReuseRefinement
from graphen_dd.linsolve.schur import capacitance_matrix, nonlinear_vertices
from graphen_dd.nonlinear.continuation import ramp
from graphen_dd.nonlinear.newton import newton_solve

pytestmark = [pytest.mark.step12, pytest.mark.core]


def _random_system(n=300, seed=0):
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density=0.02, random_state=seed, format="csr") + sp.diags_array(4.0 + rng.random(n))
    return sp.csr_array(A), rng.normal(size=n)


@pytest.fixture(scope="module")
def gfet_state():
    s = S.gfet()
    a = s.asm
    u = ramp(a, ramp(a, equilibrium_start(s), {"D": 0.1}).u, {"G": 0.5}).u
    return s, u


def test_fgmres_matches_direct():
    A, b = _random_system()
    ilu = spla.spilu(sp.csc_array(A))
    x, info = fgmres(lambda v: A @ v, b, ilu.solve, tol=1e-13, restart=20)
    assert info["converged"] and info["iterations"] < 30
    assert np.linalg.norm(x - spla.spsolve(sp.csc_array(A), b)) / np.linalg.norm(x) < 1e-11
    x2, info2 = fgmres(lambda v: A @ v, b, None, tol=1e-12, restart=5, maxiter=400)   # restarted, unpreconditioned
    assert info2["converged"] and np.linalg.norm(A @ x2 - b) / np.linalg.norm(b) < 1e-12


def test_block_extractor():
    A, _ = _random_system(80)
    r, c = np.arange(0, 80, 3), np.arange(5, 60)
    ex = BlockExtractor(A, r, c)
    assert abs(ex.extract(A) - A[r][:, c]).max() == 0.0
    A2 = A.copy()
    A2.data *= 2.0
    assert ex.matches(A2) and abs(ex.extract(A2) - A2[r][:, c]).max() == 0.0


def test_pardiso_pattern_reuse_and_copy():
    A, b = _random_system()
    p = make_solver("pardiso")
    for k in range(3):
        A.data *= 1.0 + 0.1 * k
        r = p.setup(A).solve(b)
        assert r.residual < 1e-13
    assert p.n_analyses == 1 and p.n_factorizations == 3
    A.data *= 3.0                                                # in-place change after setup (assembler behaviour)
    assert np.linalg.norm(p._A @ p.solve(b).x - b) < 1e-11       # solve stays consistent with the factorised copy
    q = make_solver("pardiso", reuse=ReusePolicy.NONE)
    for _ in range(2):
        q.setup(A)
    assert q.n_analyses == 2


def test_superlu_refinement_on_ill_conditioned_sample():
    A, b, _ = S.load_sample("qfsg_seg_tfe")
    xr = make_solver("superlu", refine_steps=2).setup(A).solve(b).x
    xp = make_solver("pardiso").setup(A).solve(b).x
    assert np.linalg.norm(xr - xp) / np.linalg.norm(xp) < 1e-10


@pytest.mark.parametrize("name", S.SAMPLES)
def test_backends_agree_on_saved_jacobians(name):
    res = S.compare_backends(name)
    assert max(v["rel_diff"] for k, v in res.items() if k != "superlu_plain") < 1e-10


def test_condensed_newton_identical(gfet_state):
    s, u0 = gfet_state
    a = s.asm
    a.V["G"] = 0.7 / S.SC.U_T
    ref = newton_solve(a, u0, solver=make_solver("superlu"))
    for mode in ("psi", "full"):
        cs = make_solver("condensed", dofmap=a.dofmap, s_vertices=nonlinear_vertices(a), mode=mode)
        r = newton_solve(a, u0, solver=cs)
        assert r.converged and r.iterations == ref.iterations
        assert np.max(np.abs(r.u - ref.u)) < 1e-10
        assert cs.n_bulk_factorizations == 1
    a.V["G"] = 0.5 / S.SC.U_T


def test_reuse_refinement_newton(gfet_state):
    s, u0 = gfet_state
    a = s.asm
    a.V["G"] = 0.7 / S.SC.U_T
    ref = newton_solve(a, u0, solver=make_solver("superlu"))
    rr = ReuseRefinement(make_solver("pardiso"))
    r = newton_solve(a, u0, solver=rr)
    assert r.converged and np.max(np.abs(r.u - ref.u)) < 1e-10
    assert rr.n_factorizations < r.iterations and rr.base.n_analyses == 1
    a.V["G"] = 0.5 / S.SC.U_T


def test_fieldsplit_iterations_and_preconditioner_reuse(gfet_state):
    s, u0 = gfet_state
    a = s.asm
    F, J = a.residual_jacobian(u0)
    for coupling in ("multiplicative", "schur", "additive"):
        fs = make_solver("fieldsplit", dofmap=a.dofmap, coupling=coupling, tol=1e-12)
        r = fs.setup(J).solve(-F)
        assert r.stats["converged"] and r.iterations <= (40 if coupling == "additive" else 15)
    fs = make_solver("fieldsplit", dofmap=a.dofmap)
    J2 = J.copy()
    J2.data *= 1.0 + 1e-3
    fs.setup(J)
    fs.setup(J2)
    assert fs.n_amg_builds == 1
    fs.setup(J2, reuse=ReusePolicy.NONE)
    assert fs.n_amg_builds == 2


def test_capacitance_matrix_planar(gfet_state):
    s, _ = gfet_state
    g = s.sheet.graph
    dirich = np.concatenate([np.asarray(e.vertices) for e in s.asm.electrodes])
    C = capacitance_matrix(s.asm.K, g.verts, dirich)
    assert np.allclose(C, C.T, atol=1e-12 * np.abs(C).max())           # reciprocity
    loc = EPS0 * C.sum(axis=1) / (g.area * S.SC.L0)
    x = s.mesh.X[g.verts, 0]
    mid = (x > 420) & (x < 530)
    ref = 16 * EPS0 / (T_HFO2_D1 * 1e-9) + 3.9 * EPS0 / 300e-9
    assert np.allclose(loc[mid], ref, rtol=0.01)


def test_fingerprint_synthetic():
    syn = S.synthetic()
    assert syn["laplacian"]["m_matrix"] and syn["upwind_convection"]["m_matrix"]
    assert not syn["laplacian_positive_offdiag"]["m_matrix"] and not syn["central_convection_Pe4"]["z_matrix"]
    rep = syn["laplacian"]["report"]
    assert rep["conditioning"]["kappa1_estimate"] > 1e3
    assert "MatrixReport" in to_markdown(rep) and to_json(rep)


def test_fingerprint_blocks(gfet_state):
    s, u = gfet_state
    _, J = s.asm.residual_jacobian(u)
    rep = matrix_report(J, s.asm.dofmap, s.sheet.graph, s.asm.K, level="basic")
    assert rep["size"]["blocks"] == {"psi": s.asm.K.shape[0], "phin": s.sheet.graph.n_vertices,
                                     "phip": s.sheet.graph.n_vertices}
    assert sum(map(sum, rep["size"]["block_nnz"])) == J.nnz
    assert rep["symmetry"]["psi"]["numeric"] < 1e-14 and rep["symmetry"]["phin"]["numeric"] > 1e-6
    assert rep["sign"]["psi"]["z_matrix"] and rep["blocks"]["sheet_diag_Cq"]["min"] > 0
    assert rep["sign"]["negative_transmissibility_edges"] == []
    assert not is_m_matrix_candidate(rep)                    # nonsymmetric coupling blocks with positive entries


def test_advisor_rules(gfet_state):
    s, u = gfet_state
    _, J = s.asm.residual_jacobian(u)
    rep = matrix_report(J, s.asm.dofmap, s.sheet.graph, s.asm.K, level="full")
    rec = recommend(rep, dim=2)
    assert rec.backend == "pardiso" and rec.reuse == "pattern"
    assert rec.offers and rec.offers[0]["offer"] == "static_condensation"
    big = copy.deepcopy(rep)
    for v in big["fill"].values():
        v["nnz_LU"] = 1e12
    big["size"]["n"] = 3e6
    rec2 = recommend(big, dim=3)
    assert rec2.backend == "fieldsplit" and rec2.options["coupling"] == "multiplicative" and not rec2.offers
    big["blocks"]["coupling_strength"] = 0.5
    big["conditioning"]["kappa1_estimate"] = 1e15
    rec3 = recommend(big, dim=3)
    assert rec3.options["coupling"] == "schur" and rec3.options.get("iterative_refinement")


def test_dump_round_trip_and_external(tmp_path):
    A, b = _random_system(60)
    D.dump(A, b, None, tmp_path / "s", formats=("npz", "mtx"), meta={"case": "random"})
    A1, b1, info = D.load(tmp_path / "s")
    (tmp_path / "s.npz").unlink()
    A2, b2, _ = D.load(tmp_path / "s")
    assert info["case"] == "random"
    assert abs(A1 - A).max() == 0 and abs(A2 - A).max() == 0 and np.array_equal(b2, b)
    script = ("import sys, numpy as np, scipy.io, scipy.sparse.linalg as s; A = scipy.io.mmread(sys.argv[1], "
              "spmatrix=False).tocsc(); b = np.asarray(scipy.io.mmread(sys.argv[2], spmatrix=False)).ravel(); "
              "np.save(sys.argv[3], s.spsolve(A, b))")
    x = D.solve_external(A, b, [sys.executable, "-I", "-c", script, "{mtx}", "{rhs}", "{x}"], tmp_path)
    assert np.linalg.norm(A @ x - b) / np.linalg.norm(b) < 1e-13


def test_matrix_inspector(gfet_state):
    s, u = gfet_state
    bus = HookBus()
    insp = MatrixInspector(bus, s.asm.dofmap, level="basic")
    a = s.asm
    ramp(a, u, {"G": 0.55}, hooks=bus)
    ramp(a, u, {"G": 0.5}, hooks=bus)
    assert len(insp.reports) == 1                            # only the first Jacobian of the sweep
    insp.new_sweep("second")
    bus.emit("on_linear_solve_start", A=a.J)
    bus.emit("on_failed", result=None, reason="test")
    assert [r["tag"] for r in insp.reports[1:]] == ["second:first", "second:failed"]
