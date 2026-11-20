"""Step 04 - built-in 2D mesh, P1 Poisson with tensor permittivity, sheet charge, MOS capacitor (TDD 13.2 step 4).

Verification content: patch test, T-13 tilted uniaxial slab, T-1 graphene MOS capacitor (C_gg vs. the analytic
C_ox - C_q series, C_q,min), Robin gap, discrete Gauss law, global 3x3 pattern (analytic nnz per block,
symmetry), scatter-map assembly vs. COO reference, FD Jacobians (coupled and equilibrium problems).
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.colors import ListedColormap

from graphen_dd.constants import EPS0
from graphen_dd.core.assembler import EquilibriumPoisson
from graphen_dd.core.poisson import Electrode, stiffness
from graphen_dd.core.scaling import Scaling
from graphen_dd.devtools.cases import (T_HFO2_D1, analytic_moscap_cgg, gated_sheet, graphene, mos_capacitor)
from graphen_dd.devtools.report import StepReport
from graphen_dd.meshmodel.builtin import Layer, layered_mesh_2d
from graphen_dd.meshmodel.kernels2d import assemble_stiffness
from graphen_dd.meshmodel.orientation import cell_permittivity, uniaxial_tensor
from graphen_dd.nonlinear.newton import newton_solve
from graphen_dd.parallel.mpi import is_root, parallel_map
from graphen_dd.physics.materials import dielectric

SC = Scaling()


# ---------------------------------------------------------------------------------------------
def _patch_test(rng) -> float:
    """Linear psi is reproduced exactly on a jittered mesh with a constant anisotropic tensor."""
    mesh = layered_mesh_2d(np.linspace(0, 10, 11), [Layer("a", "SiO2", 5.0, 5), Layer("b", "SiO2", 5.0, 5)], 0)
    X = mesh.X.copy()
    bnd = np.unique(mesh.boundary_facets)
    inner = np.setdiff1d(np.arange(mesh.n_vertices), bnd)
    X[inner] += rng.uniform(-0.3, 0.3, (inner.size, 2))
    eps = np.tile(uniaxial_tensor(3.76, 6.9, np.array([[math.sin(0.4), math.cos(0.4)]])), (mesh.n_cells, 1, 1))
    K = assemble_stiffness(X, mesh.cells, eps)
    exact = 0.7 * X[:, 0] - 1.3 * X[:, 1] + 0.2
    psi = exact.copy()
    Kii = K[inner][:, inner]
    rhs = -(K[inner][:, bnd] @ exact[bnd])
    psi[inner] = sp.linalg.spsolve(sp.csc_array(Kii), rhs)
    return float(np.max(np.abs(psi - exact)))


def _tilted_slab(theta_deg: float) -> tuple[float, float]:
    """Capacitance per area of a slab with a tilted uniaxial hBN tensor: (numeric centre value, analytic)."""
    t = 10.0
    W = 50 * t
    die = dielectric("hBN")
    th = math.radians(theta_deg)
    mesh = layered_mesh_2d(np.linspace(0, W, 501), [Layer("slab", "hBN", t, 10)], 0)
    custom = die.with_orientation("fixed", (math.sin(th), 0.0, math.cos(th)))
    eps = cell_permittivity(mesh, {"hBN": custom})
    K = assemble_stiffness(mesh.X, mesh.cells, eps)
    top, bot = mesh.vertices_of_boundary("top"), mesh.vertices_of_boundary("bottom")
    psi = np.zeros(mesh.n_vertices)
    psi[top] = 1.0
    fixed = np.concatenate([top, bot])
    free = np.setdiff1d(np.arange(mesh.n_vertices), fixed)
    psi[free] = sp.linalg.spsolve(sp.csc_array(K[free][:, free]), -(K[free][:, fixed] @ psi[fixed]))
    r = K @ psi
    xc = np.argmin(np.abs(mesh.X[top, 0] - W / 2))
    v = top[xc]
    dx = W / 500
    C_num = r[v] / dx * EPS0 / (t * 1e-9) * t      # reaction per unit length, scaled -> eps0 * eps_eff / t
    eps_zz = die.eps_normal * math.cos(th) ** 2 + die.eps_inplane * math.sin(th) ** 2
    return float(C_num), float(EPS0 * eps_zz / (t * 1e-9))


def _cgg_curve(model: str, gate: str, V: np.ndarray):
    """Numeric C_gg(V) by central differences of the gate reaction charge (+-1 mV)."""
    mat = graphene(model)
    s = mos_capacitor(mat, gate=gate)
    eq = EquilibriumPoisson(s.asm, 0.0)
    qs = s.scaling.poisson_row_scale(2) / (100.0 * s.scaling.L0)
    psi = np.zeros(s.mesh.n_vertices)
    out = []
    for v in V:
        q = []
        for d in (1e-3, -1e-3):
            s.asm.V["G"] = (v + d) / s.scaling.U_T
            r = newton_solve(eq, psi)
            if not r.converged:
                raise RuntimeError(f"Newton failed at V = {v + d}")
            psi = r.u
            q.append(eq.electrode_charges(psi)["G"] * qs)
        out.append((q[0] - q[1]) / 2e-3)
    return np.array(out)


def _cgg_task(args):
    model, gate = args
    V = np.linspace(-1.0, 1.0, 41)
    return _cgg_curve(model, gate, V)


def _block_counts(A: np.ndarray, Nw: int, Ng: int) -> dict:
    sl = {"psi": slice(0, Nw), "n": slice(Nw, Nw + Ng), "p": slice(Nw + Ng, Nw + 2 * Ng)}
    return {f"A_{a}{b}": int(A[sl[a], sl[b]].sum()) for a in sl for b in sl}


def run() -> StepReport | None:
    rep = StepReport(
        4, "poisson_moscap", title="Built-in 2D mesh, P1 Poisson, sheet-charge coupling (MOS capacitor)",
        purpose=("Bulk electrostatics and its coupling to the sheet: structured layered mesh with tags, P1 stiffness "
                 "with per-cell rotated permittivity tensors, electrodes with work functions, lumped Robin gap, sheet "
                 "charge with quantum capacitance in the Jacobian, the global [psi | phi_n | phi_p] pattern with all "
                 "assembly maps, Dirichlet elimination with reactions, and the equilibrium Poisson solve."))
    rep.add_input("MOS capacitor", f"back plane / 300 nm SiO2 / graphene / {T_HFO2_D1:.2f} nm HfO2 (EOT 4.3 nm) / gate")
    rep.add_input("gate work function", "Phi_m = Phi0 = 4.5 eV (CNP at V_G = 0)")
    rep.add_input("mesh (MOS)", "6 x-nodes, SiO2 30 cells graded 20:1 towards Gamma, HfO2 8 cells")
    rep.add_input("graphene models", "S1 clean; S1p puddles (n0 = 5e11 cm^-2, sigma_p = 67.9 meV)")
    rng = np.random.default_rng(4)

    # --- 1. patch test and tilted slab ---------------------------------------------------------
    rep.check("patch test: linear psi reproduced on a jittered mesh (constant tilted uniaxial tensor)", 0.0,
              _patch_test(rng), tol=1e-12, mode="max", note="max abs. error")
    slab_rows = {"theta_deg": [], "C_num_uF/cm2": [], "C_ana_uF/cm2": [], "rel_err": []}
    for th in (0.0, 27.0, 45.0, 90.0):
        cn, ca = _tilted_slab(th)
        slab_rows["theta_deg"].append(th)
        slab_rows["C_num_uF/cm2"].append(cn * 100)
        slab_rows["C_ana_uF/cm2"].append(ca * 100)
        slab_rows["rel_err"].append(cn / ca - 1)
        rep.check(f"T-13 tilted hBN slab, theta = {th:g} deg: C = eps0 eps_zz / t", ca * 100, cn * 100, tol=1e-3,
                  unit="uF/cm^2", mode="rel", note="eps_zz = 3.76 cos^2 + 6.9 sin^2")
    rep.save_csv("tilted_slab.csv", slab_rows, description="T-13 capacitance of the tilted uniaxial slab")

    # --- 2. MOS capacitor (MPI-parallel over the four curves) ------------------------------------
    V = np.linspace(-1.0, 1.0, 41)
    cases = [("S1", "dirichlet"), ("S1p", "dirichlet"), ("S1", "robin")]
    curves = dict(zip(cases, parallel_map(_cgg_task, cases)))
    ana = {c: analytic_moscap_cgg(graphene(c[0]), V, C_gap=2.9e-2 if c[1] == "robin" else None) for c in cases}
    for c in cases:
        err = np.max(np.abs(curves[c] / ana[c][:, 2] - 1))
        rep.check(f"T-1 C_gg(V_G) vs analytic series, graphene {c[0]}, {c[1]} gate, V_G in [-1, 1] V", 0.0, float(err),
                  tol=5e-3, mode="max", note="max rel.; FD of the gate reaction charge, dV = 1 mV")
    Cox = 3.9 * EPS0 / 4.3e-9
    Cb = 3.9 * EPS0 / 300e-9
    i0 = int(np.argmin(np.abs(V)))
    cq_min = 1.0 / (1.0 / curves[("S1", "dirichlet")][i0] - 1.0 / Cox) - Cb
    rep.check("C_q,min extracted from the numeric C_gg (S1, V_G = V_CNP)", 0.844, cq_min * 100, tol=5e-3,
              unit="uF/cm^2", mode="rel")
    cq_min_p = 1.0 / (1.0 / curves[("S1p", "dirichlet")][i0] - 1.0 / Cox) - Cb
    rep.notes.append(f"C_q,min extracted for S1p: {cq_min_p * 100:.3f} uF/cm^2 (step 1 value 1.542).")

    # --- 3. Gauss law and terminal charges --------------------------------------------------------
    s = mos_capacitor(graphene("S1p"))
    eq = EquilibriumPoisson(s.asm, 0.0)
    s.asm.V["G"] = 0.8 / SC.U_T
    s.asm.V["B"] = -0.3 / SC.U_T
    r = newton_solve(eq, np.zeros(s.mesh.n_vertices))
    tq = s.asm.terminal_quantities(eq.full_state(r.u))
    gauss = abs(tq["charge"]["G"] + tq["charge"]["B"] + tq["sheet_charge"]) / abs(tq["charge"]["G"])
    rep.check("discrete Gauss law Q_G + Q_B + Q_sheet = 0 (MOS, V_G = 0.8 V, V_B = -0.3 V)", 0.0, gauss, tol=1e-12,
              mode="max", note="relative to |Q_G|")
    gs = gated_sheet(graphene("S1p"))
    eqg = EquilibriumPoisson(gs.asm, 0.0)
    gs.asm.V["G"] = 1.0 / SC.U_T
    rg = newton_solve(eqg, np.zeros(gs.mesh.n_vertices))
    tq = gs.asm.terminal_quantities(eqg.full_state(rg.u))
    gauss = abs(tq["charge"]["G"] + tq["charge"]["B"] + tq["sheet_charge"]) / abs(tq["charge"]["G"])
    rep.check("discrete Gauss law, top-gated strip with metal gate block and air (V_G = 1 V)", 0.0, gauss, tol=1e-12,
              mode="max")
    rep.check("equilibrium Newton converged (gated strip, from psi = 0)", True, rg.converged, mode="bool",
              note=f"{rg.iterations} iterations")

    # --- 4. global pattern, maps, Jacobians ------------------------------------------------------------
    sm = mos_capacitor(graphene("S1p"), nx=7, n_sub=6, n_ox=3)
    asm = sm.asm
    nx, nz = sm.mesh.tags["structured"]["nx"], sm.mesh.tags["structured"]["nz"]
    Nw, Ng = sm.mesh.n_vertices, sm.sheet.graph.n_vertices
    A = asm.pattern.boolean().toarray()
    cnt = _block_counts(A, Nw, Ng)
    n_edges = nz * (nx - 1) + nx * (nz - 1) + (nx - 1) * (nz - 1)
    expect = {"A_psipsi": Nw + 2 * n_edges, "A_psin": 3 * Ng - 2, "A_psip": 3 * Ng - 2, "A_npsi": 3 * Ng - 2,
              "A_ppsi": 3 * Ng - 2, "A_nn": 3 * Ng - 2, "A_pp": 3 * Ng - 2, "A_np": Ng, "A_pn": Ng}
    ok = all(cnt[k] == v for k, v in expect.items())
    rep.check("nnz per block = analytic count for the structured mesh (9 blocks)", True, ok, mode="bool",
              note=", ".join(f"{k}={cnt[k]}" for k in expect))
    rep.check("global pattern structurally symmetric", True, bool((A != A.T).sum() == 0), mode="bool")
    u = np.concatenate([rng.uniform(-3, 3, Nw), rng.uniform(-2, 2, 2 * Ng)])
    u = asm.prepare(u)
    F, J = asm.residual_jacobian(u)
    Jpp = J.toarray()[:Nw, :Nw]
    rep.check("psi-psi block numerically symmetric after Dirichlet elimination", 0.0,
              float(np.max(np.abs(Jpp - Jpp.T))), tol=1e-14, mode="max")
    rep.check("Jacobian is CSR (int32 indices, float64 data), no dense object", True,
              bool(isinstance(J, sp.csr_array) and J.indices.dtype == np.int32 and J.data.dtype == np.float64),
              mode="bool")
    # COO reference assembly (gated strip with lumped contacts)
    gs2 = gated_sheet(graphene("S1p"), h_x=50.0)
    a2 = gs2.asm
    Nw2, Ng2 = gs2.mesh.n_vertices, gs2.sheet.graph.n_vertices
    u2 = a2.prepare(np.concatenate([rng.uniform(-3, 3, Nw2), rng.uniform(-2, 2, 2 * Ng2)]))
    F2, J2 = a2.residual_jacobian(u2, eliminate=False)
    ev = a2.last["eval"]
    g = gs2.sheet.graph
    k, l = g.edges[:, 0], g.edges[:, 1]
    verts = g.verts
    on, op = Nw2, Nw2 + Ng2
    loc = np.arange(Ng2)
    R, C, Vv = [a2._K_rows], [a2._K_cols], [a2._K_vals]
    dsig = ev.state.dsigma
    for j, cc in enumerate((verts, on + loc, op + loc)):
        R.append(verts)
        C.append(cc)
        Vv.append(-SC.lam * g.area * dsig[:, j])
    for o, dF, dv in ((on, ev.dFn_e, ev.dFn_v), (op, ev.dFp_e, ev.dFp_v)):
        o2 = op if o == on else on
        for j, cc in enumerate((verts[k], verts[l], o + k, o + l, o2 + k, o2 + l)):
            for sg, rr in ((1.0, o + k), (-1.0, o + l)):
                R.append(rr)
                C.append(cc)
                Vv.append(sg * dF[:, j])
        for j, cc in enumerate((verts, on + loc, op + loc)):
            R.append(o + loc)
            C.append(cc)
            Vv.append(dv[:, j])
    n2 = a2.dofmap.n
    Jref = sp.coo_array((np.concatenate(Vv), (np.concatenate(R), np.concatenate(C))), shape=(n2, n2)).toarray()
    Jref[a2.dir_dofs, :] = 0.0
    Jref[a2.dir_dofs, a2.dir_dofs] = 1.0
    rep.check("scatter-map assembly vs COO reference (coupled, lumped contacts, random state)", 0.0,
              float(np.max(np.abs(J2.toarray() - Jref)) / np.max(np.abs(Jref))), tol=1e-14, mode="max")
    # FD Jacobian of the coupled residual (columns of non-Dirichlet unknowns)
    Ja = J2.toarray()
    free = np.setdiff1d(np.arange(n2), a2.dir_dofs)
    err = 0.0
    h = 1e-6
    for j in free:
        e = np.zeros(n2)
        e[j] = h
        fd = (a2.residual_jacobian(u2 + e, False)[0] - a2.residual_jacobian(u2 - e, False)[0]) / (2 * h)
        err = max(err, float(np.max(np.abs(fd - Ja[:, j]))))
    rep.check("coupled Jacobian vs central FD (all free columns, random state)", 0.0, err / np.max(np.abs(Ja)),
              tol=1e-7, mode="max", note=f"N = {n2}; max abs. / max |J|")
    eqs = EquilibriumPoisson(asm, 0.3)
    psi = eqs.prepare(rng.uniform(-3, 3, Nw))
    Fe, Je = eqs.residual_jacobian(psi)
    Jd = Je.toarray()
    err = 0.0
    for j in np.setdiff1d(np.arange(Nw), eqs.dir_dofs):
        e = np.zeros(Nw)
        e[j] = h
        fd = (eqs.residual_jacobian(psi + e, False)[0] - eqs.residual_jacobian(psi - e, False)[0]) / (2 * h)
        err = max(err, float(np.max(np.abs(fd - Jd[:, j]))))
    rep.check("equilibrium Poisson Jacobian vs central FD", 0.0, err / np.max(np.abs(Jd)), tol=1e-7, mode="max")

    # --- figures ---------------------------------------------------------------------------------------
    _fig_mesh(rep, gs)
    _fig_spy(rep, sm)
    _fig_assembly(rep)
    _fig_cgg(rep, V, curves, ana)
    _fig_psi(rep, gs, rg.u)

    rep.assumptions += [
        "A-0401: the global pattern is structurally symmetric (TDD 5.12.2), so A_psi_n and A_psi_p carry the "
        "transposed A_n_psi pattern (3 per Gamma row in 2D/1D) as structural zeros instead of 1 (TDD 5.12.1 table).",
        "A-0402: 4H-SiC permittivity in the layer-normal convention: eps_normal (c axis) = 10.03, eps_inplane = 9.66 "
        "(Patrick & Choyke; TDD 7.4 lists 9.66/10.03 as perp/par).",
        "A-0403: Dirichlet values are imposed on u before every Newton solve (prepare); the zeroed Dirichlet columns "
        "of TDD 5.11.7 are then exact.",
        "A-0404: follow_offset_surface uses the normal of the nearest Gamma vertex (TDD 7.3 fallback); planar here.",
        "A-0405: metal regions of the built-in mesh are meshed cells whose vertices are all Dirichlet (placeholder "
        "eps = 1).",
    ]
    rep.notes.append("MPI: the three C_gg(V) sweeps run as independent tasks through parallel_map.")
    rep.tests += ["tests/unit/test_builtin_mesh.py", "tests/unit/test_poisson.py", "tests/unit/test_coupled_pattern.py"]
    if is_root():
        rep.finalize()
    return rep


# ---------------------------------------------------------------------------------------------
def _region_colors(mesh):
    names = list(mesh.tags["cell_regions"].values())
    palette = {"SiO2": "#c9dcef", "HfO2": "#f6d38b", "vacuum": "#f2f2f2", "metal": "#9a9a9a", "hBN": "#cfe8c9"}
    cols = [palette.get(mesh.material_of_region(n), "#dddddd") for n in names]
    return names, cols


def _fig_mesh(rep, s):
    mesh = s.mesh
    names, cols = _region_colors(mesh)
    rid = {n: k for k, n in mesh.tags["cell_regions"].items()}
    idx = np.array([list(rid.values()).index(r) for r in mesh.cell_region])
    fig, ax = plt.subplots(2, 1, figsize=(12, 8.5), gridspec_kw={"height_ratios": [1, 1.2]})
    xmax = float(mesh.X[:, 0].max())
    for a, (xl, zl) in zip(ax, (((0, xmax), (-300, 80)), ((300, 420), (-25, 45)))):
        a.tripcolor(mesh.X[:, 0], mesh.X[:, 1], mesh.cells, facecolors=idx, cmap=ListedColormap(cols),
                    vmin=-0.5, vmax=len(cols) - 0.5, edgecolors="k", linewidth=0.15)
        g = s.sheet.graph
        a.plot(g.X[:, 0], g.X[:, 1], "r-", lw=2, label="Gamma (graphene)")
        for e, c in zip(s.asm.electrodes, ("C2", "C4")):
            v = np.asarray(e.vertices)
            a.plot(mesh.X[v, 0], mesh.X[v, 1], ".", color=c, ms=3, label=f"electrode {e.terminal} (Dirichlet)")
        a.plot(g.X[[0, -1], 0], g.X[[0, -1], 1], "s", color="C1", ms=7, label="lumped contacts S, D")
        a.set_xlim(*xl)
        a.set_ylim(*zl)
        a.set_xlabel("x [nm]")
        a.set_ylabel("z [nm]")
    ax[0].set_title("Built-in layered mesh of a top-gated graphene strip (regions: SiO2, HfO2, air, metal gate)")
    ax[1].set_title("zoom at the source-side gate edge: every stack interface is a node row")
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=f"{n} ({mesh.material_of_region(n)})") for n, c in zip(names, cols)]
    h, lab = ax[0].get_legend_handles_labels()
    ax[0].legend(handles + h, [x.get_label() for x in handles] + lab, fontsize=7, loc="lower right", ncol=2)
    rep.save_figure(fig, "mesh_builtin.png",
                    f"built-in structured mesh ({mesh.n_vertices} vertices, {mesh.n_cells} triangles, "
                    f"N_Gamma = {s.sheet.graph.n_vertices}) with region tags, Gamma, electrodes and contacts.")
    plt.close(fig)


def _fig_spy(rep, s):
    asm = s.asm
    A = asm.pattern.boolean().toarray()
    Nw, Ng = s.mesh.n_vertices, s.sheet.graph.n_vertices
    cnt = _block_counts(A, Nw, Ng)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.spy(A, markersize=1.6, color="k")
    for b in (Nw - 0.5, Nw + Ng - 0.5):
        ax.axhline(b, color="C3", lw=1)
        ax.axvline(b, color="C3", lw=1)
    centers = {"psi": Nw / 2, "n": Nw + Ng / 2, "p": Nw + 1.5 * Ng}
    labels =[("psi", "psi"), ("psi", "n"), ("psi", "p"), ("n", "psi"), ("n", "n"), ("n", "p"), ("p", "psi"),
              ("p", "n"), ("p", "p")]
    for r_, c_ in labels:
        ax.text(centers[c_], centers[r_], f"{cnt['A_' + r_ + c_]}", ha="center", va="center", fontsize=8, color="C0",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    ax.set_title(f"Global Jacobian pattern [psi | phi_n | phi_p]: N_Omega = {Nw}, N_Gamma = {Ng}, "
                 f"nnz = {asm.pattern.nnz}\n(numbers: nnz per block)", fontsize=9)
    rep.save_figure(fig, "spy_global_pattern.png",
                    "3x3 block structure with block boundaries and nnz per block; tridiagonal Gamma blocks, diagonal "
                    "n-p coupling, psi-phi couplings on the Gamma rows/columns only.",
                    data={"row": asm.pattern.row_of, "col": asm.pattern.indices})
    plt.close(fig)


def _fig_assembly(rep):
    """Tiny mesh (3 x 3 bulk vertices, Gamma = middle row) coloured by contribution class (TDD 5.12.7)."""
    from graphen_dd.core.assembler import CoupledAssembler
    from graphen_dd.core.poisson import RobinGap
    from graphen_dd.core.sheet_dd import SheetDD
    from graphen_dd.meshmodel.sheet import SheetGraph
    from graphen_dd.physics.contacts import EdgeContact
    from graphen_dd.physics.mobility import ConstantMobility

    mesh = layered_mesh_2d(np.array([0.0, 1.0, 2.0]), [Layer("below", "SiO2", 1.0, 1), Layer("above", "HfO2", 1.0, 1)], 0)
    K = stiffness(mesh, cell_permittivity(mesh))
    g = SheetGraph.from_mesh_interface(mesh)
    sh = SheetDD(g, [graphene("S1p")], ConstantMobility(1.0, 1.0),
                 [EdgeContact("S", (0,), "lumped", 5e-4), EdgeContact("D", (2,), "lumped", 5e-4)], SC)
    asm = CoupledAssembler(K, sh, [Electrode("G", (6, 7, 8))], {"G": 0.0, "S": 0.0, "D": 0.0},
                           robin=[RobinGap("B", (0,), (1.0,))], scaling=SC)
    P = asm.pattern
    classes = [("K", "P1 stiffness K(eps)", "C0"), ("sheet_charge", "sheet charge: C_q diag + dsigma/dphi", "C1"),
               ("robin", "Robin gap (lumped)", "C5"), ("edge_n", "SG edge, electrons", "C2"),
               ("edge_p", "SG edge, holes", "C3"), ("vertex_n", "vertex terms n (contact, recombination)", "C4"),
               ("vertex_p", "vertex terms p (contact, recombination)", "C6")]
    n = P.n
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    offsets = [(-0.28, -0.28), (0.0, -0.28), (0.28, -0.28), (-0.28, 0.0), (0.28, 0.0), (-0.28, 0.28), (0.0, 0.28)]
    for (name, label, col), (dx, dy) in zip(classes, offsets):
        pos = P.maps[name]
        rr, cc = P.row_of[pos], P.indices[pos]
        uniq = np.unique(pos)
        ax.plot(P.indices[uniq] + dx, P.row_of[uniq] + dy, "s", color=col, ms=5.5,
                label=f"{label}: map '{name}', {pos.size} writes -> {uniq.size} entries")
    allpos = np.arange(P.nnz)
    ax.plot(P.indices[allpos], P.row_of[allpos], "s", mfc="none", mec="k", ms=15, mew=0.6, label=f"pattern entry (nnz = {P.nnz})")
    dd = asm.dir_dofs
    ax.plot(dd, dd, "x", color="k", ms=10, label="Dirichlet row (gate vertices 6, 7, 8)")
    Nw, Ng = mesh.n_vertices, g.n_vertices
    for b in (Nw - 0.5, Nw + Ng - 0.5):
        ax.axhline(b, color="C3", lw=1)
        ax.axvline(b, color="C3", lw=1)
    lab = [f"psi{i}" for i in range(Nw)] + [f"n{i}" for i in range(Ng)] + [f"p{i}" for i in range(Ng)]
    ax.set_xticks(range(n), lab, rotation=90, fontsize=8)
    ax.set_yticks(range(n), lab, fontsize=8)
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(n - 0.3, -0.7)
    ax.grid(alpha=0.15)
    ax.set_title("Assembly illustration: 3x3 bulk vertices, Gamma = {psi3, psi4, psi5} (local 0-2)\n"
                 "each non-zero is marked by the contribution classes (assembly maps) that write into it", fontsize=9)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    rep.save_figure(fig, "assembly_illustration.png",
                    "every pattern entry with the assembly maps writing into it (K, sheet charge, Robin, SG edges, "
                    "vertex terms); the legend lists the entry counts per map.")
    plt.close(fig)


def _fig_cgg(rep, V, curves, ana):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    styles = {("S1", "dirichlet"): ("C0", "graphene S1 (clean)"), ("S1p", "dirichlet"): ("C1", "graphene S1p (n0 = 5e11)"),
              ("S1", "robin"): ("C2", "S1, gate via Robin gap 2.9 uF/cm^2")}
    data = {"V_G": V}
    for c, (col, lab) in styles.items():
        ax[0].plot(V, ana[c][:, 2] * 100, "-", color=col, lw=1.5, label=f"analytic, {lab}")
        ax[0].plot(V, curves[c] * 100, "o", color=col, ms=4, mfc="none", label=f"numeric, {lab}")
        ax[1].semilogy(V, np.abs(curves[c] / ana[c][:, 2] - 1), "o-", color=col, ms=3, label=lab)
        data[f"Cgg_num_{c[0]}_{c[1]}_uF/cm2"] = curves[c] * 100
        data[f"Cgg_ana_{c[0]}_{c[1]}_uF/cm2"] = ana[c][:, 2] * 100
    Cox = 3.9 * EPS0 / 4.3e-9
    ax[0].axhline(Cox * 100, color="k", ls="--", lw=1, label="C_ox (EOT 4.3 nm) = 0.803")
    ax[0].set_xlabel("V_G [V] (Phi_m = Phi0)")
    ax[0].set_ylabel(r"$C_{gg}$ [$\mu$F/cm$^2$]")
    ax[0].set_title("(a) T-1: gate capacitance of the graphene MOS capacitor")
    ax[0].legend(fontsize=7)
    ax[1].axhline(5e-3, color="r", ls="--", label="tolerance 0.5 %")
    ax[1].set_ylim(1e-10, 1e-1)
    ax[1].set_xlabel("V_G [V]")
    ax[1].set_ylabel("|C_num / C_analytic - 1|")
    ax[1].set_title("(b) relative deviation (FD of the gate reaction charge, dV = 1 mV)")
    ax[1].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3, which="both")
    fig.suptitle("isothermal T = 300 K", fontsize=9)
    rep.save_figure(fig, "mos_cap_cgg.png",
                    "numeric C_gg (markers) vs the analytic series (1/C_gap +) 1/C_ox + 1/(C_q + C_back) (lines): "
                    "agreement far below 0.5 %; the dip at V_CNP is set by the finite C_q,min.", data=data)
    plt.close(fig)


def _fig_psi(rep, gs, psi_g):
    s = mos_capacitor(graphene("S1p"))
    eq = EquilibriumPoisson(s.asm, 0.0)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})
    fig.subplots_adjust(wspace=0.25)
    st = s.mesh.tags["structured"]
    z = np.asarray(st["z"])
    psi = np.zeros(s.mesh.n_vertices)
    data = {"z_nm": z}
    for v, col in ((-1.0, "C0"), (0.0, "C2"), (1.0, "C3")):
        s.asm.V["G"] = v / SC.U_T
        psi = newton_solve(eq, psi).u
        col_ids = np.arange(st["nz"]) * st["nx"] + st["nx"] // 2
        ax[0].plot(psi[col_ids] * SC.U_T, z, "-o", color=col, ms=2.5, label=f"V_G = {v:+.1f} V")
        data[f"psi_V_{v:+.1f}"] = psi[col_ids] * SC.U_T
    ax[0].axhline(0.0, color="r", lw=1, label="Gamma")
    ax[0].axhline(T_HFO2_D1, color="k", lw=0.8, ls="--", label="HfO2 / gate")
    ax[0].set_ylim(-60, T_HFO2_D1 + 2)
    ax[0].set_xlabel(r"$\psi$ [V]")
    ax[0].set_ylabel("z [nm]")
    ax[0].set_title("(a) MOS capacitor: psi(z), S1p graphene", fontsize=10)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    m = gs.mesh
    tpc = ax[1].tripcolor(m.X[:, 0], m.X[:, 1], m.cells, psi_g * SC.U_T, shading="gouraud", cmap="viridis")
    fig.colorbar(tpc, ax=ax[1], label=r"$\psi$ [V]")
    ax[1].plot(gs.sheet.graph.X[:, 0], gs.sheet.graph.X[:, 1], "r-", lw=1.2)
    ax[1].set_xlim(0, float(m.X[:, 0].max()))
    ax[1].set_ylim(-80, 50)
    ax[1].set_xlabel("x [nm]")
    ax[1].set_ylabel("z [nm]")
    ax[1].set_title("(b) top-gated strip, equilibrium, V_G = 1 V", fontsize=10)
    rep.save_figure(fig, "psi_field_moscap.png",
                    "electrostatic potential: (a) vertical cuts of the MOS capacitor (linear in every layer, kink at the "
                    "charged sheet); (b) 2D map of the gated strip showing the gate-edge fringing field.", data=data)
    plt.close(fig)
