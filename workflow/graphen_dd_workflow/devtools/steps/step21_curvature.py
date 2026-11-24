"""Step 21: curvature studies (bend amplitude / length / position, tensor rotation on/off, strain hook,
D3 membrane vs facet mode), 3D/2D equivalence on the benchmark device, D2 / D3 mesh convergence, solver-analysis
appendix (matrix fingerprints and timings) and the final BENCHMARK_REPORT.md.  Runs are distributed over MPI ranks."""

from __future__ import annotations

import copy
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np

from graphen_dd.parallel.mpi import is_root, parallel_map

from graphen_dd_workflow.deck import Deck, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT, workflow_report
from graphen_dd_workflow.post import metrics as M
from graphen_dd_workflow.post.solution import RunView
from graphen_dd_workflow.runner import Runner, read_iv

STUDIES = WORKFLOW_ROOT.parent / "studies"
DIRS = {"D1": STUDIES / "D1_meric_gfet", "D2": STUDIES / "D2_tos_wse2_gfet", "D3": STUDIES / "D3_seg_fet"}
DECKS = {"D1": DIRS["D1"] / "decks" / "D1_template.yaml", "D2": DIRS["D2"] / "decks" / "D2_template.yaml",
         "D3": DIRS["D3"] / "decks" / "D3_template.yaml"}
REPORTS = STUDIES / "reports"
I_REF_D3 = 1e-2                       # A/m (10 nA/um): constant-current threshold of the D3 p-branch


def _bend(d: dict, A: float, L: float = 250.0, center="gate_center") -> dict:
    d = copy.deepcopy(d)
    if A != 0:
        d["template"]["curvature"] = {"profile": "sin2", "A": f"{A} nm", "L_bend": f"{L} nm",
                                      "center": center if isinstance(center, str) else f"{center} nm"}
    else:
        d["template"].pop("curvature", None)
    return d


def _plan(d: dict, lo: float, hi: float, step: float, sat: bool = True) -> dict:
    d = copy.deepcopy(d)
    d["bias_plan"] = [{"name": "transfer_lin", "V_D": 0.05, "V_G": {"sweep": [lo, hi, step]}}]
    if sat:
        d["bias_plan"].append({"name": "transfer_sat", "V_D": 1.0, "V_G": {"sweep": [lo, hi, step]}})
    return d


def _half_mesh(d: dict) -> dict:
    d = copy.deepcopy(d)
    m = Deck.model_validate(d).mesh
    d["mesh"] = dict(d.get("mesh", {}), h_gamma=f"{m.h_gamma / 2} nm", h_gamma_fine=f"{m.h_gamma_fine / 2} nm")
    return d


def campaign() -> list[tuple[str, str, dict]]:
    jobs = []
    # --- D1: A x L_bend at the gate centre, positions, strain hook (HfO2 / SiO2 isotropic: no tensor study) ---
    b1 = _plan(load_yaml(DECKS["D1"]), -1.0, 2.0, 0.1)
    x_acc = Deck.model_validate(b1).to_template().x_of("contact_S_end") + 125.0
    jobs.append(("D1", "A=0", b1))
    for L in (250.0, 500.0):
        for A in (10.0, 20.0, 40.0):
            jobs.append(("D1", f"A={A:g} L={L:g}", _bend(b1, A, L)))
    jobs.append(("D1", "A=-40 L=250", _bend(b1, -40.0)))            # dip: valley (gate inside the bend) at the centre
    jobs.append(("D1", "A=40 L=250 @gate edge", _bend(b1, 40.0, 250.0, "gate_start")))
    jobs.append(("D1", "A=40 L=250 @access", _bend(b1, 40.0, 250.0, x_acc)))
    d = _bend(b1, 40.0, 250.0)
    d["strain"] = {"f_adh": 0.1, "eps_max": 0.02, "g_s": "10 eV"}
    jobs.append(("D1", "A=40 L=250 strain", d))
    # --- D2: A sweep, L_bend 500, tensor rotation off, strain, mesh h/2 ---
    b2 = _plan(load_yaml(DECKS["D2"]), -1.0, 2.0, 0.1)
    jobs.append(("D2", "A=0", b2))
    for A in (10.0, 20.0, 40.0):
        jobs.append(("D2", f"A={A:g} L=250", _bend(b2, A)))
    jobs.append(("D2", "A=40 L=500", _bend(b2, 40.0, 500.0)))
    d = _bend(b2, 40.0)
    d["anisotropy"]["orientation"].update({"hBN": "fixed", "WSe2": "fixed"})
    jobs.append(("D2", "A=40 L=250 tensors fixed", d))
    d = _bend(b2, 40.0)
    d["strain"] = {"f_adh": 0.1, "eps_max": 0.02, "g_s": "10 eV"}
    jobs.append(("D2", "A=40 L=250 strain", d))
    jobs.append(("D2", "A=0 h/2", _half_mesh(_plan(b2, -1.0, 2.0, 0.1, sat=False))))
    jobs.append(("D2", "A=0 h/4", _half_mesh(_half_mesh(_plan(b2, -1.0, 2.0, 0.1, sat=False)))))
    # --- D3: membrane A sweep, facet mode (theta_c, A), mesh h/2 ---
    b3 = _plan(load_yaml(DECKS["D3"]), -1.0, 1.0, 0.05)
    jobs.append(("D3", "A=0", b3))
    for A in (10.0, 20.0, 40.0):
        jobs.append(("D3", f"membrane A={A:g} L=250", _bend(b3, A)))
    jobs.append(("D3", "membrane A=40 L=500", _bend(b3, 40.0, 500.0)))
    for A, th in ((20.0, 5.0), (20.0, 10.0), (20.0, 20.0), (10.0, 10.0), (40.0, 10.0)):
        d = _bend(b3, A)
        d["curvature_mode"] = {"mode": "facet", "theta_c": th}
        jobs.append(("D3", f"facet A={A:g} L=250 theta_c={th:g}", d))
    jobs.append(("D3", "A=0 h/2", _half_mesh(_plan(b3, -1.0, 1.0, 0.05, sat=False))))
    jobs.append(("D3", "A=0 h/4", _half_mesh(_half_mesh(_plan(b3, -1.0, 1.0, 0.05, sat=False)))))
    # --- 3D/2D equivalence (EQ-1) on D1: planar and curved, W = 100 nm, coarse mesh ---
    for A in (0.0, 20.0):
        for dim in (2, 3):
            d = _bend(load_yaml(DECKS["D1"]), A)
            d["template"]["W"] = "100 nm"
            d["mesh"] = {"h_gamma": "5 nm", "h_gamma_fine": "5 nm", "h_y": "25 nm"}
            d["bias_plan"] = [{"name": "transfer_lin", "V_D": 0.05, "V_G": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]}]
            d["dimension"] = dim
            d["solver"] = {"linear": {"backend": "pardiso"}}
            jobs.append(("EQ", f"{dim}D A={A:g}", d))
    return jobs


def _metrics(res_path: str) -> dict:
    iv = read_iv(res_path)
    out = {}
    if "transfer_lin/01" in iv:                          # list-valued V_G (EQ runs): one combo per gate voltage
        a = np.array([iv[k][1][0] for k in sorted(iv) if k.startswith("transfer_lin/")])
        return {"lin": {"V_G": a[:, 0].tolist(), "I_D": a[:, 5].tolist(), "cons": float(np.max(a[:, 8]))}}
    for k, name in (("transfer_lin/00", "lin"), ("transfer_sat/00", "sat")):
        if k in iv:
            a = iv[k][1]
            I = np.abs(a[:, 5])
            out[name] = M.transfer_metrics(a[:, 0], I, {"V_DD": 1.0, "switch": "auto", "step": 1e-3,
                                                        "zero_gap_SS_mV_dec": 1000.0})
            out[name].update(I_max=float(I.max()), I_on_m1=float(I[np.argmin(np.abs(a[:, 0] + 1.0))]),
                             cons=float(np.max(a[I > 1e-3 * I.max(), 8])), V_G=a[:, 0].tolist(), I_D=a[:, 5].tolist(),
                             newton=float(np.mean(a[:, 9])) if a.shape[1] > 9 else math.nan)
    return out


def cnp_subgrid(V, I, half: int = 2) -> float:
    """Charge-neutrality point below the V_G step: least-squares parabola of I^2 on the 2 half + 1 points around the
    current minimum (exact for sigma = sqrt(sigma_0^2 + (C (V - V0))^2) of a uniform zero-gap channel)."""
    V, I = np.asarray(V, float), np.abs(np.asarray(I, float))
    k = int(np.clip(np.argmin(I), half, V.size - 1 - half))
    a, b, _ = np.polyfit(V[k - half:k + half + 1] - V[k], I[k - half:k + half + 1] ** 2, 2)
    return float(V[k] - b / (2 * a)) if a > 0 else float(V[k])


def v_at_current(V, I, Iref, branch: str = "p") -> float:
    """Gate voltage where |I| crosses Iref on the p-branch (left of the minimum), log interpolation."""
    V, I = np.asarray(V), np.abs(np.asarray(I))
    k = int(np.argmin(I))
    v, i = (V[:k + 1], I[:k + 1]) if branch == "p" else (V[k:], I[k:])
    li = np.log10(i)
    for j in range(len(v) - 1):
        a, b = li[j] - math.log10(Iref), li[j + 1] - math.log10(Iref)
        if a * b <= 0 and a != b:
            return float(v[j] + (v[j + 1] - v[j]) * a / (a - b))
    return math.nan


# --- local gate coupling (concave screening / convex enhancement) ------------------------------------------
def local_c(view: RunView, VG1: float, VG2: float) -> dict:
    _, lin = view.iv("transfer_lin")
    k1, k2 = (int(np.argmin(np.abs(lin[:, 0] - v))) for v in (VG1, VG2))
    pr = []
    for k in (k1, k2):
        u, _ = view.state("transfer_lin", 0, k)
        pr.append(view.gamma_profile(u))
    dV = lin[k2, 0] - lin[k1, 0]
    e = 1.602176634e-19
    sig = [(p["p_cm2"] - p["n_cm2"]) * 1e4 * e for p in pr]               # C/m^2
    C = -(sig[1] - sig[0]) / dV                                            # F/m^2 (holes decrease with V_G)
    Cq = 0.5 * (pr[0]["C_q"] + pr[1]["C_q"])
    return {"x": pr[1]["x"], "z": pr[1]["z"], "s": pr[1]["s"], "C": C, "C_q": Cq}


def neutral_vg(view: RunView, segment: str = "channel") -> float:
    """Gate voltage of zero net carrier charge int (p - n) ds over the gated segment (V_D = 50 mV sweep, linear
    interpolation): the channel CNP also where the current minimum is set by the junctions to doped access regions
    (D2) and therefore not at the channel CNP."""
    _, lin = view.iv("transfer_lin")
    q = []
    for k in range(lin.shape[0]):
        u, _ = view.state("transfer_lin", 0, k)
        p = view.gamma_profile(u)
        m = p["segment"] == segment
        o = np.argsort(p["s"][m])
        q.append(float(np.trapezoid((p["p_cm2"] - p["n_cm2"])[m][o], p["s"][m][o])))
    q, V = np.asarray(q), lin[:, 0]
    j = np.flatnonzero((q[:-1] > 0) & (q[1:] <= 0))
    if not j.size:
        return math.nan
    j = int(j[0])
    return float(V[j] + (V[j + 1] - V[j]) * q[j] / (q[j] - q[j + 1]))


def coax_factor(R: float, t: float, gate_outside: bool) -> float:
    """C_ox(coaxial shell) / C_ox(planar) per unit sheet area at sheet radius R, oxide thickness t."""
    return t / (R * math.log((R + t) / R)) if gate_outside else t / (R * math.log(R / (R - t)))


def gate_oxide(deck: Deck) -> float:
    """Total gate-stack thickness [nm] (D1: one HfO2 layer from the EOT)."""
    return float(sum(l["thickness_nm"] for l in deck.derived()["gate_stack"]))


def field_in_oxide(view: RunView, u, material: str, dmax: float = 2.0) -> dict:
    """|E| [V/m] in the cells of ``material`` whose centroid lies within dmax nm of Gamma, by x of the centroid."""
    mesh = view.lm.mesh
    names = {n for n, m in mesh.tags["region_material"].items() if m == material}
    rid = [int(k) for k, v in mesh.tags["cell_regions"].items() if v in names]
    sel = np.isin(mesh.cell_region, rid)
    cells = mesh.cells[sel]
    X = mesh.X
    psi = u[view.st.asm.dofmap.offset("psi"):view.st.asm.dofmap.offset("psi") + mesh.n_vertices] * view.sc.U_T
    P = X[cells]
    B = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], axis=1)          # (M, 2, 2)
    dpsi = np.stack([psi[cells[:, 1]] - psi[cells[:, 0]], psi[cells[:, 2]] - psi[cells[:, 0]]], axis=1)
    grad = np.linalg.solve(B, dpsi[..., None])[..., 0] / 1e-9             # V/m
    cen = P.mean(axis=1)
    pr = view.gamma_profile(u)
    G = np.column_stack([pr["x"], pr["z"]])
    from scipy.spatial import cKDTree
    d, _ = cKDTree(G).query(cen)
    m = d < dmax
    o = np.argsort(cen[m, 0])
    return {"x": cen[m, 0][o], "E": np.linalg.norm(grad[m], axis=1)[o]}


# --- solver appendix -----------------------------------------------------------------------------------------------
def solver_appendix(path: str, label: str, VG: float = 0.0) -> dict:
    import scipy.sparse as sp

    from graphen_dd.diagnostics.advisor import recommend
    from graphen_dd.diagnostics.fingerprint import matrix_report
    from graphen_dd.linsolve.api import make_solver

    v = RunView(path)
    _, lin = v.iv("transfer_lin")
    k = int(np.argmin(np.abs(lin[:, 0] - VG)))
    u, Vs = v.state("transfer_lin", 0, k)
    asm = v.st.asm
    F, J = asm.residual_jacobian(u)
    dm = asm.dofmap
    t0 = time.perf_counter()
    rep = matrix_report(J, dm, level="full", spectrum_limit=0, tag=f"{label} transfer_lin V_G={lin[k, 0]:g}")
    t_rep = time.perf_counter() - t0
    n_gamma = v.st.sheet.graph.n_vertices
    rec = recommend(rep, dim=v.lm.mesh.dim, n_gamma=n_gamma, A=J)
    P = slice(dm.offset("psi"), dm.offset("psi") + dm.size("psi"))
    C = sp.csr_array(J)[P][:, dm.offset("phin"):]
    sv = np.nonzero(np.diff(C.indptr))[0]
    b = -F
    cands = {"superlu": lambda: make_solver("superlu"), "pardiso": lambda: make_solver("pardiso"),
             "fieldsplit (GS, AMG)": lambda: make_solver("fieldsplit", dofmap=dm, tol=1e-10)}
    if v.lm.mesh.dim == 2 and sv.size <= 12000:
        cands["condensed (psi)"] = lambda: make_solver("condensed", dofmap=dm, s_vertices=sv)
    ref = None
    tim = {}
    for name, mk in cands.items():
        try:
            s = mk()
            t0 = time.perf_counter()
            s.setup(J)
            t1 = time.perf_counter()
            r = s.solve(b)
            t2 = time.perf_counter()
            if ref is None:
                ref = r.x
            tim[name] = {"setup_s": t1 - t0, "solve_s": t2 - t1, "iterations": r.iterations,
                         "residual": float(r.residual),
                         "rel_diff": float(np.linalg.norm(r.x - ref) / max(np.linalg.norm(ref), 1e-300))}
        except Exception as e:                                          # pragma: no cover - reported
            tim[name] = {"error": f"{type(e).__name__}: {e}"}
    return {"label": label, "dim": v.lm.mesh.dim, "n": int(J.shape[0]), "nnz": int(J.nnz), "n_gamma": n_gamma,
            "n_S": int(sv.size), "report": rep, "report_time_s": t_rep, "recommendation": rec.to_dict(),
            "timings": tim}


def _fmt_fp(a: dict) -> list[str]:
    r = a["report"]
    rows = [f"### {a['label']} ({a['dim']}D)", "",
            f"* n = {a['n']}, nnz = {a['nnz']}, N_Gamma = {a['n_gamma']}, nonlinear psi set N_S = {a['n_S']}",
            f"* blocks: {r['size']['blocks']}; nnz/row min/mean/max = {r['size']['nnz_per_row']}"]
    for key in r:
        if key not in ("size", "tag"):
            rows.append(f"* {key}: `{json.dumps(r[key], default=float)[:600]}`")
    rec = a["recommendation"]
    rows.append(f"* advisor: **{rec['backend']}** {rec['options']} (reuse {rec['reuse']}); "
                f"{'; '.join(rec['rationale'])}" + (f"; offers: {rec['offers']}" if rec["offers"] else "")
                + (f"; warnings: {rec['warnings']}" if rec["warnings"] else ""))
    rows += ["", "| backend | setup [s] | solve [s] | iterations | rel. residual | |x - x_ref| / |x_ref| |",
             "|---|---|---|---|---|---|"]
    for k, t in a["timings"].items():
        if "error" in t:
            rows.append(f"| {k} | - | - | - | {t['error'][:80]} | - |")
        else:
            rows.append(f"| {k} | {t['setup_s']:.3f} | {t['solve_s']:.3f} | {t['iterations']} | {t['residual']:.1e} | "
                        f"{t['rel_diff']:.1e} |")
    return rows + [""]


# =====================================================================================================================
def run():
    jobs = campaign()
    jobs.sort(key=lambda j: -(Deck.model_validate(j[2]).n_bias_points() * (8 if j[2].get("dimension") == 3 else 1)
                              * (3 if j[0] == "D3" else 1)))

    def one(job):
        dev, lab, d = job
        wd = (DIRS["D1"] if dev in ("D1", "EQ") else DIRS[dev]) / "work"
        t0 = time.perf_counter()
        try:
            o = Runner(wd).run(Deck.model_validate(d))
            return dev, lab, str(o.results), "", time.perf_counter() - t0
        except Exception as e:                                   # report instead of aborting the campaign
            return dev, lab, "", f"{type(e).__name__}: {e}", time.perf_counter() - t0
    results = parallel_map(one, jobs)
    if not is_root():
        return None
    runs = {(dev, lab): (p, err, t) for dev, lab, p, err, t in results}
    met = {k: _metrics(p) for k, (p, err, t) in runs.items() if p}
    failed = {f"{k[0]} {k[1]}": err for k, (p, err, t) in runs.items() if not p}

    rep = workflow_report(21, "curvature", "Curvature studies, 3D equivalence, benchmark report",
                          "Curvature matrix on the three benchmark devices (sin^2 bends A = 0-40 nm, "
                          "L_bend 250 / 500 nm, bend at the gate centre / gate edge / access; tensor rotation on/off; "
                          "strain hook f_adh = 0.1, g_s = 10 eV; D3 membrane vs facet mode with theta_c = 5 / 10 / "
                          "20 deg), local gate coupling C(s) vs the coaxial-shell factors, 3D/2D equivalence (EQ-1) on "
                          "the D1 template, D2 / D3 mesh convergence (h, h/2, h/4), the solver-analysis appendix "
                          "and "
                          "the final BENCHMARK_REPORT.md.", reports_dir=REPORTS)
    rep.add_input("runs", f"{len(jobs)} (D1 {sum(j[0] == 'D1' for j in jobs)}, D2 {sum(j[0] == 'D2' for j in jobs)}, "
                          f"D3 {sum(j[0] == 'D3' for j in jobs)}, EQ {sum(j[0] == 'EQ' for j in jobs)})")
    rep.add_input("decks", "studies/D*/decks/*_template.yaml with reduced sweeps (D1 / D2: V_G -1 ... 2 V step 0.1 V; "
                           "D3: -1 ... 1 V step 0.05 V; V_D = 50 mV and 1 V)")
    rep.check("all runs of the campaign converged (every bias point)", 0, len(failed), tol=0, mode="max",
              note="; ".join(f"{k}: {v[:120]}" for k, v in failed.items()) or "none failed")
    rep.check("current conservation at every point with |I_D| > 1e-3 max (all runs)", 0.0,
              max(v[s]["cons"] for v in met.values() for s in v), tol=1e-8, mode="max")

    # ---------------- 3D / 2D equivalence -------------------------------------------------------------------------
    eq_rows = []
    for A, tol in ((0.0, 0.01), (20.0, 0.02)):
        a2, a3 = met.get(("EQ", f"2D A={A:g}")), met.get(("EQ", f"3D A={A:g}"))
        if a2 and a3:
            I2, I3 = np.abs(a2["lin"]["I_D"]), np.abs(a3["lin"]["I_D"])
            err = float(np.max(np.abs(I3 / I2 - 1)))
            rep.check(f"EQ-1 (T-7) on the D1 template, {'planar' if A == 0 else 'curved A = 20 nm, L_bend = 250 nm'}: "
                      "max |I_3D/2D / (W I_2D/1D) - 1| over 7 gate voltages", 0.0, err, tol=tol, mode="max",
                      note=f"W = 100 nm, h_y = 25 nm, h_Gamma = 5 nm; 3D run time "
                           f"{runs[('EQ', f'3D A={A:g}')][2]:.0f} s vs 2D {runs[('EQ', f'2D A={A:g}')][2]:.0f} s")
            for vg, i2, i3 in zip(a2["lin"]["V_G"], I2, I3):
                eq_rows.append((A, vg, i2, i3))
    if eq_rows:
        e = np.array(eq_rows)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for A, mk in ((0.0, "o"), (20.0, "s")):
            m = e[:, 0] == A
            ax[0].plot(e[m, 1], e[m, 2] * 1e-3, "-" + mk, label=f"2D/1D, A = {A:g} nm")
            ax[0].plot(e[m, 1], e[m, 3] * 1e-3, "k" + mk, mfc="none", label=f"3D/2D, A = {A:g} nm")
            ax[1].semilogy(e[m, 1], np.abs(e[m, 3] / e[m, 2] - 1) + 1e-12, "-" + mk, label=f"A = {A:g} nm")
        ax[0].set_xlabel("V_G [V]")
        ax[0].set_ylabel("|I_D| per width [mA/um]")
        ax[0].legend(fontsize=7)
        ax[0].set_title("D1 template, V_D = 50 mV")
        ax[1].set_xlabel("V_G [V]")
        ax[1].set_ylabel("|I_3D / I_2D - 1|")
        ax[1].set_title("EQ-1 deviation")
        ax[1].legend()
        fig.tight_layout()
        rep.save_figure(fig, "equivalence_3d_2d.png", caption="3D/2D (extruded, W = 100 nm) vs 2D/1D drain current of "
                        "the D1 template, planar and curved", data={"A": e[:, 0], "V_G": e[:, 1], "I_2D_A_m": e[:, 2],
                                                                    "I_3D_A_m": e[:, 3]})
        plt.close(fig)

    # ---------------- curvature tables --------------------------------------------------------------------------
    neut = {}
    for k, (p, err, t) in runs.items():
        if p and k[0] in ("D1", "D2") and "h/" not in k[1]:
            try:
                neut[k] = neutral_vg(RunView(p))
            except Exception as ex:                              # pragma: no cover - reported
                rep.notes.append(f"channel neutrality of {k[0]} {k[1]} not evaluated: {ex}")

    def row(dev, lab, base="A=0"):
        m, b = met.get((dev, lab)), met.get((dev, base))
        if not m or not b:
            return None
        r = {"label": lab}
        if dev in ("D1", "D2"):
            r["dI_on"] = m["sat"]["I_on_m1"] / b["sat"]["I_on_m1"] - 1
            r["dV_CNP"] = neut.get((dev, lab), math.nan) - neut.get((dev, base), math.nan)
            r["dV_Imin"] = (cnp_subgrid(m["lin"]["V_G"], m["lin"]["I_D"])
                            - cnp_subgrid(b["lin"]["V_G"], b["lin"]["I_D"]))
            r["dI_min"] = m["sat"]["onoff"]["I_min"] / b["sat"]["onoff"]["I_min"] - 1
            r["ratio"] = m["sat"]["onoff"]["ratio"]
        else:
            r["dI_on"] = m["sat"]["I_on_m1"] / b["sat"]["I_on_m1"] - 1
            r["dV_T"] = (v_at_current(m["lin"]["V_G"], m["lin"]["I_D"], I_REF_D3)
                         - v_at_current(b["lin"]["V_G"], b["lin"]["I_D"], I_REF_D3))
            r["dSS"] = m["lin"]["ss"]["SS_min_mV_dec"] - b["lin"]["ss"]["SS_min_mV_dec"]
            r["dI_off"] = m["sat"]["onoff"]["I_min"] / b["sat"]["onoff"]["I_min"] - 1
            r["ratio"] = m["sat"]["onoff"]["ratio"]
            r["ratio_lin"] = m["lin"]["onoff"]["ratio"]
        return r

    md = ["# Curvature studies", "",
          "Changes relative to the planar device (A = 0) of the same reduced sweep; I_on = |I_D| at V_G = -1 V, "
          "V_D = 1 V; V_CNP = gate voltage of zero net carrier charge in the gated channel and V_Imin = current "
          "minimum (parabola of I^2 below the V_G step), both at V_D = 50 mV (the D2 minimum lies at the window "
          "edge: set by the p+/n junctions to the TOS access, not by the channel CNP); D3 V_T at |I_D| = 10 nA/um "
          "on the "
          "p-branch (V_D = 50 mV); ratios in the 1 V window at V_D = 1 V.", ""]
    tabs = {}
    for dev, cols in (("D1", ("dI_on", "dV_CNP", "dV_Imin", "dI_min", "ratio")),
                      ("D2", ("dI_on", "dV_CNP", "dI_min", "ratio")),
                      ("D3", ("dI_on", "dV_T", "dSS", "dI_off", "ratio", "ratio_lin"))):
        labs = [lab for (d, lab) in met if d == dev and lab not in ("A=0", "A=0 h/2", "A=0 h/4")]
        rows = [r for r in (row(dev, lab) for lab in sorted(labs)) if r]
        tabs[dev] = rows
        md += [f"## {dev}", "", "| variant | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for r in rows:
            cells = []
            for c in cols:
                v = r[c]
                cells.append(f"{v:+.2%}" if c.startswith("dI") else f"{v * 1e3:+.1f} mV" if c.startswith("dV")
                             else f"{v:+.1f} mV/dec" if c == "dSS" else f"{v:.3g}")
            md.append(f"| {r['label']} | " + " | ".join(cells) + " |")
        md.append("")

    # ---------------- local gate coupling (D1) ------------------------------------------------------------------
    d1 = Deck.model_validate(load_yaml(DECKS["D1"]))
    t_ox = gate_oxide(d1)
    R = 250.0 ** 2 / (2 * math.pi ** 2 * 40.0)
    xg = d1.to_template().x_of("gate_center")
    lc = {}
    for lab in ("A=0", "A=40 L=250", "A=-40 L=250", "A=40 L=250 @gate edge", "A=40 L=500"):
        if ("D1", lab) in runs and runs[("D1", lab)][0]:
            lc[lab] = local_c(RunView(runs[("D1", lab)][0]), 1.9, 2.0)
    if "A=0" in lc:
        p0 = lc["A=0"]
        Cpl = float(np.interp(xg, p0["x"], p0["C"]))
        Cq_pl = float(np.interp(xg, p0["x"], p0["C_q"]))
        Cox = 1.0 / (1.0 / Cpl - 1.0 / Cq_pl)
        for lab, outside, what in (("A=40 L=250", True, "hill top (gate outside the bend)"),
                                   ("A=-40 L=250", False, "valley bottom of a dip (gate inside the bend)")):
            if lab not in lc:
                continue
            p = lc[lab]
            f = coax_factor(R, t_ox, outside)
            Cq = float(np.interp(xg, p["x"], p["C_q"]))
            exp = 1.0 / (1.0 / (f * Cox) + 1.0 / Cq)
            obt = float(np.interp(xg, p["x"], p["C"]))
            rep.check(f"D1 local gate coupling at the {what}, R = {R:.1f} nm, t_ox = {t_ox:.2f} nm: dsigma/dV_G vs "
                      "coaxial-shell C_ox in series with the local C_q", exp * 1e2, obt * 1e2, tol=0.03,
                      unit="uF/cm^2", mode="rel",
                      note=f"coaxial factor {f:.3f}; planar dsigma/dV_G {Cpl * 1e2:.3f} uF/cm^2 (C_ox from it "
                           f"{Cox * 1e2:.3f}); obtained / planar = {obt / Cpl:.3f}")
        if "A=40 L=250 @gate edge" in lc:
            p = lc["A=40 L=250 @gate edge"]
            fv = coax_factor(R, t_ox, False)
            rep.notes.append(
                f"Foot of the gate-edge bump at the gate centre (curved valley on one side, planar on the other): "
                f"dsigma/dV_G / planar = {float(np.interp(xg, p['x'], p['C'])) / Cpl:.3f}, between the planar value 1 "
                f"and the valley coaxial factor {fv:.3f} (one-sided mean {(1 + fv) / 2:.3f}); the coaxial check "
                "therefore uses the bottom of a dip (A = -40 nm), where the curvature is two-sided.")
        fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
        for lab, p in lc.items():
            ax[0].plot(p["x"], p["z"], label=lab)
            m = (p["x"] > xg - 125) & (p["x"] < xg + 125)
            ax[1].plot(p["x"][m], p["C"][m] / np.interp(p["x"][m], p0["x"], p0["C"]), label=lab)
        for f, ls in ((coax_factor(R, t_ox, True), "--"), (coax_factor(R, t_ox, False), ":")):
            ax[1].axhline(f, color="k", ls=ls, lw=0.8)
        ax[1].text(xg - 120, coax_factor(R, t_ox, True) + 0.01, "coaxial C_ox factor, hill (R = 79 nm)", fontsize=7)
        ax[1].text(xg - 120, coax_factor(R, t_ox, False) + 0.01, "valley", fontsize=7)
        ax[0].set_ylabel("z_Gamma [nm]")
        ax[0].legend(fontsize=7)
        ax[1].set_ylabel("dsigma/dV_G / planar")
        ax[1].set_xlabel("x [nm] (gate region)")
        ax[1].set_title("D1 local gate coupling at V_G = 1.9-2.0 V (includes C_q in series)")
        fig.tight_layout()
        rep.save_figure(fig, "local_cox_vs_s.png", caption="local gate coupling along the channel of the bent D1 "
                        "(hill: bump at the gate centre, valley: dip A = -40 nm; the gate-edge bump puts its "
                        "foot at the centre) vs the planar "
                        "device; dashed / dotted: coaxial C_ox factors (without C_q)")
        plt.close(fig)
        # field crowding in the gate oxide
        fig, ax = plt.subplots(figsize=(9, 3.6))
        for lab in ("A=0", "A=40 L=250", "A=40 L=250 @gate edge"):
            if ("D1", lab) in runs and runs[("D1", lab)][0]:
                v = RunView(runs[("D1", lab)][0])
                _, lin = v.iv("transfer_lin")
                u, _ = v.state("transfer_lin", 0, int(np.argmin(np.abs(lin[:, 0] - 2.0))))
                try:
                    fe = field_in_oxide(v, u, "HfO2")
                    ax.plot(fe["x"], fe["E"] * 1e-8, ".", ms=2, label=lab)
                except Exception as ex:                          # pragma: no cover - reported
                    rep.notes.append(f"field crowding plot for {lab} skipped: {ex}")
        ax.set_xlim(xg - 150, xg + 150)
        ax.set_xlabel("x [nm]")
        ax.set_ylabel("|E| in HfO2 next to Gamma [MV/cm]")
        ax.set_title("D1, V_G = 2 V, V_D = 50 mV: field concentration on hills, screening in valleys")
        ax.legend(fontsize=7)
        fig.tight_layout()
        rep.save_figure(fig, "field_crowding.png", caption="field magnitude in the gate oxide within 2 nm of Gamma")
        plt.close(fig)

    # ---------------- strain hook ---------------------------------------------------------------------------------
    eps_max = 0.1 * (math.sqrt(1 + (math.pi * 40 / 250) ** 2) - 1)
    for dev in ("D1", "D2"):
        r = row(dev, "A=40 L=250 strain", "A=40 L=250")
        if r:
            rep.check(f"{dev} strain hook (f_adh = 0.1, g_s = 10 eV, max eps_xx = {eps_max:.4f}): the raised Dirac "
                      "point on the slopes shifts the CNP to higher V_G, by less than the maximum shift g_s eps_max",
                      True, 0.0 < r["dV_CNP"] <= 10.0 * eps_max, mode="bool",
                      note=f"dV_CNP = {r['dV_CNP'] * 1e3:+.1f} mV, dI_on = {r['dI_on']:+.2%}; g_s eps_max = "
                           f"{10 * eps_max * 1e3:.0f} meV")

    # ---------------- D3 facet mode -------------------------------------------------------------------------------
    from graphen_dd_workflow.geometry.curvature import inclined_ranges  # noqa: F401  (documented helper)
    tpl3 = Deck.model_validate(load_yaml(DECKS["D3"])).to_template()
    g0, g1 = tpl3.x_of("gate_start"), tpl3.x_of("gate_end")

    def collapsed_fraction(A, th, L=250.0):
        x = np.linspace(g0, g1, 20001)
        x0 = tpl3.x_of("gate_center") - L / 2
        u = np.clip((x - x0) / L, 0, 1)
        sl = math.pi * A / L * np.sin(2 * math.pi * u)
        return float(np.mean(np.degrees(np.arctan(np.abs(sl))) > th))
    fr = {th: collapsed_fraction(20.0, th) for th in (5.0, 10.0, 20.0)}
    rep.check("D3 facet mode: collapsed fraction of the gate length decreases with theta_c (A = 20 nm)", True,
              fr[5.0] > fr[10.0] > fr[20.0] == 0.0, mode="bool",
              note=", ".join(f"theta_c = {k:g}: {v:.1%}" for k, v in fr.items()))
    rep.check("D3 facet mode, A = 10 nm (max slope 7.2 deg < theta_c = 10 deg): no collapse -> same on current as the "
              "membrane mode (differences only from the fixed vs follow_membrane SiC axes, < 1 %)", 0.0,
              abs(met[("D3", "facet A=10 L=250 theta_c=10")]["sat"]["I_on_m1"]
                  / met[("D3", "membrane A=10 L=250")]["sat"]["I_on_m1"] - 1)
              if ("D3", "facet A=10 L=250 theta_c=10") in met and ("D3", "membrane A=10 L=250") in met else math.nan,
              tol=0.01, mode="max")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    xs = np.linspace(g0 - 60, g1 + 60, 2001)
    for A in (10.0, 20.0, 40.0):
        x0 = tpl3.x_of("gate_center") - 125.0
        u = np.clip((xs - x0) / 250.0, 0, 1)
        ax[0].plot(xs, np.degrees(np.arctan(np.abs(math.pi * A / 250.0 * np.sin(2 * math.pi * u)))), label=f"A = {A:g}")
    for th in (5.0, 10.0, 20.0):
        ax[0].axhline(th, color="k", lw=0.7, ls="--")
    ax[0].axvspan(g0, g1, color="0.9", zorder=0)
    ax[0].set_xlabel("x [nm] (grey: gate)")
    ax[0].set_ylabel("inclination [deg]")
    ax[0].set_title("D3 sin^2 bends (L_bend 250 nm): collapse where theta > theta_c")
    ax[0].legend(fontsize=7)
    grid = np.array([[collapsed_fraction(A, th) for A in (10.0, 20.0, 40.0)] for th in (5.0, 10.0, 20.0)])
    im = ax[1].imshow(grid, cmap="magma", vmin=0, vmax=1, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax[1].text(j, i, f"{grid[i, j]:.0%}", ha="center", va="center", color="w" if grid[i, j] < 0.5 else "k")
    ax[1].set_xticks(range(3), ["10", "20", "40"])
    ax[1].set_yticks(range(3), ["5", "10", "20"])
    ax[1].set_xlabel("A [nm]")
    ax[1].set_ylabel("theta_c [deg]")
    ax[1].set_title("gap-collapse map: collapsed fraction of L_g")
    fig.colorbar(im, ax=ax[1])
    fig.tight_layout()
    rep.save_figure(fig, "gap_collapse_map.png", caption="D3 facet mode: inclination along x and the collapsed "
                    "fraction of the gate length vs (A, theta_c)")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for lab in ("A=0", "membrane A=20 L=250", "facet A=20 L=250 theta_c=5", "facet A=20 L=250 theta_c=10",
                "facet A=20 L=250 theta_c=20", "facet A=40 L=250 theta_c=10"):
        if ("D3", lab) in met:
            for i, s in enumerate(("lin", "sat")):
                ax[i].semilogy(met[("D3", lab)][s]["V_G"], np.abs(met[("D3", lab)][s]["I_D"]) * 1e-3, label=lab)
    for i, t in enumerate(("V_D = 50 mV", "V_D = 1 V")):
        ax[i].set_xlabel("V_G [V]")
        ax[i].set_ylabel("|I_D| [mA/um]")
        ax[i].set_title(f"D3 transfer, {t}")
        ax[i].legend(fontsize=6)
    fig.tight_layout()
    rep.save_figure(fig, "d3_membrane_vs_facet.png", caption="D3 transfer curves: planar, membrane and facet modes")
    plt.close(fig)

    # ---------------- D1 / D2 curvature figure --------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for i, dev in enumerate(("D1", "D2")):
        for lab in ("A=0", "A=10 L=250", "A=20 L=250", "A=40 L=250", "A=40 L=500"):
            if (dev, lab) in met:
                ax[i].plot(met[(dev, lab)]["sat"]["V_G"], np.abs(met[(dev, lab)]["sat"]["I_D"]) * 1e-3, label=lab)
        ax[i].set_xlabel("V_G [V]")
        ax[i].set_ylabel("|I_D| [mA/um]")
        ax[i].set_title(f"{dev} transfer, V_D = 1 V, bend at the gate centre")
        ax[i].legend(fontsize=7)
    for dev, mk in (("D1", "o"), ("D2", "s")):
        for L, ls in ((250.0, "-"), (500.0, "--")):
            pts = [(0.0, 0.0)] + [(A, row(dev, f"A={A:g} L={L:g}")["dI_on"]) for A in (10.0, 20.0, 40.0)
                                  if row(dev, f"A={A:g} L={L:g}")]
            if len(pts) > 1:
                a = np.array(pts)
                ax[2].plot(a[:, 0], a[:, 1] * 100, ls + mk, label=f"{dev}, L_bend = {L:g}")
    ax[2].set_xlabel("A [nm]")
    ax[2].set_ylabel("dI_on / I_on [%]")
    ax[2].set_title("on-current change vs bend amplitude")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    rep.save_figure(fig, "d1_d2_curvature.png", caption="D1 / D2 transfer with bends under the gate and dI_on(A)")
    plt.close(fig)

    # ---------------- mesh convergence D2 / D3 ------------------------------------------------------------------
    # owner decision (step 21): the 1 % criterion covers the on-state (|I| > 0.1 I_max); off-state changes (set by
    # recombination / generation at p-n junctions, 1e2-1e3 x below I_on) are published without a threshold
    conv = ["# Mesh convergence of D2 / D3 (h, h/2, h/4; transfer at V_D = 50 mV)", "",
            "On-state: |I| > 0.1 I_max (criterion: h -> h/2 within 1 %); off-state: the remaining points with |I| > "
            "1e-3 I_max (no threshold). Observed order p = log2(d1 / d2) and the Richardson estimate of the error of "
            "the template mesh h at V_G = -1 V (d1 = I(h/2) - I(h), d2 = I(h/4) - I(h/2)).", "",
            "| device | h_Gamma / h_fine [nm] | on: max change h->h/2 | on: max change h/2->h/4 | I(-1 V): h->h/2 / "
            "h/2->h/4 | order p | Richardson error of h | off: max change h->h/2 | off: max change h/2->h/4 | "
            "I_min: h->h/2 / h/2->h/4 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for dev, tol in (("D2", 0.01), ("D3", 0.01)):
        a, b, c = (met.get((dev, k)) for k in ("A=0", "A=0 h/2", "A=0 h/4"))
        if not (a and b):
            continue
        Ia, Ib = np.abs(a["lin"]["I_D"]), np.abs(b["lin"]["I_D"])
        Ic = np.abs(c["lin"]["I_D"]) if c else np.full(Ia.size, np.nan)
        on = Ia > 0.1 * Ia.max()
        off = ~on & (Ia > 1e-3 * Ia.max())
        mx = lambda x, y, m: float(np.max(np.abs(y[m] / x[m] - 1))) if m.any() else math.nan     # noqa: E731
        ch, ch2 = mx(Ia, Ib, on), mx(Ib, Ic, on)
        d1, d2 = Ib[0] - Ia[0], Ic[0] - Ib[0]
        q = d1 / d2 if d2 else math.nan
        order = math.log2(q) if q > 1 else math.nan
        rich = (Ia[0] / (Ic[0] + d2 / (q - 1)) - 1) if q > 1 else math.nan
        mesh_d = Deck.model_validate(load_yaml(DECKS[dev])).mesh
        conv.append(f"| {dev} | {mesh_d.h_gamma:g} / {mesh_d.h_gamma_fine:g} | {ch:.3%} | {ch2:.3%} | "
                    f"{Ib[0] / Ia[0] - 1:+.3%} / {Ic[0] / Ib[0] - 1:+.3%} | {order:.2f} | {rich:+.2%} | "
                    f"{mx(Ia, Ib, off):.2%} | {mx(Ib, Ic, off):.2%} | "
                    f"{Ib.min() / Ia.min() - 1:+.2%} / {Ic.min() / Ib.min() - 1:+.2%} |")
        note = (f"h/2 -> h/4: {ch2:.3%}; I(-1 V) {Ib[0] / Ia[0] - 1:+.3%} / {Ic[0] / Ib[0] - 1:+.3%}, observed order "
                f"{order:.2f}, Richardson error of the template mesh {rich:+.2%}")
        rep.check(f"{dev} mesh convergence of the on-state: max relative change of the V_D = 50 mV transfer current "
                  "(|I| > 0.1 I_max) between h and h/2", 0.0, ch, tol=tol, mode="max", note=note)
        if dev == "D3" and ch > tol:
            rep.notes.append(
                f"D3 mesh convergence (FAIL, kept by owner decision): the on current is limited by the two QFSG/SEG "
                f"TE junctions (about 10 mV and 15 mV of the 50 mV at V_G = -1 V), whose quasi-Fermi steps converge "
                f"slowly and in opposite directions (source junction grows, drain junction shrinks under refinement); "
                f"observed order {order:.2f}, Richardson error of the template mesh {rich:+.1%}. Cause not identified "
                "yet: the abrupt polarization-charge step at the junction was tested and ruled out (D3 without the "
                "polarization sheet converges no better); the step-10 TE test converged to 1 % at h_j = 1.25 nm, so "
                "the slow quantity is expected in the steep SEG-side profile next to the junction. Open item.")
    rep.save_text("mesh_convergence_d2_d3.md", "\n".join(conv) + "\n", description="D2 / D3 h, h/2, h/4 table")

    # ---------------- solver appendix -----------------------------------------------------------------------------
    app = []
    for lab, key in (("D1 template", ("D1", "A=0")), ("D2 template", ("D2", "A=0")), ("D3 template", ("D3", "A=0")),
                     ("D1 3D/2D (W = 100 nm)", ("EQ", "3D A=20"))):
        if key in runs and runs[key][0]:
            try:
                app.append(solver_appendix(runs[key][0], lab))
            except Exception as ex:                              # pragma: no cover - reported
                rep.notes.append(f"solver appendix for {lab} failed: {type(ex).__name__}: {ex}")
    rep.save_json("solver_appendix.json", app, description="matrix fingerprints, advisor output and backend timings")
    tl = ["| run | dim | bias points | wall time [s] | s / point | mean Newton iterations |",
          "|---|---|---|---|---|---|"]
    for (dev, lab), (p, err, t) in sorted(runs.items()):
        if p:
            npts = sum(len(v["V_G"]) for v in met[(dev, lab)].values())
            nit = [v.get("newton", math.nan) for v in met[(dev, lab)].values()]
            tl.append(f"| {dev} {lab} | {3 if lab.startswith('3D') else 2} | {npts} | {t:.0f} | "
                      f"{t / max(npts, 1):.2f} | "
                      f"{np.nanmean(nit) if not all(math.isnan(x) for x in nit) else math.nan:.2f} |")
    appendix_md = ["# Solver-analysis appendix", "",
                   "Fingerprints of the Jacobian at V_G = 0, V_D = 50 mV (scaled system), advisor recommendation and "
                   "one setup + solve per backend on the same right-hand side (-F).  Timings on the 4-core development "
                   "host while the campaign was idle (single process).", ""]
    for a in app:
        appendix_md += _fmt_fp(a)
    appendix_md += ["## Campaign telemetry (wall time per run, including mesh-stage cache hits)", ""] + tl
    rep.save_text("solver_appendix.md", "\n".join(appendix_md) + "\n", description="solver-analysis appendix")
    rep.save_text("curvature_tables.md", "\n".join(md) + "\n", description="curvature tables of D1 / D2 / D3")
    rep.save_json("campaign_metrics.json", {f"{d} {l}": m for (d, l), m in met.items()},
                  description="metrics of every run (incl. the I-V tables)")

    # ---------------- notes, assumptions, benchmark report ------------------------------------------------------
    rep.notes += [
        "Facet mode: SEG vertices with inclination > theta_c become zero-gap graphene (S1b, n0 = "
        "5e11, host mobility / v_sat, R1 1 ps) with TE junctions to the SEG; for the sin^2 bump the steep flanks "
        "collapse while the top and the feet keep the gap, so the collapsed islands sit in series with gapped SEG and "
        "do not shunt the channel.",
        "Strain hook: eps_xx = min(f_adh (sqrt(1 + z'^2) - 1), eps_max) per Gamma vertex; Dirac sheets: "
        "both band edges follow the Dirac point g_s eps_xx; SEG: gap change a_g eps_xx symmetric about midgap "
        "(a_g unknown -> no D3 strain case).",
        "Bugs found and fixed in this step (solver): (1) 3D vertex normals cancelled at vertices shared by facets of "
        "opposite winding (extruded polylines) -> triangles are now oriented before the accumulation; (2) 3D line-"
        "contact weights only counted sheet-boundary edges, so interior lines (top-contact footprint edge) had zero "
        "weight; (3) the ballistic segment length summed all edges with the same environment id, also non-contiguous "
        "ones (D1: both access regions + footprints, 900 nm instead of 450 nm per side); the workflow now passes the "
        "contiguous-run length per edge (2D and 3D).  Fix (3) changes the D1 template currents by ~1 % (step 19 "
        "regenerated); D2 / D3 use the ballistic term only in the channel-only D3 variant and are unaffected.",
        "D2 edge contacts (found by the h / h/2 / h/4 study): the metal wall at Phi0 pinned the sheet edge near its "
        "Dirac point (p 8e12 -> 2.4e11 cm^-2 within 1.5 nm), which (a) let velocity saturation choke the last edge "
        "(-34 % on current from h/2 to h/4) and (b) made the electron / hole split of the contact current mesh "
        "dependent (effective R_C 150.5 -> 154.2 ohm um).  Remedy, owner decision: charge-neutral ohmic edge contacts "
        "as in silicon TCAD (work_function: neutral, A-2107; wall Phi_m = 4.826 eV for D2) and no v_sat within 5 nm "
        "of an edge-contact line (A-2106).  D2 on current h -> h/2 -> h/4: -0.006 % / -0.005 %.  Steps 19 / 20 were "
        "regenerated with this code.",
        "Deck schema: junctions.tunneling was never used by the solver (the D3 template always ran TE; TFE is "
        "junctions.default: tfe, a step-20 variant) and has been removed (owner decision); results files with the "
        "legacy key are still readable.",
    ]
    rep.assumptions += [
        "A-2101: facet mode uses a sharp switch at theta > theta_c (dtheta unused).",
        "A-2102: collapsed facets are undoped disordered graphene (S1b, n0 5e11) with the host mobility / v_sat and R1 "
        "1 ps (doping of collapsed facets unknown: no QFSG-like doping); edges to other gapless sheets use SG.",
        "A-2103: the SEG gap change of the strain hook is symmetric about midgap.",
        "A-2104: local gate coupling = -d(e(p - n))/dV_G between V_G = 1.9 and 2.0 V; compared with the coaxial-shell "
        "C_ox (sheet radius R = L_bend^2 / (2 pi^2 A) at the hill top of a bump / valley bottom of a dip) in "
        "series with the local C_q.",
        "A-2105: ballistic segment length = contiguous run of same-environment Gamma edges.",
        "A-2106: no velocity saturation within vsat_free_length (5 nm) of an edge-contact line.",
        "A-2107: charge-neutral ohmic edge contacts (wall value = equilibrium sheet potential 20 nm inside).",
        "Mesh-convergence criterion restricted to the on-state |I| > 0.1 I_max (owner decision); off-state changes "
        "are tabulated without a threshold.",
    ]
    rep.limitations += [
        "D3 on current not mesh converged at the template mesh (TE junctions, see notes): open item.",
        "Bend position study only for D1 (A = 40 nm); gate-length (L_g = 1000 nm) and T-band studies are "
        "not part of the campaign.",
        "3D check on a coarse mesh (h_Gamma = 5 nm) and W = 100 nm, y-invariant (no y-ripple).",
        "No D3 strain case (a_g unknown for SEG).",
    ]
    rep.tests += ["tests/test_curvature_study.py"]
    rep.finalize(command="mpiexec -n 4 python -m graphen_dd_workflow.devtools.make_report step21")
    write_benchmark_report(rep, met, tabs, conv, app)
    return rep


def _section(path, start: str, stop: str = "\n## ") -> str:
    try:
        t = path.read_text(encoding="utf-8")
    except OSError:
        return "(not available)"
    i = t.find(start)
    if i < 0:
        return "(not available)"
    j = t.find(stop, i + len(start))
    return t[i + len(start):j if j > 0 else None].strip()


def write_benchmark_report(rep, met, tabs, conv, app) -> None:
    s19 = STUDIES / "D1_meric_gfet" / "reports" / "step19_d1"
    s20 = REPORTS / "step20_d2_d3"
    s21 = rep.dir
    out = ["# GRAPHEN-DD benchmark report", "",
           "Mixed-dimensional drift-diffusion benchmark of the three devices: D1 zero-gap GFET "
           "(Meric 2008, with the D1-CAL validation), D2 TOS / WSe2 modulation-doped GFET (Choi 2021), D3 SEG-FET "
           "with seamless QFSG access (Zhao 2024).  Isothermal (300 K) drift-diffusion; all numbers are per unit "
           "width.  Generated by `mpiexec -n 4 python -m graphen_dd_workflow.devtools.make_report step21` from the "
           "step reports listed below (each with figures, data, provenance).", "",
           "| step | report | status |", "|---|---|---|"]
    for name, p in (("19 D1-CAL validation, D1 template, mesh convergence", s19),
                    ("20 D2 / D3 templates and sensitivity matrix", s20),
                    ("21 curvature, 3D equivalence, solver appendix", s21)):
        chk = p / "checks.json"
        st = "-"
        try:
            c = json.loads(chk.read_text(encoding="utf-8"))
            lst = c if isinstance(c, list) else c.get("checks", [])
            st = f"{sum(bool(x.get('passed')) for x in lst)}/{len(lst)} criteria passed"
        except (OSError, ValueError):
            pass
        out.append(f"| {name} | `{p.relative_to(STUDIES).as_posix()}/report.md` | {st} |")
    out += ["", "## 1. D1-CAL validation and D1 template (step 19)", "",
            _section(s19 / "report.md", "## Acceptance criteria (expected vs. obtained)"), "",
            "### Mesh convergence (D1)", "", _section(s19 / "mesh_convergence.md", "\n", "\n# ") or "", "",
            "## 2. D2 and D3 (step 20)", "",
            _section(s20 / "report.md", "## Acceptance criteria (expected vs. obtained)"),
            "", _section(s20 / "expectations_and_sensitivity.md", "# Statement expectations vs this work\n",
                         "\n# "), "",
            "### Mesh convergence (D2 / D3)", "", "\n".join(conv[2:]), "",
            "## 3. Curvature, 3D equivalence (step 21)", "",
            _section(s21 / "report.md", "## Acceptance criteria (expected vs. obtained)"), "",
            _section(s21 / "curvature_tables.md", "# Curvature studies\n", "\n# "), "",
            "## 4. Solver-analysis appendix", "",
            _section(s21 / "solver_appendix.md", "# Solver-analysis appendix\n", "\n# "), "",
            "## 5. Deviations, assumptions, limitations", "",
            "Deviations DEV-001 ... DEV-010: `graphen-dd/reports/deviations.md`; assumptions: `solver/ASSUMPTIONS.md`, "
            "`workflow/ASSUMPTIONS.md`.  Main physical limitations: no interband (Klein) tunnelling at graphene p-n "
            "junctions (D2 n-branch limited by tau_r), S3 SEG DOS not available (parabolic S2), isothermal, "
            "drift-diffusion with an optional ballistic-mobility bound.  HTML documentation: `docs/index.html`.", ""]
    (STUDIES / "BENCHMARK_REPORT.md").write_text("\n".join(out), encoding="utf-8")
