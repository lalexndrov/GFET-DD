"""Pipeline runner: geometry -> mesh -> bias plan, cached by content hashes, restartable.

Work directory layout::

    <workdir>/cache/geometry/<key16>/   geometry.json, geometry.brep, gamma_samples.csv, stage.json
    <workdir>/cache/mesh/<key16>/       mesh.xdmf (+ .h5), facets.xdmf, tags.json, gamma.csv, stage.json
    <workdir>/runs/<device>-<key12>/    results.h5 (C-7), deck.yaml, provenance.json, run_log.md, progress.log

Keys: geometry = hash(template, sheet segments, charge-sheet geometry, curvature mode, orientation spec, geometry code,
gmsh version); mesh = hash(geometry key, mesh spec, dimension, W, meshing code); results = hash(mesh key, physics,
bias plan, solver settings, solver sources + workflow run code: build, runner, deck, mesh I/O).  A stage whose
directory exists is a cache hit.  Stage directories are written to a temporary name and renamed (concurrent ranks of a
parallel sweep cannot leave a partial directory behind).

results.h5: one group per bias entry and combination (``/<entry>/<combo>``) with one subgroup per bias point
(``p0000`` ...: full state u, scaled terminal voltages, terminal currents and charges, Newton iterations) written as
soon as the point converges; a rerun with the same key skips finished points and continues from the last stored state
and voltages (restart).  When all points are done the I-V tables (``iv`` datasets) are written and the file is marked
complete.

Progress: ``run`` emits run, stage, sweep and bias-point events on a HookBus that also carries the Newton and
continuation events of the solver; ``graphen_dd.diagnostics.progress`` renders them (console at the resolved
verbosity, ``progress.log`` of the run directory at level 2) and collects the time / convergence summary that ends the
console output and ``run_log.md``.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml

from graphen_dd.core.scaling import Scaling
from graphen_dd.devtools.cases import equilibrium_start
from graphen_dd.diagnostics.hooks import HookBus
from graphen_dd.diagnostics.progress import ProgressReporter, RunStatistics, resolve_verbosity
from graphen_dd.linsolve.api import make_solver
from graphen_dd.nonlinear.continuation import ContinuationPolicy, ramp
from graphen_dd.nonlinear.newton import NewtonPolicy
from graphen_dd.post.currents import terminal_quantities

from . import provenance as P
from .deck import Deck

TERMINALS = ("G", "D", "S", "B")


class Interrupted(RuntimeError):
    """Raised by ``Runner.run(stop_after=k)`` after k newly computed bias points (restart tests)."""


@dataclass
class Stage:
    name: str
    key: str
    path: Path
    hit: bool
    seconds: float = 0.0


@dataclass
class RunResult:
    run_dir: Path
    results: Path
    stages: list[Stage]
    new_points: int = 0
    reused_points: int = 0
    newton_iterations: int = 0
    seconds: float = 0.0
    log: list[str] = field(default_factory=list)


def _publish(tmp: Path, final: Path) -> None:
    try:
        os.replace(tmp, final)
    except OSError:                                    # another rank published first
        shutil.rmtree(tmp, ignore_errors=True)


def geometry_key(deck: Deck, codes: dict) -> str:
    import gmsh

    d = deck.model_dump(mode="json", by_alias=True)
    sub = {"template": d["template"], "segments": d["sheet"]["segments"],
           "footprint_material": d["sheet"]["footprint_material"],
           "charge_sheets": [{k: c[k] for k in ("name", "kind", "offset", "ranges")} for c in d["charge_sheets"]],
           "curvature_mode": d["curvature_mode"], "orientation": d["anisotropy"], "contacts_geometry":
               {t: {k: d["contacts"][t][k] for k in ("geometry", "height", "metal")} for t in ("S", "D")},
           "code": codes["workflow_geometry"], "gmsh": gmsh.__version__}
    return P.canonical_hash(sub)


def mesh_key(deck: Deck, gkey: str, codes: dict) -> str:
    spec = asdict(deck.to_mesh_spec())
    spec.pop("size_map", None)
    return P.canonical_hash({"geometry": gkey, "spec": spec, "dim": deck.dimension, "W": deck.template.W,
                             "code": codes["workflow_meshing"]})


def run_key(deck: Deck, mkey: str, codes: dict) -> str:
    d = deck.model_dump(mode="json", by_alias=True)
    phys = {k: d[k] for k in ("sheet", "charge_sheets", "junctions", "contacts", "anisotropy", "temperature",
                              "bias_plan", "solver", "environment", "strain")}
    phys["back_boundary"] = d["template"]["back_boundary"]
    phys["gate_stack_eps"] = [(l.get("eps"), l.get("C_e")) for l in d["template"]["gate_stack"]]
    return P.canonical_hash({"mesh": mkey, "physics": phys, "solver_code": codes["solver_sources"],
                             "workflow_code": codes["workflow_run"]})


def solve_poisson(asm, target: dict[str, float], policy: NewtonPolicy, empty_sheet: bool,
                  hooks: HookBus | None = None) -> tuple[np.ndarray, int]:
    """Electrostatics mode (solver.mode: poisson): Poisson in psi at the terminal voltages ``target`` [V] with the
    sheet in equilibrium, phi_n = phi_p = V_S (= V_D, checked by the deck).  Returns the coupled state
    [psi | phi_n | phi_p] and the Newton iterations.  Each point starts from one linear solve (metallic sheet at
    phi for a sheet with carriers, plain Laplace for an empty one), so no voltage continuation is needed."""
    from graphen_dd.core.assembler import EquilibriumPoisson
    from graphen_dd.nonlinear.newton import newton_solve

    UT = asm.scaling.U_T
    asm.V.update({t: float(target.get(t, 0.0)) / UT for t in asm.V})
    # ASSUMPTION: A-2202 the whole sheet at the source potential (equilibrium; V_D = V_S checked by the deck)
    phi = asm.V.get("S", 0.0)
    eq = EquilibriumPoisson(asm, phi)
    r = newton_solve(eq, eq.initial_guess(metallic_sheet=not empty_sheet), policy, hooks=hooks)
    if not r.converged:
        raise RuntimeError(f"Poisson (electrostatics mode) did not converge at {target}: {r.reason}")
    return eq.full_state(r.u), r.iterations


def _backend_name(backend: str) -> str:
    return "pardiso" if backend == "auto" else backend


def _linear_info(solver, backend: str) -> dict:
    """Backend name and factorisation counters of the linear solver of a run (attributes the backends keep)."""
    return {"backend": getattr(solver, "name", backend), "factorizations": getattr(solver, "n_factorizations", None),
            "analyses": getattr(solver, "n_analyses", None)}


class Runner:
    def __init__(self, workdir: str | Path, echo=None, verbosity=None):
        """echo: console line sink of the progress output (default: stdout, flushed per line); verbosity: progress
        level 0-3 or name of ``run`` (None: environment variable GRAPHEN_DD_VERBOSITY, deck diagnostics.verbosity,
        normal)."""
        self.workdir = Path(workdir)
        self.echo = echo
        self.verbosity = verbosity
        self.codes = P.code_hashes()

    # --- stages ----------------------------------------------------------------------------------------------------
    def mesh_stage(self, deck: Deck, bus: HookBus | None = None) -> tuple[Stage, Stage]:
        """Geometry and mesh stages (cached); bus: emits on_stage for both and a message before gmsh meshing."""
        from .geometry.export import write_geometry
        from .geometry.occ import GeometryBuilder, gmsh_session
        from .meshing.gmsh_driver import extrude, mesh_2d
        from .meshing.io import write_mesh

        gk = geometry_key(deck, self.codes)
        mk = mesh_key(deck, gk, self.codes)
        gdir = self.workdir / "cache" / "geometry" / gk[:16]
        mdir = self.workdir / "cache" / "mesh" / mk[:16]
        gs = Stage("geometry", gk, gdir, gdir.exists())
        ms = Stage("mesh", mk, mdir, mdir.exists())
        emit = bus.emit if bus is not None else (lambda *a, **k: None)
        if gs.hit and ms.hit:
            emit("on_stage", name="geometry", hit=True, seconds=0.0, info={})
            emit("on_stage", name="mesh", hit=True, seconds=0.0, info={})
            return gs, ms
        prov = P.collect()
        with gmsh_session() as gmsh:
            t0 = time.perf_counter()
            geom = GeometryBuilder(deck.to_template(), 2).build()
            if not gs.hit:
                tmp = gdir.with_name(gdir.name + f".tmp{os.getpid()}")
                write_geometry(gmsh, geom, tmp, provenance=prov)
                (tmp / "stage.json").write_text(json.dumps({"key": gk, "provenance": prov}, indent=1))
                gdir.parent.mkdir(parents=True, exist_ok=True)
                _publish(tmp, gdir)
            gs.seconds = time.perf_counter() - t0
            emit("on_stage", name="geometry", hit=gs.hit, seconds=gs.seconds, info={})
            if ms.hit:
                emit("on_stage", name="mesh", hit=True, seconds=0.0, info={})
            else:
                emit("on_message", level=1, kind="info", text=f"mesh     : meshing with gmsh ({deck.dimension}D) ...")
                t0 = time.perf_counter()
                res = mesh_2d(geom, deck.to_mesh_spec())
                if deck.dimension == 3:
                    res = extrude(res, h_y=deck.mesh.h_y, W=deck.template.W)
                tmp = mdir.with_name(mdir.name + f".tmp{os.getpid()}")
                write_mesh(res, tmp, extra={"geometry_key": gk})
                (tmp / "stage.json").write_text(json.dumps({"key": mk, "geometry_key": gk, "provenance": prov},
                                                           indent=1))
                mdir.parent.mkdir(parents=True, exist_ok=True)
                _publish(tmp, mdir)
                ms.seconds = time.perf_counter() - t0
                emit("on_stage", name="mesh", hit=False, seconds=ms.seconds,
                     info={"vertices": res.mesh.n_vertices, "cells": int(res.mesh.cells.shape[0])})
        return gs, ms

    # --- run ----------------------------------------------------------------------------------------------------------
    def run_dir(self, deck: Deck, rkey: str | None = None) -> Path:
        """Run directory of a deck (keys computed from the deck and the current code; nothing is built)."""
        if rkey is None:
            gk = geometry_key(deck, self.codes)
            rkey = run_key(deck, mesh_key(deck, gk, self.codes), self.codes)
        return self.workdir / "runs" / f"{deck.device}-{rkey[:12]}"

    def results_path(self, deck: Deck) -> Path:
        """results.h5 of a deck in this work directory (it exists only after ``run``)."""
        return self.run_dir(deck) / "results.h5"

    def run(self, deck: Deck, stop_after: int | None = None, force: bool = False, label: str | None = None,
            verbosity=None) -> RunResult:
        """Run the bias plan of a deck (cached, restartable).  label: prefix of the progress lines (default the device
        name); verbosity: overrides the runner level for this run."""
        level = resolve_verbosity(verbosity if verbosity is not None else self.verbosity,
                                  deck.diagnostics.get("verbosity"))
        bus = HookBus()
        stats = RunStatistics(bus)                       # attached first: the summary needs its final numbers
        rep = ProgressReporter(label or deck.device, level, self.echo, stats).attach(bus)
        try:
            return self._run(deck, bus, stats, rep, stop_after, force)
        finally:
            rep.close()

    def _run(self, deck: Deck, bus: HookBus, stats: RunStatistics, rep: ProgressReporter, stop_after, force):
        import h5py

        from .build import build_structure
        from .meshing.io import load_mesh

        t_start = time.perf_counter()
        n_points = sum(len(values) if swept else 1 for e in deck.bias_plan for _, swept, values in e.plan())
        bus.emit("on_run_start", device=deck.device, title=deck.title, T=deck.temperature, dim=deck.dimension,
                 mode=deck.solver.mode, backend=_backend_name(deck.solver.linear.backend), n_points=n_points)
        if (w := deck.temperature_warning()) is not None:
            bus.emit("on_message", level=0, kind="warning", text=w)
        gs, ms = self.mesh_stage(deck, bus)
        rk = run_key(deck, ms.key, self.codes)
        rdir = self.run_dir(deck, rk)
        rdir.mkdir(parents=True, exist_ok=True)
        rep.open_log(rdir / "progress.log")
        h5p = rdir / "results.h5"
        if force and h5p.exists():
            h5p.unlink()
        complete = False
        if h5p.exists():
            with h5py.File(h5p, "r") as f:
                complete = bool(f.attrs.get("complete", False))
        rs = Stage("results", rk, rdir, complete)
        out = RunResult(rdir, h5p, [gs, ms, rs])
        if complete:
            bus.emit("on_stage", name="results", hit=True, seconds=0.0, info={"points": n_points})
            out.seconds = time.perf_counter() - t_start
            bus.emit("on_run_end", ok=True, seconds=0.0, new=0, reused=n_points, cached=True, linear={},
                     error=None, newton=0)
            self._write_log(deck, out)
            return out
        sc = Scaling(T=deck.temperature)
        t_b = time.perf_counter()
        lm = load_mesh(ms.path, gs.path / "geometry.json")
        st = build_structure(deck, lm, sc)
        a = st.asm
        bus.emit("on_stage", name="build", hit=False, seconds=time.perf_counter() - t_b,
                 info={"mesh vertices": lm.mesh.n_vertices, "dof": a.dofmap.n,
                       "sheet vertices": int(st.sheet.graph.n_vertices)})
        nl = deck.solver.nonlinear
        npol = NewtonPolicy(max_iter=nl.max_iter, tol_update=nl.tol_update, tol_residual=nl.tol_residual,
                            damping={"backtracking": "residual"}.get(nl.damping, nl.damping))
        cpol = ContinuationPolicy(dV_max=nl.continuation.dV_max)
        backend = deck.solver.linear.backend
        solver = make_solver(_backend_name(backend),
                             **({"dofmap": a.dofmap} if backend == "fieldsplit" else {}))
        W_m = deck.template.W * 1e-9
        poisson = deck.solver.mode == "poisson"
        prov =P.collect({"keys": {"geometry": gs.key, "mesh": ms.key, "results": rk}})
        (rdir / "deck.yaml").write_text(yaml.safe_dump(deck.model_dump(mode="json", by_alias=True), sort_keys=False),
                                        encoding="utf-8")
        (rdir / "provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
        t0 = time.perf_counter()
        try:
            self._solve_points(deck, a, st, sc, h5p, prov, npol, cpol, solver, poisson, W_m, out, bus, stop_after)
        except BaseException as e:
            bus.emit("on_run_end", ok=False, seconds=time.perf_counter() - t0, new=out.new_points,
                     reused=out.reused_points, cached=False, linear=_linear_info(solver, backend),
                     error=f"{type(e).__name__}: {e}", newton=out.newton_iterations)
            raise
        rs.seconds = time.perf_counter() - t0
        out.seconds = time.perf_counter() - t_start
        bus.emit("on_run_end", ok=True, seconds=rs.seconds, new=out.new_points, reused=out.reused_points,
                 cached=False, linear=_linear_info(solver, backend), error=None, newton=out.newton_iterations)
        self._write_log(deck, out, stats)
        return out

    def _solve_points(self, deck, a, st, sc, h5p, prov, npol, cpol, solver, poisson, W_m, out, bus, stop_after):
        import h5py

        t0 = time.perf_counter()
        u = None
        with h5py.File(h5p, "a") as f:
            f.attrs["schema"] = "graphen_dd.results/1"
            f.attrs["deck"] = json.dumps(deck.model_dump(mode="json", by_alias=True))
            f.attrs["provenance"] = json.dumps(prov)
            f.attrs["W_m"] = W_m
            f.attrs["dim"] = deck.dimension
            f.attrs["n_dof"] = a.dofmap.n
            f.attrs["mode"] = deck.solver.mode
            for e in deck.bias_plan:
                for ci, (fixed, swept, values) in enumerate(e.plan()):
                    gname = f"{e.name}/{ci:02d}"
                    g = f.require_group(gname)
                    g.attrs["fixed"] = json.dumps(fixed)
                    g.attrs["swept"] = swept or ""
                    g.attrs["values"] = np.asarray(values if swept else [0.0], float)
                    pts = values if swept else [None]
                    n = len(pts)
                    label = f"{e.name}/{ci:02d}"
                    done = [i for i in range(n) if f"p{i:04d}" in g and g[f"p{i:04d}"].attrs.get("done", False)]
                    bus.emit("on_sweep_start", entry=label, fixed=fixed, swept=swept, values=pts, n=n,
                             reused=len(done))
                    for i, v in enumerate(pts):
                        pn = f"p{i:04d}"
                        Vp = {swept: float(v)} if swept else dict(fixed)      # the sweep line lists the fixed
                        if pn in g and g[pn].attrs.get("done", False):
                            u = g[pn]["u"][...]
                            a.V.update(json.loads(g[pn].attrs["V_scaled"]))
                            out.reused_points += 1
                            bus.emit("on_point_end", entry=label, index=i, n=n, V=Vp, reused=True)
                            continue
                        bus.emit("on_point_start", entry=label, index=i, n=n, V=Vp)
                        t_p = time.perf_counter()
                        target = {t: float(x) for t, x in fixed.items() if t in a.V}
                        if swept and swept in a.V:
                            target[swept] = float(v)
                        steps = cutbacks = 0
                        if poisson:
                            u, n_it = solve_poisson(a, target, npol, deck.sheet_is_empty(), hooks=bus)
                        else:
                            if u is None:                    # equilibrium start at all-zero terminals
                                a.V.update({t: 0.0 for t in a.V})
                                bus.emit("on_message", level=2, kind="info",
                                         text="      equilibrium start: Poisson in psi at zero terminal voltages")
                                u = equilibrium_start(st, hooks=bus)
                            r = ramp(a, u, target, policy=cpol, newton_policy=npol, solver=solver, hooks=bus)
                            u, n_it = r.u, r.newton_iterations
                            steps, cutbacks = len(r.steps), sum(not s["converged"] for s in r.steps)
                        out.newton_iterations += n_it
                        q = terminal_quantities(a, u, W_m)
                        if pn in g:
                            del g[pn]
                        pg = g.create_group(pn)
                        pg.create_dataset("u", data=u, compression="gzip", compression_opts=4, shuffle=True)
                        pg.attrs["V"] = json.dumps({t: a.V[t] * sc.U_T for t in a.V})
                        pg.attrs["V_scaled"] = json.dumps({t: a.V[t] for t in a.V})
                        pg.attrs["currents"] = json.dumps(q["current"])
                        pg.attrs["charges"] = json.dumps(q["charge"])
                        pg.attrs["conservation"] = q["conservation"]
                        pg.attrs["newton_iterations"] = n_it
                        pg.attrs["done"] = True
                        f.flush()
                        out.new_points += 1
                        bus.emit("on_point_end", entry=label, index=i, n=n, V=Vp, iterations=n_it,
                                 currents={t: float(I) / W_m for t, I in q["current"].items()},
                                 seconds=time.perf_counter() - t_p, steps=steps, cutbacks=cutbacks,
                                 conservation=float(q["conservation"]), reused=False)
                        if stop_after is not None and out.new_points >= stop_after:
                            raise Interrupted(f"stopped after {out.new_points} new bias points")
            # I-V tables
            for e in deck.bias_plan:
                for ci, _ in enumerate(e.plan()):
                    g = f[f"{e.name}/{ci:02d}"]
                    rows = []
                    for pn in sorted(k for k in g if k.startswith("p")):
                        V = json.loads(g[pn].attrs["V"])
                        I = json.loads(g[pn].attrs["currents"])
                        rows.append([V.get(t, 0.0) for t in TERMINALS] + [I.get(t, 0.0) / W_m for t in TERMINALS]
                                    + [g[pn].attrs["conservation"], g[pn].attrs["newton_iterations"]])
                    if "iv" in g:
                        del g["iv"]
                    ds = g.create_dataset("iv", data=np.array(rows, float))
                    ds.attrs["columns"] = json.dumps([f"V_{t} [V]" for t in TERMINALS]
                                                     + [f"I_{t} [A/m]" for t in TERMINALS]
                                                     + ["conservation", "newton_iterations"])
            f.attrs["complete"] = True
            f.attrs["solve_seconds"] = time.perf_counter() - t0

    def _write_log(self, deck: Deck, out: RunResult, stats: RunStatistics | None = None) -> None:
        import h5py

        L = [f"# Run log - {deck.device}", "", f"*{deck.title or ''}*", "",
             f"**Model condition:** isothermal, T = {deck.temperature:g} K", ""]
        if (w := deck.temperature_warning()) is not None:
            L += [f"**{w}**", ""]
        L += ["| stage | key | cache | time [s] | path |", "|---|---|---|---|---|"]
        for s in out.stages:
            L.append(f"| {s.name} | `{s.key[:16]}` | {'hit' if s.hit else 'computed'} | {s.seconds:.2f} | "
                     f"`{s.path.relative_to(self.workdir).as_posix()}` |")
        L += ["", f"New bias points: {out.new_points}, reused (restart / cache): {out.reused_points}, Newton "
                  f"iterations: {out.newton_iterations}, wall time {out.seconds:.2f} s.", ""]
        with h5py.File(out.results, "r") as f:
            L += ["| entry | combination | swept | points | I_D range [A/m] | max conservation | Newton it. |",
                  "|---|---|---|---|---|---|---|"]
            for e in deck.bias_plan:
                for ci, _ in enumerate(e.plan()):
                    g = f[f"{e.name}/{ci:02d}"]
                    if "iv" not in g:
                        continue
                    iv = g["iv"][...]
                    L.append(f"| {e.name} | {g.attrs['fixed']} | {g.attrs['swept'] or '-'} | {iv.shape[0]} | "
                             f"{iv[:, 5].min():.4g} ... {iv[:, 5].max():.4g} | {iv[:, 8].max():.1e} | "
                             f"{int(iv[:, 9].sum())} |")
            prov = json.loads(f.attrs["provenance"])
        perf = stats.summary_lines() if stats is not None else []
        if perf:
            L += ["", "## Performance", "", "```"] + perf + ["```"]
        L += ["", "## Provenance", "", "```json", json.dumps(prov, indent=1), "```", ""]
        out.log = L
        (out.run_dir / "run_log.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


def read_iv(results: str | Path) -> dict:
    """{entry/combination: (columns, array)} of a complete results.h5."""
    import h5py

    out = {}
    with h5py.File(results, "r") as f:
        def visit(name, obj):
            if name.endswith("/iv"):
                out[name[:-3]] = (json.loads(obj.attrs["columns"]), obj[...])
        f.visititems(visit)
    return out
