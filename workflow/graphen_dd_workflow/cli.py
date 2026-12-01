"""Command line.

    graphen-dd validate deck.yaml                 # schema + consistency checks, derived quantities, variants
    graphen-dd schema [deck_schema.json]           # JSON schema of the deck
    graphen-dd mesh deck.yaml [--workdir W]        # geometry + mesh stages (cached)
    graphen-dd run deck.yaml [--workdir W] [--force] [--stop-after N] [--export]
    graphen-dd inspect-matrix results.h5 --entry NAME [--combo 0] --bias K
    graphen-dd metrics results.h5 [--config cfg.yaml] [--out DIR]     # metrics.json (no re-simulation)
    graphen-dd export deck.yaml|results.h5 [--workdir W] [--entry NAME] [--combo C] [--bias K] [--out DIR]

Field export for ParaView: ``run`` exports every bias point when the deck has ``outputs: {vtk: true}`` or with
``--export``, into ``<workdir>/fields/`` (variants: ``<workdir>/fields/<variant>/``): one VTU pair (bulk, sheet) per
point and one ``.pvd`` collection per bias series (time axis = swept voltage).  ``export`` does the same for a finished
run, addressed by its deck (the run directory is found from the deck) or by its results.h5; with ``--bias`` it writes
that single point as VTU + XDMF with a pvpython view script.

``python -m graphen_dd_workflow.cli`` is equivalent.  Variants of a deck are distributed over MPI ranks when started
under mpiexec (each variant is an independent cached run).  Exit codes: 0 ok, 1 invalid deck / failed run, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _echo(s: str) -> None:
    print(s, flush=True)


def cmd_validate(a) -> int:
    from pydantic import ValidationError

    from .deck import expand_variants, load_yaml

    try:
        vs = expand_variants(load_yaml(a.deck))
    except ValidationError as e:
        _echo(f"INVALID deck {a.deck}:\n{e}")
        return 1
    except ValueError as e:
        _echo(f"INVALID deck {a.deck}: {e}")
        return 1
    d = vs[0][1]
    der = d.derived()
    _echo(f"deck {a.deck}: valid ({d.device}, {d.dimension}D, {len(vs)} variant(s))")
    for l in der["gate_stack"]:
        _echo(f"  gate stack: {l['name']} {l['material']} {l['thickness_nm']:.4f} nm"
              + (" (derived from EOT)" if l["derived"] else ""))
    _echo(f"  EOT {der['EOT_nm']:.4f} nm, t_sub {der['t_sub_nm']:g} nm, gate work function "
          f"{der['gate_work_function_eV']:.3f} eV, {der['bias_points']} bias points")
    _echo(f"  temperature {d.temperature:g} K")
    if (w := d.temperature_warning()) is not None:
        _echo(f"  {w}")
    return 0


def cmd_schema(a) -> int:
    from .deck import json_schema

    txt = json.dumps(json_schema(), indent=1)
    if a.out:
        Path(a.out).write_text(txt + "\n", encoding="utf-8")
        _echo(f"schema written to {a.out}")
    else:
        _echo(txt)
    return 0


def cmd_mesh(a) -> int:
    from .deck import expand_variants, load_yaml
    from .runner import Runner

    r = Runner(a.workdir, _echo)
    for name, d in expand_variants(load_yaml(a.deck)):
        gs, ms = r.mesh_stage(d)
        _echo(f"[{name}] geometry {'hit' if gs.hit else 'built'} {gs.path} | mesh {'hit' if ms.hit else 'built'} "
              f"{ms.path}")
    return 0


def cmd_run(a) -> int:
    from graphen_dd.parallel.mpi import is_root, parallel_map

    from .build import NotSupported
    from .deck import expand_variants, load_yaml
    from .runner import Interrupted, Runner

    variants = expand_variants(load_yaml(a.deck))
    r = Runner(a.workdir, _echo, verbosity=0 if a.quiet else (1 + a.verbose if a.verbose else None))

    def one(item):
        name, d = item
        try:
            o = r.run(d, stop_after=a.stop_after, force=a.force, label=name if len(variants) > 1 else None)
            if a.export or d.outputs.get("vtk", False):
                out = _fields_dir(Path(a.workdir) / "fields", name, len(variants))
                ex = _export(o.results, out)
                _echo(f"[{name}] fields: {len(ex['points'])} bias point(s) -> {out}")
            return (name, "ok", str(o.run_dir), o.new_points, o.reused_points, [s.hit for s in o.stages])
        except Interrupted as e:
            return (name, "interrupted", str(e), 0, 0, [])
        except NotSupported as e:
            return (name, "not supported", str(e), 0, 0, [])
    res = parallel_map(one, variants)
    if is_root():
        for name, status, info, n_new, n_re, hits in res:
            _echo(f"[{name}] {status}: {info}" + (f" (new points {n_new}, reused {n_re}, cache hits "
                                                    f"{hits})" if status == "ok" else ""))
    return 0 if all(x[1] == "ok" for x in res) else 1


def cmd_inspect(a) -> int:
    import h5py
    import numpy as np

    from graphen_dd.diagnostics.fingerprint import matrix_report, to_markdown

    from .build import build_structure
    from .deck import deck_of_results
    from .meshing.io import load_mesh
    from .runner import Runner, geometry_key, mesh_key

    with h5py.File(a.results, "r") as f:
        deck = deck_of_results(f.attrs["deck"])
        g = f[f"{a.entry}/{a.combo:02d}/p{a.bias:04d}"]
        u = g["u"][...]
        Vs = json.loads(g.attrs["V_scaled"])
    workdir = Path(a.results).resolve().parents[2]
    r = Runner(workdir)
    gk = geometry_key(deck, r.codes)
    mk = mesh_key(deck, gk, r.codes)
    lm = load_mesh(workdir / "cache" / "mesh" / mk[:16], workdir / "cache" / "geometry" / gk[:16] / "geometry.json")
    st = build_structure(deck, lm)
    st.asm.V.update(Vs)
    F, J = st.asm.residual_jacobian(u)
    rep = matrix_report(J, st.asm.dofmap, level=a.level, tag=f"{a.entry}/{a.combo}/p{a.bias}")
    _echo(to_markdown(rep))
    _echo(f"|F| = {float(np.linalg.norm(F)):.3e} at the stored state")
    return 0


def cmd_metrics(a) -> int:
    from .post.metrics import load_config
    from .post.summary import write_metrics

    files = write_metrics(a.results, a.out or Path(a.results).parent, load_config(a.config))
    m = json.loads(files["json"].read_text(encoding="utf-8"))
    for k in ("transfer_lin", "transfer_sat"):
        if k in m:
            oo, ss = m[k]["onoff"], m[k]["ss"]
            _echo(f"{k}: I_on/I_off = {oo.get('ratio', float('nan')):.3g} ({oo.get('switch')}), I_min = "
                  f"{oo['I_min']:.4g} A/m at {oo['V_min']:.3f} V, SS_min = {ss['SS_min_mV_dec']:.4g} mV/dec"
                  + (" (zero-gap caveat)" if ss["zero_gap_caveat"] else "") + f", g_m,max = "
                  f"{m[k]['gm']['gm_max']:.4g} S/m")
    _echo(f"metrics written to {files['json']}")
    return 0


def _fields_dir(base: Path, variant: str, n_variants: int) -> Path:
    """Export directory of one variant: the base directory itself, or a subdirectory per variant."""
    return base / variant if n_variants > 1 else base


def _export(results, out, entry=None, combo=None, bias=None) -> dict:
    from .post.export import export_run

    return export_run(results, out, entry=entry, combo=combo, bias=bias)


def cmd_export(a) -> int:
    target = Path(a.target)
    if target.suffix.lower() in (".yaml", ".yml"):
        from .deck import expand_variants, load_yaml
        from .runner import Runner

        variants = expand_variants(load_yaml(target))
        r = Runner(a.workdir)
        jobs = []
        for name, d in variants:
            res = r.results_path(d)
            if not res.exists():
                _echo(f"[{name}] no results for this deck in {a.workdir} (expected {res}); run it first")
                return 1
            base = Path(a.out) if a.out else Path(a.workdir) / "fields"
            jobs.append((name, res, _fields_dir(base, name, len(variants))))
    else:
        jobs = [("results", target, Path(a.out) if a.out else target.parent / "fields")]
    for name, res, out in jobs:
        if a.bias is not None:
            from .post.export import export_point
            from .post.solution import RunView

            if a.entry is None:
                _echo("--bias needs --entry")
                return 2
            v = RunView(res)
            u, _ = v.state(a.entry, a.combo or 0, a.bias)
            files = export_point(v, u, out, f"{a.entry}_{a.combo or 0:02d}_p{a.bias:04d}")
            for k, f in files.items():
                _echo(f"{k}: {f}")
            continue
        ex = _export(res, out, entry=a.entry, combo=a.combo)
        for sr in ex["series"]:
            _echo(f"[{name}] {sr['name']}: {sr['bulk']} , {sr['gamma']}")
        _echo(f"[{name}] {len(ex['points'])} bias point(s) exported to {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="graphen-dd", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validate")
    p.add_argument("deck")
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("schema")
    p.add_argument("out", nargs="?")
    p.set_defaults(fn=cmd_schema)
    for name, fn in (("mesh", cmd_mesh), ("run", cmd_run)):
        p = sub.add_parser(name)
        p.add_argument("deck")
        p.add_argument("--workdir", default="work")
        if name == "run":
            p.add_argument("--force", action="store_true")
            p.add_argument("--stop-after", type=int, default=None)
            p.add_argument("--export", action="store_true", help="export fields for ParaView (as outputs.vtk: true)")
            g = p.add_mutually_exclusive_group()
            g.add_argument("-q", "--quiet", action="store_true", help="progress: warnings, errors and final lines only")
            g.add_argument("-v", "--verbose", action="count", default=0,
                           help="progress: -v Newton iterations and continuation steps, -vv also linear solves")
        p.set_defaults(fn=fn)
    p = sub.add_parser("inspect-matrix")
    p.add_argument("results")
    p.add_argument("--entry", required=True)
    p.add_argument("--combo", type=int, default=0)
    p.add_argument("--bias", type=int, required=True)
    p.add_argument("--level", default="basic", choices=("basic", "full"))
    p.set_defaults(fn=cmd_inspect)
    p = sub.add_parser("metrics")
    p.add_argument("results")
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_metrics)
    p = sub.add_parser("export")
    p.add_argument("target", help="deck (.yaml) of a finished run or its results.h5")
    p.add_argument("--workdir", default="work", help="work directory of the run (deck target)")
    p.add_argument("--entry", default=None)
    p.add_argument("--combo", type=int, default=None)
    p.add_argument("--bias", type=int, default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_export)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
