"""Regenerate the verification artifacts of one or all build steps.

    python -m graphen_dd.devtools.make_report step00
    python -m graphen_dd.devtools.make_report all

Each step script is a module ``graphen_dd.devtools.steps.stepNN_<name>`` exposing ``run() -> StepReport``.
Under MPI (mpiexec -n K ...) step scripts may distribute independent work; only rank 0 writes files.
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys

import matplotlib

matplotlib.use("Agg")

from graphen_dd.devtools import steps as _steps  # noqa: E402
from graphen_dd.parallel.mpi import is_root  # noqa: E402


def available_steps() -> dict[str, str]:
    """Map 'stepNN' -> module name for all step scripts."""
    out = {}
    for mod in pkgutil.iter_modules(_steps.__path__):
        if mod.name.startswith("step") and mod.name[4:6].isdigit():
            out[mod.name[:6]] = f"{_steps.__name__}.{mod.name}"
    return dict(sorted(out.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", help="'stepNN' or 'all'")
    args = parser.parse_args(argv)
    table = available_steps()
    keys = list(table) if args.step == "all" else [args.step[:6]]
    status = 0
    for key in keys:
        if key not in table:
            print(f"unknown step '{key}'; available: {', '.join(table)}", file=sys.stderr)
            return 2
        rep = importlib.import_module(table[key]).run()
        if rep is not None and is_root():
            n_pass = sum(c.passed for c in rep.checks)
            print(f"{key}: {'PASS' if rep.passed else 'FAIL'} ({n_pass}/{len(rep.checks)}) -> {rep.dir}")
            if not rep.passed:
                for c in rep.checks:
                    if not c.passed:
                        print(f"   FAIL  {c.name}: expected {c.expected}, obtained {c.obtained} (tol {c.tol}, {c.mode})")
                status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
