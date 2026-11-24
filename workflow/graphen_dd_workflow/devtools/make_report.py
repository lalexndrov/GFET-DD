"""Regenerate the verification artifacts of one or all workflow steps.

    python -m graphen_dd_workflow.devtools.make_report step14
    python -m graphen_dd_workflow.devtools.make_report all
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys

import matplotlib

matplotlib.use("Agg")

from graphen_dd_workflow.devtools import steps as _steps  # noqa: E402


def available_steps() -> dict[str, str]:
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
        if rep is None:                                  # non-root MPI rank
            continue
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
