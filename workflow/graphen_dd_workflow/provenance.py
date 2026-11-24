"""Provenance of workflow runs: versions, code hashes, host, timings.

The solver is identified by its git SHA (+ dirty flag) and a content hash of its sources (so that a dirty tree still
gives unique cache keys); the workflow (no VCS) by a content hash of its sources.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import graphen_dd
from graphen_dd.devtools import provenance as solver_prov

import graphen_dd_workflow

SOLVER_PKG = Path(graphen_dd.__file__).resolve().parent
WORKFLOW_PKG = Path(graphen_dd_workflow.__file__).resolve().parent

EXTRA_PACKAGES = ("gmsh", "meshio", "h5py", "pydantic", "pypardiso", "pyamg")


def source_hash(root: Path, subdirs: tuple[str, ...] = ("",)) -> str:
    h = hashlib.sha256()
    for sd in subdirs:
        base = root / sd if sd else root
        files = [base] if base.is_file() else sorted(base.rglob("*"))
        for p in files:
            if p.suffix in (".py", ".yaml") and "__pycache__" not in p.parts:
                h.update(p.relative_to(root).as_posix().encode())
                h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def canonical_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def code_hashes() -> dict[str, str]:
    return {"solver_sources": source_hash(SOLVER_PKG)[:16],
            "workflow_geometry": source_hash(WORKFLOW_PKG, ("geometry",))[:16],
            "workflow_meshing": source_hash(WORKFLOW_PKG, ("meshing",))[:16],
            "workflow_run": source_hash(WORKFLOW_PKG, ("build.py", "runner.py", "deck.py", "meshing/io.py"))[:16],
            "workflow_all": source_hash(WORKFLOW_PKG)[:16]}


def collect(extra: dict | None = None) -> dict:
    pk = solver_prov.package_versions(solver_prov.TRACKED_PACKAGES + EXTRA_PACKAGES)
    rec = {"graphen_dd": graphen_dd.__version__, "graphen_dd_workflow": graphen_dd_workflow.__version__,
           "solver_git": solver_prov.git_info(), "code_hashes": code_hashes(), "python": sys.version.split()[0],
           "platform": platform.platform(), "host": platform.node(), "packages": pk,
           "model_condition": "isothermal, T = 300 K",
           "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
    if extra:
        rec.update(extra)
    return rec
