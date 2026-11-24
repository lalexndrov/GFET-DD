"""Step reports of the workflow phase: the solver's StepReport writing to reports/ (index.md shared with steps 0-13)
with the workflow provenance: the repository git SHA (recorded by StepReport) plus a content hash of the workflow
sources."""

from __future__ import annotations

import hashlib
from pathlib import Path

from graphen_dd.devtools.report import StepReport

import graphen_dd_workflow

WORKFLOW_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = WORKFLOW_ROOT.parent / "reports"          # <repo>/reports (not versioned), shared with steps 0-13


def source_hash(root: Path = WORKFLOW_ROOT / "graphen_dd_workflow") -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.suffix in (".py", ".yaml") and "__pycache__" not in p.parts:
            h.update(p.relative_to(root).as_posix().encode())
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def workflow_provenance() -> dict:
    import gmsh

    return {"workflow": {"version": graphen_dd_workflow.__version__, "vcs": "git (same repository as the solver)",
                         "source_sha256_16": source_hash()},
            "gmsh_version": gmsh.__version__}


def workflow_report(step: int, name: str, title: str, purpose: str, reports_dir: Path | None = None) -> StepReport:
    return StepReport(step, name, title=title, purpose=purpose, reports_dir=reports_dir or REPORTS_DIR,
                      provenance_extra=workflow_provenance(),
                      test_command="cd workflow && python -m pytest -m step{step:02d}")
