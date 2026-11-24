"""Verification-report writer.

Every build step produces ``reports/stepNN_<name>/`` at the repository root (generated, not versioned) containing PNG
figures, the plotted data as CSV/JSON, ``report.md`` (purpose, inputs, figures, expected-vs-obtained table with
pass/fail, limitations, regeneration command, provenance) and a row in ``reports/index.md``.

Usage (inside a step script)::

    rep = StepReport(0, "skeleton", title="...", purpose="...")
    rep.add_input("T", "300 K")
    rep.check("k_B T", expected=25.85, obtained=val, tol=0.005, unit="meV", mode="abs")
    rep.save_figure(fig, "plot.png", caption="...", data={"x": x, "y": y})
    rep.finalize()
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from graphen_dd.devtools import provenance

REPORTS_DIR = provenance.REPO_ROOT.parent / "reports"    # <repo>/reports (generated, not versioned)


@dataclass
class Check:
    name: str
    expected: Any
    obtained: Any
    tol: float | None
    unit: str
    mode: str          # 'rel', 'abs', 'max' (obtained <= tol), 'min' (obtained >= tol), 'bool'
    passed: bool
    note: str = ""


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if v == 0.0 or (1e-3 <= abs(v) < 1e5):
            return f"{v:.6g}"
        return f"{v:.4e}"
    return str(v)


def _replace_with_retry(src: Path, dst: Path, attempts: int = 10, delay: float = 0.5) -> None:
    """os.replace with retries: on Windows a viewer, indexer or antivirus may briefly lock the target."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except OSError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def _cell(v: Any) -> str:
    """CSV cell: full-precision repr for numbers, str otherwise."""
    if isinstance(v, bool):
        return str(v)
    try:
        return repr(float(v))
    except (TypeError, ValueError):
        return str(v)


@dataclass
class StepReport:
    step: int
    name: str
    title: str
    purpose: str
    inputs: dict[str, str] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)
    figures: list[tuple[str, str]] = field(default_factory=list)
    files: list[tuple[str, str]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)
    reports_dir: Path | None = None        # default: graphen-dd/reports (steps 0-17); studies: studies/.../reports
    provenance_extra: dict[str, Any] = field(default_factory=dict)   # merged into the provenance record
    test_command: str = "python -m pytest -m step{step:02d}"

    def __post_init__(self) -> None:
        from graphen_dd.parallel.mpi import is_root

        self.base = Path(self.reports_dir) if self.reports_dir is not None else REPORTS_DIR
        self.dir = self.base / f"step{self.step:02d}_{self.name}"
        self.root = is_root()            # under MPI only rank 0 writes files; other ranks keep metadata only
        if self.root:
            self.dir.mkdir(parents=True, exist_ok=True)

    # --- content -------------------------------------------------------------------
    def add_input(self, key: str, value: Any) -> None:
        self.inputs[key] = _fmt(value)

    def check(self, name: str, expected: Any, obtained: Any, tol: float | None = None, unit: str = "",
              mode: str = "rel", note: str = "") -> bool:
        """Record an acceptance criterion and return whether it passed.

        mode 'rel': |obtained - expected| <= tol * |expected|;  'abs': |obtained - expected| <= tol;
        'max': obtained <= tol (expected is descriptive);      'min': obtained >= tol;
        'bool': obtained is truthy.
        """
        if mode == "rel":
            ok = abs(obtained - expected) <= tol * abs(expected)
        elif mode == "abs":
            ok = abs(obtained - expected) <= tol
        elif mode == "max":
            ok = obtained <= tol
        elif mode == "min":
            ok = obtained >= tol
        elif mode == "bool":
            ok = bool(obtained)
        else:
            raise ValueError(mode)
        if isinstance(obtained, float) and math.isnan(obtained):
            ok = False
        self.checks.append(Check(name, expected, obtained, tol, unit, mode, bool(ok), note))
        return bool(ok)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def save_figure(self, fig, filename: str, caption: str, data: dict[str, Any] | None = None,
                    dpi: int = 150) -> Path:
        """Save a matplotlib figure and (optionally) its plotted data as CSV with the same stem."""
        path = self.dir / filename
        self.figures.append((filename, caption))
        if not self.root:
            return path
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        fig.savefig(tmp, dpi=dpi, bbox_inches="tight")
        _replace_with_retry(tmp, path)
        if data is not None:
            self.save_csv(Path(filename).with_suffix(".csv").name, data, register=False)
        return path

    def save_csv(self, filename: str, columns: dict[str, Any], register: bool = True,
                 description: str = "") -> Path:
        """Write equal-length columns (lists/arrays) to CSV; header = column names (with units)."""
        path = self.dir / filename
        if register:
            self.files.append((filename, description))
        if not self.root:
            return path
        names = list(columns)
        cols = [list(columns[k]) if hasattr(columns[k], "__len__") and not isinstance(columns[k], str)
                else [columns[k]] for k in names]
        nrow = max(len(c) for c in cols)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(names)
            for i in range(nrow):
                w.writerow([_cell(c[i]) if i < len(c) else "" for c in cols])
        return path

    def save_json(self, filename: str, obj: Any, description: str = "") -> Path:
        path = self.dir / filename
        self.files.append((filename, description))
        if self.root:
            path.write_text(json.dumps(obj, indent=2, default=_fmt), encoding="utf-8", newline="\n")
        return path

    def save_text(self, filename: str, text: str, description: str = "") -> Path:
        path = self.dir / filename
        self.files.append((filename, description))
        if self.root:
            path.write_text(text, encoding="utf-8", newline="\n")
        return path

    def checks_markdown(self) -> str:
        lines = ["| Criterion | Expected | Obtained | Tolerance | Unit | Result |",
                 "|---|---|---|---|---|---|"]
        for c in self.checks:
            if c.mode == "rel":
                tol = f"rel {c.tol:g}"
            elif c.mode == "abs":
                tol = f"abs {c.tol:g}"
            elif c.mode == "max":
                tol = f"<= {c.tol:g}"
            elif c.mode == "min":
                tol = f">= {c.tol:g}"
            else:
                tol = "-"
            name = c.name + (f" ({c.note})" if c.note else "")
            lines.append(f"| {name} | {_fmt(c.expected)} | {_fmt(c.obtained)} | {tol} | {c.unit} | "
                         f"{'PASS' if c.passed else '**FAIL**'} |")
        return "\n".join(lines)

    # --- output --------------------------------------------------------------------
    def finalize(self, command: str | None = None) -> Path:
        """Write report.md and checks.json; update reports/index.md (rank 0 only).  Returns the report path."""
        if not self.root:
            return self.dir / "report.md"
        prov = provenance.collect()
        prov.update(self.provenance_extra)
        command = command or f"python -m graphen_dd.devtools.make_report step{self.step:02d}"
        n_pass = sum(c.passed for c in self.checks)
        status = "PASS" if self.passed else "FAIL"
        md = [f"# Step {self.step:02d} - {self.title}", "",
              f"**Status:** {status} ({n_pass}/{len(self.checks)} criteria passed)  ",
              "**Model condition:** isothermal, T = 300 K", "",
              "## Purpose", "", self.purpose, ""]
        md += ["## Inputs", ""]
        if self.inputs:
            md += ["| Parameter | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in self.inputs.items()]
        md += ["", "## Acceptance criteria (expected vs. obtained)", "", self.checks_markdown(), ""]
        if self.figures:
            md += ["## Figures", ""]
            for fn, cap in self.figures:
                md += [f"![{fn}]({fn})", "", f"*{fn}* - {cap}", ""]
        if self.files:
            md += ["## Data files", ""] + [f"- `{fn}`" + (f" - {d}" if d else "") for fn, d in self.files] + [""]
        if self.notes:
            md += ["## Notes", ""] + [f"- {s}" for s in self.notes] + [""]
        if self.assumptions:
            md += ["## Assumptions introduced in this step", ""] + [f"- {s}" for s in self.assumptions] + [""]
        md += ["## Known limitations", ""] + ([f"- {s}" for s in self.limitations] or ["- none"]) + [""]
        md += ["## Tests exercising this component", ""]
        md += [f"- `{t}`" for t in self.tests] or ["- none"]
        if self.tests:
            md += ["", f"Run: `{self.test_command.format(step=self.step)}`"]
        md += ["", "## Regenerate", "", "```", command, "```", "",
               "## Provenance", "", "```json", json.dumps(prov, indent=2), "```", ""]
        path = self.dir / "report.md"
        path.write_text("\n".join(md), encoding="utf-8", newline="\n")
        (self.dir / "checks.json").write_text(json.dumps(
            [c.__dict__ for c in self.checks], indent=2, default=_fmt), encoding="utf-8", newline="\n")
        self._update_index(status, n_pass, prov)
        return path

    def _update_index(self, status: str, n_pass: int, prov: dict) -> None:
        index = self.base / "index.md"
        header = ["# Verification report index", "",
                  "| Step | Component | Status | Criteria | Primary artifacts | Git SHA | Date (UTC) |",
                  "|---|---|---|---|---|---|---|"]
        rows: dict[str, str] = {}
        if index.exists():
            for line in index.read_text(encoding="utf-8").splitlines():
                if line.startswith("| ") and line[2:4].isdigit():
                    rows[line[2:4]] = line
        arts = ", ".join(f"[{fn}](step{self.step:02d}_{self.name}/{fn})" for fn, _ in self.figures[:3])
        if not arts:
            arts = ", ".join(f"[{fn}](step{self.step:02d}_{self.name}/{fn})" for fn, _ in self.files[:3])
        sha = prov["git"]["sha"] + (" (dirty)" if prov["git"]["dirty"] == "yes" else "")
        rows[f"{self.step:02d}"] = (f"| {self.step:02d} | [{self.title}](step{self.step:02d}_{self.name}/report.md) | "
                                    f"{status} | {n_pass}/{len(self.checks)} | {arts} | {sha} | "
                                    f"{prov['timestamp_utc']} |")
        body = [rows[k] for k in sorted(rows)]
        index.write_text("\n".join(header + body) + "\n", encoding="utf-8", newline="\n")
