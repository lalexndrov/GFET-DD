"""Matrix inspection on hook events (TDD 8.1): the first Jacobian of a sweep (or of an equilibrium solve) and the
Jacobian of a failed Newton solve are fingerprinted (MatrixReport) and, optionally, written to ``out_dir``.
"""

from __future__ import annotations

from pathlib import Path

from graphen_dd.diagnostics.fingerprint import matrix_report, to_json, to_markdown


class MatrixInspector:
    def __init__(self, bus, dofmap=None, graph=None, K=None, level: str = "basic", out_dir: str | Path | None = None,
                 tag: str = "sweep"):
        self.dofmap, self.graph, self.K, self.level = dofmap, graph, K, level
        self.out_dir = Path(out_dir) if out_dir else None
        self.tag = tag
        self.reports: list[dict] = []
        self._first_done = False
        self._last_A = None
        bus.subscribe("on_linear_solve_start", self._on_solve)
        bus.subscribe("on_failed", self._on_failed)

    def new_sweep(self, tag: str) -> None:
        """Arm the inspector for the first Jacobian of the next sweep."""
        self.tag, self._first_done = tag, False

    def _inspect(self, A, kind: str) -> None:
        rep = matrix_report(A, self.dofmap, self.graph, self.K, level=self.level, tag=f"{self.tag}:{kind}")
        self.reports.append(rep)
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            stem = self.out_dir / f"matrix_{self.tag}_{kind}_{len(self.reports)}"
            stem.with_suffix(".json").write_text(to_json(rep), encoding="utf-8")
            stem.with_suffix(".md").write_text(to_markdown(rep), encoding="utf-8")

    def _on_solve(self, A, **_):
        self._last_A = A
        if not self._first_done:
            self._first_done = True
            self._inspect(A, "first")

    def _on_failed(self, **_):
        if self._last_A is not None:
            self._inspect(self._last_A, "failed")
