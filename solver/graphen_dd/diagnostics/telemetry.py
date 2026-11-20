"""Standard subscribers: Newton / continuation telemetry and the conservation monitor (TDD 6.6, 8.5)."""

from __future__ import annotations

import numpy as np

from graphen_dd.diagnostics.hooks import HookBus


class NewtonTelemetry:
    """Records every Newton iteration (block norms, damping, max-residual location) and bias step."""

    def __init__(self, bus: HookBus | None = None):
        self.iterations: list[dict] = []
        self.steps: list[dict] = []
        self.tag = None
        if bus is not None:
            self.attach(bus)

    def attach(self, bus: HookBus) -> "NewtonTelemetry":
        bus.subscribe("on_newton_iter", self._on_iter)
        bus.subscribe("on_bias_step_end", self._on_step)
        return self

    def _on_iter(self, **p):
        row = {"tag": self.tag, "k": p["k"], "norm_F": p["norm_F"], "norm_du": p.get("norm_du", np.nan),
               "alpha": p.get("alpha", np.nan)}
        for name, val in (p.get("block_norms") or {}).items():
            row[f"norm_F_{name}"] = val
        mr = p.get("max_residual")
        if mr:
            row.update({f"maxres_{k}": v for k, v in mr.items()})
        self.iterations.append(row)

    def _on_step(self, **p):
        self.steps.append({k: v for k, v in p.items() if k != "u"})

    def columns(self, tag=None) -> dict[str, list]:
        rows = [r for r in self.iterations if tag is None or r["tag"] == tag]
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        return {k: [r.get(k, np.nan) for r in rows] for k in keys}


def conservation_error(currents: dict[str, float]) -> float:
    """|sum I| / max |I| over all terminals (TDD 4.10)."""
    vals = np.array(list(currents.values()), dtype=float)
    m = np.max(np.abs(vals)) if vals.size else 0.0
    return float(abs(vals.sum()) / m) if m > 0 else 0.0
