"""SolverAdvisor (TDD 8.3): solver recommendation from a MatrixReport and data-driven rules (advisor_rules.yaml).

Rule expressions are evaluated on a flat metrics dict with no builtins (project-internal rule files only).  With the
Jacobian passed to ``recommend(..., A=...)`` the static-condensation offer carries a measured speed-up estimate:
one sparse factorisation + solve of the full system vs. one dense LU of size |S| plus two bulk solves.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

DEFAULT_RULES = Path(__file__).with_name("advisor_rules.yaml")


@dataclass
class SolverRecommendation:
    backend: str
    options: dict = field(default_factory=dict)
    reuse: str = "pattern"
    offers: list = field(default_factory=list)              # e.g. static condensation with estimated speed-up
    warnings: list = field(default_factory=list)
    rationale: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"backend": self.backend, "options": self.options, "reuse": self.reuse, "offers": self.offers,
                "warnings": self.warnings, "rationale": self.rationale, "metrics": self.metrics}


def metrics_from_report(rep: dict, dim: int = 2, n_gamma: int | None = None, mem_budget: float = 8e9) -> dict:
    fill = rep.get("fill", {})
    best = min(fill.items(), key=lambda kv: kv[1]["nnz_LU"]) if fill else (None, {"nnz_LU": float("inf")})
    pard = {k: v for k, v in fill.items() if k.startswith("pardiso_")}
    bestp = min(pard.items(), key=lambda kv: kv[1]["nnz_LU"])[0].split("_", 1)[1] if pard else "metis"
    cond = rep.get("conditioning", {})
    psym = cond.get("psi_block_symmetric_part", {})
    if n_gamma is None:
        n_gamma = rep["size"]["blocks"].get("phin", 0)
    return {"n": rep["size"]["n"], "nnz": rep["size"]["nnz"], "dim": dim, "n_gamma": n_gamma,
            "fill_best": best[1]["nnz_LU"], "best_ordering": best[0], "best_pardiso_ordering": bestp,
            "mem_budget": mem_budget, "coupling": rep.get("blocks", {}).get("coupling_strength", 0.0),
            "kappa1": cond.get("kappa1_estimate", 0.0), "psi_spd": psym.get("positive_definite"),
            "psi_z": rep["sign"].get("psi", rep["sign"]["all"])["z_matrix"],
            "gamma_z": all(rep["sign"][k]["z_matrix"] for k in ("phin", "phip") if k in rep["sign"]),
            "neg_T": len(rep["sign"].get("negative_transmissibility_edges", []))}


def _eval(expr: str, ctx: dict) -> bool:
    return bool(eval(expr, {"__builtins__": {}}, dict(ctx)))     # noqa: S307 (project rule file, no builtins)


def condensation_speedup(A, n_S: int, repeats: int = 3) -> dict:
    """Measured per-iteration cost: PARDISO factorise + solve of A vs. dense LU of order n_S + two bulk solves
    (n_S = N_Gamma for the default 'psi' condensation)."""
    import scipy.linalg as sla

    from graphen_dd.linsolve.pardiso_backend import PardisoLU

    pl = PardisoLU()
    pl.analyze(A)
    b = np.ones(A.shape[0])
    t_full = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        r = pl.setup(A).solve(b)
        t_full.append(time.perf_counter() - t0)
    t_solve = r.timings["solve"]
    R = np.random.default_rng(0).normal(size=(n_S, n_S)) + n_S * np.eye(n_S)
    from graphen_dd.linsolve.api import dense_blas_threads

    t_red = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        with dense_blas_threads(n_S):
            sla.lu_solve(sla.lu_factor(R, check_finite=False), np.ones(n_S), check_finite=False)
        t_red.append(time.perf_counter() - t0 + 2 * t_solve)
    return {"t_full_s": float(min(t_full)), "t_condensed_s": float(min(t_red)),
            "estimated_speedup": float(min(t_full) / min(t_red))}


def recommend(rep: dict, dim: int = 2, n_gamma: int | None = None, mem_budget: float = 8e9,
              rules: str | Path | None = None, A=None) -> SolverRecommendation:
    with open(rules or DEFAULT_RULES, encoding="utf-8") as fh:
        R = yaml.safe_load(fh)
    if R.get("schema") != "graphen_dd.advisor_rules/1":
        raise ValueError("unsupported advisor rule schema")
    m = metrics_from_report(rep, dim, n_gamma, mem_budget)
    rec = None
    for rule in R["backend"]:
        if _eval(rule["when"], m):
            t = dict(rule["then"])
            backend, reuse = t.pop("backend"), t.pop("reuse", "pattern")
            if t.get("ordering") == "best":
                t["ordering"] = m["best_pardiso_ordering"]
            rec = SolverRecommendation(backend, t, reuse, rationale=[f"{rule['name']}: {rule['why']}"], metrics=m)
            break
    for rule in R.get("always", []):
        if not _eval(rule["when"], m):
            continue
        if "offer" in rule:
            offer = {"offer": rule["offer"], "why": rule["why"], "dense_order": m["n_gamma"],
                     "dense_MB": m["n_gamma"] ** 2 * 8 / 2 ** 20}
            if A is not None:
                offer.update(condensation_speedup(A, m["n_gamma"]))
            rec.offers.append(offer)
        if "option" in rule:
            rec.options.update(rule["option"])
            rec.rationale.append(f"{rule['name']}: {rule['why']}")
        if "warn" in rule:
            rec.warnings.append(rule["warn"])
    return rec
