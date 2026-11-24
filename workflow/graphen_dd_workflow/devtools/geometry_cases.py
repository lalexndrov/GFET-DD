"""Geometry cases of step 14 (shared by the report, the tests and the golden files).

    python -m graphen_dd_workflow.devtools.geometry_cases --update-golden     # rewrite tests/golden/geometry/*.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from graphen_dd_workflow.geometry import checks as C
from graphen_dd_workflow.geometry.export import comparable, compare, write_geometry
from graphen_dd_workflow.geometry.occ import GeometryBuilder, gmsh_session
from graphen_dd_workflow.geometry.template import preset, with_bend

GOLDEN_DIR = Path(__file__).resolve().parents[2] / "tests" / "golden" / "geometry"


def case_template(name: str):
    return {
        "D1": lambda: preset("D1"),
        "D1-CAL": lambda: preset("D1-CAL"),
        "D2": lambda: preset("D2"),
        "D3": lambda: preset("D3"),
        "D1_A40": lambda: with_bend(preset("D1"), 40.0),
        "D2_A20": lambda: with_bend(preset("D2"), 20.0),
        "D3_A10": lambda: with_bend(preset("D3"), 10.0),
        "D3_A20_facet": lambda: with_bend(preset("D3", curvature_mode="facet"), 20.0),
        "D2_TOS_overlap20": lambda: preset("D2", tos_gate_overlap=20.0),
        "D1_arc": lambda: with_bend(preset("D1"), 0.0, profile="arc", R=120.0, theta0_deg=25.0, n_hills=2),
        "D1_step": lambda: with_bend(preset("D1"), 0.0, profile="step", h=15.0, R=60.0, center="gate_start"),
    }[name]()


CASES_2D = ("D1", "D1-CAL", "D2", "D3", "D1_A40", "D2_A20", "D3_A10", "D3_A20_facet", "D2_TOS_overlap20", "D1_arc",
            "D1_step")
CASES_3D = ("D1", "D2", "D3", "D1_A40", "D2_A20")
GOLDEN = tuple((c, 2) for c in ("D1", "D1-CAL", "D2", "D3", "D1_A40")) + (("D1", 3), ("D2_A20", 3))


def build_and_check(name: str, dim: int, out_dir: Path, figure=None) -> dict:
    """Build one case, write its C-2 files and run all checks; ``figure(gmsh, model)`` is called while the model is
    alive (2D only)."""
    import gmsh

    tpl = case_template(name)
    with gmsh_session():
        t0 = time.perf_counter()
        model = GeometryBuilder(tpl, dim).build()
        t_build = time.perf_counter() - t0
        paths = write_geometry(gmsh, model, out_dir)
        rec = json.loads(paths["json"].read_text(encoding="utf-8"))
        res = {"case": name, "dim": dim, "t_build_s": t_build, "record": rec, "paths": paths,
               "areas": C.area_errors(model, gmsh), "repr": C.representation_errors(gmsh, model),
               "segments": C.segment_lengths(model), "conformity": C.conformity(model),
               "roundtrip": C.brep_roundtrip(gmsh, model, paths["brep"], rec)}
        if dim == 3:
            res["volumes"] = C.volume_errors(model)
            res["sections"] = C.cross_sections(gmsh, model, paths["brep"])
            res["face_repr"] = C.face_representation_errors(gmsh, model)
        if figure is not None and dim == 2:
            res["figure"] = figure(gmsh, model)
        res["model"] = model
    return res


def golden_path(name: str, dim: int) -> Path:
    return GOLDEN_DIR / f"{name}_{dim}d.json"


def golden_diffs(rec: dict, name: str, dim: int) -> list[str] | None:
    p = golden_path(name, dim)
    if not p.exists():
        return None
    return compare(comparable(json.loads(p.read_text(encoding="utf-8"))), comparable(rec))


def update_golden(tmp: Path) -> None:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for name, dim in GOLDEN:
        r = build_and_check(name, dim, tmp / f"{name}_{dim}d")
        golden_path(name, dim).write_bytes((json.dumps(comparable(r["record"]), indent=1) + "\n").encode("utf-8"))
        print("golden:", golden_path(name, dim).name)


if __name__ == "__main__":
    import tempfile

    ap = argparse.ArgumentParser()
    ap.add_argument("--update-golden", action="store_true")
    a = ap.parse_args()
    if a.update_golden:
        with tempfile.TemporaryDirectory() as d:
            update_golden(Path(d))
