# GRAPHEN-DD workflow

Periphery modules built on top of the solver (steps 14-18):
M1 geometry templates (gmsh-OCC), M2 meshing (gmsh, conformal shell), M9 metrics,
M10 deck schema, runner, caching, provenance and CLI, optional process-simulator adapter.

Package `graphen_dd_workflow` (reports record a content hash of its sources next to the repository git SHA).
Install next to the solver: `pip install -e solver -e workflow`.

| Step | Module | Status |
|---|---|---|
| 14 | `geometry/` - M1: templates D1 / D1-CAL / D2 / D3, EOT stacks, curvature profiles and validity, gmsh-OCC builder (2D, 3D extrusion), C-2 `geometry.json` + `.brep` + Gamma samples | done (`../reports/step14_geometry/`) |
| 15 | `meshing/` - M2: gmsh driver (exact Gamma nodes, transfinite conformal shell, graded remainder), 3D extrusion, C-3 files (XDMF + tags.json), MR-1 ... MR-10 checks, re-run of steps 3-13 on gmsh meshes, adaptivity (gmsh only, DEV-009) | done (`../reports/step15_mesh/`) |
| 16 | `deck.py`, `build.py`, `runner.py`, `provenance.py`, `cli.py` - M10: pydantic deck schema (C-1), physics binding, cached / restartable runner with results.h5, provenance, `graphen-dd` CLI; decks in `decks/` | done (`../reports/step16_runner/`) |
| 17 | `post/` - M9: table metrics (window I_on/I_off, SS, g_m + de-embedding, C_gg, Richardson) with a YAML definition file, solution-based R_acc / R_C / virtual probe / C_q, VTU / XDMF export; `graphen-dd metrics`, `graphen-dd export` | done (`../reports/step17_metrics/`) |
| 18 | process-simulator adapter (optional) | skipped (owner decision) |

Regenerate a report: `cd workflow && ../.venv/Scripts/python -m graphen_dd_workflow.devtools.make_report step14`
Tests: `cd workflow && ../.venv/Scripts/python -m pytest -m step14`
Golden geometry files: `python -m graphen_dd_workflow.devtools.geometry_cases --update-golden`
Assumptions of the workflow phase: `ASSUMPTIONS.md`.

Command line: `graphen-dd validate|schema|mesh|run|inspect-matrix|metrics|export <...>` (see `graphen_dd_workflow/cli.py`).
Extensions after the benchmarks:
- electrostatics mode `solver.mode: poisson` and the empty sheet `statistics: none` (A-2201, A-2202);
- field export from the run, `outputs: {vtk: true}` or `run --export`, into `<workdir>/fields/` with `.pvd` series;
- `graphen-dd export deck.yaml`, which finds the run from its deck.
