# GRAPHEN-DD

Mixed-dimensional drift-diffusion TCAD for monolayer-graphene and semiconducting-epigraphene transistors.

Electrostatics is solved in the 2D or 3D dielectric volume of the device. Carrier transport is solved on an embedded
transport sheet of one dimension less: a curve in 2D devices, a surface in 3D devices. Both are coupled in one Newton
system.

**Isothermal model.** The lattice and carrier temperature is one global constant set in the deck (`temperature`,
default 300 K, accepted 150-500 K). There is no heat equation and no hot-carrier temperature. Mobility parameters are
300 K values, so results away from 300 K are a small-departure approximation (a warning is printed outside 250-400 K).

## Features

- **Discretisation.**
  - P1 finite elements for Poisson with tensor permittivities (rotated uniaxial layers, curved stacks).
  - Vertex-centred finite volumes with a degenerate Scharfetter-Gummel flux on the sheet (2D/1D and 3D/2D).
- **Carrier statistics.**
  - Dirac cone (clean, puddle-averaged, broadened).
  - Parabolic gapped semiconducting epigraphene (SEG).
  - Tabulated densities of states.
- **Mobility.**
  - Split 2D/3D Matthiessen mobility with an environment probe: LA phonons, remote surface-optical phonons,
    charged-impurity planes.
  - Velocity saturation and a ballistic correction.
- **Generation-recombination.**
  - Interband relaxation (R1) for zero-gap graphene.
  - SRH, radiative and Auger models.
- **Contacts and junctions.**
  - Ideal, lumped, distributed footprint, neutral edge and Schottky contacts.
  - Thermionic / thermionic-field-emission heterojunctions.
- **Charge sheets.**
  - Fixed and polarization charge.
  - Discrete traps and interface-trap distributions.
  - Charge-transfer (TOS) bands.
- **Curved transport sheets.** Conformal layer offsets; the strain hook and the facet mode work through band-edge shifts.
- **Linear algebra.**
  - Direct solvers: SciPy SuperLU and MKL PARDISO.
  - FGMRES with a block preconditioner (AMG on the potential).
  - Static condensation.
  - Matrix diagnostics and a solver advisor.
- **Workflow.**
  - gmsh/OpenCASCADE device templates and meshes with a conformal shell around the sheet.
  - YAML device decks with strict validation.
  - Cached, restartable runner and a command line.
  - Device metrics (I_on/I_off, SS, g_m with de-embedding, C_gg, R_acc, R_C, C_q).
  - VTU/XDMF export for ParaView: single points or whole bias series as `.pvd` collections; `outputs: {vtk: true}`
    in a deck exports automatically after the run.
  - Electrostatics-only mode (`solver.mode: poisson`), including an empty sheet (`statistics: none`).

## Repository layout

| Path | Content |
|---|---|
| `solver/` | Python package `graphen_dd`: mesh model and geometric kernels, physical models, assembly, nonlinear and linear solvers, diagnostics, verification step scripts (`devtools/`), pytest suite. |
| `workflow/` | Python package `graphen_dd_workflow`: geometry templates, meshing, device decks and runner, metrics and export, command line `graphen-dd`; example decks in `workflow/decks/`. |
| `docs/` | Sources of the HTML documentation (`docs/src/*.html`), the builder `build_docs.py` and the schematic generator `schematics.py`. |
| `LIBRARIES.md` | Third-party packages, versions and where they are used. |

Generated content is not versioned:
- `reports/`: verification reports;
- `docs/*.html` and `docs/img/`: built documentation;
- `work/`: run caches.

## Installation

Python 3.11 or newer; the development platform is Windows 11 with CPython 3.13. The packages and versions are listed in
`LIBRARIES.md`.

```
python -m venv .venv
.venv/Scripts/python -m pip install numpy scipy matplotlib numba sympy pyyaml h5py meshio pydantic gmsh pyamg pypardiso threadpoolctl mpi4py pytest pytest-xdist
.venv/Scripts/python -m pip install -e solver -e workflow
```

On Linux use `.venv/bin/python`.
- **pypardiso** (MKL) is optional; without it SuperLU and the iterative path are used.
- **mpi4py** is optional; it is only needed for parallel parameter sweeps.

## Quick start

```
graphen-dd validate workflow/decks/demo_gfet.yaml                      # schema check and derived quantities
graphen-dd run workflow/decks/demo_gfet.yaml --workdir work            # geometry -> mesh -> bias sweep (cached);
                                                                        # progress: -q quiet, -v Newton, -vv linear solves
graphen-dd metrics work/runs/<run>/results.h5                          # metrics.json without re-simulation
graphen-dd export workflow/decks/demo_gfet.yaml --workdir work        # VTU + .pvd series for ParaView (work/fields/)
```

Template decks of the three benchmark devices are in `workflow/decks/`:
- **D1** (`D1_template.yaml`, `D1_cal_meric.yaml`): zero-gap GFET after Meric et al., Nat. Nanotechnol. 3, 654 (2008).
- **D2** (`D2_template.yaml`): TOS/WSe2 modulation-doped GFET after Choi et al., Nat. Electron. 4, 731 (2021).
- **D3** (`D3_template.yaml`): SEG-FET with seamless quasi-free-standing graphene access after Zhao et al., Nature 625, 60
  (2024).

## Tests and verification reports

```
.venv/Scripts/python -m pytest solver/tests -m "core or physics" -n auto     # fast regression suite
.venv/Scripts/python -m pytest workflow/tests -m workflow
.venv/Scripts/python -m graphen_dd.devtools.make_report step07               # verification report of one step (0-13)
.venv/Scripts/python -m graphen_dd_workflow.devtools.make_report step15      # workflow steps (14-17)
```

The solver was built and verified in steps. Every step has:
- regression tests, marked with `stepNN` and a category marker;
- a report script that writes figures, data and an expected-vs-obtained table to `reports/stepNN_<name>/`.

The benchmark steps 19-21 need the benchmark study directory `studies/`. It is not part of the repository, and their
tests are skipped without it.

## Documentation

```
.venv/Scripts/python docs/build_docs.py          # builds docs/*.html; open docs/index.html
```

The pages show figures of the verification reports, which are copied from `reports/` at build time. Generate the
reports first, otherwise the builder lists the missing figures. Equations are rendered by MathJax, loaded from a CDN.

## License

GRAPHEN-DD is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; see [LICENSE](LICENSE).
