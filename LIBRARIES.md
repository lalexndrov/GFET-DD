# GRAPHEN-DD - required libraries and versions (living list)

Collected step by step during implementation. "Installed" = version verified in the project virtual environment
`graphen-dd/.venv` (Windows 11, CPython 3.13.5). Formal requirement files (`requirements*.txt`, `pyproject` dependency
lists) are produced at the end of the project from this list.

## Installed and in use

| Package | Installed version | Needed by | First step | Purpose |
|---|---|---|---|---|
| Python (CPython) | 3.13.5 | all | 0 | runtime (3.11+ required) |
| numpy | 2.5.5 | solver | 0 | arrays, vectorised kernels |
| scipy | 1.18.1 | solver | 1 | sparse matrices (CSR), SuperLU, quadrature, special functions, `cKDTree` (orientation field) |
| matplotlib | 3.11.2 | solver (devtools), workflow | 0 | verification figures |
| numba | 0.68.1 (llvmlite 0.50.0) | solver | 2 | JIT edge/vertex kernels (`@njit(parallel=True, cache=True)`) |
| mpmath | 1.3.0 (installed with sympy) | solver (verification) | 2 | 50-digit references for the Bernoulli function |
| sympy | 1.14.0 | solver (build time) | 7 | generated derivative code (`physics/codegen/generate_mobility.py`); not needed at run time |
| PyYAML | 6.0.3 | solver (materials.yaml), workflow (decks) | 4 | material database (`physics/materials.yaml`) and decks |
| mpi4py | 4.1.2 | solver (optional), workflow, studies | 0 | MPI parallelism of independent tasks (sweeps), later PETSc |
| pytest | 9.2.0 | solver (tests) | 0 | regression suite (`-m "core or physics"`) |
| pytest-xdist | 3.8.0 | solver (tests) | 0 | parallel test execution (`-n auto`) |
| impi-rt | 2021.19.1 (Intel MPI Library 2021.19.0 for Windows) | runtime for mpi4py | 0 | MPI runtime + `mpiexec.exe` (in `.venv/Library/bin`), installed from PyPI |
| pypardiso | 0.4.7 | solver (M7) | 12 | MKL PARDISO direct solver (phases 11/22/33 driven directly: symbolic reuse, AMD/METIS orderings, fill statistics) |
| mkl | 2026.2.1 (with intel-openmp 2026.2.0, tbb 2023.2.0, intel-cmplr-lib-ur 2026.2.0, tcmlib 1.6.0, umf 1.2.0) | dependency of pypardiso | 12 | `mkl_rt` runtime (in `.venv/Library/bin`) |
| pyamg | 5.4.1 | solver (M7) | 12 | Ruge-Stuben / smoothed-aggregation AMG for the psi block of the FGMRES fieldsplit preconditioner |
| threadpoolctl | 3.8.0 | solver (M7) | 12 | limits OpenBLAS threads around small dense LAPACK calls (static condensation; A-1202) |
| gmsh | 4.15.2 (Python API with the bundled gmsh/OpenCASCADE library) | workflow (M1, M2) | 14 | OpenCASCADE geometry of the device templates (splines through exact offset points, fragment, extrusion, .brep export); meshing from step 15 |
| meshio | 5.3.5 (with rich 15.0.0, markdown-it-py 4.3.0, mdurl 0.1.2) | workflow (M2), later solver I/O | 15 | XDMF mesh files of contract C-3 (mesh.xdmf, facets.xdmf) and their reader |
| h5py | 3.16.0 | workflow (meshio XDMF heavy data, results.h5) | 15 | HDF5 storage of the XDMF mesh data and of the run results (C-7) |
| pydantic | 2.14.4 (pydantic-core 2.50.5, annotated-types 0.8.0, typing-extensions 4.16.0, typing-inspection 0.4.5) | workflow (M10) | 16 | deck schema C-1: strict validation, unit-aware fields, JSON schema |

## Planned (not yet installed)

| Package | Needed by | Step | Purpose | Notes for this platform (Windows) |
|---|---|---|---|---|
| VTK / ParaView | workflow (M9) | 17 | visualisation of exported fields | optional |

## Not used (decisions)

| Package | Reason |
|---|---|
| petsc / petsc4py | owner decision before step 12 (DEV-008): no native Windows wheels; replaced by PARDISO + in-house FGMRES fieldsplit with pyamg |
| scikit-umfpack | no Windows wheels for CPython 3.13 (needs a SuiteSparse build); SuperLU / PARDISO cover the direct path |
| pymetis | wheel build fails on Windows / CPython 3.13; the METIS ordering comes from PARDISO (iparm 2 = 2) |
| TetGen, MMG (executables) | owner decision before step 15 (DEV-009): gmsh only (transfinite conformal shell, Frontal-Delaunay remainder, extrusion for 3D, regeneration-based adaptivity); no pip packages for Windows |
