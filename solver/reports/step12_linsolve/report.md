# Step 12 - Linear-solver service, static condensation, diagnostics

**Status:** PASS (15/15 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Windows-native linear-solver service behind one interface (SuperLU, MKL PARDISO with symbolic reuse, FGMRES with a psi | Gamma fieldsplit preconditioner on pyamg, static condensation onto Gamma, factorisation reuse with Krylov refinement), matrix fingerprints, fill-in per ordering, solver advisor with data-driven rules, dumps for out-of-process solvers.  PETSc is not used (DEV-008).

## Inputs

| Parameter | Value |
|---|---|
| samples | planar GFET (graphene S1p, R1 1 ps, EOT 4.3 nm, V_G 0.5 -> 0.6 V, V_DS 0.1 V); curved GFET (A = 40 nm, step 11); QFSG/SEG/QFSG TFE switch (step 10, V_G -0.6, V_D -0.3 V) |
| libraries | scipy 1.18 (SuperLU, LAPACK/OpenBLAS), pypardiso 0.4.7 + MKL 2026.2, pyamg 5.4.1, threadpoolctl 3.8 |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| all backends agree with the refined SuperLU solution on the saved Jacobians (3 samples, 7 backends): ||x - x_ref||/||x_ref|| (Krylov tolerance 1e-13; reference SuperLU + 2 refinement steps; plain SuperLU differs by 4.8e-11, 1.6e-11, 4.2e-06 (QFSG/SEG TFE: kappa_1 ~ 5e13)) | 0 | 9.2583e-13 | <= 1e-10 |  | PASS |
| PARDISO ReusePolicy.PATTERN: one symbolic analysis for the whole sweep (41 numeric factorisations; NONE: 41 analyses) | 1 | 1 | abs 0 |  | PASS |
| ReusePolicy.FACTORIZATION_WITH_REFINEMENT: numeric factorisations (of 41 Newton setups) <= 3/4 (60 solves by FGMRES on the previous LU; analyses 1) | 41 | 11 | <= 30.75 |  | PASS |
| ReusePolicy.PRECONDITIONER: AMG hierarchy builds (of 41 setups) <= 1/4 | 41 | 2 | <= 10.25 |  | PASS |
| all reuse policies reproduce the SuperLU sweep (max |u - u_ref|, scaled) | 0 | 1.3500e-13 | <= 1e-09 |  | PASS |
| condensed vs. full Newton over the sweep: states identical (currents: 1.3e-15 relative; 1 bulk factorisation) | 0 | 1.0658e-13 | <= 1e-10 |  | PASS |
| MatrixReport: M-matrix / Z-matrix / symmetry detection on synthetic matrices (Laplacian, positive off-diagonal, upwind and central convection) | true | true | - |  | PASS |
| MatrixReport spectrum of the 1D Laplacian (lambda_min, analytic 2 - 2 cos(pi/51)) | 0.00379334 | 0.00379334 | rel 1e-10 |  | PASS |
| advisor on the 2D samples: direct PARDISO with pattern reuse, static condensation offered (planar_gfet: ordering amd, condensation x1.69; curved_gfet: ordering amd, condensation x1.28; qfsg_seg_tfe: ordering amd, condensation x1.55) | true | true | - |  | PASS |
| psi block SPD and Gamma blocks Z-matrices (planar GFET) | true | true | - |  | PASS |
| curved GFET: positive psi off-diagonals detected and reported by the advisor (0.053 of the psi off-diagonals (sheared cells of the mapped mesh)) | true | true | - |  | PASS |
| MatrixInspector fingerprints the first Jacobian of a sweep (hook on_linear_solve_start) | 1 | 1 | abs 0 |  | PASS |
| dump round trip (npz and MatrixMarket, 17 digits): max |difference| | 0 | 0 | <= 0 |  | PASS |
| external solve (separate Python process on the MatrixMarket dump) vs. in-process SuperLU | 0 | 0 | <= 1e-12 |  | PASS |
| FGMRES + fieldsplit (Ruge-Stuben AMG, block Gauss-Seidel): iterations bounded under h -> h/4 (iterations 10 / 11 / 12 for h_x = 5 / 2.5 / 1.25 nm; smoothed aggregation: 27 / 54 / 109) | 15 | 12 | <= 15 |  | PASS |

## Figures

![spy_rcm_amd.png](spy_rcm_amd.png)

*spy_rcm_amd.png* - Planar GFET Jacobian (N = 7831): natural field-blocked ordering with the psi | phi_n | phi_p blocks, reverse Cuthill-McKee and approximate minimum degree on A^T + A.

![fillin_vs_ordering.png](fillin_vs_ordering.png)

*fillin_vs_ordering.png* - Fill-in of the LU factors per ordering (SuperLU numeric, PARDISO symbolic phase 11) for the three samples.

![C_matrix_image.png](C_matrix_image.png)

*C_matrix_image.png* - Dirichlet-to-Neumann (capacitance) matrix of the bulk on Gamma (electrodes grounded): planar vs. curved GFET; row sums per dual length = local coupling to all electrodes (gate region shaded).

## Data files

- `backend_comparison.json` - relative differences, residuals, iterations and times
- `reuse_policies.json` - bias sweep V_G = 0 ... 1 V (11 points) with every reuse policy
- `condensation_cost.json` - per-Newton-iteration cost, PARDISO full vs. condensed
- `fingerprint_example.json` - MatrixReport of the planar GFET Jacobian
- `fingerprint_example.md` - MatrixReports of the three samples
- `advisor_recommendations.json` - SolverAdvisor output for the three samples
- `fgmres_vs_h.json` - FGMRES iterations (tol 1e-10)
- `solver_timings.md` - timings of backends, reuse policies, condensation, FGMRES

## Notes

- Condensation speed-up per Newton iteration vs. PARDISO with pattern reuse: 1.39x (N = 7831, N_Gamma = 191), 1.66x (N = 38556, N_Gamma = 476), 3.07x (N = 89964, N_Gamma = 476), 2.89x (N = 293859, N_Gamma = 951); TDD 5.12.6 expected 10-100x (DEV-008: PARDISO pattern reuse makes the full sparse system cheap).

## Assumptions introduced in this step

- A-1201: the psi-block AMG of the fieldsplit preconditioner is classical Ruge-Stuben (pyamg); smoothed aggregation needs 27 -> 109 FGMRES iterations for h_x = 5 -> 1.25 nm on the graded 2D meshes, Ruge-Stuben 10 -> 12 (close to BoomerAMG named by the TDD).
- A-1202: threading: KMP_BLOCKTIME = 0 is set before MKL is loaded and dense LAPACK calls of order < 1000 run with one BLAS thread (threadpoolctl); otherwise the idle MKL OpenMP threads and OpenBLAS's one-thread-per-logical-CPU pool oversubscribe the cores (dense LU 476 x 476: 5 ms vs. 40-200 ms).
- A-1203: the condensation set S contains Gamma and the vertices of dynamic (occupancy) charge sheets; the bulk rows are linear, so after the first exact Newton step the first bulk solve is skipped when ||b_B|| <= 1e-15 ||b||.
- A-1204: advisor rules are Python expressions in a project YAML file evaluated without builtins (not for untrusted rule files).

## Known limitations

- No PETSc (owner decision, DEV-008): no distributed-memory solves, no MUMPS/hypre/PCFIELDSPLIT, no PETSc binary dumps; UMFPACK/KLU and pymetis have no Windows wheels for CPython 3.13 (METIS ordering via PARDISO).
- Static condensation is exact but only ~1-2x faster than PARDISO with pattern reuse in 2D (TDD 5.12.6 assumed 10-100x); its main value is the DtN/capacitance matrix and bulk-heavy meshes.
- MPI ranks each start MKL/OpenBLAS thread pools; set MKL_NUM_THREADS / OPENBLAS_NUM_THREADS per rank for parallel sweeps.

## Tests exercising this component

- `tests/unit/test_linsolve.py`

Run: `python -m pytest -m step12`

## Regenerate

```
python -m graphen_dd.devtools.make_report step12
```

## Provenance

```json
{
  "graphen_dd": "0.0.1",
  "git": {
    "sha": "52a3e7c0f8ad",
    "dirty": "yes"
  },
  "python": "3.13.5",
  "platform": "Windows-11-10.0.26300-SP0",
  "packages": {
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "matplotlib": "3.11.2",
    "numba": "0.68.1",
    "sympy": "1.14.0",
    "pyyaml": "6.0.3",
    "mpi4py": "4.1.2",
    "h5py": "not installed",
    "meshio": "not installed",
    "pydantic": "not installed"
  },
  "mpi": {
    "library": "Intel(R) MPI Library 2021.19.0 for Windows* OS",
    "ranks": 4
  },
  "timestamp_utc": "2026-11-21 16:23:53"
}
```
