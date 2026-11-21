# Solver timings (development machine: 4 cores / 8 threads, Windows 11)

## One solve on the saved Jacobians (setup + solve, s; relative difference to SuperLU + 2 refinement steps; iterations)

| backend | planar_gfet | curved_gfet | qfsg_seg_tfe |
|---|---|---|---|
| superlu_plain | 0.018 s, 4.8e-11, 1 it | 0.019 s, 1.6e-11, 1 it | 0.025 s, 4.2e-06, 1 it |
| pardiso_amd | 0.129 s, 2.0e-15, 1 it | 0.013 s, 1.2e-15, 1 it | 0.018 s, 1.9e-14, 1 it |
| pardiso_metis | 0.035 s, 3.5e-15, 1 it | 0.028 s, 2.4e-15, 1 it | 0.033 s, 3.5e-14, 1 it |
| fieldsplit_gs | 0.095 s, 9.3e-13, 12 it | 0.035 s, 9.2e-13, 16 it | 0.071 s, 2.8e-13, 16 it |
| fieldsplit_schur | 0.028 s, 9.3e-13, 12 it | 0.035 s, 9.2e-13, 16 it | 0.067 s, 2.3e-13, 16 it |
| condensed_psi | 0.490 s, 2.1e-15, 1 it | 0.429 s, 1.5e-15, 1 it | 0.756 s, 1.8e-14, 1 it |
| condensed_full | 0.433 s, 5.8e-15, 1 it | 0.427 s, 1.6e-15, 1 it | 0.778 s, 1.1e-13, 1 it |
| pardiso+refinement | 0.029 s, 3.5e-15, 1 it | 0.030 s, 2.4e-15, 1 it | 0.037 s, 3.5e-14, 1 it |

## Bias sweep V_G = 0 ... 1 V (11 points, planar GFET N = 7831)

| solver / policy | time [s] | analyses | factorisations | AMG builds | max state diff |
|---|---|---|---|---|---|
| superlu (reference) | 1.54 | - | 41 | - | 0 |
| pardiso_pattern | 1.14 | 1 | 41 | - | 1.4e-13 |
| pardiso_none | 1.93 | 41 | 41 | - | 9.2e-14 |
| pardiso_refinement | 1.52 | 1 | 11 | - | 1.1e-13 |
| fieldsplit_preconditioner | 2.22 | - | 41 | 2 | 1.2e-13 |
| fieldsplit_rebuild | 2.39 | - | 41 | 41 | 1.2e-13 |
| condensed | 1.51 | - | 41 | - | 1.1e-13 |

## Per-Newton-iteration cost: PARDISO (pattern reuse) vs. static condensation

| N | N_Gamma | PARDISO [ms] | condensed [ms] | speed-up | one-off bulk work [s] |
|---|---|---|---|---|---|
| 7831 | 191 | 9.9 | 7.3 | 1.37 | 0.42 |
| 38556 | 476 | 59.3 | 33.4 | 1.77 | 5.13 |
| 89964 | 476 | 147.4 | 51.7 | 2.85 | 12.24 |
| 293859 | 951 | 544.8 | 205.0 | 2.66 | 82.79 |

## FGMRES iterations (tol 1e-10) vs. h_x

| h_x [nm] | N | RS + GS | RS + Schur | SA + GS | SA + Schur |
|---|---|---|---|---|---|
| 5.0 | 7831 | 10 | 10 | 27 | 23 |
| 2.5 | 15621 | 11 | 11 | 54 | 46 |
| 1.25 | 31201 | 12 | 12 | 109 | 93 |
