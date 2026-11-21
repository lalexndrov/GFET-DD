# Solver timings (development machine: 4 cores / 8 threads, Windows 11)

## One solve on the saved Jacobians (setup + solve, s; relative difference to SuperLU + 2 refinement steps; iterations)

| backend | planar_gfet | curved_gfet | qfsg_seg_tfe |
|---|---|---|---|
| superlu_plain | 0.037 s, 4.8e-11, 1 it | 0.027 s, 1.6e-11, 1 it | 0.049 s, 4.2e-06, 1 it |
| pardiso_amd | 0.194 s, 2.0e-15, 1 it | 0.017 s, 1.2e-15, 1 it | 0.023 s, 1.9e-14, 1 it |
| pardiso_metis | 0.051 s, 3.5e-15, 1 it | 0.039 s, 2.4e-15, 1 it | 0.058 s, 3.5e-14, 1 it |
| fieldsplit_gs | 0.144 s, 9.3e-13, 12 it | 0.052 s, 9.2e-13, 16 it | 0.100 s, 2.8e-13, 16 it |
| fieldsplit_schur | 0.055 s, 9.3e-13, 12 it | 0.052 s, 9.2e-13, 16 it | 0.099 s, 2.3e-13, 16 it |
| condensed_psi | 0.841 s, 2.1e-15, 1 it | 0.836 s, 1.5e-15, 1 it | 1.307 s, 1.8e-14, 1 it |
| condensed_full | 0.807 s, 5.8e-15, 1 it | 0.787 s, 1.6e-15, 1 it | 1.366 s, 1.1e-13, 1 it |
| pardiso+refinement | 0.056 s, 3.5e-15, 1 it | 0.059 s, 2.4e-15, 1 it | 0.059 s, 3.5e-14, 1 it |

## Bias sweep V_G = 0 ... 1 V (11 points, planar GFET N = 7831)

| solver / policy | time [s] | analyses | factorisations | AMG builds | max state diff |
|---|---|---|---|---|---|
| superlu (reference) | 2.70 | - | 41 | - | 0 |
| pardiso_pattern | 2.11 | 1 | 41 | - | 1.4e-13 |
| pardiso_none | 3.37 | 41 | 41 | - | 9.2e-14 |
| pardiso_refinement | 2.80 | 1 | 11 | - | 1.1e-13 |
| fieldsplit_preconditioner | 4.06 | - | 41 | 2 | 1.2e-13 |
| fieldsplit_rebuild | 3.85 | - | 41 | 41 | 1.2e-13 |
| condensed | 2.66 | - | 41 | - | 1.1e-13 |

## Per-Newton-iteration cost: PARDISO (pattern reuse) vs. static condensation

| N | N_Gamma | PARDISO [ms] | condensed [ms] | speed-up | one-off bulk work [s] |
|---|---|---|---|---|---|
| 7831 | 191 | 19.7 | 14.2 | 1.39 | 0.83 |
| 38556 | 476 | 86.8 | 52.4 | 1.66 | 7.99 |
| 89964 | 476 | 255.7 | 83.3 | 3.07 | 21.81 |
| 293859 | 951 | 1149.8 | 397.4 | 2.89 | 208.17 |

## FGMRES iterations (tol 1e-10) vs. h_x

| h_x [nm] | N | RS + GS | RS + Schur | SA + GS | SA + Schur |
|---|---|---|---|---|---|
| 5.0 | 7831 | 10 | 10 | 27 | 23 |
| 2.5 | 15621 | 11 | 11 | 54 | 46 |
| 1.25 | 31201 | 12 | 12 | 109 | 93 |
