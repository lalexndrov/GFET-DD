# MatrixReport planar_gfet

n = 7831, nnz = 55033 (nnz/row min/mean/max = 3/7.03/13), CSR memory 0.66 MB

| block | size | structural sym. | numeric asym. | Z-matrix | same-sign off-diag | row diag. dom. | diag range |
|---|---|---|---|---|---|---|---|
| psi | 7449 | 1.000 | 0.00e+00 | True | 0.000 | 1.000 | 1.00e+00 .. 7.32e+01 |
| phin | 191 | 1.000 | 2.09e-03 | True | 0.000 | 1.000 | 5.43e-02 .. 6.50e-01 |
| phip | 191 | 1.000 | 5.32e-03 | True | 0.000 | 1.000 | 4.17e-03 .. 1.04e-01 |
| all | 7831 | 1.000 | 5.45e-02 | False | 0.017 | 0.952 | - |

Block nnz matrix: [[51225, 571, 571], [571, 571, 191], [571, 191, 571]]

Negative transmissibility edges on Gamma: 0
Bandwidth / profile: natural 3057 / 2524979, rcm 44 / 305144
Row-norm ratio 1.64e+04 (equilibrated 1.17e+00), column-norm ratio 3.00e+02
psi-Gamma coupling strength ||A_PG A_GG^-1 A_GP||_1/||A_PP||_1 = 4.029e-02
Sheet (C_q-like) psi diagonal: min 4.356e+00, median 8.796e+00, max 1.718e+01

| ordering | nnz(L+U) | fill ratio | time [s] | tool |
|---|---|---|---|---|
| natural | 4450702 | 80.87 | 1.360 | SuperLU |
| rcm | 582354 | 10.58 | 0.051 | SuperLU |
| colamd | 409505 | 7.44 | 0.033 | SuperLU |
| mmd_at_plus_a | 357037 | 6.49 | 0.095 | SuperLU |
| pardiso_amd | 359481 | 6.53 | 0.007 | PARDISO phase 11 |
| pardiso_metis | 386451 | 7.02 | 0.034 | PARDISO phase 11 |

kappa_1 estimate: 2.032e+08
psi block, symmetric part: lambda_min 1.638e-02, lambda_max 1.410e+02, SPD True

# MatrixReport curved_gfet

n = 7831, nnz = 55033 (nnz/row min/mean/max = 3/7.03/13), CSR memory 0.66 MB

| block | size | structural sym. | numeric asym. | Z-matrix | same-sign off-diag | row diag. dom. | diag range |
|---|---|---|---|---|---|---|---|
| psi | 7449 | 1.000 | 1.32e-17 | False | 0.053 | 0.892 | 1.00e+00 .. 8.04e+01 |
| phin | 191 | 1.000 | 2.18e-03 | True | 0.000 | 1.000 | 5.43e-02 .. 7.01e-01 |
| phip | 191 | 1.000 | 5.30e-03 | True | 0.000 | 1.000 | 3.87e-03 .. 1.04e-01 |
| all | 7831 | 1.000 | 5.61e-02 | False | 0.064 | 0.846 | - |

Block nnz matrix: [[51225, 571, 571], [571, 571, 191], [571, 191, 571]]

Negative transmissibility edges on Gamma: 0
Bandwidth / profile: natural 3057 / 2524979, rcm 44 / 305144
Row-norm ratio 1.93e+04 (equilibrated 1.17e+00), column-norm ratio 3.37e+02
psi-Gamma coupling strength ||A_PG A_GG^-1 A_GP||_1/||A_PP||_1 = 3.800e-02
Sheet (C_q-like) psi diagonal: min 4.357e+00, median 8.794e+00, max 1.930e+01

| ordering | nnz(L+U) | fill ratio | time [s] | tool |
|---|---|---|---|---|
| natural | 4453884 | 80.93 | 1.122 | SuperLU |
| rcm | 582421 | 10.58 | 0.046 | SuperLU |
| colamd | 417053 | 7.58 | 0.043 | SuperLU |
| mmd_at_plus_a | 363751 | 6.61 | 0.074 | SuperLU |
| pardiso_amd | 359481 | 6.53 | 0.009 | PARDISO phase 11 |
| pardiso_metis | 386451 | 7.02 | 0.030 | PARDISO phase 11 |

kappa_1 estimate: 2.202e+08
psi block, symmetric part: lambda_min 1.639e-02, lambda_max 1.495e+02, SPD True

# MatrixReport qfsg_seg_tfe

n = 10027, nnz = 70597 (nnz/row min/mean/max = 3/7.04/17), CSR memory 0.85 MB

| block | size | structural sym. | numeric asym. | Z-matrix | same-sign off-diag | row diag. dom. | diag range |
|---|---|---|---|---|---|---|---|
| psi | 9485 | 1.000 | 0.00e+00 | True | 0.000 | 1.000 | 1.00e+00 .. 6.12e+02 |
| phin | 271 | 1.000 | 2.73e-06 | True | 0.000 | 1.000 | 1.57e-08 .. 1.00e+00 |
| phip | 271 | 1.000 | 5.45e-04 | True | 0.000 | 0.568 | 3.67e-02 .. 3.60e+01 |
| all | 10027 | 1.000 | 2.22e-02 | False | 0.017 | 0.947 | - |

Block nnz matrix: [[65173, 815, 815], [815, 811, 271], [815, 271, 811]]

Negative transmissibility edges on Gamma: 0
Bandwidth / profile: natural 3257 / 4196141, rcm 55 / 371806
Row-norm ratio 3.88e+10 (equilibrated 1.22e+00), column-norm ratio 2.62e+10
psi-Gamma coupling strength ||A_PG A_GG^-1 A_GP||_1/||A_PP||_1 = 1.941e-01
Sheet (C_q-like) psi diagonal: min 6.983e-02, median 8.496e+00, max 3.327e+01

| ordering | nnz(L+U) | fill ratio | time [s] | tool |
|---|---|---|---|---|
| natural | 7083924 | 100.34 | 2.534 | SuperLU |
| rcm | 678835 | 9.62 | 0.058 | SuperLU |
| colamd | 515936 | 7.31 | 0.041 | SuperLU |
| mmd_at_plus_a | 498999 | 7.07 | 0.078 | SuperLU |
| pardiso_amd | 482411 | 6.83 | 0.017 | PARDISO phase 11 |
| pardiso_metis | 496727 | 7.04 | 0.035 | PARDISO phase 11 |

kappa_1 estimate: 4.898e+13
psi block, symmetric part: lambda_min 2.734e-02, lambda_max 1.222e+03, SPD True
