# Constants table (TDD Appendix A, recomputed)

Tolerance = half a unit of the last digit quoted in the TDD (relative).

| Quantity | Expected (TDD) | Computed | Unit | Rel. error | Rel. tol | Result | Source |
|---|---|---|---|---|---|---|---|
| k_B T | 25.85 | 25.852 | meV | 7.74e-05 | 0.00019 | PASS | Appendix A |
| U_T | 25.85 | 25.852 | mV | 7.74e-05 | 0.00019 | PASS | Appendix A |
| hbar v_F (v_F = 1e6 m/s) | 6.582e-8 | 6.58212e-08 | eV cm | 1.82e-05 | 7.6e-05 | PASS | Appendix A |
| N_g = (2/pi)(kT/hbar v_F)^2 | 9.82e10 | 9.82057e+10 | cm^-2 | 5.85e-05 | 0.00051 | PASS | Appendix A |
| n_i graphene (clean) = N_g pi^2/12 | 8.08e10 | 8.0771e+10 | cm^-2 | 3.59e-04 | 0.00062 | PASS | Appendix A |
| C_q,min (clean, 300 K) | 0.844 | 0.84374 | uF/cm^2 | 3.08e-04 | 0.00059 | PASS | Appendix A |
| E_F(T=0) at n = 5e11 cm^-2 | 82 | 82.4946 | meV | 6.03e-03 | 0.0061 | PASS | Appendix A |
| C_q(T=0) at n = 5e11 cm^-2 | 1.94 | 1.94216 | uF/cm^2 | 1.11e-03 | 0.0026 | PASS | Appendix A |
| E_F(T=0) at n = 1e12 cm^-2 | 117 | 116.665 | meV | 2.86e-03 | 0.0043 | PASS | Appendix A |
| C_q(T=0) at n = 1e12 cm^-2 | 2.75 | 2.74663 | uF/cm^2 | 1.23e-03 | 0.0018 | PASS | Appendix A |
| E_F(T=0) at n = 5e12 cm^-2 | 261 | 260.871 | meV | 4.94e-04 | 0.0019 | PASS | Appendix A |
| C_q(T=0) at n = 5e12 cm^-2 | 6.14 | 6.14164 | uF/cm^2 | 2.68e-04 | 0.00081 | PASS | Appendix A |
| E_F(T=0) at n = 1e13 cm^-2 | 369 | 368.927 | meV | 1.97e-04 | 0.0014 | PASS | Appendix A |
| C_q(T=0) at n = 1e13 cm^-2 | 8.69 | 8.6856 | uF/cm^2 | 5.07e-04 | 0.00058 | PASS | Appendix A |
| C_ox(EOT = 4.3 nm) | 803 | 803.054 | nF/cm^2 | 6.76e-05 | 0.00062 | PASS | Appendix A |
| charge at 1 V overdrive, C_ox * 1 V / e | 5.0e12 | 5.01227e+12 | cm^-2 | 2.45e-03 | 0.01 | PASS | Appendix A |
| EOT(15 nm HfO2, eps 16) | 3.66 | 3.65625 | nm | 1.02e-03 | 0.0014 | PASS | Appendix A |
| C(15 nm HfO2, eps 16) | 944 | 944.447 | nF/cm^2 | 4.73e-04 | 0.00053 | PASS | Appendix A |
| EOT for Meric C_e = 762 nF/cm^2 | 4.53 | 4.53167 | nm | 3.69e-04 | 0.0011 | PASS | Appendix A |
| HfO2 thickness for EOT 4.3 nm (D1) | 17.64 | 17.641 | nm | 5.81e-05 | 0.00028 | PASS | TDD 3.11 |
| HfO2 over 2 nm WSe2 for EOT 4.3 nm (D2) | 9.22 | 9.21997 | nm | 2.93e-06 | 0.00054 | PASS | TDD 3.11 |
| C_back (300 nm SiO2) | 11.5 | 11.5104 | nF/cm^2 | 9.08e-04 | 0.0043 | PASS | Appendix A |
| C_back (285 nm SiO2) | 12.1 | 12.1163 | nF/cm^2 | 1.34e-03 | 0.0041 | PASS | Appendix A |
| C_back (300 nm SiC, eps 9.7) | 28.6 | 28.6285 | nF/cm^2 | 9.98e-04 | 0.0017 | PASS | Appendix A |
| SEG DOS (m* = 0.25 m0, g_v = 1) | 1.04e14 | 1.04433e+14 | eV^-1 cm^-2 | 4.16e-03 | 0.0048 | PASS | Appendix A |
| SEG N_c = N_v | 2.7e12 | 2.6998e+12 | cm^-2 | 7.46e-05 | 0.019 | PASS | Appendix A |
| SEG n_i (E_g = 0.6 eV) | 2.5e7 | 2.4635e+07 | cm^-2 | 1.46e-02 | 0.02 | PASS | Appendix A |
| ideal SS = ln10 kT/e | 59.5 | 59.5264 | mV/dec | 4.44e-04 | 0.00084 | PASS | Appendix A |
| D1 access R_sh (n0 = 5e11, mu = 1200) | 10.4 | 10.4025 | kohm/sq | 2.42e-04 | 0.0048 | PASS | Appendix A |
| D2 access R_sh (p = 1e13, mu = 17000) | 36.7 | 36.7148 | ohm/sq | 4.02e-04 | 0.0014 | PASS | Appendix A |
| QFSG access R_sh (p = 5e12, mu = 3000) | 416 | 416.101 | ohm/sq | 2.42e-04 | 0.0012 | PASS | Appendix A |
| D2 Delta E_F at p = 1e13 | 0.369 | 0.368927 | eV | 1.97e-04 | 0.0014 | PASS | Appendix A |
| D2 drop across 2 nm WSe2 (eps 3.8) at p = 1e13 | 0.95 | 0.952375 | V | 2.50e-03 | 0.0053 | PASS | Appendix A |
