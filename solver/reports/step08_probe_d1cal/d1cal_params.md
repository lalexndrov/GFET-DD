# D1-CAL parameter set

| Parameter | Value |
|---|---|
| L_g_nm | 1000.0 |
| L_acc_nm | 1000.0 |
| W_m | 2.1e-06 |
| t_sub_nm | 285.0 |
| t_ox_nm | 15.0 |
| C_e_nF_cm2 | 762.0 |
| t_air_nm | 60.0 |
| V_back | -40.0 |
| V0_top | 1.45 |
| V0_back | 2.7 |
| n0_cm2 | 500000000000.0 |
| mu_ch_cm2 | 550.0 |
| R_s_ohm | 780.4 |
| R_CW_ohm_um | 500.0 |
| vsat_prefactor | 0.2634 |
| omega_rule | weighted |
| alpha | 0.55 |
| beta | 1.0 |
| tau_r_s | 1e-12 |
| dV0 | 0.1958 |
| h_x_nm | 20.0 |
| access_saturation | none |

| derived access hole density [cm^-2] | 3.2174e+12 |
| derived access mobility [cm^2/Vs] | 1703.4 |
| gate offset (Phi0 - Phi_m)/e [V] | -1.6029 |

Closed-form fits (mu fixed at 550):

- weighted: prefactor 0.2634, R_s 780.4 ohm, dV0 +0.1958 V, max dev [0.21, 0.061, 0.024, 0.055]
- min_energy: prefactor 0.4010, R_s 779.4 ohm, dV0 +0.1863 V, max dev [0.208, 0.061, 0.024, 0.055]
