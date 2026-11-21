# Step 09 - Contacts and charge sheets

**Status:** PASS (17/17 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Distributed ohmic footprints (rho_c with the n mu_n / p mu_p conductance split and the thin-gap Robin coupling), lumped line contacts, 2D thermionic (Schottky) contacts, and charge sheets on Gamma or on offset interfaces: fixed / polarization charge, discrete traps, amphoteric D_it with shapes, the TOS Gaussian acceptor band with occupancy from the projected graphene hole quasi-Fermi level; all with exact Jacobian entries in the coupled problem.

## Inputs

| Parameter | Value |
|---|---|
| TLM sheet | graphene S1, psi^ = 10 (n ~ 4.6e12 cm^-2), mu 1000 cm^2/Vs, L_T = 200 nm, h = 2 nm, L_ch 1 um |
| TOS | Gaussian acceptor band, w_TOS = 0.2 eV (TDD 4.5); fit (N_TOS, E_TOS) to Choi Fig. 4a |
| SEG (S2) | m* 0.25/0.25, E_g 0.6 eV, chi 4.3 eV; long channel 1 um, EOT 4.3 nm HfO2, 300 nm SiO2 |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| T-2 TLM R_C W vs sqrt(rho_c R_sh) coth(L_c/L_T), L_c/L_T = 0.5 | 532.602 | 532.597 | rel 0.01 | ohm um | PASS |
| T-2 TLM R_C W vs sqrt(rho_c R_sh) coth(L_c/L_T), L_c/L_T = 1.0 | 323.17 | 323.167 | rel 0.01 | ohm um | PASS |
| T-2 TLM R_C W vs sqrt(rho_c R_sh) coth(L_c/L_T), L_c/L_T = 3.0 | 247.348 | 247.344 | rel 0.01 | ohm um | PASS |
| lumped line contact: R_tot W = 2 R_C W + R_sh L | 2230.62 | 2230.62 | rel 0.001 | ohm um | PASS |
| Schottky footprint: I/I_sat vs exp(V/U_T) - 1 (V = -0.2..0.1 V) (max rel.) | 0 | 0.00392693 | <= 0.01 |  | PASS |
| Schottky footprint: ideality factor (0.05-0.1 V) | 1 | 1.00174 | rel 0.01 |  | PASS |
| Schottky edge: I/I_sat vs exp(V/U_T) - 1 (V = -0.2..0.1 V) (max rel.) | 0 | 0.0045273 | <= 0.01 |  | PASS |
| Schottky edge: ideality factor (0.05-0.1 V) | 1 | 1.00201 | rel 0.01 |  | PASS |
| SS vs 59.5 (1 + e^2 D_it / C_ox), D_it = 0e+00 eV^-1 cm^-2 (with C_b + C_q: 60.50) | 59.5 | 60.5017 | rel 0.02 | mV/dec | PASS |
| SS vs 59.5 (1 + e^2 D_it / C_ox), D_it = 1e+12 eV^-1 cm^-2 (with C_b + C_q: 72.37) | 71.3709 | 72.3747 | rel 0.02 | mV/dec | PASS |
| SS vs 59.5 (1 + e^2 D_it / C_ox), D_it = 1e+13 eV^-1 cm^-2 (with C_b + C_q: 179.26) | 178.209 | 179.24 | rel 0.02 | mV/dec | PASS |
| SS from the drain current (long channel, V_DS = 10 mV) vs equilibrium (n + p)(V_G), D_it = 1e12 (holes carry 1-6 % of the current at E_c - E_F = 0.24 eV (n_i = 2.5e7 cm^-2)) | 73.88 | 74.1814 | rel 0.01 | mV/dec | PASS |
| TOS: zero-bias p at 1 L (t = 1.00 nm) vs Choi Fig. 4a (D2 spacer range) (Choi model: +0.203) | 11.6 | 12.7227 | rel 0.15 | 1e12 cm^-2 | PASS |
| TOS: zero-bias p at 3 L (t = 2.40 nm) vs Choi Fig. 4a (D2 spacer range) (Choi model: -0.089) | 7.62 | 6.99595 | rel 0.15 | 1e12 cm^-2 | PASS |
| TOS stack (t = 2.0 nm): potential drop across WSe2 vs e p t / eps (p = 7.989e+12 cm^-2 (TDD: 0.95 V at 1e13)) | 0.760866 | 0.763058 | rel 0.02 | V | PASS |
| QFSG: p at V = 0 from the calibrated sigma_pol (sigma_pol = -0.00808 C/m^2 = -5.0455e+12 e cm^-2) | 5.0000e+12 | 5.0000e+12 | rel 0.001 | cm^-2 | PASS |
| coupled Jacobian (footprint + Robin, Schottky edge, D_it, TOS offset sheet, fixed charge) vs FD (max |dJ| / max |J|) | 0 | 2.4365e-09 | <= 1e-07 |  | PASS |

## Figures

![tlm_check.png](tlm_check.png)

*tlm_check.png* - Distributed ohmic contact: contact resistance vs. footprint length (T-2).

![contact_profiles.png](contact_profiles.png)

*contact_profiles.png* - Quasi-Fermi potential and exchange current density along the source footprint (L_c = 3 L_T, V = 1 mV): current crowding at the inner pad edge.

![ss_vs_dit.png](ss_vs_dit.png)

*ss_vs_dit.png* - Subthreshold swing of a long-channel S2 sheet vs. uniform amphoteric D_it.

![tos_doping_vs_t.png](tos_doping_vs_t.png)

*tos_doping_vs_t.png* - Zero-bias hole density vs. TOS-graphene distance: calibrated TOS Gaussian band vs. Choi 2021 Fig. 4a.

![sheet_band_cut.png](sheet_band_cut.png)

*sheet_band_cut.png* - Electrostatic potential along z through hBN / graphene / 3L WSe2 (2.0 nm) / TOS at zero bias with the calibrated TOS band.

## Data files

- `tos_calibration.json` - TOS calibration to Choi Fig. 4a

## Notes

- TLM: R_sh = 1230.6 ohm/sq, rho_c = 4.922e-07 ohm cm^2.
- D_it = 0e+00: SS = 60.50 mV/dec at V_G = -0.041 V, n = 2.51e+08 cm^-2, C_b/C_ox = 0.0143, C_q/C_ox = 0.0020
- D_it = 1e+12: SS = 72.37 mV/dec at V_G = -0.029 V, n = 2.51e+08 cm^-2, C_b/C_ox = 0.0143, C_q/C_ox = 0.0020, transport (V_DS = 10 mV) SS = 74.18
- D_it = 1e+13: SS = 179.24 mV/dec at V_G = +0.079 V, n = 2.51e+08 cm^-2, C_b/C_ox = 0.0143, C_q/C_ox = 0.0020
- TOS fit (N_TOS fixed at the TDD default 5e13): E_TOS = 5.3854 eV below vacuum, w = 0.2 eV; deviations 0/1/3/4 L [-0.265, 0.097, -0.082, 0.465] (rms log 0.253). Joint fit: N_TOS -> 1.00e+15 (bound; infinite-DOS limit = Choi Eq. 2), E_TOS = 5.0577 eV, deviations [-0.197, 0.092, -0.121, 0.39] (rms log 0.213). Choi's own model: [-0.021, 0.203, -0.089, 0.417] (rms log 0.203). The TDD 15 % criterion at 0 L and 4 L is not reachable by this model class (DEV-006).

## Assumptions introduced in this step

- A-0901: footprint exchange is integrated over the footprint edges only (dual half-lengths inside the pad); the Robin gap uses the same measures.
- A-0902: lateral Schottky (edge) contacts use the half-Maxwellian 2D flux J0 = g_v e sqrt(m*) (kT)^(3/2) / (sqrt(2 pi) pi hbar^2) exp(-phi_B/kT) (T^(3/2) law of Ang et al. 2018); footprints take J0 per area (Richardson A* T^2 exp(-phi_B/kT) by default).
- A-0903: occupancy-dependent sheets use one reference quasi-Fermi level (E_Fp default, E_Fn optional) of the nearest Gamma vertex (normal projection of a polyline); charge sheets do not carry current.
- A-0904: TOS calibration uses Choi's own distances t = 0.3 + 0.7 L nm (Fig. 4a) and eps(WSe2) = 3.8 for the whole TOS-graphene gap; the TOS band width stays at the TDD default 0.2 eV.
- A-0905: SS is evaluated at E_c - E_F = 0.24 eV at mid-channel (deep subthreshold, C_q/C_ox < 0.5 %).

## Known limitations

- Footprint profiles and the TLM use a prescribed uniform potential (sheet-only problem); the coupled problem adds the Robin gap (verified through the Jacobian check).
- The TDD's quoted Choi values (3.2, 2.0, 1.4, 1.0, 0.4 x 1e13 for 0-4 L) differ from the digitised Fig. 3a/4a (3.20, 1.16, -, 0.76, 0.39 for 0, 1, 3, 4 L; no 2 L sample) - see DEV-006.

## Tests exercising this component

- `tests/unit/test_contacts_sheets.py`

Run: `python -m pytest -m step09`

## Regenerate

```
python -m graphen_dd.devtools.make_report step09
```

## Provenance

```json
{
  "graphen_dd": "0.0.1",
  "git": {
    "sha": "e68b0f4a0527",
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
  "timestamp_utc": "2026-11-21 14:09:33"
}
```
