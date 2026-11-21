# Step 07 - Mobility and saturation models (split 2D/3D Matthiessen)

**Status:** PASS (31/31 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Pure-function implementation of the split 2D/3D scattering model of PS 3.2: intrinsic LA phonons, in-plane and remote charged impurities through the exact screened-Coulomb angular integral, remote surface-optical phonons, ballistic correction, Caughey-Thomas high-field law and the Dorgan saturation velocity with an environment-weighted SO-phonon energy; closed-form derivatives generated with SymPy; SO-mode and impurity-plane tables in materials.yaml.

## Inputs

| Parameter | Value |
|---|---|
| graphene | v_F = 1e6 m/s, rho_LA = 30 ohm (65 ohm variant), n0 floor 5e11 cm^-2, alpha = 0.55, beta = 1 |
| screening | kappa_ref = 2.45, r_s = 2.19/kappa, mu_A = 20 e/(h n_imp) (Adam 2007) |
| SO modes | Konar 2010 Table I (Fischetti 2001 parameters); amorphous ALD HfO2: single 52.87 meV mode |
| WSe2 spacer | 0.65 nm per layer |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| angular integral table I(x, r_s) vs scipy.quad (chiral and parabolic, 4 r_s x 6 x) (max rel.) | 0 | 7.0388e-14 | <= 1e-10 |  | PASS |
| G(k_F d, r_s = 0.5) at p = 1e+13 cm^-2, d = 2.0 nm (exact TF angular integral) (TDD 13.2 step 7 / App. A) | 10.4 | 10.3603 | abs 0.1 |  | PASS |
| e^(2 k_F d) at p = 1e+13 cm^-2, d = 2.0 nm (leading-order form) | 9.4 | 9.4121 | rel 0.01 |  | PASS |
| G(k_F d, r_s = 0.5) at p = 5e+12 cm^-2, d = 2.0 nm (exact TF angular integral) (TDD 13.2 step 7 / App. A) | 5.8 | 5.75733 | abs 0.1 |  | PASS |
| e^(2 k_F d) at p = 5e+12 cm^-2, d = 2.0 nm (leading-order form) | 4.9 | 4.88091 | rel 0.01 |  | PASS |
| G(k_F d, r_s = 0.5) at p = 4e+12 cm^-2, d = 2.6 nm (exact TF angular integral) (TDD 13.2 step 7 / App. A) | 7.3 | 7.31922 | abs 0.1 |  | PASS |
| e^(2 k_F d) at p = 4e+12 cm^-2, d = 2.6 nm (leading-order form) | 6.3 | 6.31768 | rel 0.01 |  | PASS |
| mu_LA(1e13 cm^-2) at rho_LA = 30 ohm | 20800 | 20805 | rel 0.005 | cm^2/Vs | PASS |
| single mechanism: Matthiessen returns the impurity mobility (n_imp = 1e12 at d = 0) | 0.483598 | 0.483598 | rel 1e-12 | m^2/Vs | PASS |
| Matthiessen: two identical planes halve the mobility | 0.241799 | 0.241799 | rel 1e-12 |  | PASS |
| reference environment (kappa = 2.45, d = 0): mu_imp = 20 e/(h n_imp) = 4836 cm^2/Vs | 4836 | 4835.98 | rel 0.001 | cm^2/Vs | PASS |
| analytic d mu/dn and d mu/dF vs central FD (4 graphene environments x beta = 1, 2 x 3 fields, with ballistic term; SEG defective), n = 1e10 ... 3e13 cm^-2 (max error of d ln mu / d ln n and d ln mu / d ln F) | 0 | 2.9076e-10 | <= 1e-07 |  | PASS |
| SymPy-generated code is up to date (physics/codegen/mobility_generated.py) | true | true | - |  | PASS |
| Caughey-Thomas beta = 1: mu(F = v_sat/mu0) / mu0 | 0.5 | 0.5 | rel 1e-12 |  | PASS |
| Caughey-Thomas beta = 1: drift velocity -> v_sat at F = 1e5 v_sat/mu0 | 1.6876e+05 | 1.6876e+05 | rel 0.0001 | m/s | PASS |
| Caughey-Thomas beta = 2: mu(F = v_sat/mu0) / mu0 | 0.707107 | 0.707107 | rel 1e-12 |  | PASS |
| Caughey-Thomas beta = 2: drift velocity -> v_sat at F = 1e5 v_sat/mu0 | 1.6876e+05 | 1.6876e+05 | rel 0.0001 | m/s | PASS |
| ballistic factor mu_eff/mu, D2 access (l = 627 nm), L = 250 nm (TDD 3.3 table values (2 digits)) | 0.2 | 0.202402 | abs 0.01 |  | PASS |
| ballistic factor mu_eff/mu, D2 access (l = 627 nm), L = 1000 nm (TDD 3.3 table values (2 digits)) | 0.5 | 0.503736 | abs 0.01 |  | PASS |
| ballistic factor mu_eff/mu, D1 gated (l = 14 nm), L = 250 nm (TDD 3.3 table values (2 digits)) | 0.92 | 0.919149 | abs 0.01 |  | PASS |
| ballistic factor for l = 220 nm, L = 250 nm (App. A) | 0.42 | 0.419762 | abs 0.01 |  | PASS |
| ballistic factor for l = 220 nm, L = 1000 nm (App. A) | 0.74 | 0.743177 | abs 0.01 |  | PASS |
| ballistic factor for l = 600 nm, L = 250 nm (App. A) | 0.21 | 0.209648 | abs 0.01 |  | PASS |
| ballistic factor for l = 600 nm, L = 1000 nm (App. A) | 0.51 | 0.514806 | abs 0.01 |  | PASS |
| ballistic Matthiessen term = 1/(1 + pi l/(2L)) (model vs formula, n = 1e13, L = 250 nm) (n0 floor shifts k_F by 0.1 %) | 0.471476 | 0.471321 | rel 0.002 |  | PASS |
| Dorgan v_sat (hbar Omega = 55 meV) vs Meric extraction at n = 1e+13 cm^-2 (within factor 1.6) (model 8.34e+06 vs 6.3e+06 cm/s) | 1 | 1.32331 | <= 1.6 |  | PASS |
| Dorgan v_sat (hbar Omega = 55 meV) vs Meric extraction at n = 5e+11 cm^-2 (within factor 1.6) (model 3.52e+07 vs 5.5e+07 cm/s) | 1 | 1.56033 | <= 1.6 |  | PASS |
| Choi 3 L (17 000 @ 1e13) and 4 L (24 000 @ 4e12) reproduced within 15 % after fitting n_imp,TOS only (full D2 access environment: LA + TOS + hBN impurities + hBN phonons) (3L -9.5%, 4L +3.8%, n_TOS = 8.12e+11) | 0 | 0.0947973 | <= 0.15 |  | PASS |
| fitted n_imp,TOS within 0.5-2e12 cm^-2 (full environment) (8.12e+11 cm^-2) | true | true | - |  | PASS |
| materials.yaml TOS density equals the fitted value | 8.1188e+11 | 8.1200e+11 | rel 0.01 | cm^-2 | PASS |
| D2 gated mobility at 5e12 (TDD App. A estimate approx. 8e3) | 8000 | 8204.07 | rel 0.15 | cm^2/Vs | PASS |

## Figures

![mobility_vs_density.png](mobility_vs_density.png)

*mobility_vs_density.png* - mechanism-resolved mobilities per environment with Choi (3 L, 4 L) and Meric reference points; the D2 access curve passes through the Choi points with the calibrated n_TOS = 8.1e11 cm^-2.

![mobility_decomposition.png](mobility_decomposition.png)

*mobility_decomposition.png* - Matthiessen decomposition: HfO2 impurities and remote phonons limit the D1 gate, SiO2 impurities the D1 access region, LA phonons + TOS impurities the D2 access region, HfO2 phonons the D2 gate.

![mobility_vs_spacer.png](mobility_vs_spacer.png)

*mobility_vs_spacer.png* - (a) exact remote-impurity factor vs the exponential approximation (x10 suppression across 2 nm at 1e13); (b) total and TOS-limited mobility vs spacer for the database (option B), the original TDD hBN values and LA + TOS only, with the Choi 3 L point.

![vsat_vs_n.png](vsat_vs_n.png)

*vsat_vs_n.png* - saturation velocity for single SO modes of 20-116 meV, the D1-gate result of both combination rules and Meric's points; the 1/sqrt(n) trend is reproduced, the weighted rule overestimates v_sat at high density (DEV-005).

![mu_vs_field.png](mu_vs_field.png)

*mu_vs_field.png* - Caughey-Thomas high-field law for beta = 1 and 2 at three densities.

## Data files

- `choi_calibration.csv` - n_imp,TOS fit for four environment variants

## Notes

- G / e^(2 k_F d) = 1.101 at p = 1e+13, d = 2.0 nm (k_F d = 1.12).
- G / e^(2 k_F d) = 1.180 at p = 5e+12, d = 2.0 nm (k_F d = 0.79).
- G / e^(2 k_F d) = 1.159 at p = 4e+12, d = 2.6 nm (k_F d = 0.92).
- Net environment-screening factor (kappa/kappa_ref)^2 I(0, r_s,ref)/I(0, r_s): D2 gate stack 1.46 (TDD ~1.5), HfO2/SiO2 3.08 (TDD ~3.5).
- Effective SO energy of the D1 gate environment (SiO2 below, amorphous HfO2 above, d = 0): 'weighted' rule 74.2 meV, 'min_energy' rule 52.9 meV; Meric extracted 54 meV. The weighted rule is pulled up by the strongly coupled 146.5 meV SiO2 mode (DEV-005, D1-CAL step 8).
- DEV-004 (resolved, option B): with the original TDD hBN values the best fit gives 3L -18.6% (n_TOS -> 1.0e+09); the database now uses hBN impurities 3e10 cm^-2 and hBN remote-phonon mobility 1e6 cm^2/Vs.
- Choi 0 L (TOS in direct contact, 2000 @ 3.2e13): the remote-impurity model gives 2823 cm^2/Vs with the fitted n_TOS; the extra short-range/direct-contact disorder is not modelled (documented deviation, TDD 13.2 step 7).

## Assumptions introduced in this step

- A-0705: hBN charged-impurity density 3e10 cm^-2 and hBN remote-phonon mobility 1e6 cm^2/Vs (TDD 4.6: 1e11, 1e5) - owner decision DEV-004 option B; consistent with Choi's 3 L / 4 L samples on hBN reaching the LA-phonon limit (TDD 2.2, Wang et al. 2013, TDD ref. 29).
- A-0701: SO-phonon energies are the surface-optical energies of Konar 2010 Table I (SiO2 59.98/146.51, HfO2 19.42/52.87, Al2O3 55.01/94.29, SiC 116/167.58 meV) instead of the bulk TO energies quoted in TDD 4.6; thin ALD HfO2 is amorphous with a single 52.87 meV mode (Konar 2010, Zou 2010); coupling weights g = hbar w_SO [1/(eps_inf+1) - 1/(eps0+1)] (Konar Eq. 8).
- A-0702: hBN SO parameters: eps0 = sqrt(3.76 x 6.9) = 5.09, eps_inf = 3.8 (approximate), single 100 meV mode.
- A-0703: the disorder floor n~ = sqrt(n^2 + n0^2) is used in k_F of all n-dependent terms (impurity, remote phonon, ballistic, v_sat) so that every derivative stays finite at n -> 0; the LA term uses n.
- A-0704: SEG charged impurities: mu_imp = mu_imp_ref (1e12 cm^-2 / n_imp) I(0)/I(k_F d) with the non-chiral integral, k_F = sqrt(2 pi n~) and the graphene-like screening parameter r_s = 2.19/kappa_env.

## Known limitations

- Pure functions only; the per-edge integration with the environment probe and the coupled Jacobian chain rule follow in step 8.
- Meric's v_sat points are the two values quoted in TDD 2.1 (digitised Fig. 4b data are not yet available).

## Tests exercising this component

- `tests/unit/test_angular_integral.py`
- `tests/unit/test_split_mobility.py`

Run: `python -m pytest -m step07`

## Regenerate

```
python -m graphen_dd.devtools.make_report step07
```

## Provenance

```json
{
  "graphen_dd": "0.0.1",
  "git": {
    "sha": "3534aff92cd5",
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
    "ranks": 1
  },
  "timestamp_utc": "2026-11-21 09:25:49"
}
```
