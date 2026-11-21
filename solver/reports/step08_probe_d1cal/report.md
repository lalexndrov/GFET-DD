# Step 08 - Environment probe, edge-integrated mobility, D1-CAL (Meric 2008)

**Status:** PASS (13/13 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Normal-distance probe of the bulk mesh along +-n from every Gamma edge midpoint (layer stacks, electrode and charge-sheet crossings) feeding the split 2D/3D mobility per edge; the per-edge mobility mu(n_bar, F) with its chain rule in the coupled Jacobian; calibration and reproduction of the Meric 2008 output characteristics (D1-CAL, T-4).

## Inputs

| Parameter | Value |
|---|---|
| D1-CAL L_g_nm | 1000 |
| D1-CAL L_acc_nm | 1000 |
| D1-CAL W_m | 2.1000e-06 |
| D1-CAL t_ox_nm | 15 |
| D1-CAL C_e_nF_cm2 | 762 |
| D1-CAL V_back | -40 |
| D1-CAL V0_top | 1.45 |
| D1-CAL V0_back | 2.7 |
| D1-CAL R_CW_ohm_um | 500 |
| D1-CAL n0_cm2 | 5.0000e+11 |
| D1-CAL tau_r_s | 1.0000e-12 |
| D1-CAL access_saturation | none |
| Fig. 4a | vector-digitised from the publisher PDF (tests/data/meric2008), +-0.005 V / +-0.002 mA |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| T-14 D2 gate: WSe2 thickness above Gamma | 2 | 2 | abs 0.05 | nm | PASS |
| T-14 D2 gate: HfO2 entry / thickness (thickness 9.2200 nm (9.22)) | 2 | 2 | abs 0.05 | nm | PASS |
| T-14 D2 gate: gate electrode distance | 11.22 | 11.22 | abs 0.05 | nm | PASS |
| T-14 D2 access: TOS sheet crossed at 2.0 nm (and only outside the gate) (under gate: 0 crossings) | 2 | 2 | abs 0.05 | nm | PASS |
| T-14 oblique ray (30 deg): electrode distance 11.22/cos(theta) (curved-Gamma proxy) | 12.9557 | 12.9557 | abs 0.05 | nm | PASS |
| T-14 D3: AlOx impurity plane at d = 0 | 0 | -0 | abs 1e-12 | m | PASS |
| coupled Jacobian with split edge mobility (n_bar, F chain rule) vs central FD (max |dJ|/max|J|, 1 environment groups, ballistic on) | 0 | 5.0292e-10 | <= 1e-07 |  | PASS |
| DEV-005: calibrated v_sat(1e13 cm^-2) independent of the Omega_eff rule (single-mode SO stack: the rule only rescales v_sat; not identifiable from D1) | 31648.8 | 31750.6 | rel 0.02 | m/s | PASS |
| T-4 DD (channel, lumped R_s, tau_r = 1 fs) vs closed form, all curves, V_sd <= 2 V (max rel.) | 0 | 0.0106096 | <= 0.02 |  | PASS |
| T-4 DD (channel) vs closed form, V_gs <= -1.5 V, full range (max rel.) | 0 | 0.00771824 | <= 0.02 |  | PASS |
| T-4 DD (full device, 1 um access, lumped R_C) vs closed form, V_gs <= -1.5 V (V_gs = 0: 0.055) | 0 | 0.00886889 | <= 0.02 |  | PASS |
| T-4 DD (full device) vs digitised Fig. 4a, V_gs <= -1.5 V (max |dI| / I_max per curve) | 0 | 0.0625734 | <= 0.15 |  | PASS |
| T-4 DD (full device) vs Fig. 4a, V_gs = 0 (not worse than Meric's own model) (Meric model: 0.212) | 0.211778 | 0.154348 | <= 0.211778 |  | PASS |

## Figures

![probe_strip.png](probe_strip.png)

*probe_strip.png* - Probe along a D2-like Gamma: layer boundaries, gate and TOS crossings found along +n (d_max = 15 nm).

![d1cal_output.png](d1cal_output.png)

*d1cal_output.png* - D1-CAL: Meric 2008 Fig. 4a data, Meric's model, the calibrated closed form and the drift-diffusion solution of the full device (V_bg = -40 V).

![edge_mobility_along_s.png](edge_mobility_along_s.png)

*edge_mobility_along_s.png* - Hole edge mobility mu(n_bar, F) along the D1-CAL sheet at V_gs-top = -1.5 V (access: 2000 cm^2/Vs linear; channel: 550 cm^2/Vs with velocity saturation).

## Data files

- `d1cal_params.md` - D1-CAL parameter set (calibrated)

## Notes

- closed-form fit (weighted): v_sat prefactor 0.2634, R_s 780.4 ohm, dV0 +0.1958 V; per-curve max deviation [0.21, 0.061, 0.024, 0.055] (V_gs = [0.0, -1.5, -1.9, -3.0])
- closed-form fit (min_energy): v_sat prefactor 0.4010, R_s 779.4 ohm, dV0 +0.1863 V; per-curve max deviation [0.208, 0.061, 0.024, 0.055] (V_gs = [0.0, -1.5, -1.9, -3.0])
- V_gs = 0 curve, V_sd > 2 V: DD vs closed form up to 0.091 - the drain end crosses the Dirac point (ambipolar, 2D electrostatics and two quasi-Fermi levels beyond the gradual-channel single-Fermi-level model).
- per-curve max deviation from the data: DD [0.154, 0.061, 0.022, 0.063], Meric's model [0.212, 0.015, 0.013, 0.02]

## Assumptions introduced in this step

- A-0801: the split mobility is evaluated per Gamma edge with the environment probed at the edge midpoint along the edge normal (oriented to the gate side); n_bar = (n_k + n_l)/2 per carrier, F = sqrt((dphi/h)^2 + F_min^2), F_min = 1e-3 U_T / 1 um (DEV-010); edges are grouped by (material, environment, ballistic segment length).
- A-0802: contact conductance shares use a vertex mobility equal to the low-field edge mobility at 1e12 cm^-2, averaged over the adjacent edges (constant in the Newton iteration).
- A-0803: D1-CAL access regions are linear resistors (v_sat -> inf), matching Meric's lumped linear R_s; with the uncalibrated Dorgan v_sat in the access regions the full-device current drops by up to 13 % at 3 V.
- A-0804: D1-CAL electrostatics: eps_eff(HfO2) = C_e t_ox / eps0 = 12.9; ungated Dirac point at V_bg = 2.7 V by a uniform fixed sheet charge; the top-gate Dirac point is V0_top + dV0 at V_bg = 0 (gate work function); constant mu0 (Meric fit 550 cm^2/Vs) with Caughey-Thomas beta = 1 and v_sat(n) of the Dorgan form scaled by a calibrated prefactor.
- A-0805: the Laplace start with the sheet pinned to its Dirac point (EquilibriumPoisson.initial_guess) replaces psi = 0 as the equilibrium start (electrode potentials of tens of volts).

## Known limitations

- Probe is 2D only (3D ray casting in step 13); curved Gamma is represented here by oblique rays.
- Fig. 4a V_gs-top labels are assigned bottom-to-top by current (caption order), see the CSV headers.
- Meric's quoted v_sat (TDD 2.1, 6.3e6 cm/s at 1e13) is about twice the calibrated value of this model class; his density includes a different residual-carrier treatment (n0 floor here: S1p puddles).
- The ambipolar kink of the V_gs-top = 0 curve (drain end beyond the Dirac point, V_sd > 2.3 V) is not reproduced: DD and closed form saturate while the data rise; Meric's own model overshoots it (max deviations 15 % vs 21 %).
- On the three unipolar curves Meric's model fits the data within 2 %, this model class within 2-6 % (one shared prefactor for v_sat(n), R_s, dV0 at mu = 550); a DD-level refit was not needed (DD within 1 % of the closed form).

## Tests exercising this component

- `tests/unit/test_probe_edge_mobility.py`

Run: `python -m pytest -m step08`

## Regenerate

```
python -m graphen_dd.devtools.make_report step08
```

## Provenance

```json
{
  "graphen_dd": "0.0.1",
  "git": {
    "sha": "9900c53be62e",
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
    "h5py": "3.16.0",
    "meshio": "5.3.5",
    "pydantic": "2.14.4",
    "gmsh": "4.15.2"
  },
  "mpi": {
    "library": "Intel(R) MPI Library 2021.19.0 for Windows* OS",
    "ranks": 1
  },
  "timestamp_utc": "2026-11-21 20:50:03"
}
```
