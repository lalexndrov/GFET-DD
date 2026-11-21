# Step 06 - Recombination and the ambipolar regime

**Status:** PASS (15/15 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Generation-recombination on Gamma (R1 Fermi-level relaxation with an inner Newton for phi* and implicit derivatives; R2 SRH; R3 direct; R4 Auger) integrated as vertex terms of the continuity equations, tau_r homotopy, and the ambipolar / pinch-off regime of graphene FETs (T-11).

## Inputs

| Parameter | Value |
|---|---|
| device | long-channel GFET (gate overlapping the sheet), clean graphene S1, mu = 1000 cm^2/Vs, constant mobility, ideal contacts, L_g = 1 um (3 um for the tau -> 0 comparison) |
| tau_r | 1 ps default (TDD 4.7), sweep 0.1-10 ps, 1 fs for the single-Fermi-level limit |
| V0 (Dirac-point gate voltage) | 0 V (gate work function = Phi0, back plane grounded) |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| R1: R = 0 <=> phi_n = phi_p and sign(R) = sign(phi_p - phi_n) (600 random vertices) | true | true | - |  | PASS |
| R1: analytic derivatives vs central FD (incl. implicit d phi*/dx for R1) | 0 | 4.3954e-08 | <= 1e-07 |  | PASS |
| R2: R = 0 <=> phi_n = phi_p and sign(R) = sign(phi_p - phi_n) (600 random vertices) | true | true | - |  | PASS |
| R2: analytic derivatives vs central FD | 0 | 3.1715e-09 | <= 1e-07 |  | PASS |
| R3: R = 0 <=> phi_n = phi_p and sign(R) = sign(phi_p - phi_n) (600 random vertices) | true | true | - |  | PASS |
| R3: analytic derivatives vs central FD | 0 | 4.2548e-09 | <= 1e-07 |  | PASS |
| R4: R = 0 <=> phi_n = phi_p and sign(R) = sign(phi_p - phi_n) (600 random vertices) | true | true | - |  | PASS |
| R4: analytic derivatives vs central FD | 0 | 1.6673e-08 | <= 1e-07 |  | PASS |
| T-11: tau_r = 1 fs reproduces the single-Fermi-level charge-sheet current (L_g = 3 um, V_G = 0.5 V, V_DS = 0.25 ... 1 V, through pinch-off) (max rel.; includes the 1/L sheet-end effect of step 5 (0.45 % at 3 um)) | 0 | 0.00603769 | <= 0.01 |  | PASS |
| T-11: current continuity through pinch-off, max |J_n + J_p - mean| / |mean| (tau_r = 1 fs and 1 ps) | 0 | 1.9314e-13 | <= 1e-06 |  | PASS |
| T-11: recombination-zone width W = int|R| ds / max|R| vs 2 x drift-diffusion recombination length (tau_r = 1 ps, V_G = 0.5, V_DS = 0.75 V) (W = 278 nm, lambda_dd = 106 nm at E = 0.77 V/um, sqrt(D tau_r) = 55 nm; within a factor 2) | 1 | 1.30793 | abs 1 |  | PASS |
| kink voltage V_sd,kink = V_gs - V0 +- 50 mV, V_G = 0.3 V (single-Fermi-level limit, tau_r = 1 fs) | 0.295764 | 0.288525 | abs 0.05 | V | PASS |
| kink voltage V_sd,kink = V_gs - V0 +- 50 mV, V_G = 0.6 V (single-Fermi-level limit, tau_r = 1 fs) | 0.591529 | 0.571015 | abs 0.05 | V | PASS |
| kink voltage V_sd,kink = V_gs - V0 +- 50 mV, V_G = 0.9 V (single-Fermi-level limit, tau_r = 1 fs) | 0.887293 | 0.853387 | abs 0.05 | V | PASS |
| tau_r homotopy 10 ps -> 1 fs at V_G = 0.6 V, V_DS = 1 V converges at every stage (iterations per stage [1, 11, 9, 6, 5]) | true | true | - |  | PASS |

## Figures

![R1_characteristic.png](R1_characteristic.png)

*R1_characteristic.png* - R tau_r of the Fermi-level relaxation model vs the quasi-Fermi splitting at several net charges; R changes sign with phi_p - phi_n and vanishes only at zero splitting.

![ambipolar_profiles.png](ambipolar_profiles.png)

*ambipolar_profiles.png* - n, p, J_n, J_p and R along the channel: the electron current converts into hole current inside the recombination zone at the pinch-off point; J_n + J_p is constant.

![output_curves_kink.png](output_curves_kink.png)

*output_curves_kink.png* - I_D-V_DS family of the 1 um GFET with kink markers; tau_r = 1 fs coincides with the charge-sheet model and its kink sits at V_G - V0 (+- 50 mV criterion); tau_r = 1 ps shifts the kink down.

![tau_r_sensitivity.png](tau_r_sensitivity.png)

*tau_r_sensitivity.png* - (a) output curves for tau_r = 1 fs ... 10 ps; (b) zone width follows the drift-diffusion recombination length, which tends to sqrt(D tau_r) for short tau_r.

## Data files

- `recombination_model_checks.csv` - property and derivative checks of R1-R4
- `kink_voltages.csv` - kink = minimum of g_ds (parabolic refinement)

## Notes

- With tau_r = 1 ps the kink moves below V_G - V0 by -26, -74, -113 mV (V_G = 0.3/0.6/0.9 V): the finite interband relaxation spreads the recombination zone over ~2 lambda_dd and the drain end turns ambipolar before the single-Fermi-level pinch-off.  This is the physical prediction of R1, not a discretisation effect.
- MPI: the output-curve family (8 independent curves) and the tau_r sweep run through parallel_map.

## Assumptions introduced in this step

- A-0601: R1 is evaluated with the minority-carrier form R = (n - n*)/tau_r if n < p, else (p - p*)/tau_r (identical in exact arithmetic; avoids cancellation in degenerate vertices).
- A-0602: the kink criterion V_sd,kink = V_gs - V0 +- 50 mV (Meric's single-Fermi-level relation) is checked in the tau_r -> 0 limit (1 fs); V0 includes the back-gate divider C_ox/(C_ox + C_back).  The kink is the minimum of g_ds.
- A-0603: the recombination-zone criterion 'width ~ sqrt(D tau_r) within a factor 2' is applied with the drift-diffusion recombination length lambda_dd = 2 D tau / (sqrt((mu E tau)^2 + 4 D tau) - mu E tau) (-> sqrt(D tau) for E -> 0); at pinch-off the lateral field (0.7-1 V/um) makes mu E tau_r comparable to sqrt(D tau_r), and a weak-field pinch-off does not exist in a GFET (low V_G spreads the neutral region electrostatically).  W = int|R| ds / max|R| is compared with 2 lambda_dd.

## Known limitations

- Constant mobility (no velocity saturation, step 7); the absolute current levels are therefore not D1 predictions.

## Tests exercising this component

- `tests/unit/test_recombination.py`
- `tests/unit/test_ambipolar.py`

Run: `python -m pytest -m step06`

## Regenerate

```
python -m graphen_dd.devtools.make_report step06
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
  "timestamp_utc": "2026-11-21 16:15:43"
}
```
