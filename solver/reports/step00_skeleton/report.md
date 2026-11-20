# Step 00 - Skeleton, units, constants, scaling, MPI layer

**Status:** PASS (60/60 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Establish the package skeleton and the I/O-boundary utilities on which every later step relies: CODATA constants, closed-form reference expressions of TDD Appendix A, the unit parser, the scale factors of the dimensionless system (TDD 4.11), the optional MPI layer and the report tooling itself.

## Inputs

| Parameter | Value |
|---|---|
| T | 300 K (global, isothermal) |
| constants | CODATA 2018 (exact e, k_B, h; eps0, m_e measured) |
| scaling | L0 = 1 nm, N0 = 1e12 cm^-2, mu0 = 1000 cm^2/(V s), U_T = k_B T/e |
| MPI | Intel(R) MPI Library 2021.19.0 for Windows* OS |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| k_B T | 25.85 | 25.852 | rel 0.000193424 | meV | PASS |
| U_T | 25.85 | 25.852 | rel 0.000193424 | mV | PASS |
| hbar v_F (v_F = 1e6 m/s) | 6.5820e-08 | 6.5821e-08 | rel 7.59648e-05 | eV cm | PASS |
| N_g = (2/pi)(kT/hbar v_F)^2 | 9.8200e+10 | 9.8206e+10 | rel 0.000509165 | cm^-2 | PASS |
| n_i graphene (clean) = N_g pi^2/12 | 8.0800e+10 | 8.0771e+10 | rel 0.000618812 | cm^-2 | PASS |
| C_q,min (clean, 300 K) | 0.844 | 0.84374 | rel 0.000592417 | uF/cm^2 | PASS |
| E_F(T=0) at n = 5e11 cm^-2 | 82 | 82.4946 | rel 0.00609756 | meV | PASS |
| C_q(T=0) at n = 5e11 cm^-2 | 1.94 | 1.94216 | rel 0.00257732 | uF/cm^2 | PASS |
| E_F(T=0) at n = 1e12 cm^-2 | 117 | 116.665 | rel 0.0042735 | meV | PASS |
| C_q(T=0) at n = 1e12 cm^-2 | 2.75 | 2.74663 | rel 0.00181818 | uF/cm^2 | PASS |
| E_F(T=0) at n = 5e12 cm^-2 | 261 | 260.871 | rel 0.00191571 | meV | PASS |
| C_q(T=0) at n = 5e12 cm^-2 | 6.14 | 6.14164 | rel 0.000814332 | uF/cm^2 | PASS |
| E_F(T=0) at n = 1e13 cm^-2 | 369 | 368.927 | rel 0.00135501 | meV | PASS |
| C_q(T=0) at n = 1e13 cm^-2 | 8.69 | 8.6856 | rel 0.000575374 | uF/cm^2 | PASS |
| C_ox(EOT = 4.3 nm) | 803 | 803.054 | rel 0.000622665 | nF/cm^2 | PASS |
| charge at 1 V overdrive, C_ox * 1 V / e | 5.0000e+12 | 5.0123e+12 | rel 0.01 | cm^-2 | PASS |
| EOT(15 nm HfO2, eps 16) | 3.66 | 3.65625 | rel 0.00136612 | nm | PASS |
| C(15 nm HfO2, eps 16) | 944 | 944.447 | rel 0.000529661 | nF/cm^2 | PASS |
| EOT for Meric C_e = 762 nF/cm^2 | 4.53 | 4.53167 | rel 0.00110375 | nm | PASS |
| HfO2 thickness for EOT 4.3 nm (D1) | 17.64 | 17.641 | rel 0.000283447 | nm | PASS |
| HfO2 over 2 nm WSe2 for EOT 4.3 nm (D2) | 9.22 | 9.21997 | rel 0.000542299 | nm | PASS |
| C_back (300 nm SiO2) | 11.5 | 11.5104 | rel 0.00434783 | nF/cm^2 | PASS |
| C_back (285 nm SiO2) | 12.1 | 12.1163 | rel 0.00413223 | nF/cm^2 | PASS |
| C_back (300 nm SiC, eps 9.7) | 28.6 | 28.6285 | rel 0.00174825 | nF/cm^2 | PASS |
| SEG DOS (m* = 0.25 m0, g_v = 1) | 1.0400e+14 | 1.0443e+14 | rel 0.00480769 | eV^-1 cm^-2 | PASS |
| SEG N_c = N_v | 2.7000e+12 | 2.6998e+12 | rel 0.0185185 | cm^-2 | PASS |
| SEG n_i (E_g = 0.6 eV) | 2.5000e+07 | 2.4635e+07 | rel 0.02 | cm^-2 | PASS |
| ideal SS = ln10 kT/e | 59.5 | 59.5264 | rel 0.000840336 | mV/dec | PASS |
| D1 access R_sh (n0 = 5e11, mu = 1200) | 10.4 | 10.4025 | rel 0.00480769 | kohm/sq | PASS |
| D2 access R_sh (p = 1e13, mu = 17000) | 36.7 | 36.7148 | rel 0.0013624 | ohm/sq | PASS |
| QFSG access R_sh (p = 5e12, mu = 3000) | 416 | 416.101 | rel 0.00120192 | ohm/sq | PASS |
| D2 Delta E_F at p = 1e13 | 0.369 | 0.368927 | rel 0.00135501 | eV | PASS |
| D2 drop across 2 nm WSe2 (eps 3.8) at p = 1e13 | 0.95 | 0.952375 | rel 0.00526316 | V | PASS |
| parse '803 nF/cm^2' | 0.00803 | 0.00803 | rel 1e-12 | F/m^2 | PASS |
| parse '500 ohm*um' | 5.0000e-04 | 5.0000e-04 | rel 1e-12 | ohm m | PASS |
| parse '1e13 cm^-2' | 1.0000e+17 | 1.0000e+17 | rel 1e-12 | m^-2 | PASS |
| parse '17000 cm^2/(V*s)' | 1.7 | 1.7 | rel 1e-12 | m^2/(V s) | PASS |
| parse '82 meV' | 1.3138e-20 | 1.3138e-20 | rel 1e-12 | J | PASS |
| parse '5e-7 ohm*cm^2' | 5.0000e-11 | 5.0000e-11 | rel 1e-12 | ohm m^2 | PASS |
| parse '1 ps' | 1.0000e-12 | 1.0000e-12 | rel 1e-12 | s | PASS |
| parse '0.25 m0' | 2.2773e-31 | 2.2773e-31 | rel 1e-12 | kg | PASS |
| parse '1.0 um' | 1.0000e-06 | 1.0000e-06 | rel 1e-12 | m | PASS |
| parse '1 mA/um' | 1000 | 1000 | rel 1e-12 | A/m | PASS |
| parse '10 deg' | 0.174533 | 0.174533 | rel 1e-12 | rad | PASS |
| parse '300 K' | 300 | 300 | rel 1e-12 | K | PASS |
| parse '1e14 eV^-1 cm^-2' | 6.2415e+36 | 6.2415e+36 | rel 1e-12 | J^-1 m^-2 | PASS |
| parse '2.9 uF/cm^2' | 0.029 | 0.029 | rel 1e-12 | F/m^2 | PASS |
| unit round trips (17 units x 5 values), max rel. error | 0 | 1.4803e-16 | <= 1e-15 |  | PASS |
| incompatible conversion nF/cm^2 -> ohm raises | true | true | - |  | PASS |
| format_quantity(8.03e-3, 'nF/cm^2') = '803 nF/cm^2' | 803 nF/cm^2 | true | - |  | PASS |
| scaled Poisson coefficient lam = e N0 L0/(eps0 U_T) (hand value with U_T = 25.852 mV) | 6.99951 | 6.99951 | rel 0.0001 |  | PASS |
| current scale J0 = e mu0 N0 U_T / L0 | 4141.95 | 4141.95 | rel 0.0001 | A/m | PASS |
| J0 in mA/um | 4.14195 | 4.14195 | rel 0.0001 | mA/um | PASS |
| time scale t0 = L0^2/(mu0 U_T) | 3.8682e-16 | 3.8682e-16 | rel 0.0001 | s | PASS |
| tau_r = 1 ps in scaled units | 2585.2 | 2585.2 | rel 0.0001 |  | PASS |
| lam * C_q,min / C0 (Poisson diagonal from C_q) is O(1) (order-of-magnitude check) | 1 | 0.952927 | rel 0.9 |  | PASS |
| Poisson row scale x lam = sheet-charge term scale (dim 2) | 1.6022e-12 | 1.6022e-12 | rel 1e-12 |  | PASS |
| Poisson row scale x lam = sheet-charge term scale (dim 3) | 1.6022e-21 | 1.6022e-21 | rel 1e-12 |  | PASS |
| parallel_map in-process equals list comprehension | true | true | - |  | PASS |
| parallel_map on 2 MPI ranks equals serial result (2 ranks reported) | true | true | - |  | PASS |

## Data files

- `constants_table.md` - computed vs. expected Appendix A constants
- `constants_table.csv` - same as CSV
- `unit_conversions.csv` - known conversions parsed by graphen_dd.units
- `scaling.json` - scale factors of the dimensionless system (SI)

## Notes

- Scaled Poisson row: K^ psi^ - lam |omega^| sigma^ = 0 with lam = e N0 L0/(eps0 U_T) = 7.00; the same form holds in 2D/1D and 3D/2D (row scale eps0 U_T L0^(d-2)).
- Edge-flux scale: I0 = e mu0 N0 U_T = 4.14e-6 A (3D/2D), J0 = I0/L0 = 4.14 mA/um (2D/1D, per unit width).

## Assumptions introduced in this step

- A-0002: mobility scale mu0 = 1000 cm^2/(V s) (TDD 4.11 does not fix mu0); typical mu^ = 1-25.
- A-0003: unit parser supports multiplicative units only (no degree Celsius offsets); 'A' is the ampere, the Angstrom is written 'Ang'.

## Known limitations

- No figures in this step by design (TDD 13.2 step 0 artifact is constants_table.md).

## Tests exercising this component

- `tests/unit/test_constants.py`
- `tests/unit/test_units.py`
- `tests/unit/test_scaling.py`
- `tests/unit/test_mpi.py`

Run: `python -m pytest -m step00`

## Regenerate

```
python -m graphen_dd.devtools.make_report step00
```

## Provenance

```json
{
  "graphen_dd": "0.0.1",
  "git": {
    "sha": "cac2d06054fe",
    "dirty": "yes"
  },
  "python": "3.13.5",
  "platform": "Windows-11-10.0.26200-SP0",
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
  "timestamp_utc": "2026-11-20 21:48:38"
}
```
