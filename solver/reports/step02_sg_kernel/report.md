# Step 02 - Bernoulli function and degenerate SG edge kernel

**Status:** PASS (18/18 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Edge kernel of the surface finite-volume scheme on Gamma: Bernoulli pair with overflow-safe branches and the excess-chemical-potential Scharfetter-Gummel flux for arbitrary statistics with analytic derivatives (NumPy reference and Numba production kernel).

## Inputs

| Parameter | Value |
|---|---|
| units | scaled: potentials in U_T, densities in N0 = 1e12 cm^-2 |
| materials in random tests | graphene S1, graphene S1p (sigma_p = 67.9 meV), SEG S2 (E_g = 0.6 eV) |
| random edges | 1000 per carrier; psi in [-30, 30], phi in [-10, 10], band constants in [-12, 2] |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| B(x), B(-x) vs mpmath (50 digits), x in +-[1e-12, 700] (max rel.; values below 1e-290 (underflow) excluded) | 0 | 3.0846e-16 | <= 1e-15 |  | PASS |
| B'(x), B'(-x) vs mpmath (max rel.) | 0 | 4.5699e-15 | <= 1e-14 |  | PASS |
| branch continuity at the switch points (B: 1e-4, 40; B': 0.1, 40; both signs) (relative jump across one ulp) | 0 | 1.3926e-14 | <= 1e-12 |  | PASS |
| identity B(-x) = B(x) + x (abs/(1+|x|)) | 0 | 1.1102e-16 | <= 1e-15 |  | PASS |
| identity B'(-x) = -1 - B'(x) | 0 | 5.5511e-17 | <= 1e-15 |  | PASS |
| B' vs central finite differences on [-60, 60] | 0 | 2.7567e-09 | <= 1e-07 |  | PASS |
| no overflow at x = +-800: B(-800) = 800, B'(-800) = -1, B(800) = 0 | true | true | - |  | PASS |
| Numba Bernoulli vs NumPy (max abs. difference) | 0 | 0 | <= 1e-15 |  | PASS |
| T-3 zero flux at equal quasi-Fermi potentials, electrons (1000 random edges, mixed materials and band constants) (|F| / (T mu max(dens_k, dens_l))) | 0 | 4.6779e-15 | <= 1e-14 |  | PASS |
| T-3 zero flux at equal quasi-Fermi potentials, holes (1000 random edges, mixed materials and band constants) (|F| / (T mu max(dens_k, dens_l))) | 0 | 8.1260e-15 | <= 1e-14 |  | PASS |
| antisymmetry F(k,l) = -F(l,k) (400 random edges) (rel.) | 0 | 0 | <= 1e-14 |  | PASS |
| degenerate SG = classical SG in the Boltzmann limit (eta ~ -20) (max rel.) | 0 | 1.7115e-09 | <= 1e-08 |  | PASS |
| drift limit (n_k = n_l): F = -T mu n d | 0 | 2.6860e-16 | <= 1e-13 |  | PASS |
| diffusion limit (d = 0): F = T mu (n_l - n_k) | 0 | 0 | <= 1e-14 |  | PASS |
| hole diffusion limit: F = T mu (p_k - p_l) (hole current along -grad p) | 0 | 0 | <= 1e-14 |  | PASS |
| analytic edge-flux derivatives vs central FD (2 carriers x 9 material pairs x 25 states, density-dependent mobility, 6 columns) (|FD - analytic| / max|dF|) | 0 | 2.0457e-09 | <= 1e-07 |  | PASS |
| Numba edge kernel vs NumPy reference (1e6 random edges, both carriers) (max rel.) | 0 | 0 | <= 1e-12 |  | PASS |
| Numba edge kernel throughput (NumPy reference 3.7 Medges/s) | 0 | 54.1023 | >= 5 | Medges/s | PASS |

## Figures

![bernoulli.png](bernoulli.png)

*bernoulli.png* - B, B(-x), B' on [-60, 60]; panel (c): relative error against 50-digit references over 1e-12..700 with the switch points marked - no visible jumps, errors below 1e-15 (B) and 4e-15 (B').

![sg_flux_maps.png](sg_flux_maps.png)

*sg_flux_maps.png* - (a) flux at equal quasi-Fermi potentials stays at round-off (< 1e-14) for any potential step, incl. a QFSG/SEG heterojunction; (b) flux vs quasi-Fermi difference; (c) classical SG produces an equilibrium current on a degenerate sheet (eta = 10), the degenerate scheme does not; both agree for eta = -10.

## Data files

- `sg_fd_errors.csv` - max |FD - analytic| / max|dF| per derivative column, 25 random states per case, density-dependent mobility (6 columns)

## Notes

- Derivative columns of the kernel: (psi_k, psi_l, phi_k, phi_l, phi'_k, phi'_l); the last two (other carrier) are non-zero only through a mobility that depends on the total density.
- Throughput figures are for a single run on the development machine (Numba parallel loop); they are informational.

## Assumptions introduced in this step

- A-0201: B' uses a 5-term series for |x| < 0.1 (TDD: 3 terms for |x| < 1e-3) to avoid the cancellation in 1 - x - B(x); accuracy 3.5e-15 relative everywhere.

## Known limitations

- Mobility models are synthetic in this step (density-dependent test model); the physical models and their derivatives follow in step 7.

## Tests exercising this component

- `tests/unit/test_bernoulli.py`
- `tests/unit/test_sg_edge.py`

Run: `python -m pytest -m step02`

## Regenerate

```
python -m graphen_dd.devtools.make_report step02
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
  "timestamp_utc": "2026-11-21 16:14:26"
}
```
