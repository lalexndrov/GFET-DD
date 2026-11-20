# Step 03 - Sheet graph and sheet-only transport (graphene resistor)

**Status:** PASS (16/16 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

First use of the transport half of the core on a 1D sheet graph: polyline SheetGraph, field-blocked DoF map, fixed CSR pattern with scatter maps, SheetDD contributions (degenerate SG edges, ideal and lumped line contacts), damped Newton and the SciPy SuperLU backend.  psi on Gamma is prescribed.

## Inputs

| Parameter | Value |
|---|---|
| sheet | graphene S1 (clean Dirac), L = 1000 nm, W = 1 um, mu_n = mu_p = 1000 cm^2/Vs |
| contacts | ideal (Dirichlet phi) and lumped line contact R_C W = 500 ohm um |
| scaling | L0 = 1 nm, N0 = 1e12 cm^-2, mu0 = 1000 cm^2/Vs, U_T = 25.85 mV |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| Ohm's law, degenerate sheet (eta_n = 5), ideal contacts: I = e(n mu_n + p mu_p) V W / L (V = 0.1 V, Newton 6 it. from a perturbed start) | 2.2256e-05 | 2.2256e-05 | rel 1e-08 | A | PASS |
| current conservation |I_S + I_D| / |I_D|, ideal contacts | 0 | 0 | <= 1e-12 |  | PASS |
| edge current constant along the sheet, ideal contacts | 0 | 3.7772e-14 | <= 1e-10 |  | PASS |
| Ohm's law, degenerate sheet (eta_n = 5), lumped contacts: I = V / (R_sheet + 2 R_C) (V = 0.1 V, Newton 7 it. from a perturbed start) | 1.8204e-05 | 1.8204e-05 | rel 1e-08 | A | PASS |
| current conservation |I_S + I_D| / |I_D|, lumped contacts | 0 | 1.9735e-16 | <= 1e-12 |  | PASS |
| edge current constant along the sheet, lumped contacts | 0 | 4.3613e-14 | <= 1e-10 |  | PASS |
| observed order of the terminal current (non-linear psi, degenerate statistics) (fit over h = 25 ... 1.56 nm vs. reference N = 40961) | 2 | 2.00014 | abs 0.1 |  | PASS |
| all mesh-ladder Newton solves converged | true | true | - |  | PASS |
| analytic Jacobian vs central FD (both contact kinds, random states) (max abs. difference / max |J|) | 0 | 1.0030e-09 | <= 1e-07 |  | PASS |
| nnz of the pattern = 2(3N - 2) + 2N (two tridiagonal blocks + n-p diagonals) | 164 | 164 | abs 0 |  | PASS |
| bandwidth of the phi_n block (arc-length numbering) | 1 | 1 | abs 0 |  | PASS |
| pattern structurally symmetric | true | true | - |  | PASS |
| scatter-map assembly vs COO reference assembly | 0 | 0 | <= 1e-14 |  | PASS |
| Jacobian object persistent across evaluations (same data buffer) | true | true | - |  | PASS |
| Newton converged at every ramp step 0.1 -> 0.5 V (iterations per step [7, 6, 7, 5, 5]) | true | true | - |  | PASS |
| quadratic convergence: q = ln(r_k+1/r_k)/ln(r_k/r_k-1) of the last reductions above round-off | 2 | 2.17696 | abs 0.5 |  | PASS |

## Figures

![spy_sheet_only.png](spy_sheet_only.png)

*spy_sheet_only.png* - two tridiagonal SG blocks (bandwidth 1) and the diagonal n-p coupling blocks (structural, used by recombination and the contact conductance split); nnz annotated per block.

![resistor_profiles.png](resistor_profiles.png)

*resistor_profiles.png* - phi, n, p and currents along s at V_D = 0.1 and 0.5 V; currents are constant along s to round-off (discrete conservation); at 0.5 V the drain side turns p-type.

![convergence_order.png](convergence_order.png)

*convergence_order.png* - second-order convergence of the terminal current of the SG scheme with degenerate statistics (reference N = 40961).

## Data files

- `newton_history.csv` - Newton history of the last ramp step (0.4 -> 0.5 V), uniform psi (eta_n,S = 5), N = 201

## Notes

- Without the bias ramp, a direct Newton solve at V = 0.5 V from the linear initial guess stops after 5 iterations ('damping stagnation'): the quasi-Fermi formulation is exponentially sensitive in the depleted drain region (n ~ e^-14 N_g).  Bias continuation (nonlinear/continuation.py, step 5) is the remedy; here the ramp is a plain loop.
- The resistor has no recombination yet (step 6): electrons and holes carry independent, separately conserved currents; at V = 0.5 V the drain end of the uniform-psi sheet becomes hole dominated.
- MPI: the mesh-convergence ladder is evaluated with parallel_map (independent solves).
- SciPy SuperLU cannot reuse a symbolic factorisation; ReusePolicy.PATTERN reuses the CSR->CSC data permutation only (full pattern reuse with the step-12 backends).

## Assumptions introduced in this step

- A-0301: vertex mobility for the conductance split of lumped contacts = mean of the incident edge mobilities.
- A-0303: Newton residual floor = max(1e-14, 64 eps ||sum |contributions| ||, 16 eps || |J| |u| ||): the residual cannot drop below the resolution of the unknowns (observed at N = 40961, h = 0.024 nm); updates are bounded componentwise, |du_i| <= 5 U_T (TDD 5.6 item 3).
- A-0302: SheetGraph stores scaled lengths (L0); the polyline normal is the tangent rotated by +90 deg and flipped towards the 'up' direction (gate side, default +z).

## Known limitations

- none

## Tests exercising this component

- `tests/unit/test_sheet_graph.py`
- `tests/unit/test_pattern.py`
- `tests/unit/test_sheet_resistor.py`

Run: `python -m pytest -m step03`

## Regenerate

```
python -m graphen_dd.devtools.make_report step03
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
  "timestamp_utc": "2026-11-20 21:49:10"
}
```
