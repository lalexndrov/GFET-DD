# Step 05 - Coupled core: Poisson + sheet DD on a planar GFET

**Status:** PASS (8/8 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

First solution of the complete mixed-dimensional system: bulk Poisson and electron/hole continuity on Gamma solved together by Newton with the analytic coupled Jacobian, bias continuation with secant predictor, Gummel fallback, terminal currents from reactions/exchange terms, hook bus with Newton telemetry and spy diagnostics.

## Inputs

| Parameter | Value |
|---|---|
| long-channel GFET | L_g = 1 um, gate overlapping the sheet by 100 nm, HfO2 17.64 nm, 300 nm SiO2, ideal contacts, graphene S1, mu = 1000 cm^2/Vs, no velocity saturation |
| D1-like GFET | L_c = 100, L_acc = 250, L_g = 250 nm, metal gate block + air, lumped contacts R_C W = 500 ohm um, graphene S1p (n0 = 5e11), mu = 1000 cm^2/Vs |
| W | 1 um; gate work function = Phi0 (V_CNP = 0) |
| model limits of this step | no recombination (step 6), constant mobility (step 7) |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| T-3 equilibrium: max edge current with random sheet charges and electrode work functions (3 trials, coupled Newton at V = 0; |F_kl| / (max T max(n+p))) | 0 | 1.3883e-15 | <= 1e-12 |  | PASS |
| long-channel GFET (L_g = 1 um) vs gradual-channel model with C_ox - C_q series, V_DS = 10 mV, V_G in [-1, 1] V (max rel.) | 0 | 0.0136323 | <= 0.02 |  | PASS |
| deviation scales as 1/L (sheet-end electrostatics): dev(2 um)/dev(1 um) (dev at 1/2/4 um = 1.36e-02, 6.77e-03, 4.12e-03) | 0.5 | 0.496601 | abs 0.1 |  | PASS |
| current conservation |I_S + I_D| / |I_D| at V_DS = 1 V (V_G = -0.5, 0, 0.5 V) | 0 | 3.0441e-15 | <= 1e-08 |  | PASS |
| quadratic convergence of the last three Newton iterations (V_G = 0.5, V_DS -> 1 V) (q = ln(r_k+1/r_k)/ln(r_k/r_k-1)) | 2 | 1.90335 | abs 0.5 |  | PASS |
| hook bus delivered bias-step, linear-solve and Newton-iteration events (40 steps, 165 solves, 206 iterations) | true | true | - |  | PASS |
| ordering invariance: vertex-interleaved permutation gives the same solution (both converged) (max |du| [U_T]; Newton 5 / 5 it.) | 0 | 1.6875e-14 | <= 1e-10 |  | PASS |
| Gummel (4 sweeps) + Newton reaches the Newton solution (both converged) (Newton from Gummel: 3 it. vs 5 direct) | 0 | 1.7453e-13 | <= 1e-10 |  | PASS |

## Figures

![spy_coupled.png](spy_coupled.png)

*spy_coupled.png* - coupled Jacobian of the D1-like GFET: field-blocked [psi | phi_n | phi_p] with block overlay (left) and after RCM (right); the Gamma blocks are a thin border of the psi block.

![newton_convergence.png](newton_convergence.png)

*newton_convergence.png* - residual norms of the psi, phi_n, phi_p blocks; quadratic tail, damping only in early iterations.

![transfer_vs_analytic.png](transfer_vs_analytic.png)

*transfer_vs_analytic.png* - long-channel GFET vs the charge-sheet model: agreement within 1.4 % (criterion 2 %); the residual deviation is the 1/L sheet-end electrostatics.

![gamma_cuts_gfet.png](gamma_cuts_gfet.png)

*gamma_cuts_gfet.png* - psi, quasi-Fermi potentials, densities and currents along Gamma at V_G = V_CNP and V_CNP +- 0.5 V (V_DS = 1 V); the total current is constant along s (discrete conservation).

![psi_field_gfet.png](psi_field_gfet.png)

*psi_field_gfet.png* - 2D potential of the biased GFET (gate block, drain-side potential rise).

## Data files

- `newton_telemetry.csv` - all Newton iterations of the V_DS ramps

## Notes

- The systematic +1.4 % at L_g = 1 um is the 2D electrostatics at the sheet ends (the gate field beyond the sheet terminates on its edge, raising the density there); it scales as 1/L and is nearly mesh independent (h = 10 -> 5 nm: 1.36 -> 1.27 %), i.e. it is not a discretisation error.
- Robustness probe (natural-monotonicity damping): a direct 0 -> 0.6 V drain step without continuation converges in 10 iterations ('converged'); with the earlier residual-norm line search the same step stalled, because the Poisson and continuity rows of F have very different magnitudes.
- Without recombination (step 6) electrons and holes carry independent currents; in the V_DS = 1 V cuts the drain side turns p-type while the electron current saturates.  The Newton solves nevertheless converge at every continuation step.
- MPI: the channel-length study (three independent devices) runs through parallel_map.

## Assumptions introduced in this step

- A-0501: T-3 criterion ||J|| < 1e-12 is applied to the edge currents normalised by max T_kl * max(n + p) (scaled units).
- A-0502: bias continuation: dV_max = 0.1 V, growth x1.5 after <= 4 Newton iterations, halving on failure, secant predictor (TDD 5.6 item 2).
- A-0503: Newton line search: componentwise-bounded direction first, globally scaled Newton direction as fallback; failure after 5 consecutive iterations without residual decrease (lets the continuation shrink).

## Known limitations

- none

## Tests exercising this component

- `tests/unit/test_coupled_gfet.py`
- `tests/unit/test_continuation_hooks.py`

Run: `python -m pytest -m step05`

## Regenerate

```
python -m graphen_dd.devtools.make_report step05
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
  "timestamp_utc": "2026-11-20 21:49:31"
}
```
