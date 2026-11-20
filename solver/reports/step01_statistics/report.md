# Step 01 - Carrier statistics engine

**Status:** PASS (54/54 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Fermi-Dirac sheet statistics over an arbitrary D(E) (PS 3.1): DOS models S1 (Dirac), S1b (Dirac with Gaussian disorder), S2 (gapped parabolic) and S3 (tabulated); tabulated master path (quadrature -> Hermite cubic of ln F with exact node slopes) and analytic fast paths F1, F0; verification of accuracy, derivatives, inverse, asymptotics and of the disorder calibration.

## Inputs

| Parameter | Value |
|---|---|
| T | 300 K |
| eta grid | [-60, 600]: step 0.25 / 0.02 on [-20, 40] / 0.25 (5401 nodes) |
| quadrature | composite 16-pt Gauss-Legendre, unit pieces near eta, truncation at max(eta,0)+50 |
| graphene | v_F = 1e6 m/s, g_s g_v = 4 |
| SEG | m*_e = m*_h = 0.25 m0, g_v = 1, E_g = 0.6 eV |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| F1(0) = pi^2/12 | 0.822467 | 0.822467 | rel 1e-14 |  | PASS |
| analytic F1, F0 vs scipy.quad at 8 points (max rel.) | 0 | 1.3323e-15 | <= 1e-11 |  | PASS |
| F1 reflection identity F1(e)+F1(-e) = e^2/2 + pi^2/6 | 0 | 1.2149e-15 | <= 1e-14 |  | PASS |
| table build time (one carrier, 5401 nodes) | 0 | 0.421176 | <= 5 | s | PASS |
| N_ref tabulated / N_g (S1) | 1 | 1 | rel 1e-12 |  | PASS |
| N_ref tabulated / N_c (S2) | 1 | 1 | rel 1e-12 |  | PASS |
| S1 tabulated vs analytic: F (max rel., eta in [-40, 300]) | 0 | 4.6138e-11 | <= 1e-06 |  | PASS |
| S1 tabulated vs analytic: dF (max rel.) | 0 | 1.1418e-08 | <= 1e-06 |  | PASS |
| S2 tabulated vs analytic: F (max rel., eta in [-40, 300]) | 0 | 2.5585e-11 | <= 1e-06 |  | PASS |
| S2 tabulated vs analytic: dF (max rel.) | 0 | 1.1623e-08 | <= 1e-06 |  | PASS |
| S3 table of Dirac DOS vs analytic: F (max rel., eta in [-40, 300]) | 0 | 4.6138e-11 | <= 1e-06 |  | PASS |
| S3 table of Dirac DOS vs analytic: dF (max rel.) | 0 | 1.1418e-08 | <= 1e-06 |  | PASS |
| S3 table of SEG DOS vs analytic: F (max rel., eta in [-40, 300]) | 0 | 2.5585e-11 | <= 1e-06 |  | PASS |
| S3 table of SEG DOS vs analytic: dF (max rel.) | 0 | 1.1623e-08 | <= 1e-06 |  | PASS |
| dF vs central FD, S1 analytic (max rel., eta in [-40, 300]) | 0 | 3.8508e-09 | <= 1e-06 |  | PASS |
| dlog_gamma vs central FD, S1 analytic (max abs.) | 0 | 5.3874e-09 | <= 1e-06 |  | PASS |
| dF vs central FD, S1 tabulated (max rel., eta in [-40, 300]) | 0 | 1.5634e-08 | <= 1e-06 |  | PASS |
| dlog_gamma vs central FD, S1 tabulated (max abs.) | 0 | 5.3423e-09 | <= 1e-06 |  | PASS |
| dF vs central FD, S1b (82 meV) tabulated (max rel., eta in [-40, 300]) | 0 | 1.4948e-08 | <= 1e-06 |  | PASS |
| dlog_gamma vs central FD, S1b (82 meV) tabulated (max abs.) | 0 | 5.3445e-09 | <= 1e-06 |  | PASS |
| dF vs central FD, S1p (67.9 meV) tabulated (max rel., eta in [-40, 300]) | 0 | 9.5252e-09 | <= 1e-06 |  | PASS |
| dlog_gamma vs central FD, S1p (67.9 meV) tabulated (max abs.) | 0 | 5.3322e-09 | <= 1e-06 |  | PASS |
| dF vs central FD, S2 analytic (max rel., eta in [-40, 300]) | 0 | 2.5248e-09 | <= 1e-06 |  | PASS |
| dlog_gamma vs central FD, S2 analytic (max abs.) | 0 | 5.3255e-09 | <= 1e-06 |  | PASS |
| dF vs central FD, S2 tabulated (max rel., eta in [-40, 300]) | 0 | 1.6742e-08 | <= 1e-06 |  | PASS |
| dlog_gamma vs central FD, S2 tabulated (max abs.) | 0 | 5.3109e-09 | <= 1e-06 |  | PASS |
| inverse round trip |eta(F(eta)) - eta|, S1 analytic (eta in [-40, 300] + tails -80, -61, 601, 900) | 0 | 8.8676e-12 | <= 1e-10 |  | PASS |
| inverse round trip |eta(F(eta)) - eta|, S1 tabulated (eta in [-40, 300] + tails -80, -61, 601, 900) | 0 | 4.5475e-13 | <= 1e-10 |  | PASS |
| inverse round trip |eta(F(eta)) - eta|, S1b tabulated (eta in [-40, 300] + tails -80, -61, 601, 900) | 0 | 4.5475e-13 | <= 1e-10 |  | PASS |
| inverse round trip |eta(F(eta)) - eta|, S1p tabulated (eta in [-40, 300] + tails -80, -61, 601, 900) | 0 | 2.2737e-13 | <= 1e-10 |  | PASS |
| inverse round trip |eta(F(eta)) - eta|, S2 analytic (eta in [-40, 300] + tails -80, -61, 601, 900) | 0 | 3.5527e-15 | <= 1e-10 |  | PASS |
| inverse round trip |eta(F(eta)) - eta|, S2 tabulated (eta in [-40, 300] + tails -80, -61, 601, 900) | 0 | 2.8422e-13 | <= 1e-10 |  | PASS |
| S1 ln gamma at eta = 300 vs ln(eta^2/2 + pi^2/6) - eta | -289.286 | -289.286 | rel 1e-08 |  | PASS |
| S2 ln gamma at eta = 300 vs ln(eta) - eta | -294.296 | -294.296 | rel 1e-08 |  | PASS |
| S1 ln gamma at eta = 1000 vs ln(eta^2/2 + pi^2/6) - eta | -986.878 | -986.878 | rel 1e-08 |  | PASS |
| S2 ln gamma at eta = 1000 vs ln(eta) - eta | -993.092 | -993.092 | rel 1e-08 |  | PASS |
| Boltzmann limit |gamma - 1| at eta = -20, S1 | 0 | 5.1529e-10 | <= 1e-08 |  | PASS |
| Boltzmann limit |gamma - 1| at eta = -20, S1b (82 meV) | 0 | 9.6705e-10 | <= 1e-08 |  | PASS |
| Boltzmann limit |gamma - 1| at eta = -20, S2 | 0 | 1.0306e-09 | <= 1e-08 |  | PASS |
| Boltzmann limit |gamma - 1| at eta = -50, S1p (S1p correction ~ exp(eta + 1.5 s^2)/4, s = sigma/kT = 2.6) | 0 | 0 | <= 1e-08 |  | PASS |
| tail joins at eta = -60 and 600: |jump of ln gamma| | 0 | 1.9933e-09 | <= 1e-08 |  | PASS |
| dF > 0 everywhere (S1, S1b, S1p, S2 tabulated, eta in [-70, 700]) | true | true | - |  | PASS |
| S1p puddle average (Gauss-Hermite + table) vs scipy.quad at 8 points (max rel.) | 0 | 2.7423e-14 | <= 1e-10 |  | PASS |
| sigma_p reproducing n + p = 5e11 cm^-2 at eta = 0 (S1p, 300 K), numeric vs closed form (TDD criterion with the owner-approved S1p model (DEV-003); closed form sigma^2/(pi hbar^2 v^2) + 2 n_i) | 67.8724 | 67.8724 | abs 1 | meV | PASS |
| S1p default sigma_p: n + p at eta = 0 | 5.0000e+11 | 5.0000e+11 | rel 1e-08 | cm^-2 | PASS |
| S1p vs S1b (same sigma): C_q(E_F), E_F in [-0.5, 0.5] eV (max rel.; identical average DOS) | 0 | 2.7606e-09 | <= 1e-06 |  | PASS |
| S1p vs S1b (same sigma): net charge p - n (max abs. / max |p - n|) | 0 | 2.6420e-13 | <= 1e-06 |  | PASS |
| SEG n_i at midgap (tabulated S2) | 2.5000e+07 | 2.4635e+07 | rel 0.02 | cm^-2 | PASS |
| SEG n_i = p_i at midgap (symmetric masses) | 1 | 1 | rel 1e-10 |  | PASS |
| C_q,min clean graphene (tabulated) vs Appendix A | 0.844 | 0.84374 | rel 0.005 | uF/cm^2 | PASS |
| C_q,min clean: tabulated vs closed form 4e^2 kT ln2/(pi hbar^2 v^2) | 0.0084374 | 0.0084374 | rel 1e-08 | F/m^2 | PASS |
| clean n_i (tabulated) vs N_g pi^2/12 | 8.0771e+14 | 8.0771e+14 | rel 1e-08 | m^-2 | PASS |
| C_q,min of S1p (sigma_p = 67.9 meV), TDD observer value 'approx. 1.5' (DEV-003) | 1.5 | 1.54248 | rel 0.1 | uF/cm^2 | PASS |
| C_q(n = 1e13 cm^-2, 300 K) vs T = 0 value 8.69 uF/cm^2 | 8.6856 | 8.61516 | rel 0.01 | uF/cm^2 | PASS |

## Figures

![n_vs_eta.png](n_vs_eta.png)

*n_vs_eta.png* - n(eta) for S1/S1b/S2 with Boltzmann and degenerate asymptotes; panel (b) shows that the tabulated path reproduces F1, F0 below the 1e-6 tolerance everywhere on [-40, 300].

![dos_occupation.png](dos_occupation.png)

*dos_occupation.png* - D(E) of the clean and broadened Dirac cone (shading at E_F = 0: broadening fills the Dirac point) and of SEG (log scale, shading at E_F = 0.2 eV: electrons ~e^-4, holes ~e^-19 relative to the band DOS); Fermi functions at E_F = 0, 0.2, 0.4 eV.

![cq_vs_n.png](cq_vs_n.png)

*cq_vs_n.png* - C_q(n) with finite minima: 0.844 uF/cm^2 (clean, Appendix A) and 1.54 uF/cm^2 for the default S1p disorder (TDD observer value approx. 1.5); 82 meV (1.77) shown for reference; all curves join the T = 0 sqrt(n) line.

## Data files

- `statistics_table.csv` - F, dF, ln gamma at selected eta (N_ref: S1 = N_g, S2 = N_c)

## Notes

- DEV-003 (resolved, option C): the TDD value sigma_p = 82 meV follows from the T = 0 relation n0 = sigma^2/(pi hbar^2 v_F^2); with the S1b DOS convolution it gives n + p = 3.853e+11 cm^-2 at 300 K.  The puddle-averaged model S1p reproduces n0 = 5e11 cm^-2 at 300 K with sigma_p = 67.87 meV and C_q,min = 1.542 uF/cm^2; it is the default for disordered graphene.

## Assumptions introduced in this step

- A-0101: statistics normalisation N_ref = int g(eps) exp(-eps/kT) deps (Boltzmann effective density) for every DOS, so that gamma -> 1 for eta -> -inf; S1: N_ref = N_g, S2: N_ref = N_c (TDD leaves N_ref open for tabulated DOS).
- A-0102: S1b splits electrons/holes at the global Dirac point (TDD 4.4 integration limits E_ref).
- A-0103: TabulatedDOS beyond the table: 'constant' (default) or 'linear' extension, clipped at 0.
- A-0105: disordered graphene uses model S1p (puddle-averaged clean-cone densities; owner decision DEV-003 option C); sigma_p is derived from n0 at the simulation temperature: n0 = sigma^2/(pi hbar^2 v_F^2) + 2 n_i(T) (n0 = 5e11 cm^-2 -> sigma_p = 67.87 meV at 300 K).  S1b remains available.
- A-0104: tabulated ln F uses cubic Hermite interpolation with exact quadrature slopes (C^1) instead of a PCHIP fit; tails: Boltzmann (eta < -60) and power law (eta > 600), value- and slope-continuous.

## Known limitations

- Band tails / localized states (S4, charge only) belong to the charge-sheet models of step 9.
- Disorder broadening is implemented in closed form for the Dirac cone only; other broadened DOS must be supplied as tables (S3).

## Tests exercising this component

- `tests/unit/test_fermi.py`
- `tests/unit/test_dos.py`
- `tests/unit/test_statistics.py`

Run: `python -m pytest -m step01`

## Regenerate

```
python -m graphen_dd.devtools.make_report step01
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
  "timestamp_utc": "2026-11-20 21:48:59"
}
```
