# Step 10 - Gapped statistics and heterojunctions (SEG / QFSG)

**Status:** PASS (12/12 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Vertex-wise sheet materials with automatic heterojunction-edge detection; thermionic (TE) and thermionic-field-emission (TFE) junction kernel with exact derivatives as the production treatment of abrupt QFSG/SEG offsets (the effective-potential SG flux remains available); continuation in the band offsets; statistics-consistent SRH defaults for SEG; verification on an ideal long-channel SEG FET.

## Inputs

| Parameter | Value |
|---|---|
| SEG (S2) | m* 0.25, E_g 0.6 eV, chi 4.3 eV (dE_C = 0.2, dE_V = 0.4 eV vs. QFSG); SRH tau 1 ns, midgap |
| QFSG | graphene S1p, sigma_pol = -8.08e-3 C/m^2 (p = 5e12 at V = 0, step 9), mu 3000 cm^2/Vs |
| TFE | WKB triangular barrier, m_t = m* of the barrier side, field over l_F = 5 nm |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| TE/TFE junction flux at equal quasi-Fermi potentials (random psi) | 0 | 0 | <= 1e-15 |  | PASS |
| TFE junction kernel derivatives (psi_k, psi_l, phi_k, phi_l, psi_m) vs FD (max relative) | 0 | 1.1380e-09 | <= 1e-06 |  | PASS |
| TE limit: QFSG/SEG/QFSG current vs analytic two-junction series, dE_V = 0.4 eV (max rel., V = +-0.03, +-0.1 V) | 0 | 2.3757e-04 | <= 0.02 |  | PASS |
| extracted barrier = dE_V - |E_F,QFSG| (dE_V = 0.4 eV, p_QFSG = 5e+12) | 152.511 | 152.416 | abs 2 | meV | PASS |
| TE limit: QFSG/SEG/QFSG current vs analytic two-junction series, dE_V = 0.2 eV (max rel., V = +-0.03, +-0.1 V) | 0 | 5.5162e-04 | <= 0.02 |  | PASS |
| extracted barrier = dE_V - |E_F,QFSG| (dE_V = 0.2 eV, p_QFSG = 1e+12) | 114.589 | 114.736 | abs 2 | meV | PASS |
| T-12 TE junction current change for h_j = 1.25 -> 0.625 nm (5 -> 2.5: 0.133, 2.5 -> 1.25: 0.052) | 0 | 0.0112467 | <= 0.02 |  | PASS |
| T-12 TFE junction current change for h_j = 1.25 -> 0.625 nm (5 -> 2.5: 0.052, 2.5 -> 1.25: 0.012) | 0 | 0.00419565 | <= 0.02 |  | PASS |
| continuation in the band offsets (0 -> 1) reaches the direct equilibrium (max |dpsi|) | 0 | 2.9310e-14 | <= 1e-08 | U_T | PASS |
| T-10 V_T (E_c = E_Fn at mid-channel) vs analytic charge balance | 597.722 | 597.283 | abs 10 | mV | PASS |
| T-10 subthreshold swing (E_c - E_Fn > 6 kT at mid-channel) (kT ln10/e = 59.53; floating substrate (C_b = 0)) | 60 | 60.5642 | abs 1 | mV/dec | PASS |
| T-10 I_on/I_off in a 1 V window (window [-0.602, +0.398] V; [V_T - 0.5, V_T + 0.5]: 1.4e+02 (V_T at E_c = E_Fn is in strong inversion, n = N_c ln 2 = 1.9e12 cm^-2)) | 1.0000e+06 | 5.2983e+08 | >= 1e+06 |  | PASS |

## Figures

![junction_mesh_dependence.png](junction_mesh_dependence.png)

*junction_mesh_dependence.png* - QFSG/SEG/QFSG switch (V_G = -0.6 V, V_D = -0.3 V): drain current vs. junction mesh spacing for SG, TE and TFE junction treatments (T-12).

![seg_transfer_ideal.png](seg_transfer_ideal.png)

*seg_transfer_ideal.png* - Ideal long-channel SEG n-FET (L_g = 1 um, EOT 4.3 nm, n+ access by fixed donors 1e13 cm^-2): transfer characteristic (T-10).

![band_diagram_seg.png](band_diagram_seg.png)

*band_diagram_seg.png* - E_c, E_v (solid), E_Fn (dashed), E_Fp (dotted) along the SEG n-FET at V_DS = 50 mV in the off state, at V_T and in the on state.

![seg_vs_zhao_fig4.png](seg_vs_zhao_fig4.png)

*seg_vs_zhao_fig4.png* - Model-to-model: S2 sheet resistivity vs. Zhao 2024 Fig. 4a at 300 K (E_F = e V_g, ideal dielectric).

## Notes

- Junction current |I_D| [A/m] at V_G = -0.6 V, V_D = -0.3 V for h_j = 5, 2.5, 1.25, 0.625 nm: SG [235.289, 233.156, 231.841, 231.205]; TE [24.73, 21.429, 20.322, 20.093]; TFE [47.119, 44.658, 44.142, 44.327]. The SG flux is mesh-insensitive here because it makes the junction transparent (effective velocity mu dE/(e h) >> v_2D); it overestimates the TE current by a factor 11.5.
- Zhao Fig. 4a (300 K): peak 1.089e+09 ohm/sq at +0.090 V; S2: peak 3.167e+07 ohm/sq (ratio 34.4); S2 on/off over [-1, 1] V: 1.29e+06 (Zhao: > 1e6).

## Assumptions introduced in this step

- A-1001: both emission terms of the TE kernel use the barrier-side statistics N_b G_b and emission velocity sqrt(kT/(2 pi m*)) (2 v_F/pi for a Dirac barrier side), so the flux vanishes exactly at equal quasi-Fermi potentials for dissimilar DOS (the TDD form with per-side DOS does not).
- A-1002: TFE is energy-resolved with Fermi occupancy below the barrier top, WKB triangular-barrier transmission and a tunnelling window equal to the band-edge step between the two sides (m_t = barrier-side carrier mass).
- A-1003: the barrier is evaluated at the material interface, i.e. the junction-edge midpoint (psi_b = (psi_k + psi_l)/2), consistent with vertex-centred dual cells; the vertex value converges only to first order (T-12 study: 60 -> 22 A/m for h_j = 5 -> 0.31 nm).
- A-1004: F_loc for TFE is the mean field over l_F = 5 nm on the barrier side (one-edge fields sample the near-singular junction field: TFE current then grows without bound under refinement).
- A-1005: SRH default for SEG: tau_n = tau_p = 1 ns, midgap trap, n1/p1 from the material statistics.

## Known limitations

- Zhao Fig. 4a: the S2 parabolic DOS (m* = 0.25, 1e14 eV^-1 cm^-2) gives a 34x lower peak and ~3x lower band resistivity than Zhao's calculated DOS at 300 K (their T dependence implies an effective gap of ~0.69 eV); the abscissa of Fig. 4a is the gate voltage with an unspecified ideal-dielectric capacitance, so E_F = e V_g is an approximation. The D3 benchmark will use the tabulated DOS (S3) for the model-to-model comparison.
- TFE image-force barrier lowering is not implemented (off by default per TDD).

## Tests exercising this component

- `tests/unit/test_hetero.py`

Run: `python -m pytest -m step10`

## Regenerate

```
python -m graphen_dd.devtools.make_report step10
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
  "timestamp_utc": "2026-11-21 16:18:01"
}
```
