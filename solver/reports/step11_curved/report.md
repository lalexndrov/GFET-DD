# Step 11 - Curved Gamma, conformal offsets, rotated tensors

**Status:** PASS (24/24 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Curved transport sheet on the built-in mesh: analytic bend profiles with exact R_min/slope validity checks, exact offset rows for the conformal gate stack, blended substrate/air rows, exported analytic layer-normal field for rotated uniaxial permittivities, arc-length parametrization of Gamma and local gate-capacitance extraction; verification against curved resistors, coaxial electrostatics and the coaxial-shell capacitance law.

## Inputs

| Parameter | Value |
|---|---|
| profiles | sin^2 bend z = A sin^2(pi (x - x0)/L_bend); ArcTrain R = 50 nm, theta0 = 50 deg (constant |curvature|); validity R_min >= max(50 nm, t_shell + 2 nm), slope <= tan 60 deg |
| mesh mapping | conformal layers: exact offsets Gamma + d n; other rows blended linearly to the flat box top/bottom; regions/x-ranges in logical coordinates |
| dielectrics | HfO2 16 (isotropic), hBN eps_normal 3.76 / eps_inplane 6.9 follow_offset_surface |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| R_min(exact) of the sin^2 bend, A = 40 nm, L_bend = 150/200/250/500 nm vs TDD 3.8 table (28/51/79/317 nm, rounded) | 0 | 0.496583 | <= 0.6 | nm | PASS |
| profile with R_min = 28 nm < 50 nm is rejected | true | true | - |  | PASS |
| conformal oxide rows = exact offsets Gamma + d n(x) (curved GFET, A = 40 nm) | 0 | 0 | <= 1e-10 | nm | PASS |
| flat profile maps onto the planar layered mesh | 0 | 0 | <= 0 | nm | PASS |
| Gamma resolution on the bend h_Gamma <= R_min/10 (MR-3) | 7.91572 | 5.59538 | <= 7.91572 | nm | PASS |
| T-5 ripple resistor (ideal contacts) = straight resistor with the same edge lengths (V_D = 0.5 V, psi(s) non-uniform, h = 0.25 nm) | 0 | 0 | <= 1e-12 |  | PASS |
| T-5 ripple resistor (ideal contacts) = straight resistor of equal analytic arc length (chord vs. arc: O((h/R)^2)) | 0 | 4.6328e-09 | <= 1e-06 |  | PASS |
| T-5 ripple resistor (lumped contacts) = straight resistor with the same edge lengths (V_D = 0.5 V, psi(s) non-uniform, h = 0.25 nm) | 0 | 6.6613e-16 | <= 1e-12 |  | PASS |
| T-5 ripple resistor (lumped contacts) = straight resistor of equal analytic arc length (chord vs. arc: O((h/R)^2)) | 0 | 6.5497e-10 | <= 1e-06 |  | PASS |
| T-5 arc resistor (ideal contacts) = straight resistor with the same edge lengths (V_D = 0.5 V, psi(s) non-uniform, h = 0.25 nm) | 0 | 3.7526e-14 | <= 1e-12 |  | PASS |
| T-5 arc resistor (ideal contacts) = straight resistor of equal analytic arc length (chord vs. arc: O((h/R)^2)) | 0 | 8.8482e-09 | <= 1e-06 |  | PASS |
| T-5 arc resistor (lumped contacts) = straight resistor with the same edge lengths (V_D = 0.5 V, psi(s) non-uniform, h = 0.25 nm) | 0 | 0 | <= 1e-12 |  | PASS |
| T-5 arc resistor (lumped contacts) = straight resistor of equal analytic arc length (chord vs. arc: O((h/R)^2)) | 0 | 3.6055e-10 | <= 1e-06 |  | PASS |
| T-6 charged semicircular sheet: psi L_inf error order (2.8e-04, 7.1e-05, 1.8e-05 (relative to psi_sheet)) | 2 | 1.99984 | abs 0.1 |  | PASS |
| T-6 induced charge on the inner / outer electrode vs analytic (finest mesh) (dQ_a = 2.6e-06, dQ_b = -4.7e-06) | 0 | 4.7155e-06 | <= 0.005 |  | PASS |
| T-6 Newton converged on all meshes | true | true | - |  | PASS |
| coaxial capacitor, radially oriented hBN (eps_r = eps_normal = 3.76): C = 2 pi eps0 eps_r/ln(b/a) (n_r x n_theta = 32 x 256; 16x128: 1.1e-03, 64x512: 6.9e-05) | 0 | 2.7498e-04 | <= 0.001 |  | PASS |
| coaxial capacitor, isotropic SiO2 reference | 0 | 2.6100e-04 | <= 0.001 |  | PASS |
| local C_ox at a hill (R = 50 nm, t = 17.6 nm, HfO2) vs coaxial t/(R ln(1 + t/R)) | 1.16717 | 1.1672 | rel 0.02 |  | PASS |
| local C_ox in a valley (R = 50 nm, t = 17.6 nm, HfO2) vs coaxial t/(R ln(R/(R - t))) | 0.811313 | 0.811853 | rel 0.02 |  | PASS |
| local C_ox at a hill (R = 50 nm, t = 17.6 nm, hBN) vs coaxial t/(R ln(1 + t/R)) | 1.16717 | 1.16683 | rel 0.02 |  | PASS |
| local C_ox in a valley (R = 50 nm, t = 17.6 nm, hBN) vs coaxial t/(R ln(R/(R - t))) | 0.811313 | 0.813692 | rel 0.02 |  | PASS |
| T-14 curved stack (A = 40 nm): HfO2 thickness along the Gamma normal under the gate (41 vertices, t_ox = 17.641 nm) | 0 | 3.7121e-04 | <= 0.05 | nm | PASS |
| T-14 curved stack: gate electrode distance along the Gamma normal | 0 | 3.7121e-04 | <= 0.05 | nm | PASS |

## Figures

![curved_mesh.png](curved_mesh.png)

*curved_mesh.png* - Mapped built-in mesh: Gamma (red) with the exact offset rows of the HfO2 shell (blue: t_ox), blended SiO2/air rows and the conformal gate block.

![curved_vs_straight_IV.png](curved_vs_straight_IV.png)

*curved_vs_straight_IV.png* - T-5: sheet-only I-V of the curved ripple resistor vs. the straight resistor of equal analytic arc length (psi(s) = 5 + V_D s/L + 2 sin(2 pi s/L) in U_T, h = 0.5 nm).

![t6_coaxial_sheet.png](t6_coaxial_sheet.png)

*t6_coaxial_sheet.png* - T-6: charged semicircular sheet (r_s = 50 nm, sigma = 8.75e-4 C/m^2, SiO2) between grounded coaxial electrodes a = 20 nm, b = 100 nm.

![local_cox_vs_s.png](local_cox_vs_s.png)

*local_cox_vs_s.png* - Local gate capacitance of a conformal shell (Gamma metallic, stack top = gate) vs. the coaxial-shell law with the local radius of curvature.

![curvature_sweep_preview.png](curvature_sweep_preview.png)

*curvature_sweep_preview.png* - Curved GFET (graphene S1p, EOT 4.3 nm, R1 1 ps): transfer curves and electron density under the gate for A = 0, 20, 40 nm (sin^2 bend under the gate).

![field_crowding.png](field_crowding.png)

*field_crowding.png* - |E| (log scale) and D-field lines at the source-side gate edge and the start of the bend (A = 40 nm, V_G = 1 V, V_DS = 0.1 V); Gamma in red, gate masked.

## Notes

- T-5 ripple, curved vs. analytic arc length: |dI/I| = 2.96e-07 (h = 2.0 nm), 7.42e-08 (h = 1.0 nm), 1.85e-08 (h = 0.5 nm), 4.63e-09 (h = 0.25 nm); order 2.00
- Coaxial hBN with a fixed in-plane axis instead of the radial layer normal: C changes by +39.1 % (orientation matters at first order).
- hBN shell with a fixed z axis instead of the offset-surface normal: C_ox/C_planar = 1.310 (hill), 0.688 (valley), up to 1.539 on the 50 deg slopes (rotated: 1.167 / 0.814).
- Curved GFET (L_g = 250 nm, bend L_bend = 250 nm under the gate, V_DS = 0.1 V): arc length 950.0 nm (A = 0), 953.9 nm (A = 20), 965.1 nm (A = 40); I_D(V_G = 1 V) = 9.329 uA, 9.318 uA, 9.297 uA.

## Assumptions introduced in this step

- A-1101: rows outside the conformal shell (substrate, air) are blended linearly between the offset of the shell boundary and the flat box bottom/top; region overrides (gate block, pads) and x-ranges are logical coordinates, so the gate follows the stack top and its end faces follow mapped columns (normal to Gamma inside the shell) instead of being vertical.
- A-1102: the exported layer-normal field is the analytic offset-surface normal n(xi) in the shell and the normal of the mapped row elsewhere (used by follow_membrane, D3 membrane mode); 'fixed' axes are unchanged. Supersedes the nearest-Gamma-normal fallback of A-0404 for built-in meshes.
- A-1103: local C_ox(s) is defined with Gamma as a metallic sheet (C_q -> infinity) and every other electrode grounded; the vertex reaction divided by the polyline dual length gives the charge per unit sheet area.
- A-1104: Gamma vertices of the curved built-in mesh are uniform in the logical coordinate x (spacing h sqrt(1 + z'^2) along the arc); MR-3 (h <= R/10) is checked on the actual edge lengths.

## Known limitations

- Strain hook (PS 3.4, optional; default f_adh = 0) and the D3 facet-mode relabelling are not implemented; both enter only through position-dependent band parameters and follow with the D3 deck (step 21).
- Only single-valued profiles z(x) on the built-in mesh; closed or overhanging sheets need the gmsh path (step 15).  The T-6 circle uses a polar mesh with a semicircular Gamma and Neumann symmetry sides.

## Tests exercising this component

- `tests/unit/test_curved.py`

Run: `python -m pytest -m step11`

## Regenerate

```
python -m graphen_dd.devtools.make_report step11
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
  "timestamp_utc": "2026-11-21 16:18:18"
}
```
