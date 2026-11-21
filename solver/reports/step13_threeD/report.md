# Step 13 - 3D/2D path on a built-in extruded mesh

**Status:** PASS (17/17 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

P1 tetrahedra with tensor permittivity, conforming y-extrusion of the built-in 2D meshes, triangulated transport sheets (cotangent transmissibilities, mixed Voronoi areas, area-weighted normals, RCM numbering, line contacts with dual lengths along the contact), surface Delaunay check/flip, 3D environment probe, 3D footprints and offset sheets; the core (SheetDD, assembler, Newton, linear solvers) is unchanged and dimension-agnostic (EQ-1).

## Inputs

| Parameter | Value |
|---|---|
| 3D devices | y-invariant extrusions of the step-11/12 GFETs, width 20 nm, Neumann side walls, line contacts at both sheet ends (lumped R_C W = 500 ohm um) |
| MMS | sphere: -Lap u + u = f, u = x^2 - y^2 (icosphere levels 1-5); cylinder: Laplace, u = cos(2 theta) cosh(2y/R), Dirichlet end circles |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| structured rectangle surface mesh: dual areas = h_x h_y (halves/quarters on the boundary) | 0 | 0 | <= 1e-12 |  | PASS |
| structured rectangle surface mesh: T_kl = h_y/h_x, h_x/h_y, 0 on diagonals (half on the boundary) | 0 | 0 | <= 1e-12 |  | PASS |
| equilateral mesh: interior T_kl = 1/sqrt(3), dual area sqrt(3)/2 h^2 | 0 | 8.8818e-16 | <= 1e-12 |  | PASS |
| icosphere: mixed Voronoi areas sum to the polyhedral area (vs 4 pi R^2: -4.8e-03 (level 3)) | 0 | 0 | <= 1e-13 |  | PASS |
| MR-2: negative transmissibilities detected on a perturbed mesh and removed by Delaunay flips (46 negative edges -> 0 after 46 flips; area preserved) | true | True | - |  | PASS |
| T-8 sphere: observed L2 order of the surface FV operator (1.41e-01, 3.62e-02, 9.06e-03, 2.26e-03, 5.66e-04) | 2 | 2.00792 | abs 0.1 |  | PASS |
| T-8 cylinder: observed L2 order (Dirichlet ends) (4.83e-01, 1.22e-01, 3.07e-02, 7.68e-03) | 2 | 1.99707 | abs 0.1 |  | PASS |
| sheet resistor on a cylinder (nonlinear SG, V = 0.3 V) = 2D/1D resistor x polygon perimeter (I = 2.2396e-05 A) | 0 | 1.1102e-16 | <= 1e-10 |  | PASS |
| T-7 EQ-1: I_3D/2D = W I_2D/1D, planar GFET, V_G 0-1 V (N_3D = 23493; psi y-variation on Gamma 0.37 mV, max 11.6 mV at the gate corners; conservation 2.2e-15) | 0 | 3.7418e-06 | <= 0.01 |  | PASS |
| T-7 EQ-1: I_3D/2D = W I_2D/1D, curved (A = 40 nm) GFET, V_G 0-1 V (N_3D = 23493; psi y-variation on Gamma 0.73 mV, max 12.3 mV at the gate corners; conservation 2.2e-15) | 0 | 4.2271e-06 | <= 0.02 |  | PASS |
| T-14 3D (extruded D2 stack): WSe2 / HfO2 thickness and gate distance | 0 | 0 | <= 0.05 | nm | PASS |
| T-14 3D: TOS sheet crossed at 2.0 nm in the access region, not under the gate | 0 | 0 | <= 0.05 | nm | PASS |
| T-14 3D: oblique ray (30 deg in the y-z plane) hits the gate at 11.22/cos(theta) | 0 | 1.7764e-15 | <= 0.05 | nm | PASS |
| T-14 3D curved stack (A = 40 nm): HfO2 thickness and gate distance along the vertex normals (123 Gamma vertices under the gate) | 0 | 0.004871 | <= 0.05 | nm | PASS |
| 3D footprint weights and offset (TOS) sheet weights sum to their areas | 0 | 0 | <= 1e-09 | nm^2 | PASS |
| FGMRES + fieldsplit (Ruge-Stuben AMG on psi, LU on Gamma) in 3D: iterations under h -> h/4 (<= 1.5x the coarse count) (iterations 12 / 13 / 15 for N = 11808 / 75445 / 531495; smoothed aggregation 21 / 26 / 36) | 12 | 15 | <= 18 |  | PASS |
| FGMRES converged on all 3D meshes | true | true | - |  | PASS |

## Figures

![surface_dual_cells.png](surface_dual_cells.png)

*surface_dual_cells.png* - Triangulated sheet (grey) with the mixed Voronoi dual cells (blue); non-Delaunay edges with negative transmissibility in red (MR-2), removed by edge flips.

![mms_convergence.png](mms_convergence.png)

*mms_convergence.png* - T-8: manufactured solutions of the surface FV (cotangent / mixed Voronoi) operator on a sphere and a cylinder.

![equivalence_3d_2d.png](equivalence_3d_2d.png)

*equivalence_3d_2d.png* - T-7 (EQ-1): y-invariant 3D/2D GFET (W = 20 nm, Neumann side walls) vs. the 2D/1D device, planar and curved Gamma.

![fgmres_iterations_vs_h.png](fgmres_iterations_vs_h.png)

*fgmres_iterations_vs_h.png* - FGMRES with the psi | Gamma fieldsplit preconditioner on the 3D/2D GFET Jacobian (V_G = 0.5 V, V_DS = 0.1 V) under uniform refinement.

![spy_3d.png](spy_3d.png)

*spy_3d.png* - Sparsity of the coupled 3D/2D Jacobian (psi | phi_n | phi_p) and after RCM.

## Assumptions introduced in this step

- A-1301: prisms of the y-extrusion are split by the minimum-index rule (a < b < c: (a,b,c,c'), (a,b,b',c'), (a,a',b',c')), which cuts every quadrilateral face along p - q' (p < q) from both sides (conforming).
- A-1302: line-contact weights in 3D/2D are the dual lengths along the contact line only (boundary edges along the side walls do not count); with the full boundary dual length the corner vertices over-weight the contact (T-7 deviation 1.7 % instead of 4e-6).
- A-1303: the 3D footprint and offset-sheet weights are mixed Voronoi areas of the triangles fully inside the footprint / sheet; Gamma vertices are renumbered by RCM on the surface graph.
- A-1304: Delaunay flips are extrinsic (combinatorial flips of the embedded triangles), valid for nearly flat neighbourhoods before volume meshing; intrinsic flips for strongly curved discrete surfaces follow with the gmsh path (step 15).

## Known limitations

- Heterojunction TE/TFE edges (step 10) and the edge-integrated split mobility (step 8) are verified in 2D/1D only; on 3D/2D sheets the TFE field path and the ballistic segment length need the surface parametrization (workflow phase).
- No PCFIELDSPLIT/hypre (DEV-008): the 3D iterative path is the in-house FGMRES fieldsplit with pyamg.
- 3D meshes here are y-invariant extrusions; general tetrahedral meshes (gmsh/TetGen) arrive in steps 14-15.

## Tests exercising this component

- `tests/unit/test_threeD.py`

Run: `python -m pytest -m step13`

## Regenerate

```
python -m graphen_dd.devtools.make_report step13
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
  "timestamp_utc": "2026-11-21 16:26:15"
}
```
