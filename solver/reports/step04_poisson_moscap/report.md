# Step 04 - Built-in 2D mesh, P1 Poisson, sheet-charge coupling (MOS capacitor)

**Status:** PASS (19/19 criteria passed)  
**Model condition:** isothermal, T = 300 K

## Purpose

Bulk electrostatics and its coupling to the sheet: structured layered mesh with tags, P1 stiffness with per-cell rotated permittivity tensors, electrodes with work functions, lumped Robin gap, sheet charge with quantum capacitance in the Jacobian, the global [psi | phi_n | phi_p] pattern with all assembly maps, Dirichlet elimination with reactions, and the equilibrium Poisson solve.

## Inputs

| Parameter | Value |
|---|---|
| MOS capacitor | back plane / 300 nm SiO2 / graphene / 17.64 nm HfO2 (EOT 4.3 nm) / gate |
| gate work function | Phi_m = Phi0 = 4.5 eV (CNP at V_G = 0) |
| mesh (MOS) | 6 x-nodes, SiO2 30 cells graded 20:1 towards Gamma, HfO2 8 cells |
| graphene models | S1 clean; S1p puddles (n0 = 5e11 cm^-2, sigma_p = 67.9 meV) |

## Acceptance criteria (expected vs. obtained)

| Criterion | Expected | Obtained | Tolerance | Unit | Result |
|---|---|---|---|---|---|
| patch test: linear psi reproduced on a jittered mesh (constant tilted uniaxial tensor) (max abs. error) | 0 | 7.1054e-15 | <= 1e-12 |  | PASS |
| T-13 tilted hBN slab, theta = 0 deg: C = eps0 eps_zz / t (eps_zz = 3.76 cos^2 + 6.9 sin^2) | 0.332917 | 0.332917 | rel 0.001 | uF/cm^2 | PASS |
| T-13 tilted hBN slab, theta = 27 deg: C = eps0 eps_zz / t (eps_zz = 3.76 cos^2 + 6.9 sin^2) | 0.39022 | 0.39022 | rel 0.001 | uF/cm^2 | PASS |
| T-13 tilted hBN slab, theta = 45 deg: C = eps0 eps_zz / t (eps_zz = 3.76 cos^2 + 6.9 sin^2) | 0.471928 | 0.471928 | rel 0.001 | uF/cm^2 | PASS |
| T-13 tilted hBN slab, theta = 90 deg: C = eps0 eps_zz / t (eps_zz = 3.76 cos^2 + 6.9 sin^2) | 0.610939 | 0.610939 | rel 0.001 | uF/cm^2 | PASS |
| T-1 C_gg(V_G) vs analytic series, graphene S1, dirichlet gate, V_G in [-1, 1] V (max rel.; FD of the gate reaction charge, dV = 1 mV) | 0 | 1.0077e-05 | <= 0.005 |  | PASS |
| T-1 C_gg(V_G) vs analytic series, graphene S1p, dirichlet gate, V_G in [-1, 1] V (max rel.; FD of the gate reaction charge, dV = 1 mV) | 0 | 9.7846e-07 | <= 0.005 |  | PASS |
| T-1 C_gg(V_G) vs analytic series, graphene S1, robin gate, V_G in [-1, 1] V (max rel.; FD of the gate reaction charge, dV = 1 mV) | 0 | 6.7513e-06 | <= 0.005 |  | PASS |
| C_q,min extracted from the numeric C_gg (S1, V_G = V_CNP) | 0.844 | 0.843758 | rel 0.005 | uF/cm^2 | PASS |
| discrete Gauss law Q_G + Q_B + Q_sheet = 0 (MOS, V_G = 0.8 V, V_B = -0.3 V) (relative to |Q_G|) | 0 | 3.1673e-15 | <= 1e-12 |  | PASS |
| discrete Gauss law, top-gated strip with metal gate block and air (V_G = 1 V) | 0 | 1.9177e-15 | <= 1e-12 |  | PASS |
| equilibrium Newton converged (gated strip, from psi = 0) (9 iterations) | true | true | - |  | PASS |
| nnz per block = analytic count for the structured mesh (9 blocks) (A_psipsi=424, A_psin=19, A_psip=19, A_npsi=19, A_ppsi=19, A_nn=19, A_pp=19, A_np=7, A_pn=7) | true | true | - |  | PASS |
| global pattern structurally symmetric | true | true | - |  | PASS |
| psi-psi block numerically symmetric after Dirichlet elimination | 0 | 0 | <= 1e-14 |  | PASS |
| Jacobian is CSR (int32 indices, float64 data), no dense object | true | true | - |  | PASS |
| scatter-map assembly vs COO reference (coupled, lumped contacts, random state) | 0 | 0 | <= 1e-14 |  | PASS |
| coupled Jacobian vs central FD (all free columns, random state) (N = 780; max abs. / max |J|) | 0 | 4.3472e-10 | <= 1e-07 |  | PASS |
| equilibrium Poisson Jacobian vs central FD | 0 | 3.1972e-10 | <= 1e-07 |  | PASS |

## Figures

![mesh_builtin.png](mesh_builtin.png)

*mesh_builtin.png* - built-in structured mesh (7067 vertices, 13680 triangles, N_Gamma = 191) with region tags, Gamma, electrodes and contacts.

![spy_global_pattern.png](spy_global_pattern.png)

*spy_global_pattern.png* - 3x3 block structure with block boundaries and nnz per block; tridiagonal Gamma blocks, diagonal n-p coupling, psi-phi couplings on the Gamma rows/columns only.

![assembly_illustration.png](assembly_illustration.png)

*assembly_illustration.png* - every pattern entry with the assembly maps writing into it (K, sheet charge, Robin, SG edges, vertex terms); the legend lists the entry counts per map.

![mos_cap_cgg.png](mos_cap_cgg.png)

*mos_cap_cgg.png* - numeric C_gg (markers) vs the analytic series (1/C_gap +) 1/C_ox + 1/(C_q + C_back) (lines): agreement far below 0.5 %; the dip at V_CNP is set by the finite C_q,min.

![psi_field_moscap.png](psi_field_moscap.png)

*psi_field_moscap.png* - electrostatic potential: (a) vertical cuts of the MOS capacitor (linear in every layer, kink at the charged sheet); (b) 2D map of the gated strip showing the gate-edge fringing field.

## Data files

- `tilted_slab.csv` - T-13 capacitance of the tilted uniaxial slab

## Notes

- C_q,min extracted for S1p: 1.542 uF/cm^2 (step 1 value 1.542).
- MPI: the three C_gg(V) sweeps run as independent tasks through parallel_map.

## Assumptions introduced in this step

- A-0401: the global pattern is structurally symmetric (TDD 5.12.2), so A_psi_n and A_psi_p carry the transposed A_n_psi pattern (3 per Gamma row in 2D/1D) as structural zeros instead of 1 (TDD 5.12.1 table).
- A-0402: 4H-SiC permittivity in the layer-normal convention: eps_normal (c axis) = 10.03, eps_inplane = 9.66 (Patrick & Choyke; TDD 7.4 lists 9.66/10.03 as perp/par).
- A-0403: Dirichlet values are imposed on u before every Newton solve (prepare); the zeroed Dirichlet columns of TDD 5.11.7 are then exact.
- A-0404: follow_offset_surface uses the normal of the nearest Gamma vertex (TDD 7.3 fallback); planar here.
- A-0405: metal regions of the built-in mesh are meshed cells whose vertices are all Dirichlet (placeholder eps = 1).

## Known limitations

- none

## Tests exercising this component

- `tests/unit/test_builtin_mesh.py`
- `tests/unit/test_poisson.py`
- `tests/unit/test_coupled_pattern.py`

Run: `python -m pytest -m step04`

## Regenerate

```
python -m graphen_dd.devtools.make_report step04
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
  "timestamp_utc": "2026-11-21 16:14:36"
}
```
