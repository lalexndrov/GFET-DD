# Assumptions log

Every assumption not fixed by the TDD / companion documents (TDD 14.2 rule 9). Each entry is also tagged
`# ASSUMPTION:` in the code where it is applied.

| ID | Step | Assumption | Rationale | Affected results |
|---|---|---|---|---|
| A-0001 | 0 | Development platform is Windows 11 with CPython 3.13.5 in a project venv (TDD 6.7 assumes Linux, Python 3.11+). | Owner's machine. | Availability of PETSc/UMFPACK backends (see LIBRARIES.md); no effect on physics. |
| A-0002 | 0 | Mobility scale mu0 = 1000 cm^2/(V s) (= 0.1 m^2/(V s)). | TDD 4.11 defines mu^ = mu/mu0 but leaves mu0 open; with this choice mu^ = 1-25 and the sheet-current scale J0 = 4.14 mA/um is O(1) for the benchmark devices. | Scaled matrix entries only (no physical result). |
| A-0003 | 0 | Unit parser: multiplicative units only (no degree Celsius); 'A' = ampere, Angstrom written 'Ang'; 'sq' and 'dec' are dimensionless. | Simplest unambiguous grammar. | Deck/IO parsing only. |
| A-0004 | 0 | Physical constants: CODATA 2018 (exact SI e, k_B, h; eps0 = 8.8541878128e-12 F/m; m_e = 9.1093837015e-31 kg). | Standard reference set. | All constants (step 0 table). |
| A-0005 | 0 | MPI runtime: Intel MPI (PyPI package impi-rt) used by mpi4py; MPI is applied only to independent tasks (sweeps, verification campaigns) and, later, to the PETSc 3D path; not inside a single 2D/1D Newton solve. | No system MPI on the machine; owner asked for MPI only where justified. | Run time only. |
