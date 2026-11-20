# Deviations from the TDD

Entries require approval by the problem owner (TDD 13 Gate G1).

| ID | Step | TDD reference | Deviation | Cause | Impact | Status |
|---|---|---|---|---|---|---|
| DEV-001 | 0 | 13.1 rule 2(a), 14.2 rule 2 | Formal requirement files and user documentation are produced at the end of the project on a separate request, not per step. The pytest regression suite (`tests/`, markers stepNN + category) **is** built per step (owner decision, revised at step 0); CI configuration is deferred with the requirement files. | Owner decision. | None on verification; dependency lists live in ../LIBRARIES.md until then. | owner-requested |
| DEV-002 | 0 | 6.9 repository layout | The project is split into `solver/` (git repository: M3-M8, minimal post-processing of terminal quantities, devtools), `workflow/` (M1 geometry, M2 meshing, M9 metrics, M10 decks/runner/provenance/CLI) and `studies/D1..D3` instead of one `graphen_dd/` tree. | Owner decision (solver as a standalone project). | Package boundaries follow the core/periphery split of TDD 6.1; no effect on the core API. | owner-requested |
