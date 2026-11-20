"""Terminal currents and charges in physical units, conservation monitor (TDD 4.10, 5.8, 7.9).

Currents come from the assembled exchange terms / Dirichlet reactions (discretely conservative, no
post-processing differentiation).  2D/1D quantities are per unit width and multiplied by W here.
"""

from __future__ import annotations

import numpy as np

from graphen_dd.core.assembler import CoupledAssembler


def terminal_quantities(asm: CoupledAssembler, u: np.ndarray, W: float = 1e-6) -> dict:
    """{'current': {terminal: A}, 'charge': {terminal: C}, 'sheet_charge': C, 'conservation': |sum I|/max|I|}.

    Terminal currents are positive into the device.  Ideal dielectrics: gate/back currents are exactly zero.
    """
    sc, dim = asm.scaling, asm.dim
    q = asm.terminal_quantities(u)
    fac_I = sc.flux_scale(dim) * (W if dim == 2 else 1.0)
    fac_Q = sc.poisson_row_scale(dim) * (W if dim == 2 else 1.0)
    I = {t: v * fac_I for t, v in q["current"].items()}
    for t in q["charge"]:
        I.setdefault(t, 0.0)
    vals = np.array(list(I.values()))
    m = float(np.max(np.abs(vals))) if vals.size else 0.0
    cons = float(abs(vals.sum()) / m) if m > 0 else 0.0
    return {"current": I, "charge": {t: v * fac_Q for t, v in q["charge"].items()},
            "sheet_charge": q["sheet_charge"] * fac_Q, "conservation": cons}


def edge_currents(asm: CoupledAssembler, u: np.ndarray, W: float = 1e-6) -> dict:
    """Electron, hole and total current along Gamma per edge [A] (positive in the edge direction k -> l)."""
    asm.residual_jacobian(u, want_jac=False)
    ev = asm.last["eval"]
    fac = asm.scaling.flux_scale(asm.dim) * (W if asm.dim == 2 else 1.0)
    return {"n": ev.Fn_e * fac, "p": ev.Fp_e * fac, "total": (ev.Fn_e + ev.Fp_e) * fac}
