"""Gummel (decoupled) iteration used to improve initial guesses (TDD 5.6 item 4).

One sweep: nonlinear Poisson in psi for frozen (phi_n, phi_p), then the continuity equations in (phi_n, phi_p)
for frozen psi on Gamma.  Both sub-problems are solved with the damped Newton method.
"""

from __future__ import annotations

import numpy as np

from graphen_dd.core.assembler import CoupledAssembler, EquilibriumPoisson
from graphen_dd.core.sheet_problem import SheetOnlyProblem
from graphen_dd.nonlinear.newton import NewtonPolicy, newton_solve


def gummel(asm: CoupledAssembler, u: np.ndarray, sweeps: int = 5,
           policy: NewtonPolicy = NewtonPolicy(max_iter=50), tol: float = 1e-8) -> np.ndarray:
    """Return u after up to ``sweeps`` Gummel sweeps (stops early when max |du| < tol, scaled)."""
    dm = asm.dofmap
    u = asm.prepare(u)
    verts = asm.sheet.graph.verts
    Ng = asm.sheet.graph.n_vertices
    eq = EquilibriumPoisson(asm, u[dm.slice("phin")], u[dm.slice("phip")])
    for _ in range(sweeps):
        u_old = u.copy()
        eq.phin[:] = u[dm.slice("phin")]
        eq.phip[:] = u[dm.slice("phip")]
        psi = newton_solve(eq, u[dm.slice("psi")], policy).u
        so = SheetOnlyProblem(asm.sheet, psi[verts], asm.V)
        phi = newton_solve(so, np.concatenate([u[dm.slice("phin")], u[dm.slice("phip")]]), policy).u
        u = np.concatenate([psi, phi[:Ng], phi[Ng:]])
        if np.max(np.abs(u - u_old)) < tol:
            break
    return u
