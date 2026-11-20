"""Sheet charge on Gamma and its derivatives (TDD 4.2, App. B.7).

sigma = e (p - n) + sigma_f (+ traps, step 9), in units of e N0.  Derivatives w.r.t. (psi, phi_n, phi_p):

    d sigma / d psi   = -(dn + dp)   (= -C_q / C0; enters the Poisson Jacobian as + lam |w| C_q^ >= 0)
    d sigma / d phi_n = +dn,   d sigma / d phi_p = +dp
"""

from __future__ import annotations

import numpy as np

from graphen_dd.core.sheet_dd import SheetState


def sheet_charge(state: SheetState, sigma_fixed: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(sigma (N,), dsigma (N, 3)) in scaled units."""
    return state.sigma + sigma_fixed, state.dsigma
