"""Flexible GMRES (right preconditioning, restarted) (TDD 5.7, 7.7; Saad, SIAM J. Sci. Comput. 14, 461 (1993)).

Right preconditioning keeps the monitored residual the true residual ||b - A x||; the flexible variant stores the
preconditioned directions Z so that the preconditioner may change between iterations (e.g. an inner Krylov solve).
"""

from __future__ import annotations

import numpy as np


def fgmres(matvec, b: np.ndarray, precond=None, x0: np.ndarray | None = None, tol: float = 1e-10,
           restart: int = 60, maxiter: int = 600, callback=None):
    """Solve A x = b.  matvec(v) -> A v; precond(v) -> M^-1 v (identity if None).

    Stops when ||b - A x|| <= tol ||b||.  Returns (x, info) with info = {'iterations', 'residual' (relative),
    'converged', 'history' (relative residual per iteration)}.
    """
    b = np.asarray(b, float)
    n = b.size
    nb = float(np.linalg.norm(b))
    x = np.zeros(n) if x0 is None else np.array(x0, float)
    if nb == 0.0:
        return np.zeros(n), {"iterations": 0, "residual": 0.0, "converged": True, "history": [0.0]}
    M = precond if precond is not None else (lambda v: v)
    r = b - matvec(x)
    beta = float(np.linalg.norm(r))
    hist = [beta / nb]
    its = 0
    while its < maxiter:
        if beta <= tol * nb:
            break
        m = min(restart, maxiter - its)
        V = np.zeros((m + 1, n))
        Z = np.zeros((m, n))
        H = np.zeros((m + 1, m))
        cs, sn = np.zeros(m), np.zeros(m)
        g = np.zeros(m + 1)
        g[0] = beta
        V[0] = r / beta
        k_used = 0
        for j in range(m):
            Z[j] = M(V[j])
            w = matvec(Z[j])
            for i in range(j + 1):                          # modified Gram-Schmidt
                H[i, j] = float(w @ V[i])
                w = w - H[i, j] * V[i]
            H[j + 1, j] = float(np.linalg.norm(w))
            if H[j + 1, j] > 0.0:
                V[j + 1] = w / H[j + 1, j]
            for i in range(j):                              # previous Givens rotations
                t = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = t
            d = np.hypot(H[j, j], H[j + 1, j])
            cs[j], sn[j] = (H[j, j] / d, H[j + 1, j] / d) if d > 0 else (1.0, 0.0)
            H[j, j] = d
            H[j + 1, j] = 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            its += 1
            k_used = j + 1
            hist.append(abs(g[j + 1]) / nb)
            if callback is not None:
                callback(hist[-1])
            if abs(g[j + 1]) <= tol * nb or H[j, j] == 0.0:
                break
        y = np.linalg.solve(np.triu(H[:k_used, :k_used]), g[:k_used]) if k_used else np.zeros(0)
        x = x + Z[:k_used].T @ y
        r = b - matvec(x)
        beta = float(np.linalg.norm(r))
        hist[-1] = beta / nb                                # true residual at the restart
        if k_used == 0:
            break
    res = beta / nb
    return x, {"iterations": its, "residual": res, "converged": res <= tol, "history": hist}
