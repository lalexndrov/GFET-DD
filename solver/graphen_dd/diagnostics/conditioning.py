"""Conditioning estimates (TDD 8.2 'Conditioning').

* ``kappa1``: Hager/Higham 1-norm condition estimate ||A||_1 ||A^-1||_1 with ``onenormest`` on the LU factors
* ``symmetric_extremes``: extreme eigenvalues of the symmetric part (Lanczos; the smallest by shift-invert at 0)
* ``spectrum``: full dense spectrum for small matrices (n <= limit)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def kappa1(A, lu=None) -> float:
    A = sp.csc_array(A)
    lu = lu or spla.splu(A)
    n = A.shape[0]
    inv = spla.LinearOperator((n, n), matvec=lu.solve, rmatvec=lambda v: lu.solve(v, trans="T"), dtype=float)
    return float(spla.onenormest(A) * spla.onenormest(inv))


def symmetric_extremes(A) -> dict:
    """lambda_min, lambda_max of (A + A^T)/2 and whether it is positive definite."""
    H = (sp.csr_array(A) + sp.csr_array(A).T) * 0.5
    n = H.shape[0]
    if n <= 400:
        ev = np.linalg.eigvalsh(H.toarray())
        lo, hi = float(ev[0]), float(ev[-1])
    else:
        hi = float(spla.eigsh(H, k=1, which="LA", return_eigenvectors=False, tol=1e-6)[0])
        try:
            lo = float(spla.eigsh(sp.csc_array(H), k=1, sigma=0.0, which="LM", return_eigenvectors=False, tol=1e-8)[0])
        except Exception:                                  # singular symmetric part
            lo = float("nan")
    return {"lambda_min": lo, "lambda_max": hi, "positive_definite": bool(lo > 0.0), "kappa2_sym": hi / lo
            if lo > 0 else float("inf")}


def spectrum(A, limit: int = 5000) -> np.ndarray | None:
    """All eigenvalues (dense LAPACK) if n <= limit, else None."""
    if A.shape[0] > limit:
        return None
    return np.linalg.eigvals(sp.csr_array(A).toarray())
