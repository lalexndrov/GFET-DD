"""Fill-reducing / bandwidth-reducing orderings and their measures (TDD 8.2 'Bandwidth/profile').

Permutations of the symmetrised pattern: natural, RCM (SciPy csgraph), COLAMD and minimum degree on A^T + A (the
column orderings SuperLU computes internally, exposed through ``splu(...).perm_c``).  Applied symmetrically they are
used for spy plots and bandwidth/profile figures; the fill-in of each ordering is measured in ``fillin.py``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from graphen_dd.diagnostics.spy import bandwidth, rcm_permutation

SUPERLU_SPECS = {"colamd": "COLAMD", "mmd_at_plus_a": "MMD_AT_PLUS_A", "mmd_ata": "MMD_ATA", "natural": "NATURAL"}


def superlu_column_permutation(A, ordering: str) -> np.ndarray:
    """Column permutation chosen by SuperLU for ``ordering`` (pivoting with threshold 0 keeps the diagonal)."""
    lu = spla.splu(sp.csc_array(A), permc_spec=SUPERLU_SPECS[ordering], diag_pivot_thresh=0.0,
                   options={"SymmetricMode": True})
    perm_c = np.asarray(lu.perm_c)
    p = np.empty_like(perm_c)
    p[perm_c] = np.arange(perm_c.size)                     # perm_c maps old -> new; return new -> old
    return p


def permutation(A, ordering: str) -> np.ndarray:
    n = A.shape[0]
    if ordering == "natural":
        return np.arange(n)
    if ordering == "rcm":
        return rcm_permutation(A)
    return superlu_column_permutation(A, ordering)


def profile(A) -> int:
    """Envelope size sum_i (i - min{j : a_ij != 0, j <= i}) of the lower triangle."""
    C = sp.csr_array(A)
    rows = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
    first = np.full(C.shape[0], np.iinfo(np.int64).max)
    np.minimum.at(first, rows, C.indices)
    first = np.minimum(first, np.arange(C.shape[0]))
    return int(np.sum(np.arange(C.shape[0]) - first))


def ordering_measures(A, orderings=("natural", "rcm", "colamd", "mmd_at_plus_a")) -> dict:
    A = sp.csr_array(A)
    out = {}
    for o in orderings:
        p = permutation(A, o)
        B = A[p][:, p]
        out[o] = {"bandwidth": bandwidth(B), "profile": profile(B)}
    return out
