"""Spy plots with DoF-block overlay and bandwidth-reducing orderings (TDD 8, step-5 artifacts)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import reverse_cuthill_mckee


def rcm_permutation(A) -> np.ndarray:
    """Reverse Cuthill-McKee ordering of the symmetrised pattern."""
    B = sp.csr_array(A)
    S = sp.csr_array((np.ones(B.nnz), B.indices, B.indptr), shape=B.shape)
    return np.asarray(reverse_cuthill_mckee(sp.csr_matrix(S + S.T), symmetric_mode=True), dtype=np.int64)


def bandwidth(A) -> int:
    C = sp.coo_array(A)
    return int(np.max(np.abs(C.row - C.col))) if C.nnz else 0


def spy_blocks(ax, A, dofmap=None, perm=None, markersize: float = 0.5, title: str = "") -> None:
    """Spy plot of A (optionally permuted); block boundaries drawn when no permutation is applied."""
    B = sp.csr_array(A)
    if perm is not None:
        B = B[perm][:, perm]
    C = sp.coo_array(B)
    ax.plot(C.col, C.row, ",", color="k", markersize=markersize, rasterized=True)
    ax.set_xlim(-0.5, B.shape[1] - 0.5)
    ax.set_ylim(B.shape[0] - 0.5, -0.5)
    ax.set_aspect("equal")
    if dofmap is not None and perm is None:
        for f in dofmap.fields[1:]:
            o = dofmap.offset(f) - 0.5
            ax.axhline(o, color="C3", lw=0.8)
            ax.axvline(o, color="C3", lw=0.8)
    ax.set_title(title + f"\nnnz = {B.nnz}, bandwidth = {bandwidth(B)}", fontsize=9)
