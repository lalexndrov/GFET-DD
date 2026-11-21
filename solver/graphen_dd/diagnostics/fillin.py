"""Symbolic / measured fill-in nnz(L+U) per ordering (TDD 8.2 'fill-in estimate', 8.3 decision rules).

* SuperLU (numeric factorisation, COLAMD / MMD_AT_PLUS_A / NATURAL / RCM-preordered natural)
* PARDISO phase 11 (symbolic only: AMD = minimum degree, METIS = nested dissection) - the METIS ordering of the TDD
  (pymetis has no Windows wheels for CPython 3.13; PARDISO ships METIS)
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from graphen_dd.diagnostics.spy import rcm_permutation

ALL = ("natural", "rcm", "colamd", "mmd_at_plus_a", "pardiso_amd", "pardiso_metis")


def fill_superlu(A, ordering: str) -> dict:
    A = sp.csc_array(A)
    t0 = time.perf_counter()
    if ordering == "rcm":
        p = rcm_permutation(A)
        lu = spla.splu(sp.csc_array(A[p][:, p]), permc_spec="NATURAL")
    else:
        lu = spla.splu(A, permc_spec={"natural": "NATURAL", "colamd": "COLAMD",
                                      "mmd_at_plus_a": "MMD_AT_PLUS_A"}[ordering])
    return {"nnz_LU": int(lu.L.nnz + lu.U.nnz), "time": time.perf_counter() - t0, "tool": "SuperLU"}


def fill_pardiso(A, ordering: str) -> dict:
    from graphen_dd.linsolve.pardiso_backend import PardisoLU

    s = PardisoLU(ordering=ordering).analyze(A)
    return {"nnz_LU": s["nnz_LU"], "time": s["t_analysis"], "tool": "PARDISO phase 11",
            "peak_memory_kB": s["peak_memory_kB"]}


def fill_table(A, orderings=ALL, natural_limit: int = 30000) -> dict:
    """{ordering: {'nnz_LU', 'fill_ratio', 'time', 'tool'}}; NATURAL is skipped above ``natural_limit`` unknowns."""
    A = sp.csr_array(A)
    out = {}
    for o in orderings:
        if o == "natural" and A.shape[0] > natural_limit:
            continue
        r = fill_pardiso(A, o.split("_", 1)[1]) if o.startswith("pardiso_") else fill_superlu(A, o)
        r["fill_ratio"] = r["nnz_LU"] / A.nnz
        out[o] = r
    return out


def best_fill(table: dict) -> int:
    return int(min(v["nnz_LU"] for v in table.values())) if table else int(np.iinfo(np.int64).max)
