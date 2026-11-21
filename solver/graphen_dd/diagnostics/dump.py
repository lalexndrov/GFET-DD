"""Out-of-process linear-algebra mode (TDD 7.7, 5.12.4): dump / load of a linear system and an external solve.

``dump(A, b, dofmap, path)`` writes ``<path>.npz`` (indptr/indices/data/shape/b), ``<path>.mtx`` (MatrixMarket),
``<path>.rhs.mtx`` and ``<path>.dofmap.json``.  ``solve_external(A, b, cmd, workdir)`` dumps the system, runs an
external command with the placeholders {npz} {mtx} {rhs} {x} substituted (x: path of a ``.npy`` the command must
write) and reads the solution back.  PETSc binary output is not provided (DEV-008).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp


def dump(A, b, dofmap=None, path: str | Path = "system", formats=("npz", "mtx"), meta: dict | None = None) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    A = sp.csr_array(A)
    b = np.asarray(b, float)
    out = {}
    if "npz" in formats:
        p = path.with_suffix(".npz")
        np.savez_compressed(p, indptr=A.indptr, indices=A.indices, data=A.data, shape=np.array(A.shape), b=b)
        out["npz"] = p
    if "mtx" in formats:
        p = path.with_suffix(".mtx")
        scipy.io.mmwrite(str(p), sp.coo_matrix(A), precision=17)
        scipy.io.mmwrite(str(path.with_suffix(".rhs.mtx")), b.reshape(-1, 1), precision=17)
        out["mtx"], out["rhs"] = p, path.with_suffix(".rhs.mtx")
    info = {"n": int(A.shape[0]), "nnz": int(A.nnz), **(meta or {})}
    if dofmap is not None:
        info["dofmap"] = json.loads(dofmap.to_json())
    p = path.with_suffix(".dofmap.json")
    p.write_text(json.dumps(info, indent=1), encoding="utf-8")
    out["json"] = p
    return out


def load(path: str | Path):
    """(A, b, info) from a dump (npz preferred, MatrixMarket otherwise)."""
    path = Path(path)
    info = json.loads(path.with_suffix(".dofmap.json").read_text(encoding="utf-8"))
    p = path.with_suffix(".npz")
    if p.exists():
        z = np.load(p)
        A = sp.csr_array((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
        return A, z["b"], info
    A = sp.csr_array(scipy.io.mmread(str(path.with_suffix(".mtx")), spmatrix=False))
    b = np.asarray(scipy.io.mmread(str(path.with_suffix(".rhs.mtx")), spmatrix=False)).ravel()
    return A, b, info


def solve_external(A, b, cmd: list[str], workdir: str | Path, dofmap=None, timeout: float = 600.0) -> np.ndarray:
    workdir = Path(workdir)
    files = dump(A, b, dofmap, workdir / "system")
    x_path = workdir / "x.npy"
    subst = {"npz": str(files["npz"]), "mtx": str(files["mtx"]), "rhs": str(files["rhs"]), "x": str(x_path)}
    args = [c.format(**subst) for c in cmd]
    subprocess.run(args, check=True, timeout=timeout, cwd=workdir)
    return np.load(x_path)
