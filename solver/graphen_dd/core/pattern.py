"""Fixed sparse pattern and assembly maps (TDD 5.12.2-5.12.3).

The Jacobian pattern is built once per mesh from the structural couplings (vertex adjacency, Gamma edges,
projections) in canonical CSR form: sorted column indices, no duplicates, explicit diagonal, structurally
symmetric, int32 indices.  Every contribution class owns an int64 array of positions into ``data``
(an *assembly map*); numeric assembly is a single scatter-add per iteration, without COO construction,
sorting or reallocation of the pattern.

Position lookup is fully vectorised: the CSR entries are ordered by the key row * n + col, so the position
of (r, c) is ``searchsorted(keys, r * n + c)``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class SparsePattern:
    """Canonical, structurally symmetric CSR pattern of an n x n matrix with named assembly maps."""

    def __init__(self, n: int, rows, cols, symmetric: bool = True):
        rows = np.asarray(rows, dtype=np.int64).ravel()
        cols = np.asarray(cols, dtype=np.int64).ravel()
        if rows.shape != cols.shape:
            raise ValueError("rows and cols must have equal length")
        if rows.size and (rows.min() < 0 or cols.min() < 0 or rows.max() >= n or cols.max() >= n):
            raise ValueError("pattern entry out of range")
        diag = np.arange(n, dtype=np.int64)
        r = np.concatenate([rows, cols, diag]) if symmetric else np.concatenate([rows, diag])
        c = np.concatenate([cols, rows, diag]) if symmetric else np.concatenate([cols, diag])
        keys = np.unique(r * n + c)
        self.n = int(n)
        self.keys = keys
        self.row_of = (keys // n).astype(np.int64)
        self.indices = (keys % n).astype(np.int32)
        counts = np.bincount(self.row_of, minlength=n)
        self.indptr = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(counts, out=self.indptr[1:])
        self.maps: dict[str, np.ndarray] = {}
        self._transpose = None

    # --- queries ---------------------------------------------------------------------
    @property
    def nnz(self) -> int:
        return int(self.keys.size)

    def positions(self, rows, cols) -> np.ndarray:
        """Positions in ``data`` of the entries (rows[i], cols[i]); raises if an entry is not in the pattern."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        q = rows * self.n + cols
        pos = np.searchsorted(self.keys, q)
        bad = (pos >= self.keys.size) | (self.keys[np.minimum(pos, self.keys.size - 1)] != q)
        if np.any(bad):
            i = int(np.argmax(bad))
            raise KeyError(f"entry ({int(rows.flat[i])}, {int(cols.flat[i])}) is not in the pattern")
        return pos

    def register(self, name: str, rows, cols) -> np.ndarray:
        """Compute and store the assembly map ``name``."""
        self.maps[name] = self.positions(rows, cols)
        return self.maps[name]

    @property
    def diagonal_positions(self) -> np.ndarray:
        d = np.arange(self.n)
        return self.positions(d, d)

    @property
    def transpose_map(self) -> np.ndarray:
        """t such that data[t] are the values of the transposed matrix in this same pattern."""
        if self._transpose is None:
            self._transpose = self.positions(self.indices.astype(np.int64), self.row_of)
        return self._transpose

    def row_positions(self, rows) -> np.ndarray:
        """All data positions belonging to the given rows."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return np.empty(0, dtype=np.int64)
        return np.concatenate([np.arange(self.indptr[r], self.indptr[r + 1]) for r in rows])

    def col_positions(self, cols) -> np.ndarray:
        """All data positions belonging to the given columns."""
        mask = np.zeros(self.n, dtype=bool)
        mask[np.asarray(cols, dtype=np.int64)] = True
        return np.nonzero(mask[self.indices])[0]

    def bandwidth(self) -> int:
        return int(np.max(np.abs(self.row_of - self.indices))) if self.nnz else 0

    # --- data handling ---------------------------------------------------------------
    def new_data(self) -> np.ndarray:
        return np.zeros(self.nnz)

    def to_csr(self, data: np.ndarray) -> sp.csr_array:
        """CSR array sharing indptr/indices with the pattern (data is used without copy)."""
        A = sp.csr_array((data, self.indices, self.indptr), shape=(self.n, self.n), copy=False)
        A.has_sorted_indices = True
        return A

    def boolean(self) -> sp.csr_array:
        return self.to_csr(np.ones(self.nnz))


class ScatterPlan:
    """Static scatter plan: named blocks of data positions (with -1 = structurally absent) filled per iteration.

    Usage::

        plan = ScatterPlan(pattern)
        plan.add("edge_n", pos)                 # pos: int array of any shape, -1 where no entry exists
        ...
        plan.freeze()
        data = plan.assemble({"edge_n": vals, ...})   # vals: same shape as pos; values at -1 must be zero

    All positions are concatenated once; numeric assembly is one ``np.bincount`` call.
    """

    def __init__(self, pattern: SparsePattern):
        self.pattern = pattern
        self.blocks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._pos = None

    def add(self, name: str, pos: np.ndarray) -> None:
        pos = np.asarray(pos, dtype=np.int64)
        valid = pos >= 0
        self.blocks[name] = (pos, valid)
        self.pattern.maps[name] = pos[valid]
        self._pos = None

    def freeze(self) -> None:
        self._pos = np.concatenate([p[v] for p, v in self.blocks.values()]) if self.blocks else np.empty(0, np.int64)

    def assemble(self, values: dict[str, np.ndarray], out: np.ndarray | None = None, check: bool = False) -> np.ndarray:
        """Return (or write into ``out``) the data array; blocks missing in ``values`` contribute zero."""
        if self._pos is None:
            self.freeze()
        parts = []
        for name, (pos, valid) in self.blocks.items():
            v = values.get(name)
            if v is None:
                parts.append(np.zeros(int(valid.sum())))
                continue
            v = np.asarray(v, dtype=float)
            if v.shape != pos.shape:
                raise ValueError(f"block '{name}': values {v.shape} vs positions {pos.shape}")
            if check and np.any(v[~valid] != 0.0):
                raise ValueError(f"block '{name}': non-zero value at a structurally absent entry")
            parts.append(v[valid])
        data = np.bincount(self._pos, weights=np.concatenate(parts), minlength=self.pattern.nnz)
        if out is None:
            return data
        out[:] = data
        return out
