"""Degree-of-freedom map (TDD 5.11.3, 5.12.4).

The canonical ordering is field-blocked: u = [psi (N_Omega) | phi_n (N_Gamma) | phi_p (N_Gamma)], all scaled
by U_T.  A sheet-only problem (prescribed psi, step 3) uses the fields [phi_n | phi_p] only.  A
vertex-interleaved permutation of the Gamma fields is provided for ILU-type solvers and for diagnostics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DofMap:
    """Field-blocked DoF map; ``sizes`` maps field name -> number of unknowns, in order."""

    sizes: tuple[tuple[str, int], ...]

    @classmethod
    def coupled(cls, n_omega: int, n_gamma: int) -> "DofMap":
        return cls((("psi", n_omega), ("phin", n_gamma), ("phip", n_gamma)))

    @classmethod
    def sheet_only(cls, n_gamma: int) -> "DofMap":
        return cls((("phin", n_gamma), ("phip", n_gamma)))

    @property
    def fields(self) -> list[str]:
        return [f for f, _ in self.sizes]

    @property
    def n(self) -> int:
        return int(sum(n for _, n in self.sizes))

    def offset(self, field: str) -> int:
        off = 0
        for f, n in self.sizes:
            if f == field:
                return off
            off += n
        raise KeyError(field)

    def size(self, field: str) -> int:
        return dict(self.sizes)[field]

    def has(self, field: str) -> bool:
        return field in dict(self.sizes)

    def slice(self, field: str) -> slice:
        o = self.offset(field)
        return slice(o, o + self.size(field))

    def index(self, field: str, local) -> np.ndarray:
        """Global indices of local entity ids of a field."""
        return self.offset(field) + np.asarray(local, dtype=np.int64)

    def split(self, u: np.ndarray) -> dict[str, np.ndarray]:
        """Views of u per field (no copies)."""
        return {f: u[self.slice(f)] for f in self.fields}

    def index_sets(self) -> dict[str, np.ndarray]:
        return {f: np.arange(self.offset(f), self.offset(f) + n) for f, n in self.sizes}

    def interleaved_permutation(self) -> np.ndarray:
        """perm such that u[perm] lists the bulk-only unknowns first, then (phi_n, phi_p) per Gamma vertex.

        For a sheet-only map the Gamma fields are interleaved vertex by vertex.
        """
        parts = []
        if self.has("psi"):
            parts.append(np.arange(self.offset("psi"), self.offset("psi") + self.size("psi")))
        ng = self.size("phin")
        on, op = self.offset("phin"), self.offset("phip")
        inter = np.empty(2 * ng, dtype=np.int64)
        inter[0::2] = on + np.arange(ng)
        inter[1::2] = op + np.arange(ng)
        parts.append(inter)
        return np.concatenate(parts)

    def to_json(self, **extra) -> str:
        blocks = {f: [self.offset(f), self.offset(f) + n] for f, n in self.sizes}
        return json.dumps({"blocks": blocks, **extra}, indent=2)
