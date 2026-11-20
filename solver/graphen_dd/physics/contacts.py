"""Contact specifications on Gamma (TDD 4.8).  Step 3: ideal edge contact and lumped line contact.

Distributed footprints, Schottky-2D contacts and the Robin gap follow in step 9.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EdgeContact:
    """Contact at boundary vertex/vertices of Gamma.

    terminal : terminal name ('S', 'D', ...)
    vertices : local sheet vertex ids (2D/1D: one end vertex; 3D/2D: the vertices of a boundary line)
    kind     : 'ideal' (Dirichlet phi_n = phi_p = V_c) or 'lumped' (Robin, TDD 4.8 lumped line contact)
    R_CW     : contact resistance times width [ohm m] for 'lumped' (500 ohm um = 5e-4 ohm m)
    """

    terminal: str
    vertices: tuple[int, ...]
    kind: str = "ideal"
    R_CW: float = 0.0

    def __post_init__(self):
        if self.kind not in ("ideal", "lumped"):
            raise ValueError("kind must be 'ideal' or 'lumped'")
        if self.kind == "lumped" and not self.R_CW > 0.0:
            raise ValueError("lumped contact needs R_CW > 0 (use kind='ideal' for R_C -> 0)")
