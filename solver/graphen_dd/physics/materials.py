"""Access to the material database ``materials.yaml`` (TDD 7.4)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_DB = Path(__file__).with_name("materials.yaml")


@dataclass(frozen=True)
class Dielectric:
    """Uniaxial dielectric: eps_normal along the layer normal m, eps_inplane in the layer plane (relative)."""

    name: str
    eps_normal: float
    eps_inplane: float
    orientation: str = "isotropic"            # isotropic | fixed | follow_offset_surface
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    source: str = ""

    @property
    def isotropic(self) -> bool:
        return self.eps_normal == self.eps_inplane

    def with_orientation(self, orientation: str, axis=None) -> "Dielectric":
        return Dielectric(self.name, self.eps_normal, self.eps_inplane, orientation,
                          tuple(axis) if axis is not None else self.axis, self.source)


def _numeric(obj):
    """Convert numeric strings (YAML 1.1 reads '8.0e11' without an exponent sign as a string) to float."""
    if isinstance(obj, dict):
        return {k: _numeric(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_numeric(v) for v in obj]
    if isinstance(obj, str):
        try:
            return float(obj)
        except ValueError:
            return obj
    return obj


@lru_cache(maxsize=4)
def load_database(path: str | None = None) -> dict:
    with open(path or DEFAULT_DB, encoding="utf-8") as fh:
        db = _numeric(yaml.safe_load(fh))
    if db.get("schema") != "graphen_dd.materials/1":
        raise ValueError("unsupported materials database schema")
    return db


def dielectric(name: str, path: str | None = None) -> Dielectric:
    d = load_database(path)["dielectrics"][name]
    return Dielectric(name, float(d["eps_normal"]), float(d["eps_inplane"]), d.get("orientation", "isotropic"),
                      tuple(float(v) for v in d.get("axis", (0.0, 0.0, 1.0))), d.get("source", ""))
