"""Layer stacks: EOT-derived thicknesses and consistency checks (derived quantities of the decks).

EOT of a gate stack = sum_i t_i * 3.9 / eps_i with eps_i the out-of-plane (normal) permittivity of layer i (the
capacitance of a layer is set by the component along the layer normal, also for anisotropic hBN / WSe2), or the
layer's ``eps_override``.  At most one layer may have ``thickness=None``; it is derived from the EOT.  If all
thicknesses are given and an EOT is given as well, they must agree (``StackError`` otherwise; this catches
inconsistent nominal stacks, e.g. 7.5 nm HfO2 on 2 nm WSe2 with EOT 4.3 nm for D2).
"""

from __future__ import annotations

from dataclasses import dataclass

from graphen_dd.physics.materials import dielectric

EPS_SIO2 = 3.9
EOT_TOL_NM = 0.005


class StackError(ValueError):
    pass


@dataclass(frozen=True)
class ResolvedLayer:
    name: str
    material: str
    thickness: float
    extent: str
    eps_normal: float
    eps_inplane: float
    eps_override: float | None
    derived: bool

    @property
    def eps_eot(self) -> float:
        return self.eps_override if self.eps_override is not None else self.eps_normal


def _resolve(layer, thickness: float, derived: bool) -> ResolvedLayer:
    d = dielectric(layer.material)
    return ResolvedLayer(layer.name, layer.material, float(thickness), layer.extent, d.eps_normal, d.eps_inplane,
                         layer.eps_override, derived)


def eot_of(layers) -> float:
    return sum(l.thickness * EPS_SIO2 / l.eps_eot for l in layers)


def resolve_gate_stack(layers, EOT: float | None) -> tuple[list[ResolvedLayer], dict]:
    """Thicknesses of the gate stack (bottom to top) and a report {EOT_target, EOT_obtained, derived}."""
    missing = [i for i, l in enumerate(layers) if l.thickness is None]
    if len(missing) > 1:
        raise StackError("at most one gate-stack layer may have a derived thickness")
    if missing and EOT is None:
        raise StackError(f"layer '{layers[missing[0]].name}' has no thickness and no EOT is given")
    out: list[ResolvedLayer | None] = [None] * len(layers)
    known = 0.0
    for i, l in enumerate(layers):
        if l.thickness is not None:
            if l.thickness <= 0:
                raise StackError(f"layer '{l.name}': thickness must be positive")
            out[i] = _resolve(l, l.thickness, False)
            known += out[i].thickness * EPS_SIO2 / out[i].eps_eot
    if missing:
        i = missing[0]
        probe = _resolve(layers[i], 1.0, True)
        t = (EOT - known) * probe.eps_eot / EPS_SIO2
        if t <= 0:
            raise StackError(f"EOT {EOT} nm is smaller than the EOT of the fixed layers ({known:.4f} nm)")
        out[i] = _resolve(layers[i], t, True)
    res = [l for l in out if l is not None]
    eot = eot_of(res)
    if EOT is not None and abs(eot - EOT) > EOT_TOL_NM:
        raise StackError(f"EOT inconsistency: layers give {eot:.4f} nm, deck says {EOT} nm")
    rep = {"EOT_target": EOT, "EOT_obtained": eot,
           "derived": [l.name for l in res if l.derived],
           "layers": [{"name": l.name, "material": l.material, "thickness": l.thickness, "eps_eot": l.eps_eot}
                      for l in res]}
    return res, rep


def resolve_substrate(layers) -> list[ResolvedLayer]:
    if not layers:
        raise StackError("the substrate needs at least one layer")
    out = []
    for l in layers:
        if l.thickness is None or l.thickness <= 0:
            raise StackError(f"substrate layer '{l.name}' needs a positive thickness")
        if l.extent != "all":
            raise StackError(f"substrate layer '{l.name}': only extent 'all' is supported")
        out.append(_resolve(l, l.thickness, False))
    return out


def check_extents(tpl, stack: list[ResolvedLayer]) -> None:
    """Gate-stack extents must be nested (each layer lies on the one below) and stay between the contacts."""
    a_sheet, b_sheet = tpl.extent_range("sheet")
    prev = None
    for l in stack:
        if l.extent == "all":
            raise StackError(f"gate-stack layer '{l.name}': extent 'all' would cover the contacts")
        a, b = tpl.extent_range(l.extent)
        if a < a_sheet - 1e-9 or b > b_sheet + 1e-9:
            raise StackError(f"gate-stack layer '{l.name}' leaves the sheet")
        if prev is not None and (a < prev[0] - 1e-9 or b > prev[1] + 1e-9):
            raise StackError(f"gate-stack layer '{l.name}' overhangs the layer below")
        prev = (a, b)
    if stack:                                   # nested extents: the top layer covering the gate is sufficient
        a, b = tpl.extent_range(stack[-1].extent)
        g0, g1 = tpl.extent_range("gate")
        if a > g0 + 1e-9 or b < g1 - 1e-9:
            raise StackError("the gate stack must cover the gate range")
