"""Unified device template for D1, D1-CAL, D2 and D3.

All lengths in nm.  The x axis runs along the channel with the source contact footprint starting at x = 0:

    box_left | margin | contact S (L_c) | access S | gate (L_g) | access D | contact D (L_c) | margin | box_right

z is the out-of-plane axis (gate side up); y (3D only) is the width direction, 0 <= y <= W.  Gamma is the substrate
surface z_Gamma(x) (flat at z = 0 apart from the bends).  Layers above Gamma (``gate_stack``, bottom to top) and the
conformal substrate layers below Gamma are offset strips of Gamma (ALD-conformal); the lowest substrate layer
has a flat bottom, the back plane.  Metals (gate, contacts) are not meshed: their boundaries are electrode boundaries.

Layer extents: ``gate`` (over [gate_start, gate_end]), ``sheet`` (between the contacts, [contact_S_end,
contact_D_start]), ``all`` (whole box width; substrate layers only).  Contacts: ``top`` (metal pad of height t_m on
the footprint of Gamma; Gamma continues under the pad, footprint Robin, walls Dirichlet), ``edge`` (1D edge contact:
metal block butting the end of the sheet; Gamma ends at the metal wall) or ``line`` (no metal: a line contact at the
end of Gamma, e.g. on the lateral box wall with L_c = 0 and margin = 0 as in the solver's built-in test devices).

The presets are the benchmark devices; ``preset(name, **changes)`` returns a copy with changed fields and
``with_bend(tpl, ...)`` adds a curvature bend.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

from graphen_dd.constants import EPS0

SEGMENT_FEATURES = ("contact_S_start", "contact_S_end", "gate_start", "gate_center", "gate_end", "contact_D_start",
                    "contact_D_end", "box_left", "box_right")


@dataclass(frozen=True)
class Layer:
    """Dielectric layer.  thickness None: derived from the EOT (one layer of the gate stack at most)."""

    name: str
    material: str
    thickness: float | None = None
    extent: str = "gate"                       # gate | sheet | all
    eps_override: float | None = None          # effective permittivity used for the EOT bookkeeping (D1-CAL)


@dataclass(frozen=True)
class Contact:
    terminal: str
    kind: str = "top"                          # top | edge | line  (ASSUMPTION: A-1404 contact geometries)
    height: float = 50.0                       # t_m
    metal: str = "Cr"


@dataclass(frozen=True)
class Segment:
    """Sheet segment between two feature points; ``material`` is the sheet material name (graphene, SEG, QFSG)."""

    name: str
    start: str
    end: str
    material: str = "graphene"


@dataclass(frozen=True)
class ChargeSheet:
    """Charge sheet Gamma_c: offset along the normal of Gamma (0: coincident with Gamma) over segments."""

    name: str
    kind: str
    offset: float
    ranges: tuple[str, ...]
    params: dict[str, Any] = field(default_factory=dict, hash=False, compare=True)


@dataclass(frozen=True)
class Bend:
    """Curvature bend of Gamma: profile sin2 (A, L_bend), arc (R, theta0_deg, n_hills), step (h, R:
    S-shaped step of two tangent arcs) or table (x, z samples relative to the bend start, flat ends).

    center: a feature name (gate_center, gate_start, ...) or an x value; the bend is centered there."""

    profile: str = "sin2"
    A: float = 0.0
    L_bend: float = 250.0
    center: str | float = "gate_center"
    R: float | None = None
    theta0_deg: float | None = None
    n_hills: int = 1
    h: float | None = None
    table: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class DeviceTemplate:
    device: str
    L_g: float = 250.0
    L_acc_S: float = 250.0
    L_acc_D: float = 250.0
    L_c: float = 200.0
    W: float = 1000.0
    margin: float = 200.0                      # lateral margins beyond the contacts
    t_air: float = 100.0                       # air above the gate top (Neumann top)
    t_gate_metal: float = 50.0                 # ASSUMPTION: A-1401 gate electrode height above the stack
    EOT: float | None = 4.3
    gate_stack: tuple[Layer, ...] = ()
    substrate: tuple[Layer, ...] = ()
    contacts: tuple[Contact, Contact] = (Contact("S"), Contact("D"))
    segments: tuple[Segment, ...] = ()
    footprint_material: str = "graphene"
    charge_sheets: tuple[ChargeSheet, ...] = ()
    bends: tuple[Bend, ...] = ()
    orientation: tuple[tuple[str, str], ...] = ()   # (material, spec) overrides of the materials.yaml defaults
    curvature_mode: str = "membrane"           # D3: membrane | facet
    theta_c_deg: float = 10.0                  # facet-mode re-labelling threshold [ASSUMPTION]
    dtheta_deg: float = 2.0
    tos_gate_overlap: float = 0.0              # extension of access-range charge sheets under the gate (D2 sweep)
    back_boundary: str = "dirichlet"           # dirichlet (electrode B) | neumann
    R_allowed: float = 50.0                    # minimum allowed radius of curvature
    size_hints: tuple[tuple[str, float], ...] = (("gamma", 2.0), ("gamma_fine", 1.0), ("fine_radius", 30.0))

    # --- derived positions ----------------------------------------------------------------------------------------
    @property
    def features(self) -> dict[str, float]:
        cS0, cS1 = 0.0, self.L_c
        g0 = cS1 + self.L_acc_S
        g1 = g0 + self.L_g
        cD0 = g1 + self.L_acc_D
        cD1 = cD0 + self.L_c
        return {"box_left": -self.margin, "contact_S_start": cS0, "contact_S_end": cS1, "gate_start": g0,
                "gate_center": 0.5 * (g0 + g1), "gate_end": g1, "contact_D_start": cD0, "contact_D_end": cD1,
                "box_right": cD1 + self.margin}

    def x_of(self, where: str | float) -> float:
        return float(self.features[where]) if isinstance(where, str) else float(where)

    def extent_range(self, extent: str) -> tuple[float, float]:
        f = self.features
        if extent == "gate":
            return f["gate_start"], f["gate_end"]
        if extent == "sheet":
            return f["contact_S_end"], f["contact_D_start"]
        if extent == "all":
            return f["box_left"], f["box_right"]
        raise ValueError(f"unknown layer extent '{extent}'")

    @property
    def sheet_range(self) -> tuple[float, float]:
        """x range of Gamma: including the footprints for top contacts, between the metal walls for edge contacts."""
        f = self.features
        a = f["contact_S_start"] if self.contacts[0].kind == "top" else f["contact_S_end"]
        b = f["contact_D_end"] if self.contacts[1].kind == "top" else f["contact_D_start"]
        return a, b

    def segment_range(self, name: str) -> tuple[float, float]:
        for s in self.segments:
            if s.name == name:
                return self.x_of(s.start), self.x_of(s.end)
        raise KeyError(name)

    def charge_sheet_ranges(self, cs: ChargeSheet) -> list[tuple[float, float]]:
        """x ranges of a charge sheet; ranges adjacent to the gate are extended by tos_gate_overlap (>0: under the
        gate, <0: retracted)."""
        f = self.features
        out = []
        for r in cs.ranges:
            a, b = self.segment_range(r)
            if math.isclose(b, f["gate_start"]):
                b += self.tos_gate_overlap
            if math.isclose(a, f["gate_end"]):
                a -= self.tos_gate_overlap
            out.append((a, b))
        return out


# --- presets --------------------------------------------------------------------------------------------
def _segments(material_access: str, material_channel: str) -> tuple[Segment, ...]:
    return (Segment("access_S", "contact_S_end", "gate_start", material_access),
            Segment("channel", "gate_start", "gate_end", material_channel),
            Segment("access_D", "gate_end", "contact_D_start", material_access))


def _eps_from_ce(C_e_nF_cm2: float, t_nm: float) -> float:
    """Effective permittivity of a layer of thickness t with capacitance C_e."""
    return C_e_nF_cm2 * 1e-5 * t_nm * 1e-9 / EPS0


PRESETS: dict[str, DeviceTemplate] = {
    # ASSUMPTION: A-1402 gate dielectric over the gate range only in D1 / D3 (access regions uncapped)
    "D1": DeviceTemplate(
        device="D1", EOT=4.3,
        gate_stack=(Layer("HfO2", "HfO2", None, "gate"),),
        substrate=(Layer("SiO2", "SiO2", 300.0, "all"),),
        contacts=(Contact("S", "top"), Contact("D", "top")),
        segments=_segments("graphene", "graphene")),
    # D1-CAL (Meric 2008): 15 nm HfO2 with the effective permittivity of C_e = 762 nF/cm^2 (EOT 4.53 nm), 285 nm SiO2,
    # L_g = L_acc = 1 um, L_c = 500 nm (assumed), W = 2.1 um
    "D1-CAL": DeviceTemplate(
        device="D1-CAL", L_g=1000.0, L_acc_S=1000.0, L_acc_D=1000.0, L_c=500.0, W=2100.0, EOT=None,
        gate_stack=(Layer("HfO2", "HfO2", 15.0, "gate", eps_override=_eps_from_ce(762.0, 15.0)),),
        substrate=(Layer("SiO2", "SiO2", 285.0, "all"),),
        contacts=(Contact("S", "top"), Contact("D", "top")),
        segments=_segments("graphene", "graphene")),
    # D2 (Choi 2021): 275 nm SiO2 + 25 nm hBN (conformal), 3L WSe2 2.0 nm over the sheet, HfO2 from EOT 4.3 nm
    # (9.22 nm) under the gate, TOS sheet on top of the WSe2 over the access regions, 1D edge contacts
    "D2": DeviceTemplate(
        device="D2", EOT=4.3,
        gate_stack=(Layer("WSe2", "WSe2", 2.0, "sheet"), Layer("HfO2", "HfO2", None, "gate")),
        substrate=(Layer("SiO2", "SiO2", 275.0, "all"), Layer("hBN", "hBN", 25.0, "all")),
        contacts=(Contact("S", "edge"), Contact("D", "edge")),
        segments=_segments("graphene", "graphene"),
        charge_sheets=(ChargeSheet("TOS", "acceptor_gaussian", 2.0, ("access_S", "access_D"),
                                   {"N_cm2": 5e13, "E_eV": -5.6, "width_eV": 0.2,
                                    "occupancy": "local_quasi_equilibrium"}),)),
    # D3 (Zhao 2024): 4H-SiC, SEG channel with seamless QFSG access, Al2O3 from EOT 4.3 nm (9.92 nm) under the
    # gate, D_it at the SEG/Al2O3 interface and polarization doping of the QFSG (both coincident with Gamma)
    "D3": DeviceTemplate(
        device="D3", EOT=4.3,
        gate_stack=(Layer("Al2O3", "Al2O3", None, "gate"),),
        substrate=(Layer("SiC", "SiC", 300.0, "all"),),
        contacts=(Contact("S", "top"), Contact("D", "top")),
        segments=_segments("QFSG", "SEG"), footprint_material="QFSG",
        charge_sheets=(ChargeSheet("Dit", "amphoteric_table", 0.0, ("channel",),
                                   {"n_tr_cm2": 3e12, "shape": "gaussian_midgap", "width_eV": 0.1}),
                       ChargeSheet("pol", "fixed", 0.0, ("access_S", "access_D"), {"calibrate_to_p_cm2": 5e12})),
        curvature_mode="membrane"),
}


def preset(name: str, **changes) -> DeviceTemplate:
    if name not in PRESETS:
        raise KeyError(f"unknown device preset '{name}'; available: {', '.join(PRESETS)}")
    return replace(PRESETS[name], **changes)


def with_bend(tpl: DeviceTemplate, A: float, L_bend: float = 250.0, center: str | float = "gate_center",
              profile: str = "sin2", **kw) -> DeviceTemplate:
    return replace(tpl, bends=tpl.bends + (Bend(profile=profile, A=A, L_bend=L_bend, center=center, **kw),))
