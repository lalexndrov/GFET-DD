"""Device deck schema (contract C-1) - pydantic v2 models with strict validation.

* unknown keys are errors (``extra='forbid'``) on every level;
* quantities accept a bare number (in the field's engineering unit) or a string with units ("1.0 um", "500 ohm*um",
  "82 meV"); they are stored as floats in the engineering unit of the field (nm, V, eV, cm^-2, cm^2/(V s), s,
  ohm*um, ohm*cm^2, nF/cm^2) - the unit parser of the solver checks the dimensions;
* derived quantities: EOT-derived gate-stack thicknesses (geometry.stacks; an EOT mismatch is an error), the
  substrate thickness, the feature positions, the gate work function for ``auto_center_CNP``;
* ``to_template`` / ``to_mesh_spec`` convert a deck into the geometry template (M1) and the mesh spec (M2).

Sweeps over deck parameters (``variants``) are expanded by ``expand_variants`` into independent decks (runner).
"""

from __future__ import annotations

import json
import copy
import itertools
import math
from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from graphen_dd.units import from_si, parse_quantity

SCHEMA = "graphen_dd.deck/1"

# Global lattice temperature (isothermal solver: one constant T, no heat equation).  # ASSUMPTION: A-1601
T_LIMITS_K = (150.0, 500.0)          # accepted deck temperatures
T_MOBILITY_RANGE_K = (250.0, 400.0)  # range in which the 300 K mobility / v_sat parameters are used as is (A-1605)


def _q(unit: str):
    def conv(v):
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("boolean is not a quantity")
        return float(f"{from_si(parse_quantity(v, unit), unit):.14g}")       # drop conversion round-off
    return BeforeValidator(conv)


Length = Annotated[float, _q("nm")]
Voltage = Annotated[float, _q("V")]
Energy = Annotated[float, _q("eV")]
Density = Annotated[float, _q("cm^-2")]
Mobility = Annotated[float, _q("cm^2/(V*s)")]
Time = Annotated[float, _q("s")]
Temperature = Annotated[float, _q("K")]
RCW = Annotated[float, _q("ohm*um")]
RhoC = Annotated[float, _q("ohm*cm^2")]
Cap = Annotated[float, _q("nF/cm^2")]
Resistance = Annotated[float, _q("ohm")]
Angle = Annotated[float, BeforeValidator(lambda v: float(str(v).replace("deg", "").strip()) if v is not None else None)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


# --- template / geometry ----------------------------------------------------------------------------------------------
class LayerIn(Strict):
    material: str
    thickness: Union[Literal["derived"], Length] = "derived"
    extent: Literal["gate", "sheet", "all"] = "gate"
    name: str | None = None
    eps: float | None = None                 # effective permittivity override (EOT bookkeeping)
    C_e: Cap | None = None                   # effective layer capacitance -> eps = C_e t / eps0


class BendIn(Strict):
    profile: Literal["sin2", "arc", "step", "table"] = "sin2"
    A: Length = 0.0
    L_bend: Length = 250.0
    center: Union[Length, str] = "gate_center"
    R: Length | None = None
    theta0: Angle | None = None
    n_hills: int = 1
    h: Length | None = None
    table: list[tuple[float, float]] = []


class BackBoundary(Strict):
    type: Literal["dirichlet", "neumann"] = "dirichlet"
    terminal: str = "B"
    work_function: Union[Literal["Phi0"], Energy] = "Phi0"


class TemplateIn(Strict):
    L_g: Length = 250.0
    L_acc_S: Length = 250.0
    L_acc_D: Length = 250.0
    L_c: Length = 200.0
    W: Length = 1000.0
    t_sub: Length | None = None
    margin: Length = 200.0
    t_air: Length = 100.0
    t_gate_metal: Length = 50.0
    tos_gate_overlap: Length = 0.0           # extension of access-range offset sheets under the gate (D2 sweep)
    EOT: Length | None = None
    gate_stack: list[LayerIn]
    substrate: list[LayerIn]
    back_boundary: BackBoundary = BackBoundary()
    curvature: Union[BendIn, list[BendIn], None] = None

    @property
    def bends(self) -> list[BendIn]:
        if self.curvature is None:
            return []
        return self.curvature if isinstance(self.curvature, list) else [self.curvature]


# --- sheet physics ----------------------------------------------------------------------------------------------------
class MobilityIn(Strict):
    model: Literal["constant", "split_2d3d"] = "constant"
    mu_n: Mobility | None = None
    mu_p: Mobility | None = None
    ballistic: bool = False
    rho_LA: Resistance | None = None
    impurity_planes: Any = None
    remote_phonons: Any = None


class VsatIn(Strict):
    model: Literal["none", "dorgan", "meric", "constant"] = "none"
    modes: Any = None
    rule: Literal["weighted", "lowest"] = "weighted"
    alpha: float = 0.55
    beta: float = 1.0
    prefactor: float = 1.0                   # calibration factor on the Dorgan form (DEV-005: 0.263 from D1-CAL)
    v_sat: float | None = None               # cm/s for model 'constant'
    hbar_omega: Energy | None = None         # phonon energy of model 'meric' (default: database, 54 meV)
    offset: float = 0.0                      # model 'meric': v_sat = v_F (hbar_omega / E_F - offset)


class RecombinationIn(Strict):
    model: Literal["none", "R1", "R2", "R3"] = "none"
    tau_r: Time | None = None
    tau_n: Time | None = None
    tau_p: Time | None = None
    B: float | None = None


class EnvironmentIn(Strict):
    # 'none': empty sheet without carriers (no screening, electrostatics only; needs solver.mode: poisson)
    statistics: Literal["S1", "S1b", "S1p", "S2", "S3", "none"] = "S1p"
    sigma_p: Energy | None = None
    n0: Density | None = None
    E_g: Energy | None = None
    m_eff: float | None = None
    chi: Energy | None = None
    mobility: MobilityIn = MobilityIn()
    vsat: VsatIn = VsatIn()
    recombination: RecombinationIn = RecombinationIn()


class SegmentIn(Strict):
    name: str
    range: tuple[str, str]
    material: str = "graphene"
    env: str


class SheetIn(Strict):
    segments: list[SegmentIn]
    environments: dict[str, EnvironmentIn]
    footprint_env: str | None = None
    footprint_material: str | None = None


class ChargeSheetIn(Strict):
    name: str
    kind: Literal["fixed", "acceptor_gaussian", "amphoteric_table"]
    parent: str = "gamma"
    offset: Length = 0.0
    ranges: list[str]
    sigma: Density | None = None             # fixed sheet density (e cm^-2, signed)
    calibrate_to_p: Density | None = None
    N: Density | None = None
    E: Energy | None = None
    width: Energy | None = None
    occupancy: str | None = None
    n_tr: Density | None = None
    shape: str | None = None


class ContactIn(Strict):
    model: Literal["lumped_line", "ideal", "distributed_ohmic", "schottky_2d"] = "lumped_line"
    geometry: Literal["top", "edge", "line"] = "top"
    R_C_W: RCW | None = None
    rho_c: RhoC | None = None
    d_gap: Length | None = None
    eps_gap: float | None = None
    phi_B: Energy | None = None
    metal: str = "Cr"
    # 'neutral' (edge contacts, ohmic): charge-neutral contact as in silicon TCAD (psi = V + psi_bi): the wall potential
    # is set so that the metal causes no band bending in the sheet (equilibrium psi of the sheet at neutral_ref_length
    # from the contact line, A-2107); the contact physics stays in R_C
    work_function: Union[Literal["Phi0", "neutral"], Energy] = "Phi0"
    height: Length = 50.0
    neutral_ref_length: Length = 20.0
    # ASSUMPTION: A-2106 edge contacts: no velocity saturation within this distance of the contact line (metal-pinned,
    # quasi-ballistic depleted strip; contact physics is in R_C)
    vsat_free_length: Length = 5.0

    @model_validator(mode="after")
    def _need(self):
        if self.model == "lumped_line" and self.R_C_W is None:
            raise ValueError("lumped_line contact needs R_C_W")
        if self.model == "distributed_ohmic" and self.rho_c is None:
            raise ValueError("distributed_ohmic contact needs rho_c")
        if self.work_function == "neutral" and (self.geometry != "edge" or self.model not in ("lumped_line", "ideal")):
            raise ValueError("work_function: neutral needs an ohmic (lumped_line / ideal) edge contact")
        if self.neutral_ref_length <= 0:
            raise ValueError("neutral_ref_length must be positive")
        return self


class GateMetal(Strict):
    work_function: Union[Literal["auto_center_CNP", "auto_center_midgap", "Phi0"], Energy] = "auto_center_CNP"


class GateIn(Strict):
    metal: GateMetal = GateMetal()


class ContactsIn(Strict):
    S: ContactIn
    D: ContactIn
    G: GateIn = GateIn()


class JunctionsIn(Strict):
    default: Literal["sg", "te", "tfe"] = "te"
    dE_C: Energy | None = None
    dE_V: Energy | None = None


class AnisotropyIn(Strict):
    orientation: dict[str, str] = {}


class CurvatureModeIn(Strict):
    mode: Literal["membrane", "facet"] = "membrane"
    theta_c: Angle = 10.0
    dtheta: Angle = 2.0
    env: str | None = None          # facet mode: environment of the collapsed (zero-gap) Gamma vertices


class StrainIn(Strict):
    """Optional arc-length strain hook: eps_xx = min(f_adh (sqrt(1 + z'^2) - 1), eps_max);
    Dirac sheets: Dirac-point shift g_s eps_xx; gapped sheets: gap change a_g eps_xx (midgap fixed)."""
    f_adh: float = 0.0
    eps_max: float = 0.02
    g_s: Energy = 0.0
    a_g: Energy = 0.0


# --- bias plan, mesh, solver ------------------------------------------------------------------------------------------
class Sweep(Strict):
    sweep: tuple[Voltage, Voltage, Voltage]

    @model_validator(mode="after")
    def _check(self):
        a, b, s = self.sweep
        if s == 0 or (b - a) * s < 0:
            raise ValueError(f"sweep {self.sweep}: step must be non-zero and point from start to stop")
        return self

    def values(self):
        a, b, s = self.sweep
        n = int(math.floor((b - a) / s + 1e-9))
        return [a + i * s for i in range(n + 1)]


TerminalValue = Union[Sweep, Voltage, list[Voltage]]


class BiasEntry(Strict):
    name: str
    V_G: TerminalValue = 0.0
    V_D: TerminalValue = 0.0
    V_S: TerminalValue = 0.0
    V_B: TerminalValue = 0.0

    @model_validator(mode="after")
    def _one_sweep(self):
        sw = [k for k in ("V_G", "V_D", "V_S", "V_B") if isinstance(getattr(self, k), Sweep)]
        if len(sw) > 1:
            raise ValueError(f"bias entry '{self.name}': at most one swept terminal ({sw})")
        return self

    def plan(self) -> list[tuple[dict[str, float], str | None, list[float]]]:
        """[(fixed terminal values, swept terminal or None, swept values)] - one item per combination of listed
        values (outer loops) with the swept terminal inside."""
        fixed, lists, swept, sv = {}, {}, None, []
        for k in ("V_G", "V_D", "V_S", "V_B"):
            v = getattr(self, k)
            t = k[2:]
            if isinstance(v, Sweep):
                swept, sv = t, v.values()
            elif isinstance(v, list):
                lists[t] = v
            else:
                fixed[t] = float(v)
        out = []
        for combo in itertools.product(*lists.values()) if lists else [()]:
            f = dict(fixed)
            f.update(dict(zip(lists, combo)))
            out.append((f, swept, sv))
        return out


class AdaptIn(Strict):
    max_cycles: int = 0
    tol: float = 0.5


class MeshIn(Strict):
    h_gamma: Length = 2.0
    h_gamma_fine: Length = 1.0
    fine_radius: Length = 30.0
    shell_layers: dict[str, int] = {}
    h_back: Length = 50.0
    h_top: Length = 100.0
    h_margin: Length = 20.0
    h_y: Length = 25.0
    adapt: AdaptIn = AdaptIn()


class ContinuationIn(Strict):
    dV_max: Voltage = 0.1


class NonlinearIn(Strict):
    max_iter: int = 30
    tol_update: float = 1e-6
    tol_residual: float = 1e-10
    damping: Literal["backtracking", "monotonicity", "none"] = "backtracking"
    continuation: ContinuationIn = ContinuationIn()


class LinearIn(Strict):
    backend: Literal["auto", "superlu", "pardiso", "fieldsplit", "condensed"] = "auto"


class SolverIn(Strict):
    # 'dd': coupled drift-diffusion (Poisson + continuity on the sheet);
    # 'poisson': electrostatics only - Poisson in psi with the sheet in equilibrium (phi_n = phi_p = V_S = V_D);
    # exact without current, i.e. for an empty sheet (statistics: none) or V_S = V_D at every bias point
    mode: Literal["dd", "poisson"] = "dd"
    nonlinear: NonlinearIn = NonlinearIn()
    linear: LinearIn = LinearIn()


class Deck(Strict):
    schema_: Literal["graphen_dd.deck/1"] = Field(SCHEMA, alias="schema")
    device: str
    title: str | None = None
    dimension: Literal[2, 3] = 2
    temperature: Temperature = 300.0
    template: TemplateIn
    sheet: SheetIn
    charge_sheets: list[ChargeSheetIn] = []
    environment: Union[Literal["auto"], dict[str, Any]] = "auto"
    anisotropy: AnisotropyIn = AnisotropyIn()
    curvature_mode: Union[Literal["membrane", "facet"], CurvatureModeIn] = "membrane"
    strain: StrainIn = StrainIn()
    junctions: JunctionsIn = JunctionsIn()
    contacts: ContactsIn
    bias_plan: list[BiasEntry]
    mesh: MeshIn = MeshIn()
    solver: SolverIn = SolverIn()
    # verbosity: progress level of a run, 0-3 or quiet / normal / verbose / debug (graphen_dd.diagnostics.progress)
    diagnostics: dict[str, Any] = {}
    # vtk: true -> after the run every stored bias point is exported for ParaView (graphen-dd run: <workdir>/fields/)
    outputs: dict[str, Any] = {}
    variants: dict[str, list[Any]] = {}      # dotted deck path -> values (cartesian product, expand_variants)

    # --- consistency checks and derived quantities --------------------------------------------------------------------
    @model_validator(mode="after")
    def _consistency(self):
        from graphen_dd_workflow.geometry.stacks import StackError
        from graphen_dd_workflow.geometry.template import SEGMENT_FEATURES

        # ASSUMPTION: A-1601 one global temperature in [150, 500] K (default 300 K); outside 250-400 K the deck is
        # accepted with a mobility warning (temperature_warning)
        lo, hi = T_LIMITS_K
        if not lo <= self.temperature <= hi:
            raise ValueError(f"temperature {self.temperature:g} K outside the supported range {lo:g}-{hi:g} K")
        if "verbosity" in self.diagnostics:
            from graphen_dd.diagnostics.progress import parse_level

            parse_level(self.diagnostics["verbosity"])
        names = set()
        for s in self.sheet.segments:
            for f in s.range:
                if f not in SEGMENT_FEATURES:
                    raise ValueError(f"segment '{s.name}': unknown feature '{f}' (allowed: {SEGMENT_FEATURES})")
            if s.env not in self.sheet.environments:
                raise ValueError(f"segment '{s.name}': unknown environment '{s.env}'")
            names.add(s.name)
        if self.sheet.footprint_env and self.sheet.footprint_env not in self.sheet.environments:
            raise ValueError(f"footprint_env '{self.sheet.footprint_env}' is not an environment")
        for cs in self.charge_sheets:
            bad = [r for r in cs.ranges if r not in names]
            if bad:
                raise ValueError(f"charge sheet '{cs.name}': unknown segment ranges {bad}")
        if not self.bias_plan:
            raise ValueError("bias_plan is empty")
        cm = self.curvature_mode
        if not isinstance(cm, str) and cm.env is not None and cm.env not in self.sheet.environments:
            raise ValueError(f"curvature_mode.env '{cm.env}' is not an environment")
        if not isinstance(self.outputs.get("vtk", False), bool):
            raise ValueError("outputs.vtk must be true or false")
        self._check_mode()
        if self.strain.f_adh < 0 or self.strain.eps_max < 0:
            raise ValueError("strain: f_adh and eps_max must be >= 0")
        if self.template.t_sub is not None:
            tot = sum(l.thickness for l in self.template.substrate if l.thickness != "derived")
            if abs(tot - self.template.t_sub) > 1e-9:
                raise ValueError(f"t_sub = {self.template.t_sub} nm but the substrate layers sum to {tot} nm")
        try:
            self.derived()
        except StackError as e:
            raise ValueError(str(e)) from None
        return self

    def temperature_warning(self) -> str | None:
        """Warning text when T lies outside the range in which the 300 K mobility parameters are used, else None."""
        lo, hi = T_MOBILITY_RANGE_K
        if lo <= self.temperature <= hi:
            return None
        return (f"WARNING: T = {self.temperature:g} K is outside {lo:g}-{hi:g} K. Statistics, diffusion, thermionic "
                f"emission and trap occupancy follow T, but the mobility and v_sat parameters (rho_LA, remote "
                f"phonons, impurity terms, calibrated v_sat prefactors) are the 300 K values: currents are not "
                f"reliable at this temperature.")

    def derived(self) -> dict:
        from graphen_dd_workflow.geometry.stacks import resolve_gate_stack, resolve_substrate

        tpl = self.to_template()
        st, rep = resolve_gate_stack(tpl.gate_stack, tpl.EOT)
        sub = resolve_substrate(tpl.substrate)
        return {"gate_stack": [{"name": l.name, "material": l.material, "thickness_nm": l.thickness,
                                "derived": l.derived, "eps_eot": l.eps_eot} for l in st],
                "EOT_nm": rep["EOT_obtained"], "t_sub_nm": sum(l.thickness for l in sub), "features_nm": tpl.features,
                "gate_work_function_eV": self.gate_work_function_eV(), "bias_points": self.n_bias_points()}

    def sheet_is_empty(self) -> bool:
        """True when every sheet environment is 'none' (no carriers anywhere on the sheet)."""
        return all(e.statistics == "none" for e in self.sheet.environments.values())

    def bias_points(self):
        """Every bias point of the plan as (entry, combination index, point index, {terminal: V})."""
        for e in self.bias_plan:
            for ci, (fixed, swept, values) in enumerate(e.plan()):
                for k, v in enumerate(values if swept else [None]):
                    V = dict(fixed)
                    if swept:
                        V[swept] = float(v)
                    yield e.name, ci, k, V

    def _check_mode(self) -> None:
        empty = [n for n, e in self.sheet.environments.items() if e.statistics == "none"]
        if self.solver.mode == "dd":
            if empty:
                raise ValueError(f"environments {empty} have statistics 'none' (no carriers): drift-diffusion is "
                                 "undefined on an empty sheet, use solver.mode: poisson")
            return
        if self.sheet_is_empty():
            return
        for entry, ci, k, V in self.bias_points():
            if abs(V.get("S", 0.0) - V.get("D", 0.0)) > 1e-12:
                raise ValueError(f"solver.mode poisson keeps the sheet in equilibrium and needs V_S = V_D (bias "
                                 f"entry '{entry}', point {k}: V_S = {V.get('S', 0.0)}, V_D = {V.get('D', 0.0)}); "
                                 "use mode dd or an empty sheet (statistics: none)")

    def n_bias_points(self) -> int:
        return sum(max(1, len(sv)) for e in self.bias_plan for _, _, sv in e.plan())

    def gate_work_function_eV(self) -> float:
        """auto_center_CNP: Phi_m = Phi0 + e V_c with V_c the centre of the first V_G sweep (flat band of the
        graphene gate stack at V_c; back gate and fixed charges ignored).  auto_center_midgap: Phi_m = chi + E_g/2
        + e V_c of the channel environment (midgap of a gapped channel at the window centre)."""  # A-1602, A-2001
        from graphen_dd.constants import PHI0_EV

        wf = self.contacts.G.metal.work_function
        if wf == "Phi0":
            return PHI0_EV
        if wf not in ("auto_center_CNP", "auto_center_midgap"):
            return float(wf)
        vc = 0.0
        for e in self.bias_plan:
            if isinstance(e.V_G, Sweep):
                a, b, _ = e.V_G.sweep
                vc = 0.5 * (a + b)
                break
        if wf == "auto_center_CNP":
            return PHI0_EV + vc
        ch = [s for s in self.sheet.segments if tuple(s.range) == ("gate_start", "gate_end")]
        env = self.sheet.environments[ch[0].env if ch else self.sheet.segments[0].env]
        chi = env.chi if env.chi is not None else PHI0_EV
        Eg = env.E_g if (env.E_g is not None and env.statistics == "S2") else 0.0
        return chi + 0.5 * Eg + vc

    # --- conversions --------------------------------------------------------------------------------------------------
    def to_template(self):
        from graphen_dd.constants import EPS0

        from graphen_dd_workflow.geometry.template import (Bend, ChargeSheet, Contact, DeviceTemplate, Layer,
                                                           Segment)

        t = self.template

        def layer(l: LayerIn, i: int, prefix: str) -> Layer:
            th = None if l.thickness == "derived" else float(l.thickness)
            eps = l.eps
            if l.C_e is not None:
                if th is None:
                    raise ValueError("a layer with C_e needs an explicit thickness")
                eps = l.C_e * 1e-5 * th * 1e-9 / EPS0
            return Layer(l.name or (l.material if prefix == "" else f"{l.material}"), l.material, th, l.extent, eps)

        def bend(b: BendIn) -> Bend:
            return Bend(profile=b.profile, A=b.A, L_bend=b.L_bend, center=b.center, R=b.R, theta0_deg=b.theta0,
                        n_hills=b.n_hills, h=b.h, table=tuple(tuple(p) for p in b.table))

        mats = {s.material for s in self.sheet.segments}
        fp_mat = self.sheet.footprint_material or (self.sheet.segments[0].material if len(mats) else "graphene")
        cmode = self.curvature_mode if isinstance(self.curvature_mode, str) else self.curvature_mode.mode
        th_c = 10.0 if isinstance(self.curvature_mode, str) else self.curvature_mode.theta_c
        dth = 2.0 if isinstance(self.curvature_mode, str) else self.curvature_mode.dtheta
        sheets = tuple(ChargeSheet(cs.name, cs.kind, cs.offset, tuple(cs.ranges),
                                   {k: v for k, v in cs.model_dump().items()
                                    if k not in ("name", "kind", "parent", "offset", "ranges") and v is not None})
                       for cs in self.charge_sheets)
        return DeviceTemplate(
            device=self.device, L_g=t.L_g, L_acc_S=t.L_acc_S, L_acc_D=t.L_acc_D, L_c=t.L_c, W=t.W, margin=t.margin,
            t_air=t.t_air, t_gate_metal=t.t_gate_metal, EOT=t.EOT,
            gate_stack=tuple(layer(l, i, "") for i, l in enumerate(t.gate_stack)),
            substrate=tuple(layer(l, i, "") for i, l in enumerate(t.substrate)),
            contacts=(Contact("S", self.contacts.S.geometry, self.contacts.S.height, self.contacts.S.metal),
                      Contact("D", self.contacts.D.geometry, self.contacts.D.height, self.contacts.D.metal)),
            segments=tuple(Segment(s.name, s.range[0], s.range[1], s.material) for s in self.sheet.segments),
            footprint_material=fp_mat, charge_sheets=sheets, bends=tuple(bend(b) for b in t.bends),
            orientation=tuple(sorted(self.anisotropy.orientation.items())), curvature_mode=cmode, theta_c_deg=th_c,
            dtheta_deg=dth, back_boundary=t.back_boundary.type, tos_gate_overlap=t.tos_gate_overlap)

    def to_mesh_spec(self):
        from graphen_dd_workflow.meshing.sizing import MeshSpec

        m = self.mesh
        return MeshSpec(h_gamma=m.h_gamma, h_fine=m.h_gamma_fine, fine_radius=m.fine_radius,
                        layers=dict(m.shell_layers),
                        h_back=m.h_back, h_top=m.h_top, h_margin=m.h_margin, h_y=m.h_y)


# --- loading and variants ---------------------------------------------------------------------------------------------
def load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_deck(path_or_dict) -> Deck:
    d = path_or_dict if isinstance(path_or_dict, dict) else load_yaml(path_or_dict)
    return Deck.model_validate(d)


def deck_of_results(text: str) -> Deck:
    """Deck stored in a results file.  Legacy keys of older schema revisions are dropped: junctions.tunneling (never
    used by the solver; removed in step 21, TFE is junctions.default: tfe)."""
    d = json.loads(text)
    d.get("junctions", {}).pop("tunneling", None)
    return Deck.model_validate(d)


def _set_path(d: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def expand_variants(raw: dict) -> list[tuple[str, Deck]]:
    """Cartesian product of the ``variants`` entries -> [(variant name, Deck)] (no variants: one deck)."""
    var = raw.get("variants") or {}
    if not var:
        return [("base", Deck.model_validate(raw))]
    keys = list(var)
    out = []
    for combo in itertools.product(*[var[k] for k in keys]):
        d = copy.deepcopy(raw)
        d.pop("variants")
        for k, v in zip(keys, combo):
            _set_path(d, k, v)
        name = ",".join(f"{k.split('.')[-1]}={v}" for k, v in zip(keys, combo))
        out.append((name, Deck.model_validate(d)))
    return out


def json_schema() -> dict:
    return Deck.model_json_schema(by_alias=True)
