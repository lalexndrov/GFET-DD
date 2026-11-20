"""Unit parsing and conversion at the I/O boundary.

The solver works in SI internally (and in scaled units inside the kernels, see
``graphen_dd.core.scaling``).  Device-engineering units are accepted only at the boundary:

    >>> to_si(803.0, "nF/cm^2")            # -> 8.03e-3 F/m^2
    >>> parse_quantity("500 ohm*um")       # -> 5.0e-4 ohm*m
    >>> from_si(1e16, "cm^-2")             # -> 1e12

Grammar of a unit expression::

    expr   := factor (( '*' | '/' | '.' ) factor)*
    factor := atom ( ('^' | '**') signed_number )?
    atom   := NAME | '(' expr ')' | '1'

Each unit carries an SI factor and a dimension vector over the base quantities
(m, kg, s, A, K).  Additive offsets (degree Celsius) are deliberately not supported.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from graphen_dd.constants import M_E, Q_E

_BASE = ("m", "kg", "s", "A", "K")


@dataclass(frozen=True)
class Unit:
    """A multiplicative unit: value_SI = value * factor; dims are exponents of (m, kg, s, A, K)."""

    factor: float
    dims: tuple[float, float, float, float, float]

    def __mul__(self, other: "Unit") -> "Unit":
        return Unit(self.factor * other.factor, tuple(a + b for a, b in zip(self.dims, other.dims)))

    def __truediv__(self, other: "Unit") -> "Unit":
        return Unit(self.factor / other.factor, tuple(a - b for a, b in zip(self.dims, other.dims)))

    def __pow__(self, p: float) -> "Unit":
        return Unit(self.factor ** p, tuple(a * p for a in self.dims))

    def dim_string(self) -> str:
        parts = [f"{b}^{e:g}" for b, e in zip(_BASE, self.dims) if abs(e) > 1e-12]
        return " ".join(parts) if parts else "1"


def _u(factor: float, m=0, kg=0, s=0, A=0, K=0) -> Unit:
    return Unit(float(factor), (float(m), float(kg), float(s), float(A), float(K)))


# --- named units (no prefixes) ----------------------------------------------------------
_V = _u(1.0, m=2, kg=1, s=-3, A=-1)
_J = _u(1.0, m=2, kg=1, s=-2)
_OHM = _u(1.0, m=2, kg=1, s=-3, A=-2)
_NAMED: dict[str, Unit] = {
    "1": _u(1.0),
    "m": _u(1.0, m=1),
    "g": _u(1e-3, kg=1),
    "s": _u(1.0, s=1),
    "A": _u(1.0, A=1),
    "K": _u(1.0, K=1),
    "V": _V,
    "J": _J,
    "W": _u(1.0, m=2, kg=1, s=-3),
    "C": _u(1.0, s=1, A=1),
    "F": _u(1.0, m=-2, kg=-1, s=4, A=2),
    "S": _u(1.0, m=-2, kg=-1, s=3, A=2),
    "ohm": _OHM,
    "Ohm": _OHM,
    "Ω": _OHM,          # Greek capital omega
    "Ω": _OHM,          # ohm sign
    "Hz": _u(1.0, s=-1),
    "eV": Unit(Q_E * _J.factor, _J.dims),
    "m0": _u(M_E, kg=1),     # electron rest mass (effective masses)
    "sq": _u(1.0),           # "per square" in sheet resistances (dimensionless)
    "dec": _u(1.0),          # decade (subthreshold swing mV/dec; dimensionless)
    "deg": _u(math.pi / 180.0),
    "rad": _u(1.0),
    "percent": _u(1e-2),
    "%": _u(1e-2),
    "Ang": _u(1e-10, m=1),   # Angstrom ("A" is the ampere)
}

_PREFIX: dict[str, float] = {
    "a": 1e-18, "f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6,
    "m": 1e-3, "c": 1e-2, "d": 1e-1, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12,
}
# Units that accept SI prefixes.  Dimensionless helpers and m0 do not.
_PREFIXABLE = {"m", "g", "s", "A", "K", "V", "J", "W", "C", "F", "S", "ohm", "Ohm", "Ω", "Ω", "Hz", "eV"}


def _lookup(name: str) -> Unit:
    if name in _NAMED:
        return _NAMED[name]
    for plen in (1,):
        pre, base = name[:plen], name[plen:]
        if pre in _PREFIX and base in _PREFIXABLE:
            b = _NAMED[base]
            return Unit(b.factor * _PREFIX[pre], b.dims)
    raise ValueError(f"unknown unit '{name}'")


_TOKEN = re.compile(r"\s*(?:(\*\*|\^)|([*/.()])|([+-]?\d+(?:\.\d+)?)|([A-Za-zµμΩΩ%][A-Za-z0-9µμΩΩ]*))")


def _tokenize(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot parse unit expression '{expr}' at position {pos}")
        pow_, op, num, name = m.groups()
        if pow_:
            tokens.append(("pow", "^"))
        elif op:
            tokens.append(("op", op))
        elif num is not None:
            tokens.append(("num", num))
        else:
            tokens.append(("name", name))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.t = tokens
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expr(self) -> Unit:
        u = self.factor()
        while True:
            kind, val = self.peek()
            if kind == "op" and val in "*./":
                self.take()
                rhs = self.factor()
                u = u / rhs if val == "/" else u * rhs
            elif kind in ("name", "num") or (kind == "op" and val == "("):
                u = u * self.factor()          # implicit multiplication: "V s"
            else:
                return u

    def factor(self) -> Unit:
        u = self.atom()
        kind, _ = self.peek()
        if kind == "pow":
            self.take()
            kind, val = self.take()
            if kind != "num":
                raise ValueError("exponent must be a number")
            u = u ** float(val)
        return u

    def atom(self) -> Unit:
        kind, val = self.take()
        if kind == "name":
            return _lookup(val)
        if kind == "num":
            if float(val) != 1.0:
                raise ValueError("only '1' is allowed as a numeric unit atom (e.g. '1/s')")
            return _NAMED["1"]
        if kind == "op" and val == "(":
            u = self.expr()
            k2, v2 = self.take()
            if (k2, v2) != ("op", ")"):
                raise ValueError("missing ')'")
            return u
        raise ValueError(f"unexpected token '{val}'")


_CACHE: dict[str, Unit] = {}


def parse_unit(expr: str) -> Unit:
    """Parse a unit expression into a :class:`Unit` (SI factor + dimension vector)."""
    key = expr.strip()
    if key in ("", "1", "-"):
        return _NAMED["1"]
    if key not in _CACHE:
        p = _Parser(_tokenize(key))
        u = p.expr()
        if p.i != len(p.t):
            raise ValueError(f"trailing tokens in unit expression '{expr}'")
        _CACHE[key] = u
    return _CACHE[key]


def _check_compatible(a: Unit, b: Unit, ua: str, ub: str) -> None:
    if any(abs(x - y) > 1e-12 for x, y in zip(a.dims, b.dims)):
        raise ValueError(f"incompatible units '{ua}' [{a.dim_string()}] and '{ub}' [{b.dim_string()}]")


def to_si(value, unit: str):
    """Convert value(s) given in ``unit`` to SI (works for floats and NumPy arrays)."""
    return value * parse_unit(unit).factor


def from_si(value, unit: str):
    """Convert SI value(s) to ``unit``."""
    return value / parse_unit(unit).factor


def convert(value, from_unit: str, to_unit: str):
    """Convert between two compatible units."""
    a, b = parse_unit(from_unit), parse_unit(to_unit)
    _check_compatible(a, b, from_unit, to_unit)
    return value * a.factor / b.factor


_QTY = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$")


def parse_quantity(text, expect: str | None = None) -> float:
    """Parse '803 nF/cm^2' (or a bare number) into an SI float.

    If ``expect`` is given (a unit expression), the dimensions of the parsed unit must match it;
    a bare number is then interpreted as already being in ``expect`` units.
    """
    if isinstance(text, (int, float)):
        return float(text) * (parse_unit(expect).factor if expect else 1.0)
    m = _QTY.match(str(text))
    if not m:
        raise ValueError(f"cannot parse quantity '{text}'")
    num, unit = float(m.group(1)), m.group(2)
    if not unit:
        return num * (parse_unit(expect).factor if expect else 1.0)
    u = parse_unit(unit)
    if expect is not None:
        _check_compatible(u, parse_unit(expect), unit, expect)
    return num * u.factor


def format_quantity(value_si: float, unit: str, fmt: str = ".4g") -> str:
    """Format an SI value in the given unit, e.g. format_quantity(8.03e-3, 'nF/cm^2') -> '803 nF/cm^2'."""
    return f"{from_si(value_si, unit):{fmt}} {unit}"
