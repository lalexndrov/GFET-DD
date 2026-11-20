"""Step 00: unit parser and conversions at the I/O boundary."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.constants import M_E, Q_E
from graphen_dd.units import convert, format_quantity, from_si, parse_quantity, parse_unit, to_si

pytestmark = [pytest.mark.step00, pytest.mark.core]

KNOWN = [
    ("803 nF/cm^2", 8.03e-3, "F/m^2"),
    ("500 ohm*um", 5.0e-4, "ohm m"),
    ("1e13 cm^-2", 1e17, "m^-2"),
    ("17000 cm^2/(V*s)", 1.7, "m^2/(V s)"),
    ("82 meV", 82e-3 * Q_E, "J"),
    ("5e-7 ohm*cm^2", 5e-11, "ohm m^2"),
    ("1 ps", 1e-12, "s"),
    ("0.25 m0", 0.25 * M_E, "kg"),
    ("1.0 um", 1e-6, "m"),
    ("1 µm", 1e-6, "m"),
    ("1 mA/um", 1e3, "A/m"),
    ("10 deg", math.radians(10), "rad"),
    ("300 K", 300.0, "K"),
    ("1e14 eV^-1 cm^-2", 1e18 / Q_E, "J^-1 m^-2"),
    ("2.9 uF/cm^2", 2.9e-2, "F/m^2"),
    ("30 ohm", 30.0, "ohm/sq"),
    ("59.5 mV/dec", 59.5e-3, "V"),
    ("1.5e7 cm/s", 1.5e5, "m/s"),
    ("4 Ang", 4e-10, "m"),
]


@pytest.mark.parametrize("text,si,unit", KNOWN, ids=[k[0] for k in KNOWN])
def test_known_conversions(text, si, unit):
    assert parse_quantity(text, expect=unit) == pytest.approx(si, rel=1e-12)


ROUND_TRIP_UNITS = ["nm", "um", "cm^-2", "nF/cm^2", "uF/cm^2", "ohm*um", "kohm/sq", "meV", "eV", "mA/um",
                    "cm^2/(V*s)", "cm/s", "ps", "ns", "ohm*cm^2", "eV^-1*cm^-2", "mV/dec"]


@pytest.mark.parametrize("unit", ROUND_TRIP_UNITS)
def test_round_trip(unit):
    x = np.array([1.234567e-7, 0.5, 3.0, 8.03e2, 4.2e13])
    np.testing.assert_allclose(from_si(to_si(x, unit), unit), x, rtol=1e-15)


def test_incompatible_conversion_raises():
    with pytest.raises(ValueError):
        convert(1.0, "nF/cm^2", "ohm")
    with pytest.raises(ValueError):
        parse_quantity("1 nm", expect="V")


def test_unknown_unit_raises():
    with pytest.raises(ValueError):
        parse_unit("furlong")


def test_bare_number_takes_expected_unit():
    assert parse_quantity("2.0", expect="nm") == pytest.approx(2e-9)
    assert parse_quantity(3, expect="meV") == pytest.approx(3e-3 * Q_E)


def test_equivalent_spellings():
    a = parse_unit("cm^2/(V*s)")
    b = parse_unit("cm**2/V/s")
    c = parse_unit("cm^2 V^-1 s^-1")
    assert a.factor == pytest.approx(b.factor) == pytest.approx(c.factor)
    assert a.dims == b.dims == c.dims


def test_format_quantity():
    assert format_quantity(8.03e-3, "nF/cm^2") == "803 nF/cm^2"
