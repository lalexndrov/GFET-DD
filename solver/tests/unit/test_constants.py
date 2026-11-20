"""Step 00: TDD Appendix A constants recomputed from CODATA values.

Tolerance: half a unit of the last digit quoted in the TDD (the TDD value is reproduced to all quoted digits).
"""

from __future__ import annotations

import math

import pytest

from graphen_dd.constants import EPS0, K_B, Q_E, thermal_voltage
from graphen_dd.physics import closed_form as cf
from graphen_dd.units import from_si, to_si

pytestmark = [pytest.mark.step00, pytest.mark.core]

NM, CM2, T = 1e-9, 1e-4, 300.0


def half_ulp(quoted: str) -> float:
    mant = quoted.lower().split("e")[0]
    digits = mant.split(".")[1] if "." in mant else ""
    return 0.5 * 10 ** (-len(digits)) / abs(float(mant))


CASES = [
    ("k_B T [meV]", "25.85", lambda: K_B * T / Q_E * 1e3),
    ("U_T [mV]", "25.85", lambda: thermal_voltage(T) * 1e3),
    ("N_g [cm^-2]", "9.82e10", lambda: cf.dirac_Ng(T) * CM2),
    ("n_i clean graphene [cm^-2]", "8.08e10", lambda: cf.dirac_ni_clean(T) * CM2),
    ("C_q,min [uF/cm^2]", "0.844", lambda: from_si(cf.dirac_cq_min(T), "uF/cm^2")),
    ("E_F(1e12) [meV]", "117", lambda: cf.dirac_EF_T0(1e12 / CM2) / Q_E * 1e3),
    ("C_q(1e12, T=0) [uF/cm^2]", "2.75", lambda: from_si(cf.dirac_cq_T0(1e12 / CM2), "uF/cm^2")),
    ("E_F(1e13) [meV]", "369", lambda: cf.dirac_EF_T0(1e13 / CM2) / Q_E * 1e3),
    ("C_q(1e13, T=0) [uF/cm^2]", "8.69", lambda: from_si(cf.dirac_cq_T0(1e13 / CM2), "uF/cm^2")),
    ("C_ox(EOT 4.3 nm) [nF/cm^2]", "803", lambda: from_si(cf.cox_from_eot(4.3 * NM), "nF/cm^2")),
    ("EOT(15 nm HfO2, eps 16) [nm]", "3.66", lambda: cf.eot_from_layer(15 * NM, 16.0) / NM),
    ("C(15 nm HfO2) [nF/cm^2]", "944", lambda: from_si(cf.layer_capacitance(15 * NM, 16.0), "nF/cm^2")),
    ("EOT of 762 nF/cm^2 [nm]", "4.53", lambda: 3.9 * EPS0 / to_si(762, "nF/cm^2") / NM),
    ("C_back 300 nm SiO2 [nF/cm^2]", "11.5", lambda: from_si(cf.layer_capacitance(300 * NM, 3.9), "nF/cm^2")),
    ("C_back 300 nm SiC [nF/cm^2]", "28.6", lambda: from_si(cf.layer_capacitance(300 * NM, 9.7), "nF/cm^2")),
    ("SEG DOS [eV^-1 cm^-2]", "1.04e14", lambda: cf.parabolic_dos(0.25) * Q_E * CM2),
    ("SEG N_c [cm^-2]", "2.7e12", lambda: cf.parabolic_Nc(0.25, 1, T) * CM2),
    ("SEG n_i [cm^-2]", "2.5e7", lambda: cf.parabolic_ni(0.25, 0.25, 0.6 * Q_E, 1, T) * CM2),
    ("ideal SS [mV/dec]", "59.5", lambda: cf.ideal_subthreshold_swing(T) * 1e3),
    ("D1 access R_sh [kohm/sq]", "10.4", lambda: cf.sheet_resistance(5e11 / CM2, 0.12) / 1e3),
    ("D2 access R_sh [ohm/sq]", "36.7", lambda: cf.sheet_resistance(1e13 / CM2, 1.7)),
    ("QFSG access R_sh [ohm/sq]", "416", lambda: cf.sheet_resistance(5e12 / CM2, 0.3)),
    ("drop across 2 nm WSe2 at 1e13 [V]", "0.95",
     lambda: Q_E * 1e13 / CM2 / cf.layer_capacitance(2 * NM, 3.8)),
]


@pytest.mark.parametrize("name,quoted,fn", CASES, ids=[c[0] for c in CASES])
def test_appendix_a_value(name, quoted, fn):
    expected = float(quoted)
    assert fn() == pytest.approx(expected, rel=half_ulp(quoted))


def test_hbar_consistency():
    assert cf.HBAR == pytest.approx(6.62607015e-34 / (2 * math.pi), rel=1e-15)


def test_cq_min_equals_tdd_formula_at_dirac_point():
    # C_q,min = 4 e^2 kT ln2 / (pi hbar^2 v_F^2) = e^2 * 4 ln2 / pi * kT / (hbar v_F)^2
    alt = Q_E ** 2 * 4 * math.log(2) / math.pi * K_B * T / (cf.HBAR * 1e6) ** 2
    assert cf.dirac_cq_min(T) == pytest.approx(alt, rel=1e-14)
