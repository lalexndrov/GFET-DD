"""Step 09: contacts (footprint, lumped, Schottky) and charge sheets (fixed, traps, D_it, TOS)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.constants import K_B, Q_E
from graphen_dd.devtools.steps import step09_contacts_sheets as S
from graphen_dd.physics.contacts import EdgeContact, FootprintContact, schottky_J0_line
from graphen_dd.physics.sheets import LevelDistribution

pytestmark = [pytest.mark.step09, pytest.mark.physics]
kT = K_B * 300.0
EV = Q_E


@pytest.mark.parametrize("ratio", [0.5, 1.0, 3.0])
def test_T2_tlm(ratio):
    RCW, exp, *_ = S.tlm(ratio)
    assert RCW == pytest.approx(exp, rel=1e-3)


def test_lumped_contact_resistance():
    R, R_exp = S.lumped_check()
    assert R == pytest.approx(R_exp, rel=1e-4)


@pytest.mark.parametrize("kind,J0", [("footprint", 1e4), ("edge", 2e-3)])
def test_schottky_ideal_diode(kind, J0):
    V = np.array([-0.2, 0.05])
    y = S.schottky_iv(V, kind, J0)
    np.testing.assert_allclose(y, np.exp(V / S.SC.U_T) - 1.0, rtol=2e-3)


def test_contact_validation():
    with pytest.raises(ValueError):
        EdgeContact("S", (0,), "schottky")
    with pytest.raises(ValueError):
        FootprintContact("S", (0,), "ohmic")
    assert schottky_J0_line(0.2 * EV) / schottky_J0_line(0.3 * EV) == pytest.approx(math.exp(0.1 * EV / kT))


def test_discrete_acceptor_and_donor():
    acc = LevelDistribution.discrete(1e12, 0.1 * EV, "acceptor", g=2.0)
    x = np.array([-3.0, 0.0, 2.0])
    s, ds = acc.charge(x, kT)
    np.testing.assert_allclose(s, -1e16 / (1 + 2.0 * np.exp(0.1 * EV / kT + x)), rtol=1e-12)
    don = LevelDistribution.discrete(1e12, -0.1 * EV, "donor")
    s, _ = don.charge(x, kT)
    np.testing.assert_allclose(s, 1e16 / (1 + np.exp(0.1 * EV / kT - x)), rtol=1e-12)
    h = 1e-6
    fd = (acc.charge(x + h, kT)[0] - acc.charge(x - h, kT)[0]) / (2 * h)
    np.testing.assert_allclose(ds, fd, rtol=1e-6)


def test_gaussian_total_and_full_occupancy():
    d = LevelDistribution.gaussian(5e13, 0.0, 0.2 * EV)
    assert d.total == pytest.approx(5e17, rel=1e-12)
    s, _ = d.charge(np.array([-60.0]), kT)                 # E_F far above the band: fully occupied acceptors
    assert s[0] == pytest.approx(-5e17, rel=1e-9)


def test_amphoteric_dit_neutral_at_cnl_and_capacitance():
    Eg = 0.6 * EV
    d = LevelDistribution.amphoteric_dit(Eg, "uniform", D_it=1e12)
    assert d.total == pytest.approx(1e16 / EV * Eg, rel=1e-9)
    s, ds = d.charge(np.array([0.0, 2.0]), kT)             # x = (E_mid - E_F)/kT; CNL at midgap
    assert abs(s[0]) < 1e-6 * d.total
    # C_it = e^2 D_it: x up = E_F down -> fewer occupied acceptors, more ionised donors: d sigma / dx = +kT D_it
    assert ds[1] == pytest.approx(kT * 1e16 / EV, rel=1e-3)
    g = LevelDistribution.amphoteric_dit(Eg, "gaussian_midgap", n_tr_cm2=3e12)
    assert g.total == pytest.approx(3e16, rel=1e-9)


def test_ss_with_dit():
    SS, full, simple, info = S.ss_vs_dit(1e12)
    assert SS == pytest.approx(full, rel=2e-3)
    assert SS == pytest.approx(simple, rel=0.02)


def test_qfsg_polarization_charge():
    sig, p = S.qfsg_polarization()
    assert p == pytest.approx(5e12, rel=1e-3)
    assert sig / Q_E / 1e4 == pytest.approx(-5.05e12, rel=0.01)


def test_tos_stack_regression():
    r = S.tos_stack(2.4, 5e13, 5.3854)
    assert r["p_cm2"] == pytest.approx(7.0e12, rel=0.02)


def test_coupled_jacobian_fd():
    assert S.fd_check() < 1e-7
