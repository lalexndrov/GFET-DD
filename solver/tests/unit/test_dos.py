"""Step 01: sheet DOS models."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from graphen_dd.constants import HBAR, M_E, Q_E
from graphen_dd.physics.dos import BroadenedDiracDOS, DiracDOS, Parabolic2DDOS, TabulatedDOS

pytestmark = [pytest.mark.step01, pytest.mark.physics]
MEV = 1e-3 * Q_E


def test_dirac_slope_and_symmetry():
    d = DiracDOS()
    E = np.linspace(-0.5, 0.5, 11) * Q_E
    np.testing.assert_allclose(d.D(E), 2 * np.abs(E) / (math.pi * HBAR ** 2 * 1e12))
    np.testing.assert_allclose(d.g_n(np.abs(E)), d.g_p(np.abs(E)))
    assert d.E_g == 0.0


def test_broadened_dirac_is_convolution():
    s = 82 * MEV
    b, d = BroadenedDiracDOS(s), DiracDOS()
    for E in (0.0, 0.03 * Q_E, 0.2 * Q_E, -0.1 * Q_E):
        ref = quad(lambda x: d.D(E - x) * math.exp(-0.5 * (x / s) ** 2) / (math.sqrt(2 * math.pi) * s),
                   -12 * s, 12 * s, points=[E], epsrel=1e-12)[0]
        assert float(b.D(E)) == pytest.approx(ref, rel=1e-9)
    # far from the Dirac point the broadened DOS approaches the clean cone
    assert float(b.D(1.0 * Q_E)) == pytest.approx(float(d.D(1.0 * Q_E)), rel=1e-12)


def test_broadened_dirac_requires_positive_sigma():
    with pytest.raises(ValueError):
        BroadenedDiracDOS(0.0)


def test_parabolic_dos_values():
    p = Parabolic2DDOS(0.25, 0.4, 0.6 * Q_E, g_v=1)
    assert p.D_e == pytest.approx(0.25 * M_E / (math.pi * HBAR ** 2))
    assert p.D_h == pytest.approx(0.4 * M_E / (math.pi * HBAR ** 2))
    assert p.E_g == pytest.approx(0.6 * Q_E)
    assert float(p.D(0.0)) == 0.0
    assert float(p.D(0.31 * Q_E)) == pytest.approx(p.D_e)
    assert float(p.D(-0.31 * Q_E)) == pytest.approx(p.D_h)


def test_tabulated_dos_interpolation_and_tails():
    E = np.array([0.0, 1.0, 2.0])
    D = np.array([0.0, 2.0, 3.0])
    t = TabulatedDOS(E, D, E_c=0.0, E_v=0.0, tail="constant")
    assert float(t.D(0.5)) == pytest.approx(1.0)
    assert float(t.D(5.0)) == pytest.approx(3.0)
    tl = TabulatedDOS(E, D, E_c=0.0, E_v=0.0, tail="linear")
    assert float(tl.D(3.0)) == pytest.approx(4.0)
    assert float(tl.D(-5.0)) == 0.0                     # clipped at zero
    np.testing.assert_allclose(t.breakpoints_n(), [1.0, 2.0])


@pytest.mark.parametrize("bad", [
    dict(E=[0.0, 0.0], D=[1.0, 1.0]),
    dict(E=[0.0, 1.0], D=[1.0, -1.0]),
    dict(E=[0.0], D=[1.0]),
])
def test_tabulated_dos_validation(bad):
    with pytest.raises(ValueError):
        TabulatedDOS(bad["E"], bad["D"], 0.0, 0.0)
