"""Step 07: screened-Coulomb angular integral and the remote-impurity factor G(k_F d, r_s)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from graphen_dd.physics.angular_integral import angular_integral, get_table

pytestmark = [pytest.mark.step07, pytest.mark.physics]


def _ref(x, rs, chiral):
    f = (lambda t: math.sin(t) ** 2) if chiral else (lambda t: 1 - math.cos(t))
    return quad(lambda t: f(t) * math.exp(-4 * x * math.sin(t / 2)) / (2 * math.sin(t / 2) + 4 * rs) ** 2,
                0, 2 * math.pi, epsabs=0, epsrel=1e-13, limit=400)[0]


@pytest.mark.parametrize("chiral", [True, False])
@pytest.mark.parametrize("rs", [0.2, 0.5, 0.89, 1.5])
def test_table_vs_quad(chiral, rs):
    tab = get_table(rs, chiral)
    xs = np.array([0.0, 0.4, 1.12, 3.0, 10.0, 30.0])
    ref = np.array([_ref(x, rs, chiral) for x in xs])
    np.testing.assert_allclose(tab.eval(xs)[0], ref, rtol=1e-10)
    np.testing.assert_allclose(angular_integral(xs, rs, chiral)[0], ref, rtol=1e-10)


def test_derivative():
    tab = get_table(0.5)
    x = np.linspace(0.01, 35.0, 2001)
    h = 1e-6
    fd = (tab.eval(x + h)[0] - tab.eval(x - h)[0]) / (2 * h)
    np.testing.assert_allclose(tab.eval(x)[1], fd, rtol=1e-6)


@pytest.mark.parametrize("n,d,ref", [(1e13, 2.0, 10.4), (5e12, 2.0, 5.8), (4e12, 2.6, 7.3)])
def test_G_values_reference(n, d, ref):
    x = math.sqrt(math.pi * n * 1e4) * d * 1e-9
    assert float(get_table(0.5).G(np.array([x]))[0]) == pytest.approx(ref, abs=0.1)


def test_G_asymptotics():
    tab = get_table(0.5)
    assert float(tab.G(np.array([0.0]))[0]) == pytest.approx(1.0)
    # small-angle scattering is never exponentially suppressed: G grows slower than e^(2x) for large x
    x = np.array([5.0, 10.0])
    G = tab.G(x)
    assert np.all(G < np.exp(2 * x))
    slope = np.log(G[1] / G[0]) / np.log(x[1] / x[0])
    assert 2.5 < slope < 3.5                                  # ~ (k_F d)^3
