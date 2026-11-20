"""Step 01: analytic Fermi-Dirac integrals F0, F1 (fast paths and references)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from graphen_dd.physics import fermi

pytestmark = [pytest.mark.step01, pytest.mark.physics]


def test_f1_at_zero():
    assert float(fermi.fd1(0.0)) == pytest.approx(math.pi ** 2 / 12, rel=1e-14)


@pytest.mark.parametrize("eta", [-30.0, -5.0, -0.5, 0.0, 0.3, 0.7, 3.0, 20.0, 80.0])
def test_f1_f0_against_quadrature(eta):
    ref1 = quad(lambda x: x / (1 + math.exp(min(x - eta, 700))), 0, max(eta, 0) + 60, limit=200,
                epsabs=0, epsrel=1e-13)[0]
    assert float(fermi.fd1(eta)) == pytest.approx(ref1, rel=1e-11)
    assert float(fermi.fd0(eta)) == pytest.approx(math.log1p(math.exp(eta)), rel=1e-14)


def test_reflection_identity():
    e = np.linspace(-40, 300, 20001)
    lhs = fermi.fd1(e) + fermi.fd1(-e)
    np.testing.assert_allclose(lhs, e ** 2 / 2 + math.pi ** 2 / 6, rtol=1e-14)


def test_series_spence_branch_join():
    # x = e^eta = 0.5 switches between the series and spence branches
    e0 = math.log(0.5)
    a, b = float(fermi.fd1(e0 - 1e-12)), float(fermi.fd1(e0 + 1e-12))
    assert abs(a - b) < 1e-11


def test_log_gamma_stable_extremes():
    e = np.array([-1000.0, -745.0, -60.0, 0.0, 60.0, 1000.0])
    for lg in (fermi.fd1_log_gamma(e), fermi.fd0_log_gamma(e)):
        assert np.all(np.isfinite(lg))
    assert abs(float(fermi.fd1_log_gamma(-1000.0))) < 1e-300 + 1e-15
    assert float(fermi.fd1_log_gamma(1000.0)) == pytest.approx(math.log(1000.0 ** 2 / 2 + math.pi ** 2 / 6) - 1000.0)
    assert float(fermi.fd0_log_gamma(1000.0)) == pytest.approx(math.log(1000.0) - 1000.0)


def test_derivative_relations():
    e = np.linspace(-30, 50, 4001)
    h = 1e-5
    np.testing.assert_allclose((fermi.fd1(e + h) - fermi.fd1(e - h)) / (2 * h), fermi.fd0(e), rtol=1e-8)
    np.testing.assert_allclose((fermi.fd0(e + h) - fermi.fd0(e - h)) / (2 * h), fermi.dfd0(e), rtol=1e-8)


def test_fd0_inverse():
    e = np.linspace(-700, 700, 14001)
    np.testing.assert_allclose(fermi.fd0_inverse(fermi.fd0(e)), e, atol=1e-10, rtol=1e-14)
