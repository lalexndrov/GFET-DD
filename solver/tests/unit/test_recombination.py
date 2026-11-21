"""Step 06: generation-recombination models R1-R4 (properties and analytic derivatives)."""

from __future__ import annotations

import numpy as np
import pytest

from graphen_dd.devtools.cases import graphene
from graphen_dd.devtools.steps.step06_recombination import _density
from graphen_dd.nonlinear.homotopy import geometric_schedule
from graphen_dd.physics.recombination import SRH, Auger, DirectRecombination, FermiLevelRelaxation

pytestmark = [pytest.mark.step06, pytest.mark.physics]

MODELS = {"R1": FermiLevelRelaxation(2.0), "R2": SRH(1.0, 2.0, 0.3, 0.3), "R3": DirectRecombination(0.7),
          "R4": Auger(0.1, 0.2)}


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(60)
    N = 400
    psi, phin, phip = rng.uniform(-8, 8, N), rng.uniform(-5, 5, N), rng.uniform(-5, 5, N)
    phip[:30] = phin[:30]
    return _density(graphene("S1p")), psi, phin, phip, np.zeros(N)


@pytest.mark.parametrize("name", list(MODELS))
def test_zero_and_sign(setup, name):
    dens, psi, phin, phip, cz = setup
    R, _ = MODELS[name].evaluate(dens, psi, phin, phip, cz, cz)
    assert np.all(R[:30] == 0.0)
    assert np.all(np.sign(R[30:]) == np.sign(phip[30:] - phin[30:]))


@pytest.mark.parametrize("name", list(MODELS))
def test_derivatives_fd(setup, name):
    dens, psi, phin, phip, cz = setup
    m = MODELS[name]
    R, dR = m.evaluate(dens, psi, phin, phip, cz, cz)
    for j in range(3):
        a = [psi.copy(), phin.copy(), phip.copy()]
        b = [psi.copy(), phin.copy(), phip.copy()]
        a[j] += 1e-6
        b[j] -= 1e-6
        fd = (m.evaluate(dens, *a, cz, cz)[0] - m.evaluate(dens, *b, cz, cz)[0]) / 2e-6
        assert np.max(np.abs(fd - dR[:, j]) / (np.abs(dR).max(axis=1) + 1e-300)) < 1e-7


def test_R1_conserves_local_net_charge(setup):
    dens, psi, phin, phip, cz = setup
    m = MODELS["R1"]
    x = m.solve_phi_star(dens, psi, phin, phip, cz, cz)
    n, _, p, _ = dens(psi - phin, phip - psi)
    ns, _, ps, _ = dens(psi - x, x - psi)
    np.testing.assert_allclose(ps - ns, p - n, rtol=1e-10, atol=1e-12 * np.max(np.abs(p - n)))
    lo, hi = np.minimum(phin, phip), np.maximum(phin, phip)
    assert np.all((x >= lo - 1e-14) & (x <= hi + 1e-14))
    R, _ = m.evaluate(dens, psi, phin, phip, cz, cz)
    np.testing.assert_allclose(R * m.tau, np.where(n < p, n - ns, p - ps), rtol=1e-12)


def test_R1_scales_with_tau(setup):
    dens, psi, phin, phip, cz = setup
    R1, _ = FermiLevelRelaxation(1.0).evaluate(dens, psi, phin, phip, cz, cz)
    R2, _ = FermiLevelRelaxation(4.0).evaluate(dens, psi, phin, phip, cz, cz)
    np.testing.assert_allclose(R1, 4.0 * R2, rtol=1e-12)


def test_geometric_schedule():
    assert geometric_schedule(1e-11, 1e-15, 10.0) == pytest.approx([1e-11, 1e-12, 1e-13, 1e-14, 1e-15])
    assert geometric_schedule(1.0, 100.0, 10.0) == pytest.approx([1.0, 10.0, 100.0])
