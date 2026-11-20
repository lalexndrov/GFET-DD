"""Step 02: degenerate Scharfetter-Gummel edge kernel (TDD 5.11.6, App. B.3/B.5, test T-3)."""

from __future__ import annotations

import numpy as np
import pytest

from graphen_dd.constants import Q_E
from graphen_dd.core.sg_edge import carrier_vertex_state, edge_flux, edge_flux_compiled, edge_flux_n, edge_flux_p
from graphen_dd.physics.dos import DiracDOS, Parabolic2DDOS, PuddleDiracDOS, puddle_sigma_for_n0
from graphen_dd.physics.statistics import SheetStatistics

pytestmark = [pytest.mark.step02, pytest.mark.core]
N0 = 1e16


@pytest.fixture(scope="module")
def mats():
    return [SheetStatistics(DiracDOS()), SheetStatistics(PuddleDiracDOS(puddle_sigma_for_n0(5e15, 300.0))),
            SheetStatistics(Parabolic2DDOS(0.25, 0.25, 0.6 * Q_E))]


def state(mats, carrier, m, psi, phi, c_band):
    st = mats[m].n if carrier == "n" else mats[m].p
    return carrier_vertex_state(carrier, st, np.atleast_1d(psi), np.atleast_1d(phi), c_band, np.log(st.N_ref / N0))


def flux(mats, carrier, mk, ml, x, cbk, cbl, T=0.8, mu=2.5, dmu=None):
    a = state(mats, carrier, mk, x[0], x[2], cbk)
    b = state(mats, carrier, ml, x[1], x[3], cbl)
    return edge_flux(carrier, np.atleast_1d(T), np.atleast_1d(mu), np.atleast_1d(x[0]), np.atleast_1d(x[1]),
                     a[5], b[5], a[1], b[1], a[2], b[2], a[3], b[3], a[4], b[4], dmu=dmu), a, b


@pytest.mark.parametrize("carrier", ["n", "p"])
def test_T3_zero_flux_random(mats, carrier):
    rng = np.random.default_rng(7 if carrier == "n" else 8)
    worst = 0.0
    for _ in range(1000):
        mk, ml = (int(v) for v in rng.integers(0, 3, 2))
        psi_k, psi_l = rng.uniform(-30, 30, 2)
        phi = rng.uniform(-10, 10)
        cbk, cbl = rng.uniform(-12, 2, 2)
        (F, _), a, b = flux(mats, carrier, mk, ml, [psi_k, psi_l, phi, phi], cbk, cbl)
        worst = max(worst, abs(float(F[0])) / (0.8 * 2.5 * max(float(a[1][0]), float(b[1][0]))))
    assert worst < 1e-14


@pytest.mark.parametrize("carrier", ["n", "p"])
def test_antisymmetry(mats, carrier):
    rng = np.random.default_rng(11)
    for _ in range(100):
        mk, ml = (int(v) for v in rng.integers(0, 3, 2))
        x = rng.uniform(-10, 10, 4)
        cbk, cbl = rng.uniform(-8, 2, 2)
        (Fkl, Jkl), _, _ = flux(mats, carrier, mk, ml, x, cbk, cbl)
        (Flk, Jlk), _, _ = flux(mats, carrier, ml, mk, x[[1, 0, 3, 2]], cbl, cbk)
        assert abs(float(Fkl[0] + Flk[0])) <= 1e-14 * abs(float(Fkl[0]))
        np.testing.assert_allclose(Jkl[0], -Jlk[0][[1, 0, 3, 2]], rtol=1e-12, atol=1e-14 * np.abs(Jkl).max())


def _mu_model(mats, carrier, mk, ml, x, cbk, cbl, mu0=5.0, nref=30.0):
    """mu = mu0/(1 + total density/nref) with exact (1, 6) derivatives."""
    other = "p" if carrier == "n" else "n"
    a = state(mats, carrier, mk, x[0], x[2], cbk)
    b = state(mats, carrier, ml, x[1], x[3], cbl)
    ok = state(mats, other, mk, x[0], x[4], -cbk - 1.0)
    ol = state(mats, other, ml, x[1], x[5], -cbl - 1.0)
    s = 1.0 if carrier == "n" else -1.0
    tot = a[1] + b[1] + ok[1] + ol[1]
    mu = mu0 / (1 + tot / nref)
    g = -mu0 / nref / (1 + tot / nref) ** 2
    dmu = np.stack([g * (s * a[2] - s * ok[2]), g * (s * b[2] - s * ol[2]), -g * s * a[2], -g * s * b[2],
                    g * s * ok[2], g * s * ol[2]], axis=1)
    return mu, dmu


@pytest.mark.parametrize("carrier", ["n", "p"])
@pytest.mark.parametrize("mk,ml", [(0, 0), (1, 1), (2, 2), (1, 2), (2, 0)])
def test_derivatives_vs_fd(mats, carrier, mk, ml):
    rng = np.random.default_rng(100 * mk + ml)
    for _ in range(10):
        x0 = np.concatenate([rng.uniform(-8, 8, 2), rng.uniform(-3, 3, 4)])
        cbk, cbl = rng.uniform(-6, 2, 2)

        def f(x):
            mu, dmu = _mu_model(mats, carrier, mk, ml, x, cbk, cbl)
            return flux(mats, carrier, mk, ml, x, cbk, cbl, mu=mu, dmu=dmu)[0]

        F0, J0 = f(x0)
        sc = np.max(np.abs(J0))
        for j in range(6):
            h = 1e-6
            xp, xm = x0.copy(), x0.copy()
            xp[j] += h
            xm[j] -= h
            fd = (f(xp)[0][0] - f(xm)[0][0]) / (2 * h)
            assert abs(fd - J0[0, j]) <= 1e-7 * sc


def test_boltzmann_limit_equals_classical(mats):
    st = mats[0].n
    psi = np.linspace(-1, 1, 101)
    a = carrier_vertex_state("n", st, np.zeros_like(psi), np.full_like(psi, 20.0), 0.0, 0.0)
    b = carrier_vertex_state("n", st, psi, np.full_like(psi, 20.3), 0.0, 0.0)
    args = (np.ones_like(psi), np.ones_like(psi), np.zeros_like(psi), psi, a[5], b[5], a[1], b[1], a[2], b[2],
            a[3], b[3], a[4], b[4])
    Fd, Fc = edge_flux("n", *args)[0], edge_flux("n", *args, classical=True)[0]
    assert np.max(np.abs(Fd / Fc - 1)) < 1e-8


def test_classical_sg_inconsistent_for_degenerate(mats):
    # documents why the degenerate scheme is mandatory: equilibrium current of classical SG at eta = 10
    o = np.ones(1)
    a = state(mats, "n", 0, 0.0, -10.0, 0.0)
    b = state(mats, "n", 0, 1.0, -10.0, 0.0)
    args = (o, o, 0 * o, o, a[5], b[5], a[1], b[1], a[2], b[2], a[3], b[3], a[4], b[4])
    assert abs(float(edge_flux("n", *args, classical=True)[0][0])) > 0.1 * float(a[1][0])
    assert abs(float(edge_flux("n", *args)[0][0])) < 1e-14 * float(b[1][0])


def test_drift_and_diffusion_limits():
    d = np.linspace(-50, 50, 501)
    o = np.ones_like(d)
    z = 0 * o
    F = edge_flux_n(0.5 * o, 2.0 * o, z, d, z, z, 3.7 * o, 3.7 * o, o, o, z, z, z, z)[0]
    np.testing.assert_allclose(F, -0.5 * 2.0 * 3.7 * d, rtol=1e-13, atol=1e-13)
    nl = np.linspace(0.1, 10, d.size)
    F = edge_flux_n(0.5 * o, 2.0 * o, z, z, z, z, 2 * o, nl, o, o, z, z, z, z)[0]
    np.testing.assert_allclose(F, nl - 2.0, atol=1e-14)
    Fp = edge_flux_p(0.5 * o, 2.0 * o, z, z, z, z, 2 * o, nl, o, o, z, z, z, z)[0]
    np.testing.assert_allclose(Fp, 2.0 - nl, atol=1e-14)


def test_hole_drift_sign():
    # uniform holes, psi_l > psi_k: field points k -> l?  E = -grad psi points l -> k, holes drift l -> k,
    # hole current flows l -> k, i.e. the outward current from k is negative (psit = psi here, d = +1).
    o = np.ones(1)
    z = 0 * o
    F = edge_flux_p(o, o, z, o, z, z, o, o, o, o, z, z, z, z)[0]
    assert F[0] < 0


@pytest.mark.parametrize("carrier", ["n", "p"])
def test_numba_matches_numpy(carrier):
    rng = np.random.default_rng(3)
    n = 20000
    args = [rng.uniform(0.1, 2, n), rng.uniform(1, 20, n), rng.uniform(-30, 30, n), rng.uniform(-30, 30, n),
            rng.uniform(-5, 5, n), rng.uniform(-5, 5, n), rng.uniform(0.01, 100, n), rng.uniform(0.01, 100, n),
            rng.uniform(0.01, 100, n), rng.uniform(0.01, 100, n), rng.uniform(-3, 0, n), rng.uniform(-3, 0, n),
            rng.uniform(-1, 0, n), rng.uniform(-1, 0, n)]
    for dmu in (None, rng.normal(size=(n, 6))):
        Fa, Ja = edge_flux(carrier, *args, dmu=dmu)
        Fb, Jb = edge_flux_compiled(carrier, *args, dmu=dmu)
        assert np.max(np.abs(Fa - Fb) / np.maximum(np.abs(Fa), 1e-300)) < 1e-12
        assert np.max(np.abs(Ja - Jb)) < 1e-12 * np.max(np.abs(Ja))
    Fc, _ = edge_flux_compiled(carrier, *args, classical=True)
    np.testing.assert_allclose(Fc, edge_flux(carrier, *args, classical=True)[0], rtol=1e-12)
