"""Step 01: carrier-statistics engine (TDD 13.2 step 1 acceptance criteria)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from graphen_dd.constants import Q_E
from graphen_dd.physics.closed_form import dirac_cq_T0, dirac_cq_min, dirac_ni_clean
from graphen_dd.physics.dos import (BroadenedDiracDOS, DiracDOS, Parabolic2DDOS, PuddleDiracDOS, TabulatedDOS,
                                    puddle_sigma_for_n0)
from graphen_dd.physics.statistics import (DiracStatistics, ParabolicStatistics, SheetStatistics,
                                           carrier_statistics)

pytestmark = [pytest.mark.step01, pytest.mark.physics]

CM2 = 1e-4
MEV = 1e-3 * Q_E
ETA = np.linspace(-40.0, 300.0, 34001)


@pytest.fixture(scope="module")
def dirac():
    return DiracDOS()


@pytest.fixture(scope="module")
def seg():
    return Parabolic2DDOS(0.25, 0.25, 0.6 * Q_E, 1)


@pytest.fixture(scope="module")
def s1(dirac):
    return carrier_statistics(dirac, "n"), DiracStatistics()


@pytest.fixture(scope="module")
def s2(seg):
    return carrier_statistics(seg, "n"), ParabolicStatistics(seg.D_e)


@pytest.fixture(scope="module")
def s1b():
    return SheetStatistics(BroadenedDiracDOS(82 * MEV))


@pytest.fixture(scope="module")
def all_models(s1, s2, s1b):
    return {"S1tab": s1[0], "S1an": s1[1], "S2tab": s2[0], "S2an": s2[1], "S1b": s1b.n}


# --- accuracy of the tabulated master path ------------------------------------------------
@pytest.mark.parametrize("which", ["s1", "s2"])
def test_tabulated_vs_analytic(which, request):
    tab, an = request.getfixturevalue(which)
    assert tab.N_ref == pytest.approx(an.N_ref, rel=1e-12)
    for a, b in zip(tab.eval(ETA)[:2], an.eval(ETA)[:2]):
        assert np.max(np.abs(a / b - 1)) < 1e-6
    assert np.max(np.abs(tab.log_gamma(ETA) - an.log_gamma(ETA))) < 1e-6
    assert np.max(np.abs(tab.dlog_gamma(ETA) - an.dlog_gamma(ETA))) < 1e-6


def test_tabulated_dos_reproduces_analytic(dirac, seg, s1, s2):
    Et = np.linspace(-2.0, 2.0, 4001) * Q_E
    t_d = carrier_statistics(TabulatedDOS(Et, dirac.D(Et), 0.0, 0.0, tail="linear"), "n")
    Es = np.linspace(-1.5, 1.5, 3001) * Q_E
    t_s = carrier_statistics(TabulatedDOS(Es, seg.D(Es), seg.E_c, seg.E_v, tail="constant"), "n")
    assert np.max(np.abs(t_d.F(ETA) / s1[1].F(ETA) - 1)) < 1e-6
    assert np.max(np.abs(t_s.F(ETA) / s2[1].F(ETA) - 1)) < 1e-6


# --- derivative and inverse consistency ---------------------------------------------------
@pytest.mark.parametrize("name", ["S1tab", "S1an", "S2tab", "S2an", "S1b"])
def test_derivatives_vs_fd(all_models, name):
    st = all_models[name]
    h = 1e-5
    fd = (st.F(ETA + h) - st.F(ETA - h)) / (2 * h)
    assert np.max(np.abs(st.dF(ETA) / fd - 1)) < 1e-6
    fdl = (st.log_gamma(ETA + h) - st.log_gamma(ETA - h)) / (2 * h)
    assert np.max(np.abs(st.dlog_gamma(ETA) - fdl)) < 1e-6


@pytest.mark.parametrize("name", ["S1tab", "S1an", "S2tab", "S2an", "S1b"])
def test_inverse_round_trip(all_models, name):
    st = all_models[name]
    e = np.concatenate([ETA, [-80.0, -61.0, 601.0, 900.0]])
    assert np.max(np.abs(st.inverse(st.F(e)) - e)) < 1e-10


def test_eval_matches_individual_methods(all_models):
    for st in all_models.values():
        F, dF, lg, dlg = st.eval(ETA[::50])
        np.testing.assert_array_equal(F, st.F(ETA[::50]))
        np.testing.assert_allclose(dF, st.dF(ETA[::50]), rtol=1e-15)
        np.testing.assert_allclose(lg, st.log_gamma(ETA[::50]), rtol=1e-15, atol=1e-15)
        np.testing.assert_allclose(dlg, st.dlog_gamma(ETA[::50]), rtol=1e-14, atol=1e-15)


# --- asymptotics ----------------------------------------------------------------------------
@pytest.mark.parametrize("eta", [300.0, 1000.0])
def test_log_gamma_asymptotics(s1, s2, eta):
    assert float(s1[0].log_gamma(eta)) == pytest.approx(math.log(eta ** 2 / 2 + math.pi ** 2 / 6) - eta, rel=1e-8)
    assert float(s2[0].log_gamma(eta)) == pytest.approx(math.log(eta) - eta, rel=1e-8)


@pytest.mark.parametrize("name", ["S1tab", "S2tab", "S1b"])
def test_boltzmann_limit(all_models, name):
    assert abs(math.exp(float(all_models[name].log_gamma(-20.0))) - 1.0) < 1e-8


def test_tails_continuous(s1):
    tab = s1[0]
    g = tab.eta_nodes
    for x in (g[0], g[-1]):
        lo, hi = tab.eval(np.array([x - 1e-9, x + 1e-9]))[2]
        assert abs(lo - hi) < 1e-8


def test_monotone(all_models):
    e = np.linspace(-70, 700, 200001)
    for st in all_models.values():
        assert np.all(st.dF(e) > 0)


# --- physical calibration points ----------------------------------------------------------
def test_seg_intrinsic_density(seg):
    st = SheetStatistics(seg)
    n, p = st.densities(0.0)
    assert float(n) * CM2 == pytest.approx(2.5e7, rel=0.02)
    assert float(n / p) == pytest.approx(1.0, rel=1e-10)


def test_clean_graphene_cq_min_and_ni(dirac):
    st = SheetStatistics(dirac)
    assert float(st.quantum_capacitance(0.0)) == pytest.approx(dirac_cq_min(), rel=1e-8)
    assert float(st.quantum_capacitance(0.0)) / 1e-2 == pytest.approx(0.844, rel=0.005)
    assert float(st.densities(0.0)[0]) == pytest.approx(dirac_ni_clean(), rel=1e-8)


def test_cq_degenerate_limit(dirac):
    st = SheetStatistics(dirac)
    EF = Q_E * brentq(lambda e: float(np.subtract(*st.densities(e * Q_E))) - 1e17, 0.0, 1.0, xtol=1e-12)
    assert float(st.quantum_capacitance(EF)) == pytest.approx(dirac_cq_T0(1e17), rel=0.01)


def test_sheet_charge_neutrality_symmetric_dirac(s1b):
    n, p = s1b.densities(np.array([0.0]))
    assert float(n[0]) == pytest.approx(float(p[0]), rel=1e-14)


# --- model S1p (puddle-averaged Dirac cone; owner decision DEV-003, option C) ---------------
@pytest.fixture(scope="module")
def s1p():
    return SheetStatistics(PuddleDiracDOS(puddle_sigma_for_n0(5e11 / CM2, 300.0)))


def test_puddle_sigma_default_value():
    assert puddle_sigma_for_n0(5e11 / CM2, 300.0) / MEV == pytest.approx(67.872, abs=1e-3)
    with pytest.raises(ValueError):
        puddle_sigma_for_n0(1e11 / CM2, 300.0)        # below 2 n_i


def test_s1p_reproduces_n0(s1p):
    n, p = s1p.densities(0.0)
    assert float(n + p) * CM2 == pytest.approx(5e11, rel=1e-8)


def test_s1p_sigma_calibration_within_1meV():
    """TDD 13.2 step 1 criterion (sigma_p reproduces n + p = 5e11 within 1 meV) with the S1p model."""
    def n0(sig_meV):
        st = SheetStatistics(PuddleDiracDOS(sig_meV * MEV), eta_grid=np.linspace(-30, 30, 1201))
        n, p = st.densities(0.0)
        return float(n + p)

    sig = brentq(lambda s: n0(s) - 5e11 / CM2, 30.0, 200.0, xtol=1e-6)
    assert abs(sig - puddle_sigma_for_n0(5e11 / CM2, 300.0) / MEV) <= 1.0


@pytest.mark.parametrize("eta", [-40.0, -10.0, -2.0, 0.0, 1.5, 7.0, 40.0, 300.0])
def test_s1p_against_quadrature(s1p, eta):
    from scipy.integrate import quad
    from graphen_dd.constants import K_B
    from graphen_dd.physics import fermi
    s = s1p.n.sigma / (K_B * 300.0)
    ref = quad(lambda v: float(fermi.fd1(eta - v)) * math.exp(-v * v / (2 * s * s)) / (math.sqrt(2 * math.pi) * s),
               -14 * s, 14 * s, epsrel=1e-13, epsabs=0, limit=400)[0]
    assert float(s1p.n.F(eta)) * math.exp(0.5 * s * s) == pytest.approx(ref, rel=1e-10)


def test_s1p_same_electrostatics_as_s1b(s1p):
    sb = SheetStatistics(BroadenedDiracDOS(s1p.n.sigma))
    E = np.linspace(-0.5, 0.5, 2001) * Q_E
    np.testing.assert_allclose(s1p.quantum_capacitance(E), sb.quantum_capacitance(E), rtol=1e-6)
    n1, p1 = s1p.densities(E)
    n2, p2 = sb.densities(E)
    assert np.max(np.abs((p1 - n1) - (p2 - n2))) < 1e-6 * np.max(np.abs(p2 - n2))


def test_s1p_cq_min_close_to_tdd_observer_value(s1p):
    assert float(s1p.quantum_capacitance(0.0)) / 1e-2 == pytest.approx(1.5, rel=0.10)


def test_s1p_consistency(s1p):
    st = s1p.n
    h = 1e-5
    assert np.max(np.abs(st.dF(ETA) / ((st.F(ETA + h) - st.F(ETA - h)) / (2 * h)) - 1)) < 1e-6
    assert np.max(np.abs(st.inverse(st.F(ETA)) - ETA)) < 1e-10
    assert abs(math.exp(float(st.log_gamma(-50.0))) - 1.0) < 1e-8


def test_s1b_82meV_regression():
    """Documents the S1b behaviour behind DEV-003 (n + p = 3.85e11 cm^-2 at 82 meV, 300 K)."""
    st = SheetStatistics(BroadenedDiracDOS(82 * MEV), eta_grid=np.linspace(-30, 30, 1201))
    n, p = st.densities(0.0)
    assert float(n + p) * CM2 == pytest.approx(3.853e11, rel=1e-3)


def test_analytic_path_rejected_for_broadened():
    with pytest.raises(ValueError):
        carrier_statistics(BroadenedDiracDOS(0.05 * Q_E), "n", path="analytic")
