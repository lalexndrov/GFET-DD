"""Step 00: scale factors of the dimensionless system (TDD 4.11, core/scaling.py docstring)."""

from __future__ import annotations

import pytest

from graphen_dd.constants import EPS0, K_B, Q_E
from graphen_dd.core.scaling import Scaling
from graphen_dd.physics.closed_form import dirac_cq_min

pytestmark = [pytest.mark.step00, pytest.mark.core]


@pytest.fixture
def sc():
    return Scaling()


def test_defaults(sc):
    assert (sc.T, sc.L0, sc.N0, sc.mu0) == (300.0, 1e-9, 1e16, 0.1)
    assert sc.U_T == pytest.approx(K_B * 300 / Q_E, rel=1e-15)


def test_poisson_coefficient(sc):
    assert sc.lam == pytest.approx(Q_E * 1e16 * 1e-9 / (EPS0 * sc.U_T), rel=1e-15)
    assert sc.lam == pytest.approx(7.00, abs=0.01)


def test_current_scales(sc):
    assert sc.I0 == pytest.approx(Q_E * 0.1 * 1e16 * sc.U_T, rel=1e-15)
    assert sc.J0 == pytest.approx(sc.I0 / 1e-9, rel=1e-15)
    assert sc.J0 / 1e3 == pytest.approx(4.14, abs=0.01)          # mA/um
    assert sc.flux_scale(2) == sc.J0 and sc.flux_scale(3) == sc.I0
    with pytest.raises(ValueError):
        sc.flux_scale(1)


@pytest.mark.parametrize("dim", [2, 3])
def test_poisson_row_balances_sheet_term(sc, dim):
    # K^ psi^ - lam |w^| sigma^ : the row scale times lam equals the sheet-charge term scale e N0 L0^(d-1)
    assert sc.poisson_row_scale(dim) * sc.lam == pytest.approx(Q_E * sc.N0 * sc.L0 ** (dim - 1), rel=1e-14)


def test_derived_scales_consistent(sc):
    assert sc.R0 == pytest.approx(sc.J0 / (Q_E * sc.L0), rel=1e-14)
    assert sc.t0 == pytest.approx(sc.N0 / sc.R0, rel=1e-14)
    assert sc.g_area0 == pytest.approx(sc.J0 / (sc.L0 * sc.U_T), rel=1e-14)
    assert sc.g_line0 == pytest.approx(sc.J0 / sc.U_T, rel=1e-14)
    assert sc.C0 == pytest.approx(sc.sigma0 / sc.U_T, rel=1e-14)


def test_quantum_capacitance_term_is_order_one(sc):
    # lam * C_q^ is the scaled Poisson diagonal contribution of the sheet; must be O(1) for conditioning
    val = sc.lam * dirac_cq_min() / sc.C0
    assert 0.1 < val < 10.0


def test_summary_keys(sc):
    s = sc.summary()
    for key in ("U_T_V", "lam", "I0_A", "J0_A/m", "t0_s", "C0_F/m2"):
        assert key in s
