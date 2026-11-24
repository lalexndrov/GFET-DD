"""Step 07: split 2D/3D mobility, saturation velocity, high-field law, ballistic correction, codegen."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.constants import Q_E
from graphen_dd.devtools.steps.step07_mobility import NOMINAL_HBN, _fd_check, choi_fit, environments
from graphen_dd.physics.codegen import generate_mobility
from graphen_dd.physics.materials import load_database
from graphen_dd.physics.split_mobility import (ScatteringEnvironment, SheetTransport, ballistic_factor, field_mobility,
                                               low_field_mobility, mean_free_path, saturation_velocity, so_coupling)

pytestmark = [pytest.mark.step07, pytest.mark.physics]
CM2 = 1e4


@pytest.fixture(scope="module")
def sheet():
    return SheetTransport.from_database("graphene")


def test_codegen_up_to_date():
    assert generate_mobility.check_up_to_date()


def test_database_numeric_and_so_tables():
    db = load_database()
    assert db["impurity_planes"]["SiO2_graphene"]["density_cm2"] == 8e11
    assert db["remote_phonons"]["HfO2"]["so_modes_meV"]["amorphous"] == [52.87]
    assert so_coupling(3.9, 2.5) == pytest.approx(1 / 3.5 - 1 / 4.9)


def test_LA_limit(sheet):
    mu = low_field_mobility(np.array([1e13 * CM2]), sheet, ScatteringEnvironment(kappa_env=2.45))[0]
    assert float(mu[0]) * 1e4 == pytest.approx(2.08e4, rel=5e-3)


def test_reference_impurity_mobility():
    sh = SheetTransport.from_database("graphene", rho_LA=None)
    env = ScatteringEnvironment(kappa_env=2.45, imp_density=np.array([1e16]), imp_distance=np.array([0.0]))
    assert float(low_field_mobility(np.array([5e16]), sh, env)[0][0]) * 1e4 == pytest.approx(4836.0, rel=1e-3)


def test_matthiessen_additivity(sheet):
    one = ScatteringEnvironment.from_stack("vacuum", "SiO2", [(1e12, 0.0)], [("SiO2", 0.0)])
    two = ScatteringEnvironment.from_stack("vacuum", "SiO2", [(1e12, 0.0), (1e12, 0.0)], [("SiO2", 0.0)])
    n = np.array([3e12 * CM2])
    _, _, p1 = low_field_mobility(n, sheet, one)
    m2, _, p2 = low_field_mobility(n, sheet, two)
    assert float(p2["imp0"][0] + p2["imp1"][0]) == pytest.approx(2 * float(p1["imp0"][0]))
    assert float(1 / m2[0]) == pytest.approx(sum(float(v[0]) for v in p2.values()))


@pytest.mark.parametrize("beta", [1.0, 2.0])
def test_derivatives_all_environments(beta):
    n = np.geomspace(1e10, 3e13, 40) * CM2
    for env in environments().values():
        sh = SheetTransport.from_database("graphene", beta=beta, L_ballistic=250e-9)
        for F in (1e4, 3e5, 3e6):
            assert _fd_check(sh, env, n, np.full_like(n, F)) < 1e-7


def test_derivatives_seg():
    seg = SheetTransport.from_database("SEG")
    env = ScatteringEnvironment.from_stack("Al2O3", "SiC", [("AlOx_defective", 0.0)], [("SiC", 0.0), ("Al2O3", 0.0)])
    n = np.geomspace(1e10, 3e13, 40) * CM2
    assert _fd_check(seg, env, n, np.full_like(n, 1e5)) < 1e-7
    mu0 = low_field_mobility(np.array([1e12 * CM2]), seg, ScatteringEnvironment(kappa_env=5.0))[0]
    assert float(mu0[0]) * 1e4 == pytest.approx(5500.0)


@pytest.mark.parametrize("beta,ratio", [(1.0, 0.5), (2.0, 2 ** -0.5)])
def test_caughey_thomas_shapes(beta, ratio):
    sh = SheetTransport.from_database("graphene", beta=beta)
    env = environments()["D1 gate (SiO2 / Gr / HfO2)"]
    n = np.array([5e12 * CM2])
    _, _, _, info = field_mobility(n, np.array([1.0]), sh, env)
    Fc = info["vsat"] / info["mu0"]
    assert float(field_mobility(n, Fc, sh, env)[0][0] / info["mu0"][0]) == pytest.approx(ratio, rel=1e-12)
    v = field_mobility(n, 1e5 * Fc, sh, env)[0] * 1e5 * Fc
    assert float(v[0]) == pytest.approx(float(info["vsat"][0]), rel=1e-4)


@pytest.mark.parametrize("l_nm,L_nm,ref", [(627, 250, 0.20), (627, 1000, 0.50), (14, 250, 0.92), (220, 250, 0.42),
                                           (220, 1000, 0.74), (600, 250, 0.21), (600, 1000, 0.51)])
def test_ballistic_factors(l_nm, L_nm, ref):
    assert float(ballistic_factor(l_nm * 1e-9, L_nm * 1e-9)) == pytest.approx(ref, abs=0.01)


def test_mean_free_path_D2():
    assert float(mean_free_path(1e13 * CM2, 1.7)) * 1e9 == pytest.approx(627, abs=2)


def test_vsat_meric_and_cap(sheet):
    env = ScatteringEnvironment(kappa_env=2.45, so_energy=np.array([55e-3 * Q_E]), so_weight=np.array([1.0]),
                                so_distance=np.array([0.0]))
    v13 = float(saturation_velocity(np.array([1e13 * CM2]), sheet, env)[0][0]) * 100
    assert 1 / 1.6 < v13 / 6.3e6 < 1.6
    vlow = float(saturation_velocity(np.array([0.0]), sheet, env)[0][0]) * 100
    assert 1 / 1.6 < vlow / 5.5e7 < 1.6
    env116 = ScatteringEnvironment(kappa_env=2.45, so_energy=np.array([116e-3 * Q_E]), so_weight=np.array([1.0]),
                                   so_distance=np.array([0.0]))
    assert float(saturation_velocity(np.array([1e14]), sheet, env116)[0][0]) == pytest.approx(0.55e6)   # capped
    # 1/sqrt(n) trend at high density
    v1, v2 = saturation_velocity(np.array([5e16, 2e17]), sheet, env)[0]
    assert v1 / v2 == pytest.approx(2.0, rel=0.05)


def test_omega_rules(sheet):
    env = environments()["D1 gate (SiO2 / Gr / HfO2)"]
    n = np.array([5e12 * CM2])
    Om_w = float(saturation_velocity(n, sheet, env)[2][0]) / Q_E * 1e3
    sh_min = SheetTransport.from_database("graphene", omega_rule="min_energy")
    Om_m = float(saturation_velocity(n, sh_min, env)[2][0]) / Q_E * 1e3
    assert Om_m == pytest.approx(52.87)
    assert 52.87 < Om_w < 146.51


def test_choi_calibration(sheet):
    """DEV-004 option B: the full D2 access environment reproduces Choi 3 L / 4 L with one fitted n_TOS."""
    nt, err = choi_fit(sheet, True, True)
    assert 5e11 <= nt <= 2e12 and max(abs(e) for e in err.values()) < 0.15
    assert load_database()["impurity_planes"]["TOS"]["density_cm2"] == pytest.approx(nt, rel=0.01)
    _, err_nominal = choi_fit(sheet, True, True, NOMINAL_HBN)            # nominal hBN values cannot reach 3 L
    assert abs(err_nominal["3L"]) > 0.15


def test_d2_gate_estimate(sheet):
    mu = low_field_mobility(np.array([5e12 * CM2]), sheet, environments()["D2 gate (hBN / Gr / 3L WSe2 / HfO2)"])[0]
    assert float(mu[0]) * 1e4 == pytest.approx(8e3, rel=0.15)
