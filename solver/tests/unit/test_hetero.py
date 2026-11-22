"""Step 10: heterojunction edges (TE/TFE kernel), band-offset continuation, SRH defaults, ideal SEG FET (T-10, T-12)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from graphen_dd.constants import K_B, Q_E
from graphen_dd.devtools.cases import qfsg_seg_fet, seg
from graphen_dd.devtools.steps import step10_hetero as S
from graphen_dd.physics.recombination import srh_for_material

pytestmark = [pytest.mark.step10, pytest.mark.physics]


def test_junction_detection():
    s = qfsg_seg_fet(L_g=60, L_acc=60, h_x=5.0, junction="tfe")
    sh = s.sheet
    assert sh.hetero_edges.size == 2
    assert np.all(sh.kind_e[sh.hetero_edges] == 2)
    for car in ("n", "p"):                               # SEG is the barrier side for both carriers vs QFSG
        assert np.all(sh.graph.mat_v[sh.hj.side[car]["b"]] == 1)


@pytest.mark.parametrize("kind", ["te", "tfe"])
def test_zero_flux_at_equal_phi(kind):
    s = qfsg_seg_fet(L_g=60, L_acc=60, h_x=5.0, junction=kind)
    sh = s.sheet
    rng = np.random.default_rng(1)
    psi = rng.uniform(-15, -9, sh.graph.n_vertices)
    phi = np.full(sh.graph.n_vertices, -0.4)
    for car in ("n", "p"):
        assert np.max(np.abs(sh.hj.flux(car, sh, psi, phi, S.SC)[0])) < 1e-15


@pytest.mark.parametrize("kind", ["te", "tfe"])
def test_kernel_derivatives(kind):
    assert S.te_kernel_fd(kind) < 1e-6


@pytest.mark.parametrize("dEV,pq", [(0.4, 5e12), (0.2, 1e12)])
def test_te_limit_and_barrier(dEV, pq):
    sh, psi, info = S.te_chain(dEV, pq)
    for v in (-0.05, 0.05):
        assert S.te_chain_current(sh, psi, v) == pytest.approx(S.te_chain_analytic(sh, psi, v), rel=2e-3)
    d = 0.2 * S.UT
    G0 = (S.te_chain_current(sh, psi, d) - S.te_chain_current(sh, psi, -d)) / (2 * d / S.UT)
    sd = sh.hj.side["p"]
    phiB = -S.UT * math.log(2 * G0 / (sd["v"][0] * sd["N"][0]))
    assert phiB == pytest.approx(dEV - S.UT * info["eta_q"], abs=2e-3)


def test_srh_defaults_midgap():
    mat = seg()
    r = srh_for_material(mat, S.SC, 1e-9)
    kT = K_B * 300.0
    ni = mat.stats.n.N_ref * math.exp(-0.5 * mat.E_g / kT) / S.SC.N0
    assert r.n1 == pytest.approx(ni, rel=1e-4) and r.p1 == pytest.approx(ni, rel=1e-4)      # F0 vs Boltzmann
    assert r.tau_n * S.SC.t0 == pytest.approx(1e-9)


def test_band_offset_continuation():
    assert S.offset_continuation() < 1e-8


def test_T10_ideal_seg_fet():
    tr = S.seg_transfer()
    VG, I = tr["V_G"], np.abs(tr["I"])
    sub = tr["eta_mid"] < -6
    SS = np.min(np.diff(VG[sub]) / np.diff(np.log10(I[sub]))) * 1e3
    assert SS == pytest.approx(60.0, abs=1.0)
    VT = float(np.interp(0.0, tr["eta_mid"], VG))
    assert VT == pytest.approx(S.vt_analytic(float(np.interp(VT, VG, tr["phin_mid"]))), abs=0.01)


@pytest.mark.slow
def test_T12_te_mesh_convergence():
    a, b = S.junction_current("te", 1.25), S.junction_current("te", 0.625)
    assert abs(b / a - 1) < 0.02


@pytest.mark.parametrize("vertex", [0, -1])
def test_band_shifts_sign_and_equivalence(vertex):
    """apply_band_shifts (strain hook, TDD 4.3): raising both band edges by dE equals lowering psi by dE/e."""
    s = qfsg_seg_fet(L_g=60, L_acc=60, h_x=5.0, junction="te")
    sh = s.sheet
    N = sh.graph.n_vertices
    rng = np.random.default_rng(3)
    psi = rng.uniform(-14, -10, N)
    phin, phip = np.full(N, -0.2), np.full(N, 0.3)
    ref = sh.state(psi, phin, phip)
    cn0, cp0 = sh._c_target[0].copy(), sh._c_target[1].copy()
    dE = 0.05 * Q_E
    kT = sh.scaling.kT
    shift = np.zeros(N)
    shift[vertex] = dE
    sh.apply_band_shifts(shift, shift)
    st = sh.state(psi + shift / kT, phin, phip)          # same local band position -> same densities
    assert np.allclose(st.n, ref.n, rtol=1e-13) and np.allclose(st.p, ref.p, rtol=1e-13)
    assert sh.state(psi, phin, phip).n[vertex] < ref.n[vertex]          # raised E_c at fixed psi: fewer electrons
    assert np.allclose(sh._c_target[0] - cn0, -shift / kT) and np.allclose(sh._c_target[1] - cp0, shift / kT)
    assert np.allclose(sh.cpsit_n, sh.c_n + sh.lnN_n)
