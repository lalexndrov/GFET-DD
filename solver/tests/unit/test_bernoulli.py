"""Step 02: Bernoulli function B(x) = x/(e^x - 1) and its derivative."""

from __future__ import annotations

import mpmath as mp
import numpy as np
import pytest

from graphen_dd.core.bernoulli import (X_LARGE, X_SERIES_B, X_SERIES_DB, bernoulli, bernoulli_pair,
                                       bernoulli_pair_numba, bernoulli_pair_scalar)

pytestmark = [pytest.mark.step02, pytest.mark.core]
mp.mp.dps = 50

XS = np.concatenate([-np.logspace(-12, np.log10(700), 400)[::-1], [0.0], np.logspace(-12, np.log10(700), 400)])


def _ref(x):
    x = mp.mpf(x)
    if x == 0:
        return mp.mpf(1), mp.mpf(-0.5)
    return x / mp.expm1(x), (mp.expm1(x) - x * mp.exp(x)) / mp.expm1(x) ** 2


def test_accuracy_vs_mpmath():
    B, Bm, dB, dBm = bernoulli_pair(XS)
    for i, x in enumerate(XS):
        rB, rdB = _ref(x)
        rBm, rdBm = _ref(-x)
        for val, ref, tol in ((B[i], rB, 1e-15), (Bm[i], rBm, 1e-15), (dB[i], rdB, 1e-14), (dBm[i], rdBm, 1e-14)):
            if abs(ref) > 1e-290:
                assert abs(float(val / ref - 1)) < tol, x


@pytest.mark.parametrize("xsw,idx", [(X_SERIES_B, 0), (X_LARGE, 0), (X_SERIES_DB, 2), (X_LARGE, 2)])
@pytest.mark.parametrize("sgn", [1.0, -1.0])
def test_branch_continuity(xsw, idx, sgn):
    lo = np.array([np.nextafter(xsw, 0.0) * sgn])
    hi = np.array([np.nextafter(xsw, 1e3) * sgn])
    vl, vh = bernoulli_pair(lo)[idx][0], bernoulli_pair(hi)[idx][0]
    assert abs(vl - vh) <= 1e-12 * abs(vh)


def test_identities():
    B, Bm, dB, dBm = bernoulli_pair(XS)
    assert np.max(np.abs(bernoulli(-XS) - (B + XS)) / (1 + np.abs(XS))) < 1e-15
    np.testing.assert_array_equal(Bm, bernoulli(-XS))
    assert np.max(np.abs(dBm + 1.0 + dB)) < 1e-15


def test_derivative_vs_fd():
    x = np.linspace(-60, 60, 24001)
    h = 1e-6
    fd = (bernoulli(x + h) - bernoulli(x - h)) / (2 * h)
    dB = bernoulli_pair(x)[2]
    assert np.max(np.abs(fd - dB) / np.maximum(np.abs(dB), 1e-3)) < 1e-7


def test_no_overflow_at_800():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        B, Bm, dB, dBm = bernoulli_pair(np.array([-800.0, 800.0]))
    assert B[0] == 800.0 and B[1] == 0.0 and dB[0] == -1.0
    assert Bm[1] == 800.0 and dBm[1] == -1.0
    assert all(np.all(np.isfinite(v)) for v in (B, Bm, dB, dBm))


def test_numba_matches_numpy():
    a = bernoulli_pair(XS)
    b = bernoulli_pair_numba(XS)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
    assert bernoulli_pair_scalar(0.3) == tuple(float(v[0]) for v in bernoulli_pair(np.array([0.3])))
