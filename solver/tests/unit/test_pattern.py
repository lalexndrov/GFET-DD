"""Step 03: fixed sparse pattern, assembly maps and scatter plan (TDD 5.12)."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from graphen_dd.core.pattern import ScatterPlan, SparsePattern

pytestmark = [pytest.mark.step03, pytest.mark.core]


@pytest.fixture
def pat():
    return SparsePattern(6, rows=[0, 1, 4, 2], cols=[1, 2, 5, 2])


def test_canonical_csr(pat):
    A = pat.boolean()
    assert A.has_canonical_format
    assert pat.indices.dtype == np.int32 and pat.indptr.dtype == np.int32
    assert np.all(A.diagonal() == 1)                      # explicit diagonal
    assert (A != A.T).nnz == 0                            # structurally symmetric
    assert pat.nnz == 6 + 2 * 3                           # diagonal + 3 symmetric off-diagonal pairs


def test_positions_and_missing(pat):
    pos = pat.positions([0, 1, 5], [1, 0, 4])
    data = pat.new_data()
    data[pos] = [1.0, 2.0, 3.0]
    A = pat.to_csr(data).toarray()
    assert A[0, 1] == 1.0 and A[1, 0] == 2.0 and A[5, 4] == 3.0
    with pytest.raises(KeyError):
        pat.positions([0], [5])


def test_transpose_map(pat):
    rng = np.random.default_rng(0)
    data = rng.normal(size=pat.nnz)
    A = pat.to_csr(data).toarray()
    At = pat.to_csr(data[pat.transpose_map]).toarray()
    np.testing.assert_array_equal(At, A.T)


def test_to_csr_shares_buffer(pat):
    data = pat.new_data()
    A = pat.to_csr(data)
    data[pat.diagonal_positions] = 7.0
    assert A.diagonal().tolist() == [7.0] * 6


def test_row_col_positions(pat):
    rp = pat.row_positions([1])
    assert sorted(pat.indices[rp].tolist()) == [0, 1, 2]
    cp = pat.col_positions([2])
    assert sorted(pat.row_of[cp].tolist()) == [1, 2]


def test_scatter_plan_matches_coo():
    rng = np.random.default_rng(1)
    n = 30
    r = rng.integers(0, n, 80)
    c = rng.integers(0, n, 80)
    pat = SparsePattern(n, r, c)
    plan = ScatterPlan(pat)
    # block with duplicates and absent (-1) entries
    rows = np.stack([r, c], axis=1)
    cols = np.stack([c, np.where(rng.random(80) < 0.3, -1, r)], axis=1)
    pos = np.full(rows.shape, -1, dtype=np.int64)
    ok = cols >= 0
    pos[ok] = pat.positions(rows[ok], cols[ok])
    plan.add("blk", pos)
    plan.freeze()
    vals = rng.normal(size=rows.shape)
    vals[~ok] = 0.0
    data = plan.assemble({"blk": vals}, check=True)
    ref = sp.coo_array((vals[ok], (rows[ok], cols[ok])), shape=(n, n)).toarray()
    np.testing.assert_allclose(pat.to_csr(data).toarray(), ref, atol=1e-14)
    bad = vals.copy()
    bad[~ok] = 1.0
    if (~ok).any():
        with pytest.raises(ValueError):
            plan.assemble({"blk": bad}, check=True)
