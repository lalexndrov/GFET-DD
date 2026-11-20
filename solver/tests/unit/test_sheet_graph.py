"""Step 03: SheetGraph.from_polyline and DofMap."""

from __future__ import annotations

import numpy as np
import pytest

from graphen_dd.core.dofmap import DofMap
from graphen_dd.meshmodel.sheet import SheetGraph

pytestmark = [pytest.mark.step03, pytest.mark.core]


def test_straight_polyline_measures():
    x = np.array([0.0, 1.0, 3.0, 6.0])
    g = SheetGraph.from_polyline(np.stack([x, np.zeros(4)], axis=1))
    np.testing.assert_allclose(g.h, [1, 2, 3])
    np.testing.assert_allclose(g.T, [1, 0.5, 1 / 3])
    np.testing.assert_allclose(g.area, [0.5, 1.5, 2.5, 1.5])
    assert g.area.sum() == pytest.approx(6.0)
    np.testing.assert_allclose(g.s, [0, 1, 3, 6])
    np.testing.assert_allclose(g.normal, np.tile([0.0, 1.0], (4, 1)))
    assert g.bverts.tolist() == [0, 3]
    assert g.check()["negative_T_edges"] == []


def test_arc_measures_and_normals():
    th = np.linspace(np.pi, 0.0, 181)                 # upper half circle, radius 50, traversed left to right
    X = 50.0 * np.stack([np.cos(th), np.sin(th)], axis=1)
    g = SheetGraph.from_polyline(X)
    assert g.area.sum() == pytest.approx(g.h.sum())
    chord = 2 * 50 * np.sin(np.pi / 180 / 2) * 180
    assert g.h.sum() == pytest.approx(chord, rel=1e-12)
    # normals point upward-outward (+z side), radial on the arc interior
    radial = X / 50.0
    assert np.min(np.sum(g.normal[1:-1] * radial[1:-1], axis=1)) > 1 - 1e-12


def test_normal_orientation_follows_up_vector():
    X = np.stack([np.linspace(0, 1, 5), np.zeros(5)], axis=1)
    g = SheetGraph.from_polyline(X, up=(0.0, -1.0))
    np.testing.assert_allclose(g.normal[:, 1], -1.0)


def test_global_ids_and_g2l():
    X = np.stack([np.linspace(0, 1, 3), np.zeros(3)], axis=1)
    g = SheetGraph.from_polyline(X, verts=[7, 3, 9], n_global=12)
    assert g.g2l.shape == (12,)
    assert g.g2l[[7, 3, 9]].tolist() == [0, 1, 2]
    assert (g.g2l >= 0).sum() == 3


def test_invalid_polyline():
    with pytest.raises(ValueError):
        SheetGraph.from_polyline(np.zeros((3, 2)))
    with pytest.raises(ValueError):
        SheetGraph.from_polyline(np.zeros((1, 2)))


def test_heterojunction_edges():
    X = np.stack([np.linspace(0, 1, 5), np.zeros(5)], axis=1)
    g = SheetGraph.from_polyline(X, mat_v=[0, 0, 1, 1, 0])
    assert g.heterojunction_edges.tolist() == [1, 3]


def test_dofmap():
    d = DofMap.coupled(10, 4)
    assert d.n == 18 and d.offset("phin") == 10 and d.offset("phip") == 14
    assert d.slice("phip") == slice(14, 18)
    u = np.arange(18.0)
    parts = d.split(u)
    assert parts["phin"].base is u                      # views, no copies
    perm = d.interleaved_permutation()
    assert sorted(perm.tolist()) == list(range(18))
    assert perm[10:14].tolist() == [10, 14, 11, 15]
    s = DofMap.sheet_only(3)
    assert s.fields == ["phin", "phip"] and not s.has("psi")
    import json
    assert json.loads(s.to_json(scaling={"L0": 1e-9}))["blocks"]["phip"] == [3, 6]
