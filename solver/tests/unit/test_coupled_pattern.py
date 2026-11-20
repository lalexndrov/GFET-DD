"""Step 04: global [psi | phi_n | phi_p] pattern, assembly maps, Dirichlet elimination, FD Jacobians."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from graphen_dd.core.assembler import EquilibriumPoisson
from graphen_dd.devtools.cases import gated_sheet, graphene, mos_capacitor
from graphen_dd.devtools.steps.step04_poisson_moscap import _block_counts

pytestmark = [pytest.mark.step04, pytest.mark.core]


@pytest.fixture(scope="module")
def small():
    return mos_capacitor(graphene("S1p"), nx=7, n_sub=6, n_ox=3)


def test_block_counts(small):
    st = small.mesh.tags["structured"]
    nx, nz = st["nx"], st["nz"]
    Nw, Ng = small.mesh.n_vertices, small.sheet.graph.n_vertices
    cnt = _block_counts(small.asm.pattern.boolean().toarray(), Nw, Ng)
    n_edges = nz * (nx - 1) + nx * (nz - 1) + (nx - 1) * (nz - 1)
    assert cnt["A_psipsi"] == Nw + 2 * n_edges
    for k in ("A_psin", "A_psip", "A_npsi", "A_ppsi", "A_nn", "A_pp"):
        assert cnt[k] == 3 * Ng - 2
    assert cnt["A_np"] == cnt["A_pn"] == Ng


def test_symmetry_and_types(small):
    A = small.asm.pattern.boolean()
    assert (A != A.T).nnz == 0
    rng = np.random.default_rng(0)
    Nw, Ng = small.mesh.n_vertices, small.sheet.graph.n_vertices
    u = small.asm.prepare(np.concatenate([rng.uniform(-3, 3, Nw), rng.uniform(-2, 2, 2 * Ng)]))
    F, J = small.asm.residual_jacobian(u)
    assert isinstance(J, sp.csr_array) and J.indices.dtype == np.int32 and J.data.dtype == np.float64
    Jpp = J.toarray()[:Nw, :Nw]
    assert np.max(np.abs(Jpp - Jpp.T)) == 0.0
    # Dirichlet rows are unit rows, Dirichlet columns zero elsewhere
    d = small.asm.dir_dofs
    Jd = J.toarray()
    np.testing.assert_array_equal(Jd[d][:, d], np.eye(d.size))
    other = np.setdiff1d(np.arange(J.shape[0]), d)
    assert np.all(Jd[np.ix_(other, d)] == 0.0)
    assert np.all(F[d] == 0.0)                                   # prepare() imposed the values


def test_coupled_fd_jacobian():
    s = gated_sheet(graphene("S1p"), h_x=50.0)
    a = s.asm
    n = a.dofmap.n
    rng = np.random.default_rng(1)
    Nw, Ng = s.mesh.n_vertices, s.sheet.graph.n_vertices
    u = a.prepare(np.concatenate([rng.uniform(-3, 3, Nw), rng.uniform(-2, 2, 2 * Ng)]))
    Ja = a.residual_jacobian(u, eliminate=False)[1].toarray()
    free = np.setdiff1d(np.arange(n), a.dir_dofs)
    cols = np.concatenate([free[free >= Nw - 400], rng.choice(free, 100, replace=False)])  # Gamma + bulk sample
    h = 1e-6
    for j in np.unique(cols):
        e = np.zeros(n)
        e[j] = h
        fd = (a.residual_jacobian(u + e, False)[0] - a.residual_jacobian(u - e, False)[0]) / (2 * h)
        assert np.max(np.abs(fd - Ja[:, j])) <= 1e-7 * np.max(np.abs(Ja))


def test_equilibrium_fd_jacobian(small):
    eq = EquilibriumPoisson(small.asm, 0.3)
    Nw = small.mesh.n_vertices
    psi = eq.prepare(np.random.default_rng(2).uniform(-3, 3, Nw))
    J = eq.residual_jacobian(psi)[1].toarray()
    h = 1e-6
    for j in np.setdiff1d(np.arange(Nw), eq.dir_dofs):
        e = np.zeros(Nw)
        e[j] = h
        fd = (eq.residual_jacobian(psi + e, False)[0] - eq.residual_jacobian(psi - e, False)[0]) / (2 * h)
        assert np.max(np.abs(fd - J[:, j])) <= 1e-7 * np.max(np.abs(J))


def test_jacobian_persistent(small):
    rng = np.random.default_rng(3)
    Nw, Ng = small.mesh.n_vertices, small.sheet.graph.n_vertices
    u = small.asm.prepare(np.concatenate([rng.uniform(-3, 3, Nw), rng.uniform(-2, 2, 2 * Ng)]))
    J1 = small.asm.residual_jacobian(u)[1]
    J2 = small.asm.residual_jacobian(u + 0.01)[1]
    assert J1 is J2 and np.shares_memory(J1.data, small.asm.data)
