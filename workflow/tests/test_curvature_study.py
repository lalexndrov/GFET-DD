"""Step 21: D3 facet-mode gap collapse (re-labelling of inclined SEG vertices), strain hook, deck checks."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
from pydantic import ValidationError

from graphen_dd.constants import Q_E
from graphen_dd_workflow import build as B
from graphen_dd_workflow.deck import Deck, load_yaml
from graphen_dd_workflow.devtools.report import WORKFLOW_ROOT
from graphen_dd_workflow.meshing.io import load_mesh
from graphen_dd_workflow.runner import Runner

pytestmark = [pytest.mark.step21,
              pytest.mark.skipif(not (WORKFLOW_ROOT.parent / "studies").is_dir(),
                                 reason="needs the benchmark decks in studies/ (not part of the repository)")]

D3 = WORKFLOW_ROOT.parent / "studies" / "D3_seg_fet" / "decks" / "D3_template.yaml"
H = 4.0


def _deck(A=20.0, L=250.0, mode="facet", theta_c=10.0, strain=None):
    raw = load_yaml(D3)
    raw["template"]["curvature"] = {"profile": "sin2", "A": f"{A} nm", "L_bend": f"{L} nm", "center": "gate_center"}
    raw["curvature_mode"] = {"mode": mode, "theta_c": theta_c}
    raw["mesh"] = {"h_gamma": f"{H} nm", "h_gamma_fine": f"{H / 2} nm"}
    if strain:
        raw["strain"] = strain
    return Deck.model_validate(raw)


def _mesh(deck, tmp_path_factory):
    r = Runner(tmp_path_factory.getbasetemp() / "curv")
    st = r.mesh_stage(deck)
    st = st[-1] if isinstance(st, tuple) else st
    return load_mesh(st.path)


def test_facet_relabel_matches_analytic_slope(tmp_path_factory):
    d = _deck(A=20.0)
    res = _mesh(d, tmp_path_factory)
    envs, ev = B.vertex_envs(d, res.gamma)
    d2, envs2, ev2, m = B.curvature_relabel(d, res, envs, ev)
    assert envs2[-1] == B.FACET_ENV and m.sum() > 0
    assert d2.sheet.environments[B.FACET_ENV].statistics == "S1b"
    x = res.mesh.X[res.gamma["order"]][:, 0]
    x0 = d.to_template().x_of("gate_center") - 125.0          # sin^2 bump on [x0, x0 + L]
    # analytic: slope = (pi A / L) sin(2 pi (x - x0) / L) > tan(theta_c)
    a = math.asin(math.tan(math.radians(10.0)) / (math.pi * 20.0 / 250.0)) / (2 * math.pi) * 250.0
    exact = [(x0 + a, x0 + 125.0 - a), (x0 + 125.0 + a, x0 + 250.0 - a)]
    edges = x[np.flatnonzero(np.diff(m.astype(int)))]
    assert edges.size == 4
    for (lo, hi), (e0, e1) in zip(exact, edges.reshape(2, 2)):
        assert abs(e0 - lo) < 2 * H and abs(e1 - hi) < 2 * H
    assert np.all(np.isin(np.asarray(res.gamma["segment"])[m], ["channel"]))   # only SEG vertices collapse


def test_membrane_and_small_slope_do_not_collapse(tmp_path_factory):
    for d in (_deck(A=20.0, mode="membrane"), _deck(A=10.0)):          # A = 10 nm: max slope 7.2 deg < 10 deg
        res = _mesh(d, tmp_path_factory)
        envs, ev = B.vertex_envs(d, res.gamma)
        _, envs2, _, m = B.curvature_relabel(d, res, envs, ev)
        assert not m.any() and envs2 == envs


def test_facet_junctions_are_te(tmp_path_factory):
    d = _deck(A=20.0)
    st = B.build_structure(d, _mesh(d, tmp_path_factory))
    sh = st.sheet
    assert len(sh.materials) == 3
    fac = sh.materials.__len__() - 1
    mk, ml = sh.graph.mat_v[sh.graph.edges[:, 0]], sh.graph.mat_v[sh.graph.edges[:, 1]]
    sel = ((mk == fac) & (ml == 1)) | ((mk == 1) & (ml == fac))       # SEG (env 1) / facet graphene
    assert sel.sum() == 4 and np.all(sh.kind_e[sel] == 1)


def test_strain_hook_values(tmp_path_factory):
    strain = {"f_adh": 0.5, "eps_max": 0.01, "g_s": "10 eV", "a_g": "2 eV"}
    d = _deck(A=40.0, mode="membrane", strain=strain)
    res = _mesh(d, tmp_path_factory)
    envs, ev = B.vertex_envs(d, res.gamma)
    eps, dEc, dEv = B.strain_shifts(d, res, envs, ev)
    x = res.mesh.X[res.gamma["order"]][:, 0]
    x0 = d.to_template().x_of("gate_center") - 125.0
    u = np.clip((x - x0) / 250.0, 0.0, 1.0)
    sl = math.pi * 40.0 / 250.0 * np.sin(2 * math.pi * u)
    exact = np.minimum(0.5 * (np.sqrt(1 + sl ** 2) - 1), 0.01)
    assert np.max(np.abs(eps - exact)) < 1e-3 and eps.max() == pytest.approx(0.01)
    gapped = np.array([envs[i] == "SEG" for i in ev])
    assert np.allclose(dEc[~gapped], 10.0 * eps[~gapped] * Q_E) and np.allclose(dEv[~gapped], dEc[~gapped])
    assert np.allclose(dEc[gapped] - dEv[gapped], 2.0 * eps[gapped] * Q_E) and np.allclose(dEc + dEv, 2 * dEc * ~gapped)
    assert B.strain_shifts(_deck(A=40.0, mode="membrane"), res, envs, ev) is None       # hook off by default


def test_strain_applied_to_band_constants(tmp_path_factory):
    strain = {"f_adh": 0.1, "eps_max": 0.02, "g_s": "10 eV", "a_g": "0 eV"}
    d0, d1 = _deck(A=40.0, mode="membrane"), _deck(A=40.0, mode="membrane", strain=strain)
    res = _mesh(d0, tmp_path_factory)
    s0, s1 = B.build_structure(d0, res).sheet, B.build_structure(d1, res).sheet
    envs, ev = B.vertex_envs(d1, res.gamma)
    eps, dEc, _ = B.strain_shifts(d1, res, envs, ev)
    assert np.allclose(s0.c_n - s1.c_n, dEc / s0.scaling.kT)
    assert np.max(s0.c_n - s1.c_n) > 0                                # QFSG Dirac point raised on the slopes


def test_edge_contact_vsat_free_strip(tmp_path_factory):
    """A-2106: D2 edge contacts -> edges within 5 nm of each contact vertex run without velocity saturation."""
    D2 = WORKFLOW_ROOT.parent / "studies" / "D2_tos_wse2_gfet" / "decks" / "D2_template.yaml"
    d = Deck.model_validate(load_yaml(D2))
    res = _mesh(d, tmp_path_factory)
    st = B.build_structure(d, res)
    g = st.sheet.graph
    m = st.sheet.mobility.vsat_free
    mid = 0.5 * (g.X[g.edges[:, 0], 0] + g.X[g.edges[:, 1], 0])
    xs = [g.X[B.contact_line_vertices(res, g, t)[0], 0] for t in ("S", "D")]
    exact = (np.abs(mid - xs[0]) < 5.0) | (np.abs(mid - xs[1]) < 5.0)
    assert m is not None and np.array_equal(m, exact) and 4 <= m.sum() <= 20
    raw = load_yaml(D2)
    for t in ("S", "D"):
        raw["contacts"][t]["vsat_free_length"] = "0 nm"
    assert B.vsat_free_edges(Deck.model_validate(raw), res, g) is None
    d3 = _deck(A=10.0, mode="membrane")                                # top contacts: no strip
    r3 = _mesh(d3, tmp_path_factory)
    assert B.vsat_free_edges(d3, r3, B.build_structure(d3, r3).sheet.graph) is None


def test_neutral_edge_contacts(tmp_path_factory):
    """A-2107: charge-neutral ohmic edge contacts - wall value = equilibrium sheet potential 20 nm inside; the metal
    no longer depletes the sheet edge (Phi0 walls: p drops ~30x at the contact vertex)."""
    from graphen_dd.constants import PHI0_EV
    from graphen_dd.devtools.cases import equilibrium_start

    D2 = WORKFLOW_ROOT.parent / "studies" / "D2_tos_wse2_gfet" / "decks" / "D2_template.yaml"
    raw = load_yaml(D2)
    d = Deck.model_validate(raw)
    assert d.contacts.S.work_function == "neutral"
    res = _mesh(d, tmp_path_factory)
    out = {}
    for lab in ("neutral", "Phi0"):
        r = copy.deepcopy(raw)
        for t in ("S", "D"):
            r["contacts"][t]["work_function"] = lab
        st = B.build_structure(Deck.model_validate(r), res)
        g = st.sheet.graph
        u = equilibrium_start(st)
        p = st.sheet.state(u[g.verts], np.zeros(g.n_vertices), np.zeros(g.n_vertices)).p
        cv = B.contact_line_vertices(res, g, "S")[0]
        ref = int(np.argmin(np.abs(np.linalg.norm(g.X - g.X[cv], axis=1) - 20.0)))
        wf = {e.terminal: e.work_function / Q_E for e in st.asm.electrodes if e.terminal in ("S", "D")}
        out[lab] = (p[cv] / p[ref], wf, u[g.verts][ref])
    ratio, wf, psi_ref = out["neutral"]
    assert wf["S"] == pytest.approx(wf["D"], abs=1e-4) and wf["S"] > PHI0_EV + 0.25           # p-doped access
    assert wf["S"] == pytest.approx(PHI0_EV - psi_ref * st.scaling.kT / Q_E, abs=2e-4)
    assert ratio > 0.5 and out["Phi0"][0] < 0.2                      # h: 0.74 vs 0.11
    bad = copy.deepcopy(load_yaml(D3))
    bad["contacts"]["S"]["work_function"] = "neutral"                  # D3: top contacts
    with pytest.raises(ValidationError):
        Deck.model_validate(bad)


def test_deck_checks():
    raw = load_yaml(D3)
    bad = copy.deepcopy(raw)
    bad["curvature_mode"] = {"mode": "facet", "env": "nope"}
    with pytest.raises(ValidationError):
        Deck.model_validate(bad)
    bad = copy.deepcopy(raw)
    bad["strain"] = {"f_adh": -0.1}
    with pytest.raises(ValidationError):
        Deck.model_validate(bad)
    bad["strain"] = {"f_adh": 0.1, "unknown": 1}
    with pytest.raises(ValidationError):
        Deck.model_validate(bad)
