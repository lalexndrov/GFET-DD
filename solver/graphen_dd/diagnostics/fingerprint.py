"""Matrix fingerprint ``MatrixReport`` (TDD 8.2) of a scaled Jacobian with its DofMap block structure.

Groups: size/pattern, symmetry, sign structure (Z-matrix, diagonal dominance, negative transmissibilities),
bandwidth/profile, fill-in per ordering, scaling, conditioning, block diagnostics (psi-Gamma coupling strength,
C_q-like sheet diagonal), all as a JSON-serialisable dict; ``to_markdown`` renders it for reports.

Sign convention for the Z-matrix / M-matrix tests: a row is normalised by the sign of its diagonal (our residual rows
have positive or negative diagonals depending on the field); an off-diagonal entry violates the Z property when it has
the same sign as the diagonal.
"""

from __future__ import annotations

import json

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from graphen_dd.diagnostics import conditioning, fillin, ordering


def _blocks(n: int, dofmap):
    if dofmap is None:
        return {"all": np.arange(n)}
    return {f: np.arange(dofmap.offset(f), dofmap.offset(f) + dofmap.size(f)) for f in dofmap.fields}


def sign_structure(A) -> dict:
    A = sp.csr_array(A)
    d = A.diagonal()
    C = sp.coo_array(A)
    off = (C.row != C.col) & (C.data != 0.0)
    r, v = C.row[off], C.data[off]
    s = np.sign(d[r])
    s[s == 0] = 1.0
    viol = (v * s) > 0
    absA = sp.csr_array((np.abs(A.data), A.indices, A.indptr), shape=A.shape)
    rows_off = np.asarray(absA.sum(axis=1)).ravel() - np.abs(d)
    cols_off = np.asarray(absA.sum(axis=0)).ravel() - np.abs(d)
    return {"n_offdiag": int(v.size), "frac_same_sign_offdiag": float(viol.mean()) if v.size else 0.0,
            "z_matrix": bool(not viol.any()), "zero_diagonals": int(np.sum(d == 0.0)),
            "row_diag_dominant_frac": float(np.mean(np.abs(d) >= rows_off * (1 - 1e-12))),
            "row_strict_diag_dominant_frac": float(np.mean(np.abs(d) > rows_off * (1 + 1e-12))),
            "col_diag_dominant_frac": float(np.mean(np.abs(d) >= cols_off * (1 - 1e-12)))}


def symmetry(A) -> dict:
    A = sp.csr_array(A)
    S = sp.csr_array((np.ones(A.nnz), A.indices, A.indptr), shape=A.shape)
    both = S.multiply(S.T)
    nf = float(sp.linalg.norm(A))
    return {"structural": float(both.nnz / A.nnz) if A.nnz else 1.0,
            "numeric": float(sp.linalg.norm(A - A.T) / nf) if nf > 0 else 0.0}


def scaling_report(A) -> dict:
    A = sp.csr_array(A)
    rn = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    cn = np.sqrt(np.asarray(A.multiply(A).sum(axis=0)).ravel())
    Dr = 1.0 / np.where(rn > 0, rn, 1.0)
    Ae = sp.diags_array(Dr) @ A
    cne = np.sqrt(np.asarray(Ae.multiply(Ae).sum(axis=0)).ravel())
    Ae = Ae @ sp.diags_array(1.0 / np.where(cne > 0, cne, 1.0))
    rn2 = np.sqrt(np.asarray(Ae.multiply(Ae).sum(axis=1)).ravel())
    cn2 = np.sqrt(np.asarray(Ae.multiply(Ae).sum(axis=0)).ravel())

    def rng(x):
        x = x[x > 0]
        return [float(x.min()), float(x.max()), float(x.max() / x.min())] if x.size else [0.0, 0.0, 1.0]
    return {"row_norm_min_max_ratio": rng(rn), "col_norm_min_max_ratio": rng(cn),
            "equilibrated_row_ratio": rng(rn2)[2], "equilibrated_col_ratio": rng(cn2)[2]}


def coupling_strength(A, P, G) -> float:
    """||A_PG A_GG^-1 A_GP||_1 / ||A_PP||_1 (1-norm estimates; TDD 8.3 Schur vs. block Gauss-Seidel)."""
    A = sp.csr_array(A)
    App, Agg, Apg, Agp = A[P][:, P], A[G][:, G].tocsc(), A[P][:, G], A[G][:, P]
    lu = spla.splu(Agg)
    n = P.size
    op = spla.LinearOperator((n, n), matvec=lambda v: Apg @ lu.solve(Agp @ v),
                             rmatvec=lambda v: Agp.T @ lu.solve(Apg.T @ v, trans="T"), dtype=float)
    return float(spla.onenormest(op) / spla.onenormest(App))


def matrix_report(A, dofmap=None, graph=None, K=None, level: str = "full", spectrum_limit: int = 2000,
                  tag: str = "") -> dict:
    """MatrixReport dict.  level 'basic' skips fill-in tables, conditioning and spectra."""
    A = sp.csr_array(A)
    n = A.shape[0]
    rows = np.diff(A.indptr)
    blocks = _blocks(n, dofmap)
    names = list(blocks)
    bnnz = [[int(A[blocks[a]][:, blocks[b]].nnz) for b in names] for a in names]
    rep = {"tag": tag, "size": {"n": n, "nnz": int(A.nnz), "nnz_per_row": [int(rows.min()), float(rows.mean()),
                                                                             int(rows.max())],
                                "nnz_per_row_histogram": {int(k): int(v) for k, v in
                                                          zip(*np.unique(rows, return_counts=True))},
                                "blocks": {k: int(v.size) for k, v in blocks.items()}, "block_nnz": bnnz,
                                "memory_MB": (A.data.nbytes + A.indices.nbytes + A.indptr.nbytes) / 2 ** 20}}
    rep["symmetry"] = {"all": symmetry(A)}
    rep["sign"] = {"all": sign_structure(A)}
    rep["diag_range"] = {}
    for k, idx in blocks.items():
        Bk = A[idx][:, idx]
        rep["symmetry"][k] = symmetry(Bk)
        rep["sign"][k] = sign_structure(Bk)
        d = np.abs(Bk.diagonal())
        d = d[d > 0]
        rep["diag_range"][k] = [float(d.min()), float(d.max())] if d.size else [0.0, 0.0]
    if graph is not None:
        rep["sign"]["negative_transmissibility_edges"] = np.nonzero(graph.T < 0.0)[0].tolist()
    rep["ordering"] = ordering.ordering_measures(A, ("natural", "rcm"))
    rep["scaling"] = scaling_report(A)
    if dofmap is not None and dofmap.has("psi") and len(names) > 1:
        P = blocks["psi"]
        G = np.setdiff1d(np.arange(n), P)
        blk = {"coupling_strength": coupling_strength(A, P, G), "n_psi": int(P.size), "n_gamma_dofs": int(G.size)}
        if graph is not None and K is not None:
            v = graph.verts
            sheet = A.diagonal()[P][v] - sp.csr_array(K).diagonal()[v]
            blk["sheet_diag_Cq"] = {"min": float(sheet.min()), "median": float(np.median(sheet)),
                                    "max": float(sheet.max())}
        rep["blocks"] = blk
    if level == "full":
        rep["fill"] = fillin.fill_table(A)
        lu = spla.splu(sp.csc_array(A))
        rep["conditioning"] = {"kappa1_estimate": conditioning.kappa1(A, lu)}
        if dofmap is not None and dofmap.has("psi"):
            P = blocks["psi"]
            rep["conditioning"]["psi_block_symmetric_part"] = conditioning.symmetric_extremes(A[P][:, P])
        ev = conditioning.spectrum(A, spectrum_limit)
        if ev is not None:
            rep["conditioning"]["spectrum"] = {"min_abs": float(np.abs(ev).min()), "max_abs": float(np.abs(ev).max()),
                                               "min_real": float(ev.real.min()),
                                               "max_imag": float(np.abs(ev.imag).max())}
    return rep


def is_m_matrix_candidate(rep: dict, block: str = "all") -> bool:
    """Z-matrix with weak row diagonal dominance (sufficient with irreducibility and one strict row)."""
    s = rep["sign"][block]
    return bool(s["z_matrix"] and s["row_diag_dominant_frac"] == 1.0 and s["row_strict_diag_dominant_frac"] > 0)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def to_json(rep: dict) -> str:
    return json.dumps(rep, indent=1, default=_json_default)


def to_markdown(rep: dict) -> str:
    s = rep["size"]
    out = [f"# MatrixReport {rep.get('tag', '')}", "",
           f"n = {s['n']}, nnz = {s['nnz']} (nnz/row min/mean/max = {s['nnz_per_row'][0]}/{s['nnz_per_row'][1]:.2f}/"
           f"{s['nnz_per_row'][2]}), CSR memory {s['memory_MB']:.2f} MB", "",
           "| block | size | structural sym. | numeric asym. | Z-matrix | same-sign off-diag | row diag. dom. | "
           "diag range |", "|---|---|---|---|---|---|---|---|"]
    for k, sz in s["blocks"].items():
        sy, sg, dr = rep["symmetry"][k], rep["sign"][k], rep["diag_range"][k]
        out.append(f"| {k} | {sz} | {sy['structural']:.3f} | {sy['numeric']:.2e} | {sg['z_matrix']} | "
                   f"{sg['frac_same_sign_offdiag']:.3f} | {sg['row_diag_dominant_frac']:.3f} | "
                   f"{dr[0]:.2e} .. {dr[1]:.2e} |")
    sy, sg = rep["symmetry"]["all"], rep["sign"]["all"]
    out.append(f"| all | {s['n']} | {sy['structural']:.3f} | {sy['numeric']:.2e} | {sg['z_matrix']} | "
               f"{sg['frac_same_sign_offdiag']:.3f} | {sg['row_diag_dominant_frac']:.3f} | - |")
    out += ["", "Block nnz matrix: " + json.dumps(s["block_nnz"]), ""]
    if "negative_transmissibility_edges" in rep["sign"]:
        out.append(f"Negative transmissibility edges on Gamma: {len(rep['sign']['negative_transmissibility_edges'])}")
    o = rep["ordering"]
    out.append("Bandwidth / profile: " + ", ".join(f"{k} {v['bandwidth']} / {v['profile']}" for k, v in o.items()))
    sc = rep["scaling"]
    out.append(f"Row-norm ratio {sc['row_norm_min_max_ratio'][2]:.2e} "
               f"(equilibrated {sc['equilibrated_row_ratio']:.2e}), "
               f"column-norm ratio {sc['col_norm_min_max_ratio'][2]:.2e}")
    if "blocks" in rep:
        b = rep["blocks"]
        out.append(f"psi-Gamma coupling strength ||A_PG A_GG^-1 A_GP||_1/||A_PP||_1 = {b['coupling_strength']:.3e}")
        if "sheet_diag_Cq" in b:
            c = b["sheet_diag_Cq"]
            out.append(f"Sheet (C_q-like) psi diagonal: min {c['min']:.3e}, median {c['median']:.3e}, "
                       f"max {c['max']:.3e}")
    if "fill" in rep:
        out += ["", "| ordering | nnz(L+U) | fill ratio | time [s] | tool |", "|---|---|---|---|---|"]
        for k, v in rep["fill"].items():
            out.append(f"| {k} | {v['nnz_LU']} | {v['fill_ratio']:.2f} | {v['time']:.3f} | {v['tool']} |")
    if "conditioning" in rep:
        c = rep["conditioning"]
        out += ["", f"kappa_1 estimate: {c['kappa1_estimate']:.3e}"]
        if "psi_block_symmetric_part" in c:
            e = c["psi_block_symmetric_part"]
            out.append(f"psi block, symmetric part: lambda_min {e['lambda_min']:.3e}, "
                       f"lambda_max {e['lambda_max']:.3e}, "
                       f"SPD {e['positive_definite']}")
        if "spectrum" in c:
            e = c["spectrum"]
            out.append(f"Spectrum: |lambda| {e['min_abs']:.3e} .. {e['max_abs']:.3e}, min Re {e['min_real']:.3e}, "
                       f"max |Im| {e['max_imag']:.3e}")
    return "\n".join(out) + "\n"


__all__ = ["matrix_report", "to_json", "to_markdown", "is_m_matrix_candidate", "sign_structure", "symmetry",
           "coupling_strength"]
