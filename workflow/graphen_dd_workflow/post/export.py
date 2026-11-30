"""Field export: bulk fields and Gamma fields as VTU and XDMF (meshio), readable by ParaView.

* ``bulk``  : the 2D triangulation (z = 0 plane of ParaView: x, z_device) with point data psi [V] and cell data
              E [V/m], |E|, D [C/m^2], region id;
* ``gamma`` : Gamma as a polyline dataset with point data s, psi, phi_n, phi_p, phi_F [V], n, p [cm^-2],
              E_F - E_ref [eV], C_q [F/m^2] and cell (edge) data J_n, J_p, J [A/m], sigma [S].

``export_point`` writes one bias point (VTU + XDMF + a pvpython script with standard views); ``export_run`` writes
every stored point of a results file as VTU plus one ParaView collection (``.pvd``) per bias entry and combination,
whose time axis is the swept terminal voltage (index of the point when nothing is swept), so a sweep plays as an
animation.  ParaView itself is not part of the test environment.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from graphen_dd.post.fields import cell_fields

PV_SCRIPT = '''# pvpython script: standard views of a GRAPHEN-DD export (psi map, |E| near the gate edge, Gamma cuts)
from paraview.simple import *  # noqa: F401,F403
bulk = XMLUnstructuredGridReader(FileName=["{bulk}"])
gamma = XMLUnstructuredGridReader(FileName=["{gamma}"])
rv = GetActiveViewOrCreate("RenderView")
d = Show(bulk, rv)
ColorBy(d, ("POINTS", "psi_V"))
d.SetScalarBarVisibility(rv, True)
g = Show(gamma, rv)
g.LineWidth = 3.0
ColorBy(g, ("POINTS", "n_cm2"))
rv.InteractionMode = "2D"
ResetCamera()
SaveScreenshot("psi_map.png", rv, ImageResolution=[1600, 900])
'''

PV_SERIES_SCRIPT = '''# pvpython script: psi map of the bias series "{series}" (time axis = {axis})
from paraview.simple import *  # noqa: F401,F403
bulk = PVDReader(FileName="{bulk}")
gamma = PVDReader(FileName="{gamma}")
rv = GetActiveViewOrCreate("RenderView")
d = Show(bulk, rv)
ColorBy(d, ("POINTS", "psi_V"))
d.SetScalarBarVisibility(rv, True)
g = Show(gamma, rv)
g.LineWidth = 3.0
ColorBy(g, ("POINTS", "psi"))
rv.InteractionMode = "2D"
ResetCamera()
GetAnimationScene().UpdateAnimationUsingDataTimeSteps()
SaveScreenshot("{series}_psi_map.png", rv, ImageResolution=[1600, 900])
'''


def export_point(view, u, out_dir: str | Path, name: str = "point", formats=("vtu", "xdmf"),
                 views: bool = True) -> dict[str, Path]:
    import meshio

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st = view.st
    m = st.mesh
    if m.dim != 2:
        raise NotImplementedError("3D field export comes with the 3D benchmark runs (step 21)")
    sc = st.scaling
    psi = u[st.asm.dofmap.slice("psi")]
    E, D = cell_fields(m, psi, st.eps, sc)
    pts = np.column_stack([m.X, np.zeros(m.n_vertices)])
    pdata = {"psi_V": psi * sc.U_T}
    cdata = {"E_V_m": [np.column_stack([E, np.zeros(len(E))])], "E_abs_V_m": [np.linalg.norm(E, axis=1)],
             "D_C_m2": [np.column_stack([D, np.zeros(len(D))])], "region": [m.cell_region.astype(np.int32)]}
    bulk = meshio.Mesh(pts, [("triangle", m.cells.astype(np.int64))], point_data=pdata, cell_data=cdata)
    files = {}
    for ext in formats:
        files[f"bulk_{ext}"] = out / f"{name}_bulk.{ext}"
        meshio.write(str(files[f"bulk_{ext}"]), bulk)
    pr = view.gamma_profile(u)
    gp = np.column_stack([pr["x"], pr["z"], np.zeros(pr["x"].size)])
    gpd = {k: np.asarray(pr[k], float) for k in ("s", "psi", "phi_n", "phi_p", "phi_F", "n_cm2", "p_cm2",
                                                  "EF_minus_Eref_eV", "C_q", "E_c_eV", "E_v_eV", "E_D_eV",
                                                  "E_Fn_eV", "E_Fp_eV")}
    gcd = {k: [np.asarray(pr[k], float)] for k in ("J_n", "J_p", "J")}
    gcd["sigma_S"] = [pr["sigma_edge"]]
    gam = meshio.Mesh(gp, [("line", pr["edges"].astype(np.int64))], point_data=gpd, cell_data=gcd)
    for ext in formats:
        files[f"gamma_{ext}"] = out / f"{name}_gamma.{ext}"
        meshio.write(str(files[f"gamma_{ext}"]), gam)
    if views and "vtu" in formats:
        files["pvpython"] = out / f"{name}_views.py"
        files["pvpython"].write_text(PV_SCRIPT.format(bulk=files["bulk_vtu"].name, gamma=files["gamma_vtu"].name),
                                     encoding="utf-8")
    return files


def write_pvd(path: Path, items: list[tuple[float, str]]) -> Path:
    """ParaView collection file: [(time value, file name relative to the .pvd)]."""
    rows = "\n".join(f'    <DataSet timestep="{t:.10g}" part="0" file="{f}"/>' for t, f in items)
    path.write_text('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n  <Collection>\n'
                    f"{rows}\n  </Collection>\n</VTKFile>\n", encoding="utf-8")
    return path


def export_run(results: str | Path, out_dir: str | Path, entry: str | None = None, combo: int | None = None,
               bias: int | None = None) -> dict:
    """Export the stored bias points of a results file (optionally one entry / combination / point) as VTU, with one
    ``<entry>_<combo>_bulk.pvd`` / ``_gamma.pvd`` collection and a pvpython script per series.
    Returns {"points": [file dicts], "series": [{"name", "swept", "bulk", "gamma", "views"}]}."""
    import h5py

    from .solution import RunView

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    v = RunView(results)
    todo = []
    with h5py.File(v.path, "r") as f:
        for e in v.deck.bias_plan:
            if entry is not None and e.name != entry:
                continue
            for ci, _ in enumerate(e.plan()):
                if combo is not None and ci != combo:
                    continue
                g = f[f"{e.name}/{ci:02d}"]
                swept = g.attrs["swept"]
                values = np.asarray(g.attrs["values"], float)
                pts = sorted(int(k[1:]) for k in g if k.startswith("p") and g[k].attrs.get("done", False))
                pts = [k for k in pts if bias is None or k == bias]
                if pts:
                    fixed = json.loads(g.attrs["fixed"])
                    todo.append((e.name, ci, swept, values, pts, fixed))
    res = {"points": [], "series": []}
    for name, ci, swept, values, pts, fixed in todo:
        series = f"{name}_{ci:02d}"
        items = {"bulk": [], "gamma": []}
        for k in pts:
            u, _ = v.state(name, ci, k)
            fl = export_point(v, u, out, f"{series}_p{k:04d}", formats=("vtu",), views=False)
            res["points"].append(fl)
            t = float(values[k]) if swept else float(k)
            items["bulk"].append((t, fl["bulk_vtu"].name))
            items["gamma"].append((t, fl["gamma_vtu"].name))
        axis = f"V_{swept} [V]" if swept else "point index"
        sr = {"name": series, "swept": swept or None, "fixed": fixed,
              "bulk": write_pvd(out / f"{series}_bulk.pvd", items["bulk"]),
              "gamma": write_pvd(out / f"{series}_gamma.pvd", items["gamma"])}
        sr["views"] = out / f"{series}_views.py"
        sr["views"].write_text(PV_SERIES_SCRIPT.format(series=series, axis=axis, bulk=sr["bulk"].name,
                                                       gamma=sr["gamma"].name), encoding="utf-8")
        res["series"].append(sr)
    return res
