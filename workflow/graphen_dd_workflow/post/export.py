"""Field export: bulk fields and Gamma fields as VTU and XDMF (meshio), readable by ParaView.

* ``bulk``  : the 2D triangulation (z = 0 plane of ParaView: x, z_device) with point data psi [V] and cell data
              E [V/m], |E|, D [C/m^2], region id;
* ``gamma`` : Gamma as a polyline dataset with point data s, psi, phi_n, phi_p, phi_F [V], n, p [cm^-2],
              E_F - E_ref [eV], C_q [F/m^2] and cell (edge) data J_n, J_p, J [A/m], sigma [S].
A pvpython script with standard views is written next to the files (ParaView itself is not part of the test
environment).
"""

from __future__ import annotations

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


def export_point(view, u, out_dir: str | Path, name: str = "point") -> dict[str, Path]:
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
    for ext in ("vtu", "xdmf"):
        files[f"bulk_{ext}"] = out / f"{name}_bulk.{ext}"
        meshio.write(str(files[f"bulk_{ext}"]), bulk)
    pr = view.gamma_profile(u)
    gp = np.column_stack([pr["x"], pr["z"], np.zeros(pr["x"].size)])
    gpd = {k: np.asarray(pr[k], float) for k in ("s", "psi", "phi_n", "phi_p", "phi_F", "n_cm2", "p_cm2",
                                                  "EF_minus_Eref_eV", "C_q")}
    gcd = {k: [np.asarray(pr[k], float)] for k in ("J_n", "J_p", "J")}
    gcd["sigma_S"] = [pr["sigma_edge"]]
    gam = meshio.Mesh(gp, [("line", pr["edges"].astype(np.int64))], point_data=gpd, cell_data=gcd)
    for ext in ("vtu", "xdmf"):
        files[f"gamma_{ext}"] = out / f"{name}_gamma.{ext}"
        meshio.write(str(files[f"gamma_{ext}"]), gam)
    files["pvpython"] = out / f"{name}_views.py"
    files["pvpython"].write_text(PV_SCRIPT.format(bulk=files["bulk_vtu"].name, gamma=files["gamma_vtu"].name),
                                 encoding="utf-8")
    return files
