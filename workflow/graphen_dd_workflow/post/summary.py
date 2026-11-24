"""metrics.json of a run: transfer metrics, de-embedded g_m, R_acc / R_C / virtual probe, C_gg and C_q.

Everything is computed from the stored results.h5 and the metric configuration; no Newton solve is performed
(the structure is rebuilt only to evaluate the stored states).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import metrics as M
from .solution import RunView


def _has(view, entry):
    import h5py

    with h5py.File(view.path, "r") as f:
        return entry in f


def metrics_from_results(results: str | Path, cfg: dict | None = None) -> dict:
    cfg = cfg or M.load_config()
    v = RunView(results)
    ent = cfg["entries"]
    out = {"schema": "graphen_dd.metrics_result/1", "config": cfg, "device": v.deck.device,
           "model_condition": "isothermal, T = 300 K", "units": {"I": "A/m (per width)", "g": "S/m", "R": "ohm um",
                                                                   "C": "F/m^2", "SS": "mV/dec", "V": "V"}}
    lin = sat = None
    if _has(v, ent["transfer_lin"]):
        _, lin = v.iv(ent["transfer_lin"])
        out["transfer_lin"] = M.transfer_metrics(lin[:, 0], lin[:, 5], cfg)
    if _has(v, ent["transfer_sat"]):
        _, sat = v.iv(ent["transfer_sat"])
        out["transfer_sat"] = M.transfer_metrics(sat[:, 0], sat[:, 5], cfg)
    # solution-based resistances at the on point of the linear transfer
    if lin is not None:
        von = out["transfer_lin"]["onoff"].get("V_on", float(lin[-1, 0]))
        k = int(np.argmin(np.abs(lin[:, 0] - von)))
        u, V = v.state(ent["transfer_lin"], 0, k)
        res = {"V_G": float(lin[k, 0]), "I_D_A_m": v.drain_current(u)}
        for sgm in cfg["access_segments"]:
            res[f"R_acc_{sgm}"] = v.access_resistance(u, sgm)
        for t in ("S", "D"):
            res[f"R_C_{t}_ohm_um"] = v.contact_resistance(u, V, t)
        vp = cfg["virtual_probe"]
        res["virtual_probe"] = v.virtual_probe(u, vp["segment"], tuple(vp["fractions"]))
        out["resistances"] = res
        # C_gg from the gate charge, C_q at the CNP point
        Q = [c["G"] for c in v.charges(ent["transfer_lin"])]
        Lg = v.deck.template.L_g * 1e-9
        Vg, C = M.cgg(lin[:, 0], Q, Lg * v.W_m if v.deck.dimension == 2 else Lg * v.W_m)
        km = int(np.argmin(np.abs(lin[:, 0] - out["transfer_lin"]["onoff"]["V_min"])))
        u0, _ = v.state(ent["transfer_lin"], 0, km)
        out["capacitance"] = {"V_G": Vg.tolist(), "C_gg_F_m2": C.tolist(), "V_CNP": float(lin[km, 0]),
                              "C_q_CNP_F_m2": v.quantum_capacitance(u0, cfg.get("cq_point", "channel_center")),
                              "C_gg_CNP_F_m2": float(C[int(np.argmin(np.abs(Vg - lin[km, 0])))])}
    # de-embedded g_m at the saturation g_m maximum
    if sat is not None and _has(v, ent.get("gds_probe", "")):
        _, satm = v.iv(ent["gds_probe"])
        g = out["transfer_sat"]["gm"]
        vg = g["V_gm_max"]
        dVd = float(sat[0, 1] - satm[0, 1])
        gds = (M.value_at(sat[:, 0], sat[:, 5], vg) - M.value_at(satm[:, 0], satm[:, 5], vg)) / dVd
        ks = int(np.argmin(np.abs(sat[:, 0] - vg)))
        us, Vs = v.state(ent["transfer_sat"], 0, ks)           # series resistances at the same bias point
        acc = cfg["access_segments"]
        Rs = v.contact_resistance(us, Vs, "S") + v.access_resistance(us, acc[0])["drop_ohm_um"]
        Rd = v.contact_resistance(us, Vs, "D") + v.access_resistance(us, acc[-1])["drop_ohm_um"]
        gm_e = abs(g["gm_max"])
        den = 1.0 - gm_e * Rs * 1e-6 - gds * (Rs + Rd) * 1e-6
        out["gm_de_embedded"] = {"V_G": float(sat[ks, 0]), "gm_ext_S_m": gm_e, "gds_ext_S_m": gds, "R_s_ohm_um": Rs,
                                 "R_d_ohm_um": Rd, "denominator": den,
                                 "ill_conditioned": bool(abs(den) < cfg.get("deembed_min_denominator", 0.1)),
                                 "gm_int_S_m": M.de_embed(gm_e, gds, Rs * 1e-6, Rd * 1e-6) if abs(den) >=
                                 cfg.get("deembed_min_denominator", 0.1) else None}
    return out


def write_metrics(results, out_dir, cfg: dict | None = None) -> dict[str, Path]:
    import csv

    m = metrics_from_results(results, cfg)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    js = out / "metrics.json"
    js.write_text(json.dumps(m, indent=1, default=float), encoding="utf-8")
    cs = out / "metrics_cgg.csv"
    if "capacitance" in m:
        with cs.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["V_G [V]", "C_gg [F/m^2]"])
            for a, b in zip(m["capacitance"]["V_G"], m["capacitance"]["C_gg_F_m2"]):
                w.writerow([repr(a), repr(b)])
    return {"json": js, "cgg_csv": cs}
