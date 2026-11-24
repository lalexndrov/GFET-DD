"""Device metrics from I-V tables.

All functions work on raw tables (no re-simulation); the definitions and their parameters live in a machine-readable
configuration (``metrics_config.yaml``) so that they can be changed after a run.

* resampling: monotone cubic (PCHIP) interpolation of log10|I| (ratios, SS) or of I (g_m) on a fine grid
* ``onoff``  constant-window ratio: max over V_off of I(V_off + V_DD)/I(V_off) (n-switch) or I(V_off - V_DD)/I(V_off)
             (p-switch); I_min and V_min (CNP / off point) and the ratios of the windows anchored there
* ``ss``     min over the window of dV_gs / d log10|I_d| on each flank; zero-gap caveat flag above a threshold
* ``gm``     max |dI_d/dV_gs| (extrinsic); ``de_embed``: g_m,int = g_m / (1 - g_m R_s - g_ds (R_s + R_d))
* ``cgg``    dQ_G/dV_G per gate area (cubic-spline derivative)
* ``richardson``  observed order, extrapolated value and grid-convergence index of a quantity on three meshes
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import PchipInterpolator

CONFIG = Path(__file__).with_name("metrics_config.yaml")


def load_config(path: str | Path | None = None, **override) -> dict:
    cfg = yaml.safe_load(Path(path or CONFIG).read_text(encoding="utf-8"))
    cfg.update(override)
    return cfg


def _fine(V, step: float):
    V = np.asarray(V, float)
    o = np.argsort(V)
    return o, np.arange(V[o][0], V[o][-1] + 0.5 * step, step).clip(V[o][0], V[o][-1])


def log_interp(V, I, step: float = 1e-3):
    o, Vf = _fine(V, step)
    f = PchipInterpolator(np.asarray(V, float)[o], np.log10(np.abs(np.asarray(I, float)[o]) + 1e-300))
    return Vf, f


def onoff(V, I, window: float, switch: str = "auto", step: float = 1e-3) -> dict:
    Vf, f = log_interp(V, I, step)
    L = f(Vf)
    k = int(round(window / step))
    out = {"I_min": float(10 ** L.min()), "V_min": float(Vf[int(np.argmin(L))])}
    res = {}
    if k < Vf.size:
        rn = L[k:] - L[:-k]                     # n-switch: on at V_off + window
        i = int(np.argmax(rn))
        res["n"] = (float(10 ** rn[i]), float(Vf[i]), float(Vf[i + k]))
        rp = L[:-k] - L[k:]                     # p-switch: on at V_off - window
        j = int(np.argmax(rp))
        res["p"] = (float(10 ** rp[j]), float(Vf[j + k]), float(Vf[j]))
    if switch == "auto":
        switch = max(res, key=lambda s: res[s][0]) if res else "n"
    if switch in res:
        out.update({"switch": switch, "ratio": res[switch][0], "V_off": res[switch][1], "V_on": res[switch][2]})
    vm = out["V_min"]
    Lm = float(f(vm))
    for side, vv in (("plus", vm + window), ("minus", vm - window)):
        if Vf[0] - 1e-12 <= vv <= Vf[-1] + 1e-12:
            out[f"ratio_anchored_{side}"] = float(10 ** (float(f(vv)) - Lm))
    return out


def ss(V, I, window: tuple[float, float] | None = None, step: float = 1e-3, zero_gap_mV_dec: float = 1000.0) -> dict:
    Vf, f = log_interp(V, I, step)
    d = f.derivative()(Vf)                       # decades per volt
    m = np.ones(Vf.size, bool) if window is None else (Vf >= min(window) - 1e-12) & (Vf <= max(window) + 1e-12)
    L = f(Vf)
    vmin = Vf[int(np.argmin(L))]
    out = {}
    for flank, sel in (("n", m & (d > 0)), ("p", m & (d < 0))):
        if np.any(sel):
            s = 1e3 / np.abs(d[sel])
            i = int(np.argmin(s))
            out[f"SS_{flank}_mV_dec"] = float(s[i])
            out[f"V_SS_{flank}"] = float(Vf[sel][i])
    vals = [v for k, v in out.items() if k.startswith("SS_")]
    out["SS_min_mV_dec"] = min(vals) if vals else math.inf
    out["zero_gap_caveat"] = bool(out["SS_min_mV_dec"] > zero_gap_mV_dec)
    out["V_min"] = float(vmin)
    return out


def gm(V, I, step: float = 1e-3) -> dict:
    V = np.asarray(V, float)
    o = np.argsort(V)
    f = PchipInterpolator(V[o], np.asarray(I, float)[o])
    Vf = np.arange(V[o][0], V[o][-1] + 0.5 * step, step).clip(V[o][0], V[o][-1])
    g = f.derivative()(Vf)
    i = int(np.argmax(np.abs(g)))
    return {"gm_max": float(g[i]), "V_gm_max": float(Vf[i]), "I_at_gm_max": float(f(Vf[i]))}


def slope_at(X, Y, x: float) -> float:
    X = np.asarray(X, float)
    o = np.argsort(X)
    return float(PchipInterpolator(X[o], np.asarray(Y, float)[o]).derivative()(x))


def value_at(X, Y, x: float) -> float:
    X = np.asarray(X, float)
    o = np.argsort(X)
    return float(PchipInterpolator(X[o], np.asarray(Y, float)[o])(x))


def de_embed(gm_ext: float, gds_ext: float, R_s: float, R_d: float) -> float:
    """Intrinsic transconductance of a FET with series source / drain resistances (all per width or absolute)."""
    return gm_ext / (1.0 - gm_ext * R_s - gds_ext * (R_s + R_d))


def cgg(V, Q, area: float) -> tuple[np.ndarray, np.ndarray]:
    """C_gg from a smooth gate charge: derivative of a not-a-knot cubic spline (4th-order accurate)."""
    from scipy.interpolate import CubicSpline

    V = np.asarray(V, float)
    o = np.argsort(V)
    f = CubicSpline(V[o], np.asarray(Q, float)[o])
    return V[o], f.derivative()(V[o]) / area


def richardson(q, r: float = 2.0) -> dict:
    """q = (coarse, medium, fine) on meshes refined by the constant ratio r."""
    q1, q2, q3 = (float(x) for x in q)
    e21, e32 = q2 - q1, q3 - q2
    if e32 == 0.0 or e21 == 0.0 or e21 * e32 < 0 or abs(e32) >= abs(e21):
        # oscillating or not (yet) converging: no asymptotic estimate
        return {"order": math.log(abs(e21 / e32)) / math.log(r) if e32 and e21 else math.nan, "extrapolated": q3,
                "gci_fine": math.nan, "monotone": False, "converging": False}
    p = math.log(abs(e21 / e32)) / math.log(r)
    ext = q3 + e32 / (r ** p - 1.0)
    gci = 1.25 * abs(e32 / q3) / (r ** p - 1.0)
    return {"order": p, "extrapolated": ext, "gci_fine": gci, "monotone": True, "converging": True}


def transfer_metrics(V, I, cfg: dict) -> dict:
    win = float(cfg["V_DD"])
    oo = onoff(V, I, win, cfg.get("switch", "auto"), cfg.get("step", 1e-3))
    w = (oo["V_off"], oo["V_on"]) if "V_off" in oo else None
    s = ss(V, I, w, cfg.get("step", 1e-3), cfg.get("zero_gap_SS_mV_dec", 1000.0))
    return {"onoff": oo, "ss": s, "gm": gm(V, I, cfg.get("step", 1e-3))}
