"""Step 00 - skeleton, units, constants, scaling, MPI layer, report tooling (TDD 13.2 step 0).

Verification content:
  * Appendix A constants recomputed from CODATA values (tolerance: half a unit of the last digit
    quoted in the TDD, i.e. the TDD value is reproduced to all quoted digits);
  * unit parser: round trips and known conversions;
  * scale factors of the dimensionless system against hand-evaluated formulas;
  * MPI layer: parallel_map on 2 ranks reproduces the serial result (if an MPI runtime exists).
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

from graphen_dd.constants import EPS0, K_B, Q_E, T_DEFAULT, thermal_voltage
from graphen_dd.core.scaling import Scaling
from graphen_dd.devtools.report import StepReport
from graphen_dd.parallel import mpi
from graphen_dd.physics import closed_form as cf
from graphen_dd.units import convert, format_quantity, from_si, parse_quantity, to_si


def _half_ulp(text: str) -> float:
    """Half a unit of the last quoted digit of a decimal mantissa, relative to the value."""
    mant = text.lower().split("e")[0]
    digits = mant.split(".")[1] if "." in mant else ""
    return 0.5 * 10 ** (-len(digits)) / abs(float(mant))


def _constants_checks(rep: StepReport) -> list[dict]:
    T = T_DEFAULT
    nm, cm2 = 1e-9, 1e-4
    rows = []

    def add(name, quoted, value, unit, source="Appendix A"):
        expected = float(quoted)
        tol = _half_ulp(quoted)
        ok = rep.check(name, expected, value, tol=tol, unit=unit, mode="rel")
        rows.append({"quantity": name, "expected": quoted, "computed": f"{value:.6g}", "unit": unit,
                     "rel_tol": f"{tol:.2g}", "rel_err": f"{abs(value - expected) / abs(expected):.2e}",
                     "result": "PASS" if ok else "FAIL", "source": source})

    add("k_B T", "25.85", K_B * T / Q_E * 1e3, "meV")
    add("U_T", "25.85", thermal_voltage(T) * 1e3, "mV")
    add("hbar v_F (v_F = 1e6 m/s)", "6.582e-8", cf.HBAR * 1e6 / Q_E * 100, "eV cm")
    add("N_g = (2/pi)(kT/hbar v_F)^2", "9.82e10", cf.dirac_Ng(T) * cm2, "cm^-2")
    add("n_i graphene (clean) = N_g pi^2/12", "8.08e10", cf.dirac_ni_clean(T) * cm2, "cm^-2")
    add("C_q,min (clean, 300 K)", "0.844", from_si(cf.dirac_cq_min(T), "uF/cm^2"), "uF/cm^2")
    for n, ef, cq in (("5e11", "82", "1.94"), ("1e12", "117", "2.75"), ("5e12", "261", "6.14"), ("1e13", "369", "8.69")):
        nn = float(n) / cm2
        add(f"E_F(T=0) at n = {n} cm^-2", ef, cf.dirac_EF_T0(nn) / Q_E * 1e3, "meV")
        add(f"C_q(T=0) at n = {n} cm^-2", cq, from_si(cf.dirac_cq_T0(nn), "uF/cm^2"), "uF/cm^2")
    cox = cf.cox_from_eot(4.3 * nm)
    add("C_ox(EOT = 4.3 nm)", "803", from_si(cox, "nF/cm^2"), "nF/cm^2")
    add("charge at 1 V overdrive, C_ox * 1 V / e", "5.0e12", cox * 1.0 / Q_E * cm2, "cm^-2")
    add("EOT(15 nm HfO2, eps 16)", "3.66", cf.eot_from_layer(15 * nm, 16.0) / nm, "nm")
    add("C(15 nm HfO2, eps 16)", "944", from_si(cf.layer_capacitance(15 * nm, 16.0), "nF/cm^2"), "nF/cm^2")
    add("EOT for Meric C_e = 762 nF/cm^2", "4.53", 3.9 * EPS0 / to_si(762, "nF/cm^2") / nm, "nm")
    add("HfO2 thickness for EOT 4.3 nm (D1)", "17.64", 4.3 * 16 / 3.9, "nm", "TDD 3.11")
    add("HfO2 over 2 nm WSe2 for EOT 4.3 nm (D2)", "9.22", (4.3 - 2.0 * 3.9 / 3.8) * 16 / 3.9, "nm", "TDD 3.11")
    add("C_back (300 nm SiO2)", "11.5", from_si(cf.layer_capacitance(300 * nm, 3.9), "nF/cm^2"), "nF/cm^2")
    add("C_back (285 nm SiO2)", "12.1", from_si(cf.layer_capacitance(285 * nm, 3.9), "nF/cm^2"), "nF/cm^2")
    add("C_back (300 nm SiC, eps 9.7)", "28.6", from_si(cf.layer_capacitance(300 * nm, 9.7), "nF/cm^2"), "nF/cm^2")
    add("SEG DOS (m* = 0.25 m0, g_v = 1)", "1.04e14", cf.parabolic_dos(0.25) * Q_E * cm2, "eV^-1 cm^-2")
    add("SEG N_c = N_v", "2.7e12", cf.parabolic_Nc(0.25, 1, T) * cm2, "cm^-2")
    add("SEG n_i (E_g = 0.6 eV)", "2.5e7", cf.parabolic_ni(0.25, 0.25, 0.6 * Q_E, 1, T) * cm2, "cm^-2")
    add("ideal SS = ln10 kT/e", "59.5", cf.ideal_subthreshold_swing(T) * 1e3, "mV/dec")
    add("D1 access R_sh (n0 = 5e11, mu = 1200)", "10.4", cf.sheet_resistance(5e11 / cm2, 0.12) / 1e3, "kohm/sq")
    add("D2 access R_sh (p = 1e13, mu = 17000)", "36.7", cf.sheet_resistance(1e13 / cm2, 1.7), "ohm/sq")
    add("QFSG access R_sh (p = 5e12, mu = 3000)", "416", cf.sheet_resistance(5e12 / cm2, 0.3), "ohm/sq")
    add("D2 Delta E_F at p = 1e13", "0.369", cf.dirac_EF_T0(1e13 / cm2) / Q_E, "eV")
    add("D2 drop across 2 nm WSe2 (eps 3.8) at p = 1e13", "0.95",
        Q_E * 1e13 / cm2 / cf.layer_capacitance(2 * nm, 3.8), "V")
    return rows


def _unit_checks(rep: StepReport) -> list[dict]:
    rows = []
    known = [
        ("803 nF/cm^2", 8.03e-3, "F/m^2"),
        ("500 ohm*um", 5.0e-4, "ohm m"),
        ("1e13 cm^-2", 1e17, "m^-2"),
        ("17000 cm^2/(V*s)", 1.7, "m^2/(V s)"),
        ("82 meV", 82e-3 * Q_E, "J"),
        ("5e-7 ohm*cm^2", 5e-11, "ohm m^2"),
        ("1 ps", 1e-12, "s"),
        ("0.25 m0", 0.25 * 9.1093837015e-31, "kg"),
        ("1.0 um", 1e-6, "m"),
        ("1 mA/um", 1e3, "A/m"),
        ("10 deg", math.radians(10), "rad"),
        ("300 K", 300.0, "K"),
        ("1e14 eV^-1 cm^-2", 1e18 / Q_E, "J^-1 m^-2"),
        ("2.9 uF/cm^2", 2.9e-2, "F/m^2"),
    ]
    for text, si, unit in known:
        val = parse_quantity(text, expect=unit)
        ok = rep.check(f"parse '{text}'", si, val, tol=1e-12, unit=unit, mode="rel")
        rows.append({"input": text, "expected_SI": si, "parsed_SI": val, "SI_unit": unit, "result": "PASS" if ok else "FAIL"})
    # round trips value -> SI -> value for typical I/O units
    units = ["nm", "um", "cm^-2", "nF/cm^2", "uF/cm^2", "ohm*um", "kohm/sq", "meV", "eV", "mA/um",
             "cm^2/(V*s)", "cm/s", "ps", "ns", "ohm*cm^2", "eV^-1*cm^-2", "mV/dec"]
    worst = 0.0
    for u in units:
        for x in (1.234567e-7, 0.5, 3.0, 8.03e2, 4.2e13):
            worst = max(worst, abs(from_si(to_si(x, u), u) - x) / abs(x))
    rep.check("unit round trips (17 units x 5 values), max rel. error", 0.0, worst, tol=1e-15, mode="max")
    # incompatible conversion must raise
    try:
        convert(1.0, "nF/cm^2", "ohm")
        raised = False
    except ValueError:
        raised = True
    rep.check("incompatible conversion nF/cm^2 -> ohm raises", True, raised, mode="bool")
    text = format_quantity(8.03e-3, "nF/cm^2")
    rep.check(f"format_quantity(8.03e-3, 'nF/cm^2') = '{text}'", "803 nF/cm^2", text == "803 nF/cm^2", mode="bool")
    return rows


def _scaling_checks(rep: StepReport) -> dict:
    sc = Scaling()
    UT = 0.025852  # hand value at 300 K
    lam_hand = 1.602176634e-19 * 1e16 * 1e-9 / (8.8541878128e-12 * UT)
    rep.check("scaled Poisson coefficient lam = e N0 L0/(eps0 U_T)", lam_hand, sc.lam, tol=1e-4, mode="rel",
              note="hand value with U_T = 25.852 mV")
    J0_hand = 1.602176634e-19 * 0.1 * 1e16 * UT / 1e-9
    rep.check("current scale J0 = e mu0 N0 U_T / L0", J0_hand, sc.J0, tol=1e-4, unit="A/m", mode="rel")
    rep.check("J0 in mA/um", J0_hand / 1e3, from_si(sc.J0, "mA/um"), tol=1e-4, unit="mA/um", mode="rel")
    rep.check("time scale t0 = L0^2/(mu0 U_T)", 1e-18 / (0.1 * UT), sc.t0, tol=1e-4, unit="s", mode="rel")
    rep.check("tau_r = 1 ps in scaled units", 1e-12 / (1e-18 / (0.1 * UT)), 1e-12 / sc.t0, tol=1e-4, mode="rel")
    # The C_q term of the Poisson Jacobian, lam * C_q^, must be O(1) at the clean-graphene minimum
    cq_hat = cf.dirac_cq_min() / sc.C0
    rep.check("lam * C_q,min / C0 (Poisson diagonal from C_q) is O(1)", 1.0, sc.lam * cq_hat, tol=0.9, mode="rel",
              note="order-of-magnitude check")
    # Dimension consistency: F_psi = K^ psi^ - lam |w^| sigma^ in 2D and 3D
    for d in (2, 3):
        row = sc.poisson_row_scale(d)
        sheet_term = Q_E * sc.N0 * sc.L0 ** (d - 1)     # e N0 * |omega| scale
        rep.check(f"Poisson row scale x lam = sheet-charge term scale (dim {d})", sheet_term, row * sc.lam,
                  tol=1e-12, mode="rel")
    return sc.summary()


def _square(x):
    return x * x


def _mpi_check(rep: StepReport) -> None:
    serial = [_square(i) for i in range(10)]
    rep.check("parallel_map in-process equals list comprehension", True,
              mpi.parallel_map(_square, range(10)) == serial, mode="bool")
    mpiexec = shutil.which("mpiexec") or str(Path(sys.prefix) / "Library" / "bin" / "mpiexec.exe")
    if mpi.size() > 1 or not mpi.mpi_available() or not Path(mpiexec).exists():
        rep.notes.append("MPI 2-rank check skipped (no mpiexec found or already running under MPI).")
        return
    code = ("from graphen_dd.parallel.mpi import parallel_map, size, rank\n"
            "r = parallel_map(lambda x: x*x, range(10))\n"
            "print(f'RANK{rank()}/{size()}:', r)\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[3]) + os.pathsep + env.get("PYTHONPATH", "")
    try:
        out = subprocess.run([mpiexec, "-n", "2", sys.executable, "-c", code], capture_output=True, text=True,
                             timeout=120, env=env).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        out = f"error: {exc}"
    lines = [ln for ln in out.splitlines() if ln.startswith("RANK")]
    ok = len(lines) == 2 and all(ln.endswith(str(serial)) and "/2:" in ln for ln in lines)
    rep.check(f"parallel_map on 2 MPI ranks equals serial result ({len(lines)} ranks reported)",
              True, ok, mode="bool")
    if not ok:
        rep.notes.append(f"MPI check output: {out.strip()[:300] or 'no output'}")


def run() -> StepReport | None:
    rep = StepReport(
        0, "skeleton", title="Skeleton, units, constants, scaling, MPI layer",
        purpose=("Establish the package skeleton and the I/O-boundary utilities on which every later step relies: "
                 "CODATA constants, closed-form reference expressions of TDD Appendix A, the unit parser, the "
                 "scale factors of the dimensionless system (TDD 4.11), the optional MPI layer and the report "
                 "tooling itself."))
    rep.add_input("T", "300 K (global, isothermal)")
    rep.add_input("constants", "CODATA 2018 (exact e, k_B, h; eps0, m_e measured)")
    rep.add_input("scaling", "L0 = 1 nm, N0 = 1e12 cm^-2, mu0 = 1000 cm^2/(V s), U_T = k_B T/e")
    rep.add_input("MPI", mpi.mpi_library_version())

    rows = _constants_checks(rep)
    table = ["# Constants table (TDD Appendix A, recomputed)", "",
             "Tolerance = half a unit of the last digit quoted in the TDD (relative).", "",
             "| Quantity | Expected (TDD) | Computed | Unit | Rel. error | Rel. tol | Result | Source |",
             "|---|---|---|---|---|---|---|---|"]
    table += [f"| {r['quantity']} | {r['expected']} | {r['computed']} | {r['unit']} | {r['rel_err']} | "
              f"{r['rel_tol']} | {r['result']} | {r['source']} |" for r in rows]
    rep.save_text("constants_table.md", "\n".join(table) + "\n", "computed vs. expected Appendix A constants")
    rep.save_csv("constants_table.csv", {k: [r[k] for r in rows] for k in rows[0]}, description="same as CSV")

    urows = _unit_checks(rep)
    rep.save_csv("unit_conversions.csv", {k: [r[k] for r in urows] for k in urows[0]},
                 description="known conversions parsed by graphen_dd.units")
    rep.save_json("scaling.json", _scaling_checks(rep), "scale factors of the dimensionless system (SI)")
    _mpi_check(rep)

    rep.assumptions += [
        "A-0002: mobility scale mu0 = 1000 cm^2/(V s) (TDD 4.11 does not fix mu0); typical mu^ = 1-25.",
        "A-0003: unit parser supports multiplicative units only (no degree Celsius offsets); 'A' is the ampere, "
        "the Angstrom is written 'Ang'.",
    ]
    rep.notes += [
        "Scaled Poisson row: K^ psi^ - lam |omega^| sigma^ = 0 with lam = e N0 L0/(eps0 U_T) = 7.00; the same form "
        "holds in 2D/1D and 3D/2D (row scale eps0 U_T L0^(d-2)).",
        "Edge-flux scale: I0 = e mu0 N0 U_T = 4.14e-6 A (3D/2D), J0 = I0/L0 = 4.14 mA/um (2D/1D, per unit width).",
    ]
    rep.tests += ["tests/unit/test_constants.py", "tests/unit/test_units.py", "tests/unit/test_scaling.py",
                  "tests/unit/test_mpi.py"]
    rep.limitations.append("No figures in this step by design (TDD 13.2 step 0 artifact is constants_table.md).")
    if mpi.is_root():
        rep.finalize()
    return rep
