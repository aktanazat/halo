"""Fit simulated impedance spectra with the open-source impedance.py package."""

from __future__ import annotations

import json
import platform
from importlib.metadata import version
from math import pi, sqrt
from pathlib import Path

import numpy as np
from lab_os.envs.registry import make_instrument

from connectors.validation import plotstyle

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
HERE = Path(__file__).resolve().parent
CIRCUIT = "R0-p(R1-W1,C1)"
PARAMETERS = ("Rs_ohm", "Rct_ohm", "Aw_ohm_s_neg_half", "Cdl_F")
SEEDS = (230, 82, 30, 151, 146, 60)
ACQUISITION = {"f_min_Hz": 0.5, "f_max_Hz": 1e5, "amplitude_mV": 5.0}
LIN_KK = {"c": 0.85, "max_M": 20, "fit_type": "complex", "add_cap": True}
TOLERANCES = {
    "Rs_error_pct": 2.0,
    "Rct_error_pct": 3.0,
    "Aw_error_pct": 3.0,
    "Cdl_error_pct": 3.0,
    "fit_rms_pct": 0.5,
    "analytic_rms_pct": 0.5,
    "linKK_rms_pct": 0.5,
    "linKK_analytic_rms_pct": 0.25,
}
FARADAY = 96485.33212
GAS = 8.314462618


def acquire(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Acquire a public trace and calculate the expected circuit parameters."""
    inst = make_instrument("potentiostat")
    briefing = inst.reset(seed, "easy", [])
    for name, args in (("measure_ocp", {}), ("read_cell_status", {}), ("run_eis", ACQUISITION)):
        result = inst.execute_tool(name, args)
        if not result.ok:
            raise RuntimeError(f"{name} refused: {result.error}")
    data = result.measurement
    hidden = inst.get_state_snapshot(include_hidden=True)["hidden"]
    constants = briefing["constants"]
    area = constants["electrode_area_cm2"] * 1e-4
    conc = constants["total_concentration_mM"] / 2
    n = constants["electron_count"]
    rt = GAS * constants["temperature_K"]
    factor = rt / ((n * FARADAY) ** 2 * area * conc)
    rct = factor / hidden["k0_m_s"]
    aw = 2 * factor / sqrt(2 * hidden["D_m2_s"])
    expected = np.array([hidden["Rs_ohm"], rct, aw, hidden["Cdl_F"]])
    f = np.array(data["frequency_Hz"])
    z = np.array(data["Z_real_ohm"]) + 1j * np.array(data["Z_imag_ohm"])
    return f, z, expected


def analytic_spectrum(f: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Closed-form series R with parallel capacitance and charge-transfer plus diffusion."""
    rs, rct, aw, cdl = params
    omega = 2 * pi * f
    return rs + 1 / (1j * omega * cdl + 1 / (rct + aw * (1 - 1j) / np.sqrt(omega)))


def initial_guess(f: np.ndarray, z: np.ndarray) -> list[float]:
    """Positive seeds for the fit, based on the high-frequency limit and the low-frequency tail."""
    rs = max(z[-1].real, 1.0)
    cdl = max(-1 / (2 * pi * f[-2] * min(z[-2].imag, -0.1)), 1e-9)
    # Remove the capacitance before estimating the Warburg slope and intercept.
    omega = 2 * pi * f[:5]
    branch = 1 / (1 / (z[:5] - rs) - 1j * omega * cdl)
    aw, rct = np.polyfit(1 / np.sqrt(omega), branch.real, 1)
    return [rs, max(rct, 1.0), max(aw, 1.0), cdl]


def rms_pct(residual: np.ndarray) -> float:
    return float(100 * np.sqrt(np.mean(np.abs(residual) ** 2)))


def compare(seed: int) -> tuple[dict, dict]:
    """Fit one spectrum and compare it with the analytic circuit and a linear KK fit."""
    from impedance.models.circuits import CustomCircuit
    from impedance.validation import linKK

    f, z, expected = acquire(seed)
    initial = initial_guess(f, z)
    model = CustomCircuit(circuit=CIRCUIT, initial_guess=initial)
    model.fit(f, z, weight_by_modulus=True)
    fitted = model.predict(f)
    analytic = analytic_spectrum(f, expected)
    errors = 100 * (model.parameters_ / expected - 1)
    # impedance.py 1.7.1 builds expressions from list reprs of NumPy scalars.
    with np.printoptions(legacy="1.25"):
        m, mu, _, kk_real, kk_imag = linKK(f, z, **LIN_KK)
        ma, mua, _, ka_real, ka_imag = linKK(f, analytic, **LIN_KK)
    kk = kk_real + 1j * kk_imag
    kk_analytic = ka_real + 1j * ka_imag
    row = {
        "seed": seed,
        "points": int(f.size),
        "initial_guess": dict(zip(PARAMETERS, initial, strict=True)),
        "parameters_expected": dict(zip(PARAMETERS, expected.tolist(), strict=True)),
        "parameters_fitted": dict(zip(PARAMETERS, model.parameters_.tolist(), strict=True)),
        "parameter_error_pct": dict(zip(PARAMETERS, errors.tolist(), strict=True)),
        "fit_rms_pct": rms_pct((z - fitted) / abs(z)),
        "analytic_rms_pct": rms_pct((z - analytic) / abs(z)),
        "linKK_rms_pct": rms_pct(kk),
        "linKK_analytic_rms_pct": rms_pct(kk_analytic),
        "linKK_terms": int(m), "linKK_mu": float(mu),
        "linKK_analytic_terms": int(ma), "linKK_analytic_mu": float(mua),
    }
    return row, {"frequency": f, "z": z, "fit": fitted, "analytic": analytic,
                 "kk": kk, "kk_analytic": kk_analytic}


def evaluate(rows: list[dict]) -> list[dict]:
    """Apply limits to the maximum error in the seed set."""
    values = {
        key: max(abs(row["parameter_error_pct"][param]) for row in rows)
        for key, param in zip(("Rs_error_pct", "Rct_error_pct", "Aw_error_pct", "Cdl_error_pct"),
                              PARAMETERS, strict=True)
    }
    values.update({key: max(row[key] for row in rows) for key in TOLERANCES if key not in values})
    return [{"name": name, "value": value, "tolerance": TOLERANCES[name],
             "pass": value <= TOLERANCES[name]} for name, value in values.items()]


def plot_results(rows: list[dict], curves: list[dict]) -> None:
    """Show the impedance, parameter errors and consistency residuals."""
    plt = plotstyle.plt
    sim, ref, grey = plotstyle.SIM, plotstyle.REF, plotstyle.GREY
    figures = HERE / "figures"
    plotstyle.apply()
    plt.rcParams["figure.constrained_layout.h_pad"] = 0.21

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), layout="constrained")
    for ax, row, curve in zip(axes, rows[:2], curves[:2], strict=True):
        z, fit, analytic = (curve[key] for key in ("z", "fit", "analytic"))
        ax.plot(analytic.real, -analytic.imag, color=grey, ls=":", label="Analytic")
        ax.plot(fit.real, -fit.imag, color=ref, label="impedance.py fit")
        ax.scatter(z.real, -z.imag, s=13, facecolors="none", edgecolors=sim, label="Simulator")
        ax.set(xlabel="Real impedance (Ω)", ylabel="Negative imaginary impedance (Ω)",
               title=f"Cell seed {row['seed']}")
        ax.set_aspect("equal", adjustable="box")
    axes[0].legend()
    fig.suptitle("Nyquist spectra at two charge-transfer rates")
    plotstyle.save(fig, figures, "eis_nyquist")

    fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.6), sharex=True, layout="constrained")
    curve = curves[0]
    f, z, fit = (curve[key] for key in ("frequency", "z", "fit"))
    for ax, transform in zip(axes, (np.abs, lambda z: np.angle(z, deg=True)), strict=True):
        ax.plot(f, transform(fit), color=ref, label="impedance.py fit")
        ax.plot(f, transform(z), ".", color=sim, label="Simulator")
    axes[0].set(yscale="log", ylabel="Impedance magnitude (Ω)")
    axes[1].set(xscale="log", xlabel="Frequency (Hz)", ylabel="Impedance phase (degrees)")
    axes[0].legend()
    fig.suptitle(f"Bode spectrum for cell seed {rows[0]['seed']}")
    plotstyle.save(fig, figures, "eis_bode")

    fig, ax = plt.subplots(figsize=(7.4, 4.1), layout="constrained")
    x = np.arange(len(PARAMETERS))
    ax.axhline(0, lw=0.8, color=ref, label="Expected parameters")
    for offset, row in zip(np.linspace(-0.24, 0.24, len(rows)), rows, strict=True):
        ax.scatter(x + offset, [row["parameter_error_pct"][key] for key in PARAMETERS],
                   color=sim, s=20)
    ax.set_xticks(x, ["Series resistance", "Charge transfer", "Warburg coefficient", "Capacitance"])
    ax.set(ylabel="Fit minus expected (% of expected)", title="Circuit parameter recovery")
    ax.legend()
    plotstyle.save(fig, figures, "eis_params")

    fig, ax = plt.subplots(figsize=(6.8, 4.1), layout="constrained")
    ax.axhline(0, color=grey, lw=0.8)
    ax.plot(f, 100 * abs(curve["kk"]), color=sim, label="Simulator")
    ax.plot(f, 100 * abs(curve["kk_analytic"]), color=ref, label="Noise-free analytic circuit")
    ax.set(xscale="log", xlabel="Frequency (Hz)", ylabel="Complex residual (% of |Z|)",
           title=f"Linear Kramers-Kronig fit for cell seed {rows[0]['seed']}")
    ax.legend()
    plotstyle.save(fig, figures, "eis_kk_residual")


def main() -> int:
    rows, curves = map(list, zip(*(compare(seed) for seed in SEEDS), strict=True))
    checks = evaluate(rows)
    report = {
        "disclosure": DISCLOSURE,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     **{name: version(name) for name in ("impedance", "scipy", "matplotlib")}},
        "acquisition": ACQUISITION, "circuit": CIRCUIT,
        "linKK": LIN_KK,
        "checks": checks, "cases": rows,
    }
    path = HERE / "results" / "eis_randles.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_results(rows, curves)
    for check in checks:
        status = "PASS" if check["pass"] else "FAIL"
        print(f"{status} {check['name']}: {check['value']:.4g} (limit {check['tolerance']:g})")
    return int(not all(check["pass"] for check in checks))


if __name__ == "__main__":
    raise SystemExit(main())
