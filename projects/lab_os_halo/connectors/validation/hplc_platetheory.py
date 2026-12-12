"""Compare public HPLC chromatograms with linear-solvent-strength and plate theory.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from math import exp, expm1, hypot, log1p, pi, sqrt
from pathlib import Path

import lmfit
import numpy as np
import scipy
from lmfit.models import ExponentialGaussianModel, GaussianModel, LinearModel
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.signal import find_peaks, peak_widths
from scipy.stats import exponnorm, norm

from connectors.core import DISCLOSURE
from connectors.validation import plotstyle

from lab_os.envs.hplc import HPLC  # isort: skip

HERE = Path(__file__).resolve().parent
LENGTH_M = 0.15
AREA_M2 = pi * (0.003 / 2) ** 2
POROSITY = 0.65
VOID_ML = LENGTH_M * AREA_M2 * POROSITY * 1e6
AREA_PER_UM = 0.8
VAN_DEEMTER = (7e-6, 1e-8, 0.004)
EXTRA_SIGMA_MIN = 0.008
TAIL_FRACTION = 0.22
TAIL_MIN = 0.016
TOLERANCES = {
    "closed_vs_quadrature_max_abs_min": 1e-8,
    "retention_max_abs_min": 0.001,
    "plate_count_max_relative": 0.02,
    "area_max_relative": 0.01,
    "theory_resolution_max_abs": 1e-8,
    "fitted_resolution_max_relative": 0.01,
    "area_slope_max_relative": 0.01,
    "area_intercept_max_abs_mAU_min": 0.02,
    "area_min_r_squared": 0.999,
    "predicted_trace_rmse_mAU": 0.075,
}


@dataclass(frozen=True)
class Method:
    name: str
    flow_mL_min: float
    start_phi: float
    end_phi: float
    gradient_min: float
    run_min: float = 12.0


@dataclass(frozen=True)
class Analyte:
    name: str
    kw: float
    strength: float


@dataclass(frozen=True)
class Peak:
    retention_min: float
    sigma_min: float
    area_mAU_min: float


METHODS = (
    Method("isocratic", 0.85, 0.42, 0.42, 0.0),
    Method("gradient", 0.85, 0.35, 0.60, 1.8),
    Method("slow_gradient", 0.62, 0.35, 0.60, 2.6),
    Method("fast_isocratic", 1.08, 0.42, 0.42, 0.0),
)
ANALYTES = tuple(Analyte(name, k * exp(s * 0.42), s) for name, k, s in (
    ("A", 0.11, 5.5), ("B", 2.0, 7.0), ("C", 9.0, 8.0),
))


def retention(method, analyte, void_min, dwell_min):
    """Invert integral of 1/k over the travelling gradient's reduced clock."""
    start = analyte.kw * exp(-analyte.strength * method.start_phi)
    if method.start_phi == method.end_phi:
        return void_min * (1 + start), start, "isocratic"
    reduced_iso_min = void_min * start
    if reduced_iso_min <= dwell_min:
        return void_min + reduced_iso_min, start, "before_gradient"
    slope = analyte.strength * (method.end_phi - method.start_phi) / method.gradient_min
    elapsed = log1p(slope * (reduced_iso_min - dwell_min)) / slope
    if elapsed <= method.gradient_min:
        return void_min + dwell_min + elapsed, start * exp(-slope * elapsed), "in_gradient"
    end = analyte.kw * exp(-analyte.strength * method.end_phi)
    integral = expm1(slope * method.gradient_min) / (slope * start)
    after_min = (void_min - dwell_min / start - integral) * end
    return void_min + dwell_min + method.gradient_min + after_min, end, "after_gradient"


def retention_by_quadrature(method, analyte, void_min, dwell_min):
    """Solve the migration integral by adaptive quadrature and root finding."""
    if method.start_phi == method.end_phi:
        breaks = ()
    else:
        breaks = (dwell_min, dwell_min + method.gradient_min)

    def inverse_k(clock):
        phi = method.start_phi
        if breaks:
            fraction = min(1.0, max(0.0, (clock - dwell_min) / method.gradient_min))
            phi += (method.end_phi - method.start_phi) * fraction
        return exp(analyte.strength * phi) / analyte.kw

    def residual(clock):
        integral, _ = quad(inverse_k, 0.0, clock, points=[b for b in breaks if b < clock],
                           epsabs=1e-12, epsrel=1e-12)
        return integral - void_min

    k_max = analyte.kw * exp(-analyte.strength * min(method.start_phi, method.end_phi))
    clock = brentq(residual, 0.0, 2 * void_min * k_max, xtol=1e-12)
    return void_min + clock


def plate_count(flow):
    u = flow * 1e-6 / (60 * AREA_M2 * POROSITY)
    a, b, c = VAN_DEEMTER
    return LENGTH_M / (a + b / u + c * u)


def resolution(peaks):
    """Smallest adjacent Rs using mixture standard deviations, not apex widths."""
    centers = np.array([p.retention_min for p in peaks])
    widths = np.array([hypot(p.sigma_min, sqrt(TAIL_FRACTION * (2 - TAIL_FRACTION)) * TAIL_MIN)
                       for p in peaks])
    return float(np.min(np.diff(centers) / (2 * (widths[1:] + widths[:-1]))))


def inject(method, concentrations, seed):
    sim = HPLC()
    constants = sim.reset(seed, "easy", [])["constants"]
    sim.load_sample([(a.kw, a.strength, c) for a, c in zip(ANALYTES, concentrations, strict=True)])
    calls = (
        ("set_method", {"flow_mL_min": method.flow_mL_min, "start_phi": method.start_phi,
                        "end_phi": method.end_phi, "gradient_min": method.gradient_min,
                        "run_min": method.run_min}),
        ("read_status", {}),
        ("equilibrate", {"column_volumes": 5}),
        ("read_status", {}),
        ("run_injection", {}),
    )
    for tool, arguments in calls:
        result = sim.execute_tool(tool, arguments)
        if not result.ok:
            raise RuntimeError(f"{method.name}: {tool} refused: {result.error}")
    _, recorded_resolution = sim._evidence[result.step]
    return (np.array(result.measurement["time_min"]), np.array(result.measurement["uv_mAU"]),
            recorded_resolution, constants)


def fit_trace(axis, trace, count):
    """Detect and fit areas, centers and Gaussian widths without retention or plate inputs."""
    candidates, props = find_peaks(trace, prominence=0.5, distance=5)
    if len(candidates) < count:
        raise ValueError(f"Found {len(candidates)} peaks, expected {count}.")
    chosen = np.argsort(props["prominences"])[-count:]
    indices = np.sort(candidates[chosen])
    centers = axis[indices]
    dx = axis[1] - axis[0]
    widths = peak_widths(trace, indices, rel_height=0.5)[0] * dx / 2.355
    model = LinearModel()
    params = model.make_params(intercept=float(trace[0]), slope=0.0)
    for i, (index, center, width) in enumerate(zip(indices, centers, widths, strict=True)):
        g, e = f"g{i}_", f"e{i}_"
        gaussian = GaussianModel(prefix=g)
        emg = ExponentialGaussianModel(prefix=e)
        model += gaussian + emg
        amplitude = max(0.1, (trace[index] - trace[0]) * width * sqrt(2 * pi))
        params.update(gaussian.make_params(amplitude=amplitude, center=center, sigma=width))
        params.update(emg.make_params())
        left = (centers[i - 1] + center) / 2 if i else axis[0]
        right = (centers[i + 1] + center) / 2 if i + 1 < count else axis[-1]
        params[g + "center"].set(min=left, max=right)
        params[g + "sigma"].set(min=dx / 4, max=0.25)
        params[e + "amplitude"].set(expr=f"{g}amplitude * {TAIL_FRACTION / (1 - TAIL_FRACTION)}")
        params[e + "center"].set(expr=g + "center")
        params[e + "sigma"].set(expr=g + "sigma")
        params[e + "gamma"].set(value=1 / TAIL_MIN, max=np.inf, vary=False)
    fit = model.fit(trace, params, x=axis, max_nfev=600)
    if not fit.success:
        raise RuntimeError(f"Peak fit did not converge: {fit.message}")
    peaks = [Peak(fit.values[f"g{i}_center"], fit.values[f"g{i}_sigma"],
                  fit.values[f"g{i}_amplitude"] / (1 - TAIL_FRACTION)) for i in range(count)]
    return peaks, fit.best_fit


def evaluate(method, concentrations=(4.0, 7.0, 10.0), seed=21):
    time, uv, sim_rs, constants = inject(method, concentrations, seed)
    fitted, fit_uv = fit_trace(time, uv, len(ANALYTES))
    void = VOID_ML / method.flow_mL_min
    dwell = constants["dwell_mL"] / method.flow_mL_min
    n = plate_count(method.flow_mL_min)
    predictions = sorted((retention(method, analyte, void, dwell), analyte, conc)
                         for analyte, conc in zip(ANALYTES, concentrations, strict=True))
    rows, theoretical = [], []
    for ((center, exit_k, region), analyte, conc), peak in zip(predictions, fitted, strict=True):
        local_time = void * (1 + exit_k)
        sigma = hypot(local_time / sqrt(n), EXTRA_SIGMA_MIN)
        excess_variance = peak.sigma_min**2 - EXTRA_SIGMA_MIN**2
        if excess_variance <= 0:
            raise ValueError(f"{method.name}: fitted peak is narrower than extra-column spread")
        n_fit = local_time**2 / excess_variance
        n_no_compression = center**2 / excess_variance
        area = conc * AREA_PER_UM
        theoretical.append(Peak(center, sigma, area))
        rows.append({
            "analyte": analyte.name, "elution_region": region, "concentration_uM": conc,
            "reference_retention_min": center, "quadrature_retention_min": retention_by_quadrature(
                method, analyte, void, dwell),
            "fitted_retention_min": peak.retention_min,
            "retention_error_min": peak.retention_min - center,
            "reference_sigma_min": sigma, "fitted_sigma_min": peak.sigma_min,
            "reference_plates": n, "fitted_plates": n_fit,
            "isocratic_width_formula_plates": n_no_compression,
            "plate_error_relative": n_fit / n - 1,
            "reference_area_mAU_min": area, "fitted_area_mAU_min": peak.area_mAU_min,
            "area_error_relative": peak.area_mAU_min / area - 1,
        })
    predicted_uv = 0.15 + 0.035 * time
    for peak in theoretical:
        center, sigma, area = peak.retention_min, peak.sigma_min, peak.area_mAU_min
        predicted_uv += area * (
            (1 - TAIL_FRACTION) * norm.pdf(time, loc=center, scale=sigma)
            + TAIL_FRACTION * exponnorm.pdf(time, TAIL_MIN / sigma, loc=center, scale=sigma)
        )
    theory_rs = resolution(theoretical)
    fit_rs = resolution(fitted)
    metrics = {
        "closed_vs_quadrature_max_abs_min": max(abs(r["reference_retention_min"]
                                                  - r["quadrature_retention_min"]) for r in rows),
        "retention_max_abs_min": max(abs(r["retention_error_min"]) for r in rows),
        "plate_count_max_relative": max(abs(r["plate_error_relative"]) for r in rows),
        "area_max_relative": max(abs(r["area_error_relative"]) for r in rows),
        "theory_resolution_max_abs": abs(theory_rs - sim_rs),
        "fitted_resolution_max_relative": abs(fit_rs / sim_rs - 1),
        "predicted_trace_rmse_mAU": float(np.sqrt(np.mean((uv - predicted_uv)**2))),
    }
    return ({"method": asdict(method), "seed": seed, "peaks": rows, "metrics": metrics,
             "simulator_resolution": sim_rs, "theory_resolution": theory_rs,
             "fitted_resolution": fit_rs}, (time, uv, fit_uv))


def area_linearity(method, levels=(2.0, 4.0, 8.0, 12.0), replicates=2):
    concentrations, measured = [], {a.name: [] for a in ANALYTES}
    for i, concentration in enumerate(levels):
        for repeat in range(replicates):
            result, _ = evaluate(method, (concentration,) * len(ANALYTES), seed=40 + 3 * i + repeat)
            for row in result["peaks"]:
                measured[row["analyte"]].append(row["fitted_area_mAU_min"])
            concentrations.append(concentration)
    rows = []
    for analyte, areas in measured.items():
        slope, intercept = np.polyfit(concentrations, areas, 1)
        predicted = np.array(concentrations) * slope + intercept
        r_squared = 1 - np.sum((areas - predicted)**2) / np.sum((areas - np.mean(areas))**2)
        rows.append({"analyte": analyte, "slope_mAU_min_per_uM": float(slope),
                     "intercept_mAU_min": float(intercept), "r_squared": float(r_squared),
                     "fitted_area_mAU_min": areas})
    metrics = {
        "area_slope_max_relative": max(
            abs(r["slope_mAU_min_per_uM"] / AREA_PER_UM - 1) for r in rows
        ),
        "area_intercept_max_abs_mAU_min": max(abs(r["intercept_mAU_min"]) for r in rows),
        "area_min_r_squared": min(r["r_squared"] for r in rows),
    }
    return {"concentration_uM": concentrations, "analytes": rows, "metrics": metrics}


def passes(metrics):
    return {k: (v >= TOLERANCES[k] if k == "area_min_r_squared" else v <= TOLERANCES[k])
            for k, v in metrics.items()}


def figures(results, traces, linearity):
    plotstyle.apply()
    plt = plotstyle.plt
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
    for ax, result, (t, uv, fit) in zip(axes, results[:2], traces[:2], strict=True):
        name = result["method"]["name"].capitalize()
        ax.plot(t, uv, color=plotstyle.SIM, label="Simulator UV trace")
        ax.plot(t, fit, color=plotstyle.REF, linestyle="--", label="Peak model fit")
        for row in result["peaks"]:
            center = row["reference_retention_min"]
            ax.axvline(center, color=plotstyle.REF, alpha=0.55, linewidth=0.8)
            ax.text(center + 0.06, ax.get_ylim()[1] * 0.78, row["analyte"], color=plotstyle.REF)
        ax.set(title=f"{name} UV chromatogram and retention predictions", ylabel="UV signal (mAU)")
        ax.legend(loc="upper center" if name == "Isocratic" else "upper right")
    axes[-1].set_xlim(0, 9.1)
    axes[-1].set_xlabel("Time (min)")
    plotstyle.save(fig, HERE / "figures", "hplc_chromatograms")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    concentration = np.array(linearity["concentration_uM"])
    ax = axes[0]
    for i, row in enumerate(linearity["analytes"]):
        residuals = np.array(row["fitted_area_mAU_min"]) - AREA_PER_UM * concentration
        ax.scatter(concentration, residuals,
                   marker=("o", "s", "v")[i], alpha=0.75, color=plotstyle.SIM,
                   label=f"Analyte {row['analyte']}")
    ax.axhline(0, color=plotstyle.REF, linestyle="--", label="Linear response")
    ax.set(title="Fitted area minus linear response", xlabel="Concentration (uM)",
           ylabel="Area difference (mAU min)")
    ax.legend(ncols=2)
    ax = axes[1]
    flow = [r["method"]["flow_mL_min"] for r in results for _ in r["peaks"]]
    observed = [p["fitted_plates"] for r in results for p in r["peaks"]]
    flow_axis = np.linspace(0.55, 1.16, 100)
    ax.plot(flow_axis, plate_count(flow_axis), color=plotstyle.REF, label="van Deemter")
    ax.scatter(flow, observed, color=plotstyle.SIM, label="From fitted widths")
    ax.set(title="Column efficiency and flow", xlabel="Flow (mL/min)", ylabel="Plate count (1)")
    ax.legend()
    plotstyle.save(fig, HERE / "figures", "hplc_plate_count_and_area")


def main():
    runs = [evaluate(method) for method in METHODS]
    results, traces = zip(*runs, strict=True)
    linearity = area_linearity(METHODS[0])
    metrics = {
        key: max(result["metrics"][key] for result in results) for key in results[0]["metrics"]
    }
    metrics.update(linearity["metrics"])
    pass_flags = passes(metrics)
    report = {"disclosure": DISCLOSURE, "versions": {"numpy": np.__version__,
              "scipy": scipy.__version__, "lmfit": lmfit.__version__},
              "analytes": [asdict(a) for a in ANALYTES], "metrics": metrics,
              "column": {"length_m": LENGTH_M, "area_m2": AREA_M2, "porosity": POROSITY,
                         "void_mL": VOID_ML, "van_deemter_A_m": VAN_DEEMTER[0],
                         "van_deemter_B_m2_s": VAN_DEEMTER[1], "van_deemter_C_s": VAN_DEEMTER[2]},
              "uv": {"area_mAU_min_per_uM": AREA_PER_UM, "extra_sigma_min": EXTRA_SIGMA_MIN,
                     "tail_fraction": TAIL_FRACTION, "tail_decay_min": TAIL_MIN},
              "tolerances": TOLERANCES, "pass_flags": pass_flags,
              "passed": all(pass_flags.values()),
              "methods": results, "area_linearity": linearity}
    output = HERE / "results" / "hplc_platetheory.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                      encoding="utf-8")
    figures(results, traces, linearity)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
