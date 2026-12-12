"""Cyclic voltammetry of the potentiostat simulator against electrochemical theory.

The simulator is driven only through its public tool calls (`execute_tool`); its hidden cell
parameters are read through `get_state_snapshot(include_hidden=True)`. Three comparisons:

1. Randles-Sevcik peak current and the Nicholson peak-separation working curve.
2. An independent finite-difference solution of semi-infinite planar diffusion with
   Butler-Volmer kinetics, double-layer charging and ohmic drop. It is written here in numpy and
   scipy on an exponentially expanding grid and shares nothing with the simulator code. No
   third-party voltammetry package was available offline.
3. The shift of the peak separation caused by uncompensated resistance.

Shared theory family: the simulator and the reference solve the same model, so agreement tests
implementation faithfulness, not experimental truth.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from math import exp, pi, sqrt
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.sparse import csc_array
from scipy.sparse.linalg import splu

from connectors.validation import plotstyle

from lab_os.envs.registry import make_instrument  # isort: skip

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
HERE = Path(__file__).resolve().parent
FARADAY = 96485.33212
GAS = 8.314462618
HALF_SWEEP = 90
SUBSTEPS = 16
SIM_REACH = 3
RATES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
SCALING_RATE = 0.01
# Nicholson (1965) working curve for alpha = 0.5, n = 1, 25 C: psi -> n * dEp / mV.
NICHOLSON = ((0.1, 212.0), (0.25, 141.0), (0.35, 121.0), (0.5, 105.0), (0.75, 92.0), (1.0, 84.0),
             (2.0, 72.0), (3.0, 68.0), (4.0, 66.0), (5.0, 65.0), (6.0, 64.0), (7.0, 63.0),
             (20.0, 61.0))
TOLERANCES = {
    "randles_sevcik_ratio_pct": 4.0,
    "scan_rate_exponent_abs": 0.03,
    "exponent_vs_reference_abs": 0.01,
    "diffusion_exponent_abs": 0.04,
    "reference_rmse_pct_of_peak": 1.5,
    "aligned_rmse_pct_of_peak": 1.0,
    "reference_peak_current_pct": 2.0,
    "reference_peak_potential_mV": 3.0,
    "nicholson_dEp_mV": 4.0,
    "nicholson_reference_mV": 6.0,
    "ratio_ipc_ipa_abs": 0.04,
    "e_half_mV": 4.0,
    "ir_shift_mV": 1.5,
    "ir_shift_vs_reference_mV": 3.0,
    "ir_reference_vs_analytic_pct": 30.0,
    "reversible_separation_mV": 3.0,
    "reference_self_convergence_pct": 0.5,
}


@dataclass(frozen=True)
class Cell:
    """Hidden cell parameters plus the constants quoted in the briefing."""

    k0: float
    alpha: float
    diffusion: float
    rs: float
    cdl: float
    e0: float
    area: float = 0.25e-4
    conc: float = 1.0
    temperature: float = 298.15

    @property
    def beta(self) -> float:
        return FARADAY / (GAS * self.temperature)


@dataclass
class Voltammogram:
    seed: int
    rate: float
    comp: float
    cell: Cell
    potential: np.ndarray
    current: np.ndarray

    @property
    def cap(self) -> np.ndarray:
        """Double-layer charging current, positive on the forward half sweep."""
        sign = np.where(np.arange(self.current.size) <= HALF_SWEEP, 1.0, -1.0)
        return sign * self.cell.cdl * self.rate

    @property
    def faradaic(self) -> np.ndarray:
        return self.current - self.cap


def cell_from_snapshot(hidden: dict, briefing: dict) -> Cell:
    constants = briefing["constants"]
    return Cell(k0=hidden["k0_m_s"], alpha=hidden["alpha"], diffusion=hidden["D_m2_s"],
                rs=hidden["Rs_ohm"], cdl=hidden["Cdl_F"], e0=hidden["E0_V"],
                area=constants["electrode_area_cm2"] * 1e-4,
                conc=constants["total_concentration_mM"], temperature=constants["temperature_K"])


def hidden_cell(seed: int) -> Cell:
    inst = make_instrument("potentiostat")
    briefing = inst.reset(seed, "easy", [])
    return cell_from_snapshot(inst.get_state_snapshot(include_hidden=True)["hidden"], briefing)


def acquire(seed: int, rate: float, comp: float = 0.0, half_width: float = 0.25) -> Voltammogram:
    """Run the public sequence: OCP, broad EIS, optional compensation, window, read-back, CV."""
    inst = make_instrument("potentiostat")
    briefing = inst.reset(seed, "easy", [])
    cell = cell_from_snapshot(inst.get_state_snapshot(include_hidden=True)["hidden"], briefing)

    def run(name, **arguments):
        result = inst.execute_tool(name, arguments)
        if not result.ok:
            raise RuntimeError(f"{name} refused: {result.error}")
        return result

    ocp = run("measure_ocp").measurement["ocp_V"]
    run("read_cell_status")
    run("run_eis")
    if comp:
        run("correct_ir_or_recondition", mode="compensate_ir", compensation_fraction=comp)
    run("set_potential_window", E_min_V=ocp - half_width, E_max_V=ocp + half_width,
        scan_rate_V_s=rate)
    run("read_cell_status")
    data = run("run_cv").measurement
    return Voltammogram(seed, rate, comp, cell, np.array(data["potential_V"]),
                        np.array(data["current_A"]))


def _expanding_grid(initial: float, ratio: float, length: float) -> np.ndarray:
    nodes = [0.0]
    step = initial
    while nodes[-1] < length:
        nodes.append(nodes[-1] + step)
        step *= ratio
    return np.array(nodes)


def reference_cv(cell: Cell, low: float, high: float, rate: float, comp: float = 0.0,
                 substeps: int = SUBSTEPS, grid_ratio: float = 1.05, initial_cell: float = 0.05,
                 half_sweep: int = HALF_SWEEP):
    """Independent finite-difference CV: implicit Euler in time, expanding grid in space.

    One species is solved (the other follows from conservation, equal diffusion coefficients).
    The surface flux solves the Butler-Volmer condition with ohmic drop and a charging current
    by root finding at each step. Returns applied potential, total current and faradaic flux
    current on a grid `substeps` times finer than the simulator sampling.
    """
    steps = half_sweep * substeps
    dt = (high - low) / (steps * rate)
    diffusion = cell.diffusion
    x = _expanding_grid(initial_cell * sqrt(diffusion * dt), grid_ratio,
                        6.0 * sqrt(diffusion * 2 * steps * dt))
    n = x.size
    spacing = np.diff(x)
    lower = np.zeros(n)
    main = np.ones(n)
    upper = np.zeros(n)
    coef = 2 * dt * diffusion / (spacing[1:] + spacing[:-1])
    lower[1:n - 1] = -coef / spacing[:-1]
    upper[1:n - 1] = -coef / spacing[1:]
    main[1:n - 1] = 1 + coef / spacing[:-1] + coef / spacing[1:]
    surface = 2 * dt * diffusion / spacing[0] ** 2
    main[0], upper[0] = 1 + surface, -surface
    matrix = csc_array((np.concatenate((main, upper[:-1], lower[1:])),
                        (np.concatenate((np.arange(n), np.arange(n - 1), np.arange(1, n))),
                         np.concatenate((np.arange(n), np.arange(1, n), np.arange(n - 1))))),
                       shape=(n, n))
    solver = splu(matrix)
    unit = np.zeros(n)
    unit[0] = 2 * dt / spacing[0]
    response = solver.solve(unit)
    gain = FARADAY * cell.area
    resistance = cell.rs * (1 - comp)
    beta = cell.beta
    total = 2 * steps
    potential = np.concatenate((np.linspace(low, high, steps + 1),
                                np.linspace(high, low, steps + 1)[1:]))
    cap_current = cell.cdl * rate
    oxidized = np.zeros(n)
    current = np.zeros(total + 1)
    current[0] = cap_current
    faradaic = np.zeros(total + 1)
    conc = cell.conc
    for k in range(1, total + 1):
        previous = solver.solve(oxidized)
        capacitive = cap_current if k <= steps else -cap_current
        overpotential = potential[k] - cell.e0

        def residual(flux):
            surface_conc = previous[0] + flux * response[0]
            eta = overpotential - resistance * (gain * flux + capacitive)
            forward = cell.k0 * exp(beta * (1 - cell.alpha) * eta)
            backward = cell.k0 * exp(-beta * cell.alpha * eta)
            return flux - (forward * (conc - surface_conc) - backward * surface_conc)

        low_flux = -previous[0] / response[0]
        high_flux = (conc - previous[0]) / response[0]
        flux = brentq(residual, low_flux, high_flux, xtol=1e-18, rtol=1e-13)
        oxidized = previous + flux * response
        faradaic[k] = gain * flux
        current[k] = faradaic[k] + capacitive
    return potential, current, faradaic


def parabolic_peak(x: np.ndarray, y: np.ndarray, index: int, reach: int) -> tuple[float, float]:
    """Vertex of a parabola fitted to the samples within `reach` points of `index`."""
    window = slice(index - reach, index + reach + 1)
    a, b, c = np.polyfit(x[window], y[window], 2)
    vertex = -b / (2 * a)
    return float(vertex), float(c + b * vertex + a * vertex**2)


def peak_summary(potential: np.ndarray, faradaic: np.ndarray, half: int, reach: int) -> dict:
    """Peak potentials and currents, Nicholson's i_pc/i_pa ratio and the midpoint."""
    ka = int(np.argmax(faradaic[:half + 1]))
    epa, ipa = parabolic_peak(potential, faradaic, ka, reach)
    kc = half + int(np.argmin(faradaic[half:]))
    epc, ipc = parabolic_peak(potential, faradaic, kc, reach)
    ratio = abs(ipc) / ipa + 0.485 * faradaic[half] / ipa + 0.086
    return {"Epa_V": epa, "ipa_A": ipa, "Epc_V": epc, "ipc_A": ipc,
            "dEp_mV": (epa - epc) * 1e3, "E_half_V": 0.5 * (epa + epc),
            "ipc_over_ipa": float(ratio)}


def randles_sevcik(cell: Cell, rate: float, n: int = 1) -> float:
    """Reversible peak current, A: 0.4463 n F A C sqrt(n F v D / R T)."""
    return (0.4463 * n * FARADAY * cell.area * cell.conc
            * sqrt(n * cell.beta * rate * cell.diffusion))


def nicholson_psi(cell: Cell, rate: float) -> float:
    """Kinetic parameter psi = k0 / sqrt(pi D F v / R T) for equal diffusion coefficients."""
    return cell.k0 / sqrt(pi * cell.diffusion * cell.beta * rate)


def nicholson_dep_mv(psi: float) -> float:
    """Working-curve peak separation, log-log interpolation of the tabulated points."""
    table = np.array(NICHOLSON)
    return float(np.exp(np.interp(np.log(psi), np.log(table[:, 0]), np.log(table[:, 1]))))


def ir_corrected_dep(peaks: dict, resistance: float, cap: float) -> float:
    """Remove the estimated series drop evaluated at the two peak currents."""
    return peaks["dEp_mV"] - (peaks["ipa_A"] - peaks["ipc_A"] + 2 * cap) * resistance * 1e3


def compare_run(run: Voltammogram, substeps: int = SUBSTEPS) -> tuple[dict, tuple]:
    """Compare against the reference on the same waveform.

    Half-sample alignment is a timing diagnostic, not a substitute for raw agreement.
    """
    low, high = float(run.potential[0]), float(run.potential[HALF_SWEEP])
    potential, current, faradaic = reference_cv(run.cell, low, high, run.rate, run.comp,
                                                substeps)
    peak_ref = float(np.max(np.abs(faradaic)))
    error = run.current - current[::substeps]
    lag = substeps // 2
    aligned = run.current[1:] - current[substeps - lag::substeps][:2 * HALF_SWEEP]
    sim = peak_summary(run.potential, run.faradaic, HALF_SWEEP, SIM_REACH)
    ref = peak_summary(potential, faradaic, HALF_SWEEP * substeps, SIM_REACH * substeps)
    cell = run.cell
    resistance = cell.rs * (1 - run.comp)
    rs_current = randles_sevcik(cell, run.rate)
    psi = nicholson_psi(cell, run.rate)
    row = {
        "seed": run.seed, "rate_V_s": run.rate, "comp": run.comp, "psi": psi,
        "k0_m_s": cell.k0, "alpha": cell.alpha, "D_m2_s": cell.diffusion, "Rs_ohm": cell.rs,
        "Cdl_F": cell.cdl,
        "step_mV": 1e3 * (high - low) / HALF_SWEEP,
        "rmse_pct_of_peak": float(100 * np.sqrt(np.mean(error**2)) / peak_ref),
        "rmse_half_step_aligned_pct": float(100 * np.sqrt(np.mean(aligned**2)) / peak_ref),
        "max_abs_pct_of_peak": float(100 * np.max(np.abs(error)) / peak_ref),
        "ipa_over_randles_sevcik_sim": sim["ipa_A"] / rs_current,
        "ipa_over_randles_sevcik_ref": ref["ipa_A"] / rs_current,
        "ipa_error_vs_ref_pct": 100 * (sim["ipa_A"] / ref["ipa_A"] - 1),
        "ipc_error_vs_ref_pct": 100 * (sim["ipc_A"] / ref["ipc_A"] - 1),
        "Epa_error_vs_ref_mV": 1e3 * (sim["Epa_V"] - ref["Epa_V"]),
        "Epc_error_vs_ref_mV": 1e3 * (sim["Epc_V"] - ref["Epc_V"]),
        "dEp_sim_mV": sim["dEp_mV"], "dEp_ref_mV": ref["dEp_mV"],
        "dEp_sim_iR_corrected_mV": ir_corrected_dep(sim, resistance, cell.cdl * run.rate),
        "dEp_ref_iR_corrected_mV": ir_corrected_dep(ref, resistance, cell.cdl * run.rate),
        "dEp_nicholson_mV": nicholson_dep_mv(psi),
        "ipc_over_ipa_sim": sim["ipc_over_ipa"], "ipc_over_ipa_ref": ref["ipc_over_ipa"],
        "E_half_sim_minus_E0_mV": 1e3 * (sim["E_half_V"] - cell.e0),
        "E_half_ref_minus_E0_mV": 1e3 * (ref["E_half_V"] - cell.e0),
        "sim_peaks": sim, "ref_peaks": ref,
    }
    return row, (potential, current, faradaic)


def reference_convergence(cell: Cell, low: float, high: float, rate: float, comp: float = 0.0,
                          substeps: int = SUBSTEPS) -> float:
    """Percent change of the reference peak when time steps halve and the grid is refined."""
    coarse = reference_cv(cell, low, high, rate, comp, substeps)[2]
    fine = reference_cv(cell, low, high, rate, comp, 2 * substeps, grid_ratio=1.025,
                        initial_cell=0.025)[2]
    return float(100 * abs(np.max(coarse) - np.max(fine)) / np.max(fine))


def _spread(items: list, count: int) -> list:
    picks = np.linspace(0, len(items) - 1, min(count, len(items))).astype(int)
    return [items[i] for i in picks]


def choose_cells(search: int = 300) -> dict:
    """Pick scenario cells from hidden parameters over seeds 1 through `search`."""
    cells = {seed: hidden_cell(seed) for seed in range(1, search + 1)}
    ids = list(cells)
    reversible = max(ids, key=lambda s: cells[s].k0 / sqrt(cells[s].diffusion))
    fast = sorted((s for s in ids if nicholson_psi(cells[s], SCALING_RATE) >= 15),
                  key=lambda s: cells[s].diffusion)
    central = sorted((s for s in ids if abs(cells[s].alpha - 0.5) < 0.04),
                     key=lambda s: cells[s].k0)
    resistive = sorted(ids, key=lambda s: -cells[s].rs)[:3]
    slow = min(central, key=lambda s: cells[s].k0)
    return {"cells": cells, "reversible": reversible, "fast": fast, "central": central,
            "resistive": resistive, "slow": slow}


def _row(seed: int, rate: float, comp: float, half_width: float, substeps: int) -> dict:
    return compare_run(acquire(seed, rate, comp, half_width), substeps)[0]


def _width(cell: Cell) -> float:
    return 0.30 if cell.k0 < 1e-4 else 0.25


def run_scenarios(reduced: bool = False) -> dict:
    """Every scenario row; `reduced` keeps a representative subset for the fast test."""
    pick = choose_cells()
    cells = pick["cells"]
    substeps = SUBSTEPS
    rates = RATES[::2] if reduced else RATES
    scan = [_row(pick["reversible"], rate, 0.85, 0.25, substeps) for rate in rates]
    scaling = [_row(s, SCALING_RATE, 0.85, 0.25, substeps)
               for s in _spread(pick["fast"], 4 if reduced else 8)]
    nicholson = [_row(s, rate, 0.85, _width(cells[s]), substeps)
                 for s in _spread(pick["central"], 4 if reduced else 8)
                 for rate in ((0.01, 0.2) if reduced else (0.01, 0.05, 0.2, 1.0))]
    resistance = []
    for s in pick["resistive"][:2 if reduced else 3]:
        for rate in ((0.5,) if reduced else (0.1, 0.5, 1.0)):
            raw = _row(s, rate, 0.0, 0.25, substeps)
            held = _row(s, rate, 0.85, 0.25, substeps)
            resistance.append({"raw": raw, "compensated": held})
    return {"pick": pick, "scan": scan, "scaling": scaling, "nicholson": nicholson,
            "resistance": resistance}


def log_slope(x: list[float], y: list[float]) -> float:
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def ir_shift(pair: dict) -> dict:
    """Peak-separation growth caused by the uncompensated resistance, simulator vs analytic."""
    raw, held = pair["raw"], pair["compensated"]
    removed = raw["Rs_ohm"] * (held["comp"] - raw["comp"])
    cap = raw["Cdl_F"] * raw["rate_V_s"]

    def estimate(key: str) -> float:
        peaks = (raw[key], held[key])
        current_sum = sum(p["ipa_A"] - p["ipc_A"] for p in peaks) / 2 + 2 * cap
        return 1e3 * removed * current_sum

    return {"seed": raw["seed"], "rate_V_s": raw["rate_V_s"], "Rs_ohm": raw["Rs_ohm"],
            "step_mV": raw["step_mV"],
            "shift_sim_mV": raw["dEp_sim_mV"] - held["dEp_sim_mV"],
            "shift_ref_mV": raw["dEp_ref_mV"] - held["dEp_ref_mV"],
            "shift_analytic_mV": estimate("sim_peaks"),
            "shift_analytic_ref_mV": estimate("ref_peaks")}


def _check(name: str, value: float, tolerance: float, note: str, count: int) -> dict:
    return {"name": name, "value": float(value), "tolerance": tolerance,
            "pass": bool(value <= tolerance), "cases": count, "note": note}


def evaluate(scen: dict) -> tuple[list[dict], dict]:
    """Metrics and pass flags from scenario rows."""
    cells = scen["pick"]["cells"]
    scan, scaling, nich = scen["scan"], scen["scaling"], scen["nicholson"]
    pool = scan + scaling + nich
    reversible = [r for r in pool if r["psi"] >= 5]
    in_range = [r for r in scan if r["psi"] >= 5]
    rates = [r["rate_V_s"] for r in in_range]
    exp_sim = log_slope(rates, [r["sim_peaks"]["ipa_A"] for r in in_range])
    exp_ref = log_slope(rates, [r["ref_peaks"]["ipa_A"] for r in in_range])
    d_sim = log_slope([r["D_m2_s"] for r in scaling], [r["sim_peaks"]["ipa_A"] for r in scaling])
    d_ref = log_slope([r["D_m2_s"] for r in scaling], [r["ref_peaks"]["ipa_A"] for r in scaling])
    everything = pool + [r[k] for r in scen["resistance"] for k in ("raw", "compensated")]
    quasi = [r for r in nich if r["psi"] >= 1 and abs(r["alpha"] - 0.5) < 0.04]
    shifts = [ir_shift(p) for p in scen["resistance"]]
    convergence_cells = [(cells[scen["pick"]["reversible"]], 0.05),
                         (cells[scen["pick"]["slow"]], 0.5)]
    convergence = max(reference_convergence(c, c.e0 - _width(c), c.e0 + _width(c), rate, 0.85)
                      for c, rate in convergence_cells)
    slowest_scan = scan[0]
    reversible_separation = 1e3 * 2.218 / cells[slowest_scan["seed"]].beta
    checks = [
        _check("randles_sevcik_peak_current_pct",
               max(abs(r["ipa_over_randles_sevcik_sim"] - 1) for r in reversible) * 100,
               TOLERANCES["randles_sevcik_ratio_pct"],
               "max |i_pa(sim)/i_RS - 1| over cells with psi >= 5", len(reversible)),
        _check("scan_rate_exponent_error", abs(exp_sim - 0.5),
               TOLERANCES["scan_rate_exponent_abs"],
               "|d ln i_pa / d ln v - 0.5| for the most reversible cell, psi >= 5", len(in_range)),
        _check("scan_rate_exponent_vs_reference", abs(exp_sim - exp_ref),
               TOLERANCES["exponent_vs_reference_abs"],
               "same exponent, simulator minus finite-difference reference", len(in_range)),
        _check("diffusion_exponent_error", abs(d_sim - 0.5), TOLERANCES["diffusion_exponent_abs"],
               "|d ln i_pa / d ln D - 0.5| across cells at fixed rate", len(scaling)),
        _check("voltammogram_rmse_pct_of_peak", max(r["rmse_pct_of_peak"] for r in everything),
               TOLERANCES["reference_rmse_pct_of_peak"],
               "worst whole-curve RMSE against the reference, percent of reference peak",
               len(everything)),
        _check("voltammogram_rmse_half_step_aligned_pct",
               max(r["rmse_half_step_aligned_pct"] for r in everything),
               TOLERANCES["aligned_rmse_pct_of_peak"],
               "same, with the reference read half a sampling interval earlier", len(everything)),
        _check("peak_current_vs_reference_pct",
               max(max(abs(r["ipa_error_vs_ref_pct"]), abs(r["ipc_error_vs_ref_pct"]))
                   for r in everything), TOLERANCES["reference_peak_current_pct"],
               "worst anodic or cathodic peak current error", len(everything)),
        _check("peak_potential_vs_reference_mV",
               max(max(abs(r["Epa_error_vs_ref_mV"]), abs(r["Epc_error_vs_ref_mV"]))
                   - 0.5 * r["step_mV"] for r in everything),
               TOLERANCES["reference_peak_potential_mV"],
               "worst peak-potential error beyond half a sampling step", len(everything)),
        _check("nicholson_dEp_simulator_mV",
               max(abs(r["dEp_sim_iR_corrected_mV"] - r["dEp_nicholson_mV"]) - r["step_mV"]
                   for r in nich), TOLERANCES["nicholson_dEp_mV"],
               "worst |dEp(sim) - working curve| beyond one sampling step", len(nich)),
        _check("nicholson_dEp_reference_mV",
               max(abs(r["dEp_ref_iR_corrected_mV"] - r["dEp_nicholson_mV"]) for r in nich),
               TOLERANCES["nicholson_reference_mV"],
               "worst |dEp(reference) - working curve|, tests the reference itself", len(nich)),
        _check("ipc_over_ipa_error",
               max(abs(r["ipc_over_ipa_sim"] - 1) for r in quasi),
               TOLERANCES["ratio_ipc_ipa_abs"], "|i_pc/i_pa - 1|, alpha near 0.5, psi >= 1",
               len(quasi)),
        _check("e_half_vs_E0_mV",
               max(abs(r["E_half_sim_minus_E0_mV"]) for r in nich if r["psi"] >= 5),
               TOLERANCES["e_half_mV"], "|(Epa+Epc)/2 - E0|, psi >= 5",
               len([r for r in nich if r["psi"] >= 5])),
        _check("reversible_dEp_mV",
               max(0.0, abs(slowest_scan["dEp_sim_iR_corrected_mV"] - reversible_separation)
                   - slowest_scan["step_mV"]),
               TOLERANCES["reversible_separation_mV"],
               "departure from the reversible limit beyond one sampling step, highest psi", 1),
        _check("ir_shift_vs_analytic_mV",
               max(0.0, max(abs(s["shift_sim_mV"] - s["shift_analytic_mV"]) - s["step_mV"]
                            for s in shifts)), TOLERANCES["ir_shift_mV"],
               "worst iR shift error beyond one sampling step, using total peak currents",
               len(shifts)),
        _check("ir_shift_vs_reference_mV",
               max(abs(s["shift_sim_mV"] - s["shift_ref_mV"]) for s in shifts),
               TOLERANCES["ir_shift_vs_reference_mV"],
               "worst simulator minus finite-difference iR shift", len(shifts)),
        _check("ir_reference_vs_analytic_pct",
               max(100 * abs(s["shift_ref_mV"] - s["shift_analytic_ref_mV"]) / s["shift_ref_mV"]
                   for s in shifts), TOLERANCES["ir_reference_vs_analytic_pct"],
               "worst relative error of the approximate ohmic estimate vs the reference",
               len(shifts)),
        _check("reference_self_convergence_pct", convergence,
               TOLERANCES["reference_self_convergence_pct"],
               "reference peak change when time step halves and grid is refined", 2),
    ]
    summary = {
        "scan_rate_exponent_sim": exp_sim, "scan_rate_exponent_ref": exp_ref,
        "diffusion_exponent_sim": d_sim, "diffusion_exponent_ref": d_ref,
        "median_rmse_pct_of_peak": float(np.median([r["rmse_pct_of_peak"] for r in everything])),
        "median_rmse_half_step_aligned_pct": float(np.median(
            [r["rmse_half_step_aligned_pct"] for r in everything])),
        "mean_dEp_sim_minus_ref_in_steps": float(np.mean(
            [(r["dEp_sim_mV"] - r["dEp_ref_mV"]) / r["step_mV"] for r in everything])),
        "mean_ipa_error_vs_ref_pct": float(np.mean(
            [r["ipa_error_vs_ref_pct"] for r in everything])),
        "reversible_limit_mV": reversible_separation,
        "slowest_scan_corrected_dEp_mV": slowest_scan["dEp_sim_iR_corrected_mV"],
        "max_ir_shift_analytic_error_mV": max(
            abs(s["shift_sim_mV"] - s["shift_analytic_mV"]) for s in shifts),
        "ir_shifts": shifts,
    }
    return checks, summary


def plot_results(scen: dict, summary: dict) -> None:
    """Render the reference comparisons and compensation experiment."""
    plt = plotstyle.plt
    sim, ref, grey = plotstyle.SIM, plotstyle.REF, plotstyle.GREY
    figures = HERE / "figures"
    plotstyle.apply()
    plt.rcParams["figure.constrained_layout.h_pad"] = 0.21

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 5.6),
                             gridspec_kw={"height_ratios": (3, 1)}, layout="constrained")
    for col, rate in enumerate((0.02, 0.2, 1.0)):
        run = acquire(scen["pick"]["reversible"], rate, 0.85)
        _, (potential, current, _) = compare_run(run)
        top, bottom = axes[:, col]
        top.plot(potential, 1e6 * current, color=ref, label="Finite difference")
        top.plot(run.potential, 1e6 * run.current, ".", ms=2.3, color=sim, label="Simulator")
        top.set_title(f"{rate:g} V/s")
        time = np.linspace(0, 2 * np.ptp(potential) / rate, run.current.size)
        bottom.axhline(0, color=grey, lw=0.8)
        bottom.plot(time, 1e6 * (run.current - current[::SUBSTEPS]), color=sim)
        bottom.set_xlabel("Sweep time (s)")
        top.set_xlabel("Applied potential (V)")
    axes[0, 0].set_ylabel("Current (µA)")
    axes[1, 0].set_ylabel("Residual (µA)")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Cyclic voltammograms and unaligned residuals")
    plotstyle.save(fig, figures, "cv_overlay")

    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    rows = scen["scan"]
    xs = [sqrt(row["rate_V_s"]) for row in rows]
    ip = [row["sim_peaks"]["ipa_A"] * 1e6 for row in rows]
    rs = [value / row["ipa_over_randles_sevcik_sim"] for value, row in zip(ip, rows, strict=True)]
    ax.plot(xs, rs, color=ref, label="Reversible Randles-Sevcik limit")
    ax.scatter(xs, ip, color=sim, label="Simulator", zorder=3)
    ax.set(xlabel="Square root of scan rate (√(V/s))", ylabel="Anodic peak current (µA)",
           title="Peak current across scan rates")
    ax.legend()
    plotstyle.save(fig, figures, "cv_randles_sevcik")

    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    rows = scen["nicholson"]
    xs = [row["psi"] for row in rows]
    psi = np.geomspace(min(xs), max(xs), 150)
    ax.plot(psi, [nicholson_dep_mv(x) for x in psi], color=grey, label="Nicholson working curve")
    ax.scatter(xs, [row["dEp_ref_iR_corrected_mV"] for row in rows], color=ref,
               marker="x", label="Finite difference")
    ax.scatter(xs, [row["dEp_sim_iR_corrected_mV"] for row in rows], color=sim,
               s=15, label="Simulator")
    ax.axhline(57, color=grey, ls=":", label="Reversible limit (57 mV)")
    ax.set(xscale="log", xlabel="Kinetic parameter ψ (dimensionless)",
           ylabel="Corrected peak separation (mV)", title="Peak separation across cell kinetics")
    ax.legend()
    plotstyle.save(fig, figures, "cv_nicholson")

    fig, ax = plt.subplots(figsize=(5.7, 3.8), layout="constrained")
    shifts = summary["ir_shifts"]
    xs = [row["shift_analytic_mV"] for row in shifts]
    ax.plot([0, max(xs)], [0, max(xs)], color=grey, ls=":", label="Agreement line")
    ax.scatter(xs, [row["shift_sim_mV"] for row in shifts], color=sim, label="Simulator")
    ax.scatter([row["shift_analytic_ref_mV"] for row in shifts],
               [row["shift_ref_mV"] for row in shifts], color=ref, marker="x",
               label="Finite difference")
    ax.set(xlabel="Ohmic estimate of separation shift (mV)",
           ylabel="Computed separation shift (mV)", title="Effect of removing compensation")
    ax.legend()
    plotstyle.save(fig, figures, "cv_ir_shift")


def main() -> int:
    scen = run_scenarios()
    checks, summary = evaluate(scen)
    path = HERE / "results" / "cv_randles_sevcik.json"
    path.parent.mkdir(exist_ok=True)
    report = {
        "disclosure": DISCLOSURE,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "matplotlib": version("matplotlib")},
        "reference_substeps": SUBSTEPS,
        "checks": checks, "summary": summary,
        "scenarios": {key: scen[key] for key in ("scan", "scaling", "nicholson", "resistance")},
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_results(scen, summary)
    for check in checks:
        status = "PASS" if check["pass"] else "FAIL"
        print(f"{status} {check['name']}: {check['value']:.4g} (limit {check['tolerance']:g})")
    return int(not all(check["pass"] for check in checks))


if __name__ == "__main__":
    raise SystemExit(main())
