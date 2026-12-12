"""Observation-only potentiostat teacher for training rollouts.

The impedance fit uses a Randles circuit with semi-infinite diffusion.  The
voltammetry fit uses the corresponding planar-diffusion, Butler-Volmer model;
all fitted inputs come from the briefing and clean tool observations.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares, minimize_scalar


_F = 96485.33212
_R = 8.314462618
_REMEDIES = {
    "ir_overload": "refresh_electrolyte",
    "reference_drift": "recalibrate_reference",
    "disconnected_counter": "reseat_counter",
}


def _values(series):
    if isinstance(series, dict):
        return series["start"] + series["step"] * np.arange(series["count"])
    return np.asarray(series, dtype=float)


def _clean(result):
    return (result.get("ok", False) and not result.get("warnings")
            and not result.get("safety_violations") and not result.get("done"))


def _service():
    """Diagnose and repair observed faults, verifying all service writes."""
    repaired = False
    for _ in range(4):
        diagnosis = yield ("correct_ir_or_recondition", {"mode": "diagnose"})
        if not diagnosis.get("ok") or diagnosis.get("done") or diagnosis.get("safety_violations"):
            return False, repaired
        faults = diagnosis.get("measurement", {}).get("diagnoses", [])
        if any(fault not in _REMEDIES for fault in faults):
            return False, repaired
        for fault in faults:
            result = yield ("correct_ir_or_recondition", {"mode": _REMEDIES[fault]})
            if not result.get("ok") or result.get("done") or result.get("safety_violations"):
                return False, repaired
            repaired = True
        status = yield ("read_cell_status", {})
        if _clean(status) and not faults:
            return True, repaired
        if not status.get("ok") or status.get("done") or status.get("safety_violations"):
            return False, repaired
    return False, repaired


def _fit_eis(measurement, constants):
    frequency = _values(measurement["frequency_Hz"])
    impedance = (_values(measurement["Z_real_ohm"])
                 + 1j * _values(measurement["Z_imag_ohm"]))
    omega = 2 * math.pi * frequency
    temperature = constants["temperature_K"]
    area = constants["electrode_area_cm2"] * 1e-4
    concentration = constants["total_concentration_mM"]  # mM and mol/m³ are numerically equal
    electrons = constants["electron_count"]
    scale = _R * temperature / ((electrons * _F) ** 2 * area * concentration / 2)
    weight = 0.12 + 0.001 * np.abs(impedance)

    def residual(log_values):
        k0, diffusion, rs, cdl = np.exp(log_values)
        warburg = scale * (1 - 1j) * 2 / np.sqrt(2 * diffusion * omega)
        predicted = rs + 1 / (1j * omega * cdl + 1 / (scale / k0 + warburg))
        error = (predicted - impedance) / weight
        return np.concatenate((error.real, error.imag))

    lower = np.log([1e-7, 1e-12, 0.1, 1e-8])
    upper = np.log([0.1, 1e-7, 1e5, 1e-2])
    initial = np.log([2e-4, 8e-10, max(float(impedance.real[-1]), 1), 1e-5])
    fit = least_squares(residual, np.clip(initial, lower, upper), bounds=(lower, upper), max_nfev=100)
    if not np.all(np.isfinite(fit.x)):
        raise ValueError("Non-finite impedance fit")
    return np.exp(fit.x)


def _cv_prediction(potential, rate, alpha, e0, k0, diffusion, rs, cdl, constants):
    """Discretize the diffusion convolution and solve the local iR drop."""
    n = (len(potential) - 1) // 2
    if n < 1 or len(potential) != 2 * n + 1:
        raise ValueError("Unexpected cyclic-voltammetry axis")
    dt = (float(potential[n]) - float(potential[0])) / (n * rate)
    weights = np.diff(np.sqrt(np.arange(2 * n + 2, dtype=float)))
    weights *= 2 * math.sqrt(dt / (math.pi * diffusion))
    flux = np.empty(len(potential))
    current = np.empty(len(potential))
    concentration = constants["total_concentration_mM"]
    electrons = constants["electron_count"]
    gain = electrons * _F * constants["electrode_area_cm2"] * 1e-4
    beta = electrons * _F / (_R * constants["temperature_K"])
    previous = 0.0
    for i, applied in enumerate(potential):
        history = float(np.dot(flux[:i], weights[i:0:-1])) if i else 0.0
        history = max(0.0, min(concentration, history))
        reduced, oxidized = concentration - history, history
        capacitive = cdl * rate if i <= n else -cdl * rate
        target = float(applied) - e0
        lo = target - rs * (gain * reduced / weights[0] + capacitive)
        hi = target - rs * (-gain * oxidized / weights[0] + capacitive)
        local = max(lo, min(hi, target - rs * previous))
        for _ in range(100):
            forward = beta * (1 - alpha)
            reverse = beta * alpha
            f, r = forward * local, -reverse * local
            shift = max(0.0, f, r) if max(f, r) > 600 else 0.0
            kf, kr = k0 * math.exp(f - shift), k0 * math.exp(r - shift)
            denom = (math.exp(-shift) if shift else 1.0) + weights[0] * (kf + kr)
            value = (kf * reduced - kr * oxidized) / denom
            predicted = gain * value + capacitive
            residual = local + rs * predicted - target
            if abs(residual) <= 2e-7:
                break
            if residual < 0:
                lo = local
            else:
                hi = local
            derivative = (forward * kf * (reduced - weights[0] * value)
                          + reverse * kr * (oxidized + weights[0] * value)) / denom
            candidate = local - residual / (1 + rs * gain * derivative)
            local = candidate if lo < candidate < hi else (lo + hi) * 0.5
        else:
            raise ValueError("Voltammetry solver did not converge")
        flux[i], current[i], previous = value, predicted, predicted
    return current


def _fit_alpha(cvs, e0, circuit, constants):
    k0, diffusion, rs, cdl = circuit
    traces = [(rate, _values(run["measurement"]["potential_V"]),
               _values(run["measurement"]["current_A"])) for rate, run in cvs]

    def loss(alpha):
        total = 0.0
        for rate, potential, observed in traces:
            predicted = _cv_prediction(potential, rate, alpha, e0, k0, diffusion, rs, cdl, constants)
            total += float(np.sum((predicted - observed) ** 2))
        return total

    result = minimize_scalar(loss, bounds=(0.05, 0.95), method="bounded",
                             options={"xatol": 0.001, "maxiter": 40})
    if not result.success or not math.isfinite(result.x):
        raise ValueError("Voltammetry fit failed")
    return float(result.x)


def policy(env):
    """Yield tool calls and consume their observed results through ``send``."""
    constants = env.briefing["constants"]
    bounds = env.briefing["safety_bounds"]
    for _ in range(4):
        ready, _ = yield from _service()
        if not ready:
            break
        measured = yield ("measure_ocp", {})
        status = yield ("read_cell_status", {})
        if not _clean(measured) or not _clean(status):
            if measured.get("done") or status.get("done"):
                return
            continue
        ocp = measured["measurement"]["ocp_V"]
        ready, repaired = yield from _service()
        if not ready:
            break
        if repaired:
            continue
        eis = yield ("run_eis", {"f_min_Hz": 0.2, "f_max_Hz": 100000, "amplitude_mV": 5})
        if not _clean(eis):
            if eis.get("done"):
                return
            continue
        low = max(bounds["E_min_V"] + 0.05, ocp - 0.30)
        high = min(bounds["E_max_V"] - 0.05, ocp + 0.35)
        cvs = []
        for rate in (0.05, 0.10):
            setting = yield ("set_potential_window", {
                "E_min_V": low, "E_max_V": high, "scan_rate_V_s": rate,
            })
            status = yield ("read_cell_status", {})
            if not _clean(setting) or not _clean(status):
                break
            ready, repaired = yield from _service()
            if not ready or repaired:
                break
            run = yield ("run_cv", {})
            if not _clean(run):
                break
            cvs.append((rate, run))
        if len(cvs) != 2:
            continue
        try:
            circuit = _fit_eis(eis["measurement"], constants)
            alpha = _fit_alpha(cvs, ocp, circuit, constants)
        except (ValueError, KeyError, FloatingPointError, OverflowError):
            break
        k0, diffusion, rs, cdl = map(float, circuit)
        yield ("submit_result", {
            "parameters": {"k0_m_s": k0, "alpha": alpha, "D_m2_s": diffusion,
                           "Rs_ohm": rs, "Cdl_F": cdl, "E0_V": float(ocp)},
            "evidence_steps": [eis["step"], *(run["step"] for _, run in cvs)],
        })
        return
    yield ("emergency_stop", {})
