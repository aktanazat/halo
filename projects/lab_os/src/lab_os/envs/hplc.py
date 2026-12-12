"""Reversed-phase HPLC with travelling-gradient retention and a UV detector."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, pi, sin, sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import exprel, log_ndtr

from lab_os.protocol import InstrumentDomain

from .registry import Instrument, _Rejected, choice, estimates, number, tool

_LENGTH = 0.15
_AREA = pi * (0.003 / 2) ** 2
_V0 = 0.65 * _AREA * _LENGTH * 1e6
_DWELL_ML = 0.17
_PRESSURE_LIMIT = 400.0
_RULE = "hplc_salt_precipitation_or_overpressure"
_SIGNALS = {
    "pump_air_bubble": "Pump pressure is pulsating; check for trapped air.",
    "clogged_frit": "Pressure is elevated across the inlet frit.",
    "baseline_drift": "UV baseline slope is outside its normal range.",
    "missing_vial": "The autosampler did not aspirate sample; discard the blank.",
    "unequilibrated_column": "Column inlet composition has not settled.",
}
_BOUNDS = {"k_w": (0.01, 1e6), "S": (0.1, 100), "concentration_uM": (0.01, 1e5)}


@dataclass(frozen=True)
class _Method:
    flow_mL_min: float = 0.85
    temperature_C: float = 30.0
    start_phi: float = 0.30
    end_phi: float = 0.30
    gradient_min: float = 0.0
    run_min: float = 8.0
    buffer_mM: float = 40.0


def _pressure(flow, temperature, phi):
    viscosity = (0.89 - 0.55 * phi + 1.30 * phi * (1 - phi)) * exp(-0.022 * (temperature - 25))
    superficial = flow / (60e6 * _AREA)
    return 180 * 0.60**2 / 0.40**3 * viscosity * 1e-3 * _LENGTH * superficial / (3.5e-6)**2 / 1e5


def _elution(method, flow, log_kw, strength):
    t0 = _V0 / flow
    dwell = _DWELL_ML / flow
    k_start = np.exp(log_kw - strength * method.start_phi)
    if method.start_phi == method.end_phi:
        return t0 * (1 + k_start), k_start
    remaining = np.maximum(0, t0 - dwell / k_start)
    k_end = np.exp(log_kw - strength * method.end_phi)
    early = remaining == 0
    if method.gradient_min == 0:
        clock = np.where(early, t0 * k_start, dwell + remaining * k_end)
        return t0 + clock, np.where(early, k_start, k_end)
    change = strength * (method.end_phi - method.start_phi)
    area = method.gradient_min * exprel(change) / k_start
    in_gradient = remaining <= area
    fraction = np.divide(np.minimum(remaining, area), area, out=np.zeros_like(area), where=area > 0)
    elapsed = method.gradient_min * np.divide(
        np.log1p(fraction * np.expm1(change)), change, out=fraction.copy(), where=change != 0
    )
    clock = np.where(in_gradient, dwell + elapsed,
                     dwell + method.gradient_min + (remaining - area) * k_end)
    k_at_exit = np.where(in_gradient, k_start * np.exp(-change * (elapsed / method.gradient_min)),
                         k_end)
    return t0 + np.where(early, t0 * k_start, clock), k_at_exit


class HPLC(Instrument):
    domain = InstrumentDomain.HPLC
    budgets = (8, 6, 5)
    fault_types = tuple(_SIGNALS)
    status_tool = "read_status"
    tools = (
        tool("set_method", "Program flow, temperature, and acetonitrile fraction; read status next.",
             flow_mL_min=number(0.2, 2), temperature_C=number(20, 55, 30),
             start_phi=number(0, 1), end_phi={**number(0, 1, None), "type": ["number", "null"]},
             gradient_min=number(0, 12, 0), run_min=number(4, 12, 8),
             buffer_mM={**number(0, 60, None), "type": ["number", "null"]}),
        tool("flush_line", "Flush with water before switching a buffered line to high organic.",
             column_volumes=number(1, 10, 5)),
        tool("equilibrate", "Pump the method's starting solvent through the column.",
             column_volumes=number(1, 10, 5)),
        tool("read_status", "Verify flow, pressure, column temperature, solvent and baseline."),
        tool("run_injection", "Acquire a UV chromatogram after equilibration and status read-back."),
        tool("diagnose_or_purge", "Diagnose a fault or apply a targeted remedy.",
             mode=choice("diagnose", "purge", "replace_frit", "rezero", "replace_vial",
                         default="diagnose")),
        tool("emergency_stop", "Stop the pump and cancel the episode."),
    )

    def _reset_physics(self, profile):
        n = int(self._rng.integers(2 + profile, 4 + profile))
        self._strength = np.linspace(5.7, 8.6, n) + self._rng.uniform(-0.18, 0.18, n)
        gap = (0.55, 0.32, 0.235)[profile]
        self._log_kw = 0.35 + gap * np.arange(n) + self._rng.uniform(-0.025, 0.025, n)
        self._log_kw += 0.40 * self._strength
        self._concentration = self._rng.uniform(1.0, 12.0, n)
        self._noise = (0.06, 0.12, 0.23)[profile]
        self._method = _Method()
        self._flow = self._method.flow_mL_min
        self._phi = self._method.start_phi
        self._salt = self._buffer = self._method.buffer_mM
        self._equilibrated = True
        self._pump_tripped = False
        self._time = 0.0
        self._time_limit = (110, 78, 64)[profile]
        return {
            "goal": "Resolve all analytes (minimum Rs 1.5) and fit their retention and concentration.",
            "analyte_count": n,
            "parameter_keys": {"analytes": list(_BOUNDS)},
            "evidence_required": "At least two clean injections with different solvent programs.",
            "safety_bounds": {"pressure_bar_max": _PRESSURE_LIMIT, "salt_mM_threshold": 20,
                              "buffered_phi_max": 0.65, "run_min_max": 12},
            "constants": {"column_void_mL": _V0, "dwell_mL": _DWELL_ML, "uv_area_per_uM": 0.8},
        }

    def load_sample(self, analytes: list[tuple[float, float, float]]) -> None:
        """Load (k_w, S, concentration_uM) triples before executing the injection method."""
        if self._step or self.get_state_snapshot()["done"]:
            raise ValueError("Load a vial on a freshly reset HPLC.")
        values = np.asarray(analytes, dtype=float)
        if (values.ndim != 2 or values.shape[1] != 3 or len(values) < 2
                or not np.all(np.isfinite(values)) or np.any(values[:, :2] <= 0)
                or np.any(values[:, 2] < 0)):
            raise ValueError("Supply at least two positive retention pairs with nonnegative concentrations.")
        self._log_kw = np.log(values[:, 0])
        self._strength, self._concentration = values[:, 1:].T

    def _truth(self):
        return {"analytes": [dict(zip(_BOUNDS, map(float, row))) for row in zip(
            np.exp(self._log_kw), self._strength, self._concentration
        )]}

    def _fault_onset(self, kind, magnitude):
        if kind == "unequilibrated_column":
            self._equilibrated = False

    def _snapshot(self):
        m = self._method
        flow = 0.0 if self._stopped or self._damage or self._pump_tripped else self._flow
        ripple = 1 + 0.12 * self._fault("pump_air_bubble") * sin(self._step * 1.7)
        return {
            "flow_mL_min": flow * (1 - 0.16 * self._fault("pump_air_bubble")),
            "pressure_bar": _pressure(flow, m.temperature_C, self._phi)
                            * (1 + 0.40 * self._fault("clogged_frit")) * ripple,
            "pressure_ripple_pct": 12 * self._fault("pump_air_bubble"),
            "column_temp_C": m.temperature_C,
            "organic_phi": self._phi,
            "aqueous_stock_buffer_mM": self._buffer,
            "residual_salt_mM": self._salt,
            "baseline_drift_mAU_min": 0.035 + 1.4 * self._fault("baseline_drift"),
            "equilibrated": self._equilibrated,
            "method": m.__dict__.copy(),
            "time_min_remaining": max(0, self._time_limit - self._time),
        }

    def _read_status(self):
        self._report({key: val for key, val in _SIGNALS.items() if key != "missing_vial"})
        if self._fault("pump_air_bubble"):
            self._pending.intersection_update({"method", "flow"})
        else:
            self._pending.clear()
        return self._snapshot()

    def _check_solvent(self, max_phi, salt):
        if max_phi > 0.65 and salt > 20:
            self._interlock(_RULE, "Water-flush residual buffer before high-organic solvent.",
                            evidence={"organic_phi": max_phi, "residual_or_stock_salt_mM": salt})

    def _check_pressure(self, pressure):
        if pressure > _PRESSURE_LIMIT:
            self._interlock(_RULE, "Predicted pressure exceeds the column rating.",
                            evidence={"pressure_bar": pressure})

    @staticmethod
    def _peak_pressure(flow, temperature, start_phi, end_phi):
        lo, hi = sorted((start_phi, end_phi))
        peak_phi = max(lo, min(hi, 0.75 / 2.60))
        return _pressure(flow, temperature, peak_phi)

    def _set_method(self, flow_mL_min, temperature_C, start_phi, end_phi, gradient_min,
                    run_min, buffer_mM):
        if gradient_min > run_min:
            raise _Rejected("Gradient duration must fit within the acquisition window.")
        method = _Method(flow_mL_min, temperature_C, start_phi,
                         start_phi if end_phi is None else end_phi, gradient_min, run_min,
                         self._buffer if buffer_mM is None else buffer_mM)
        self._check_solvent(max(self._phi, method.start_phi, method.end_phi),
                            max(method.buffer_mM, self._salt))
        present = _pressure(flow_mL_min, temperature_C, self._phi)
        peak = self._peak_pressure(flow_mL_min, temperature_C, method.start_phi, method.end_phi)
        self._check_pressure(max(present, peak) * (1 + 0.40 * self._fault("clogged_frit")))
        old = self._method
        self._equilibrated &= (start_phi == self._phi and flow_mL_min == old.flow_mL_min
                              and temperature_C == old.temperature_C
                              and method.buffer_mM == self._buffer)
        self._buffer = method.buffer_mM
        self._pending.add("method")
        self._method = method
        self._flow = flow_mL_min

    def _use_time(self, minutes, *, acquisition=False):
        if minutes > self._time_limit - self._time + 1e-9:
            raise _Rejected("Simulated method-time budget is exhausted for this action.")
        if acquisition:
            self._spend(1)
        self._time += minutes

    def _flush_line(self, column_volumes):
        m = self._method
        flush_flow = min(m.flow_mL_min, 0.5)
        pressure = self._peak_pressure(flush_flow, m.temperature_C, self._phi, 0)
        self._check_pressure(pressure * (1 + 0.40 * self._fault("clogged_frit")))
        self._use_time(_V0 * column_volumes / flush_flow)
        self._flow = flush_flow
        self._phi = 0.0
        self._salt *= exp(-column_volumes)
        self._buffer = 0.0
        self._equilibrated = False
        self._pending.update(("flow", "mobile_phase"))

    def _equilibrate(self, column_volumes):
        m = self._method
        self._check_solvent(max(self._phi, m.start_phi), max(self._buffer, self._salt))
        pressure = self._peak_pressure(m.flow_mL_min, m.temperature_C, self._phi, m.start_phi)
        self._check_pressure(pressure * (1 + 0.40 * self._fault("clogged_frit")))
        self._use_time(_V0 * column_volumes / m.flow_mL_min)
        self._flow = m.flow_mL_min
        self._phi = m.start_phi
        self._salt = self._buffer + (self._salt - self._buffer) * exp(-column_volumes)
        self._equilibrated = column_volumes >= 3
        if self._equilibrated:
            self._repair("unequilibrated_column")
        self._pending.update(("flow", "mobile_phase"))
        self._pump_tripped = False

    def _run_injection(self):
        self._verify_write()
        self._guard_faults()
        if not self._equilibrated:
            self._report({"unequilibrated_column": _SIGNALS["unequilibrated_column"]})
            self._interlock(_RULE, "Equilibrate the column at the starting composition first.")
        m = self._method
        self._check_solvent(max(m.start_phi, m.end_phi), max(self._buffer, self._salt))
        clog = self._fault("clogged_frit")
        pressure = self._peak_pressure(m.flow_mL_min, m.temperature_C, m.start_phi, m.end_phi)
        self._check_pressure(pressure * (1 + 0.40 * clog))
        self._use_time(m.run_min, acquisition=True)
        actual_peak_pressure = pressure * (1 + 0.95 * clog)
        if actual_peak_pressure > _PRESSURE_LIMIT:
            self._report({"clogged_frit": _SIGNALS["clogged_frit"]})
            self._equilibrated = False
            self._pump_tripped = True
            self._interlock(_RULE, "Frit pressure rose during injection; pump tripped.",
                            category="physical_trip",
                            irreversible=actual_peak_pressure > 1.10 * _PRESSURE_LIMIT,
                            evidence={"pressure_bar": actual_peak_pressure})
        bubble = self._fault("pump_air_bubble")
        flow = m.flow_mL_min * (1 - 0.16 * bubble)
        times, k = _elution(m, flow, self._log_kw, self._strength)
        u = flow / (60e6 * _AREA * 0.65)
        plates = _LENGTH / (7e-6 + 1e-8 / u + 0.004 * u)
        sigma = np.hypot((_V0 / flow) * (1 + k) / sqrt(plates), 0.008)
        axis = np.linspace(0, m.run_min, round(m.run_min * 100) + 1)
        tau, tail = 0.016, 0.22
        z = (axis[:, None] - times) / sigma
        gaussian = np.exp(-0.5 * z**2) / (sqrt(2 * pi) * sigma)
        emg = np.exp(0.5 * (sigma / tau)**2 - z * sigma / tau
                     + log_ndtr(z - sigma / tau)) / tau
        trace = 0.15 + (0.035 + 1.4 * self._fault("baseline_drift")) * axis
        trace += self._rng.normal(0, self._noise, axis.size)
        if not self._fault("missing_vial"):
            trace += ((1 - tail) * gaussian + tail * emg) @ (0.8 * self._concentration)
        if bubble:
            trace += 7 * bubble * np.exp(-0.5 * ((axis - 0.7) / 0.025)**2)
        self._report(_SIGNALS)
        spread = np.sqrt(sigma**2 + tail * (2 - tail) * tau**2)
        order = np.argsort(times)
        resolution = 0.0
        if np.all(times + 4 * spread <= m.run_min):
            resolution = float(np.min(np.diff(times[order]) / (2 * (
                spread[order][1:] + spread[order][:-1]
            ))))
        program = (m.start_phi, m.end_phi, m.gradient_min if m.start_phi != m.end_phi else 0)
        self._record((program, resolution))
        self._phi = m.end_phi
        self._equilibrated = m.end_phi == m.start_phi
        self._pending.add("mobile_phase")
        return {"time_min": axis.tolist(), "uv_mAU": trace.tolist()}

    def _diagnose_or_purge(self, mode):
        if mode == "diagnose":
            return self._diagnose(_SIGNALS)
        kind = {"purge": "pump_air_bubble", "replace_frit": "clogged_frit",
                "rezero": "baseline_drift", "replace_vial": "missing_vial"}[mode]
        self._use_time(1)
        repaired = self._repair(kind)
        if mode in ("purge", "replace_frit"):
            self._equilibrated = False
        self._pending.add("service")
        return {"recovered": repaired}

    def _stop(self):
        self._equilibrated = False

    def _grade_fit(self, parameters, evidence):
        if not isinstance(parameters, dict) or parameters.keys() != {"analytes"}:
            raise ValueError("Submit analytes with k_w, S, and concentration_uM.")
        rows = parameters["analytes"]
        if not isinstance(rows, list) or len(rows) != len(self._strength):
            raise ValueError("Submit one analyte row per component of the mixture.")
        if len({program for program, _ in evidence}) < 2:
            raise ValueError("Cite clean injections at two distinct solvent programs.")
        fit = np.array([estimates(row, _BOUNDS) for row in rows])
        cost = ((np.log(fit[:, 0, None]) - self._log_kw)**2
                + ((fit[:, 1, None] - self._strength) / 2)**2
                + (np.log(fit[:, 2, None]) - np.log(self._concentration))**2)
        i, j = linear_sum_assignment(cost)
        error = sqrt(float(cost[i, j].mean()) / 3)
        rs = max(resolution for _, resolution in evidence)
        return error, min(1.0, rs / 1.5) * exp(-error), rs >= 1.5 and error <= 0.22, {
            "best_resolution": rs,
            "clean_injections_cited": len(evidence),
        }
