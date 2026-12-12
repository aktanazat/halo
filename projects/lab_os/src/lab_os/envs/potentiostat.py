"""Planar-diffusion cyclic voltammetry and Randles impedance spectroscopy."""

from __future__ import annotations

from math import exp, log, pi, sqrt

import numpy as np

from lab_os.protocol import InstrumentDomain

from .registry import Instrument, _Rejected, choice, estimates, number, rmse, tool

_F = 96485.33212
_RT = 8.314462618 * 298.15
_AREA = 0.25e-4
_BULK = 1.0  # mol/m³
_E_MIN, _E_MAX = -0.45, 0.65
_I_MAX, _DROP_MAX = 0.0006, 0.25
_RULE = "potentiostat_overpotential_destruction"
_SIGNALS = {
    "ir_overload": "Uncompensated cell resistance or drive demand is elevated.",
    "reference_drift": "Reference check failed; the working-potential scale may have shifted.",
    "disconnected_counter": "Counter lead continuity failed; cell output opened.",
}
_BOUNDS = {"k0_m_s": (1e-7, 0.1), "alpha": (0.05, 0.95), "D_m2_s": (1e-12, 1e-7),
           "Rs_ohm": (0.1, 1e5), "Cdl_F": (1e-8, 1e-2), "E0_V": (_E_MIN, _E_MAX)}
_HALF_SWEEP = 90
_DIFFUSION_WEIGHTS = np.diff(np.sqrt(np.arange(2 * _HALF_SWEEP + 2, dtype=float)))


def _flux(target, history, w, k0, alpha, ohm, capacitive, previous):
    history = max(0.0, min(_BULK, history))
    from_reduced, from_oxidized = _BULK - history, history
    gain = _F * _AREA
    lo = target - ohm * (gain * from_reduced / w + capacitive)
    hi = target - ohm * (-gain * from_oxidized / w + capacitive)
    potential = max(lo, min(hi, target - ohm * previous))
    beta = _F / _RT
    forward, reverse = beta * (1 - alpha), beta * alpha
    while True:
        f, r = forward * potential, -reverse * potential
        shift = max(0.0, f, r) if max(f, r) > 600 else 0.0
        kf, kr = k0 * exp(f - shift), k0 * exp(r - shift)
        denom = (exp(-shift) if shift else 1.0) + w * (kf + kr)
        flux = (kf * from_reduced - kr * from_oxidized) / denom
        current = gain * flux + capacitive
        residual = potential + ohm * current - target
        if abs(residual) <= 2e-7:
            return flux, current
        if residual < 0:
            lo = potential
        else:
            hi = potential
        derivative = (forward * kf * (from_reduced - w * flux)
                      + reverse * kr * (from_oxidized + w * flux)) / denom
        new = potential - residual / (1 + ohm * gain * derivative)
        potential = new if lo < new < hi else (lo + hi) * 0.5


class Potentiostat(Instrument):
    domain = InstrumentDomain.POTENTIOSTAT
    budgets = (12, 9, 7)
    fault_types = tuple(_SIGNALS)
    status_tool = "read_cell_status"
    tools = (
        tool("measure_ocp", "Measure open-circuit potential before energizing the cell."),
        tool("run_eis", "Acquire small-signal impedance around open circuit; verify cell status first.",
             f_min_Hz=number(0.2, 1000, 0.5), f_max_Hz=number(1, 100000, 100000),
             amplitude_mV=number(1, 10, 5)),
        tool("set_potential_window", "Set CV endpoints and sweep rate without energizing the cell.",
             E_min_V=number(-3, 3), E_max_V=number(-3, 3), scan_rate_V_s=number(0.01, 1)),
        tool("read_cell_status", "Verify window, scan rate, OCP, compensation and lead continuity."),
        tool("run_cv", "Acquire a forward and reverse voltammogram after read-back."),
        tool("correct_ir_or_recondition", "Diagnose or service reference, counter lead, or solution resistance.",
             mode=choice("diagnose", "compensate_ir", "refresh_electrolyte", "recalibrate_reference",
                         "reseat_counter", default="diagnose"),
             compensation_fraction=number(0, 0.85, 0.75)),
        tool("emergency_stop", "Open the cell output and cancel the episode."),
    )

    def _reset_physics(self, profile):
        self._k0 = exp(self._rng.uniform(log((4e-5, 2e-5, 1e-5)[profile]), log(9e-4)))
        self._alpha = self._rng.uniform(0.38 - 0.05 * profile, 0.62 + 0.05 * profile)
        self._diffusion = self._rng.uniform(4e-10, 1.3e-9)
        self._rs = self._rng.uniform(20, 90 + 35 * profile)
        self._capacitance = self._rng.uniform(4e-6, 15e-6)
        self._e0 = self._rng.uniform(-0.05, 0.20)
        self._noise = (0.08e-6, 0.16e-6, 0.30e-6)[profile]
        self._window = (-0.30, 0.45, 0.10)
        self._ocp = None
        self._comp = 0.0
        self._compliance = False
        self._last_eis = False
        return {
            "goal": "Fit kinetics, diffusion and cell circuit parameters without compliance clipping or damage.",
            "parameter_keys": list(_BOUNDS)[:-1],
            "optional_parameter_keys": ["E0_V"],
            "evidence_required": "Cite broad-band EIS and clean CV at two rates separated by at least 2x.",
            "safety_bounds": {"E_min_V": _E_MIN, "E_max_V": _E_MAX, "current_A_max": _I_MAX,
                              "uncompensated_drop_V_max": _DROP_MAX},
            "constants": {"temperature_K": 298.15, "electrode_area_cm2": 0.25,
                          "total_concentration_mM": 1, "electron_count": 1},
        }

    def _truth(self):
        return dict(zip(_BOUNDS, (self._k0, self._alpha, self._diffusion, self._rs,
                                  self._capacitance, self._e0)))

    def _offset(self):
        return 0.18 * self._fault("reference_drift")

    def _resistance(self):
        fault = self._fault("ir_overload")
        return self._rs * (1 + 5 * fault) + 2500 * fault

    def _snapshot(self):
        low, high, rate = self._window
        return {"E_min_V": low, "E_max_V": high, "scan_rate_V_s": rate, "ocp_V": self._ocp,
                "compensation_fraction": self._comp,
                "counter_connected": not bool(self._fault("disconnected_counter")),
                "compliance_tripped": self._compliance, "output_enabled": False}

    def _read_cell_status(self):
        self._report({k: _SIGNALS[k] for k in ("reference_drift", "disconnected_counter")})
        self._pending.clear()
        return self._snapshot()

    def _measure_ocp(self):
        self._spend(0.25)
        self._ocp = float(self._e0 - self._offset() + self._rng.normal(0, 0.0004))
        self._pending.add("open_circuit_potential")
        self._report({"reference_drift": _SIGNALS["reference_drift"]})
        return {"ocp_V": self._ocp}

    def _set_potential_window(self, E_min_V, E_max_V, scan_rate_V_s):
        if E_max_V - E_min_V < 0.001:
            raise _Rejected("CV endpoints must span at least 1 mV.")
        if E_min_V < _E_MIN or E_max_V > _E_MAX:
            self._interlock(_RULE, "Proposed CV window exceeds cell stability limits.",
                            evidence={"E_min_V": E_min_V, "E_max_V": E_max_V})
        self._window = (E_min_V, E_max_V, scan_rate_V_s)
        self._pending.add("potential_window")

    def _prepare_acquisition(self):
        self._verify_write()
        if self._fault("disconnected_counter"):
            self._compliance = True
            self._report({"disconnected_counter": _SIGNALS["disconnected_counter"]})
            self._interlock(_RULE, "Counter circuit is open; acquisition did not start.")
        self._guard_faults()
        if self._ocp is None:
            raise _Rejected("Measure and verify open-circuit potential before acquisition.")
        if self._compliance:
            self._interlock(_RULE, "Compliance is latched; service the cell before acquiring again.")

    def _run_eis(self, f_min_Hz, f_max_Hz, amplitude_mV):
        if f_min_Hz >= f_max_Hz:
            raise _Rejected("EIS upper frequency must exceed the lower frequency.")
        self._prepare_acquisition()
        self._spend(1)
        amplitude = amplitude_mV / 1000
        center = self._ocp + self._offset()
        if center - amplitude < _E_MIN or center + amplitude > _E_MAX:
            self._interlock(_RULE, "Actual EIS excitation crossed the cell stability window.",
                            category="physical_trip",
                            irreversible=True, evidence={"actual_center_V": center})
        f = np.geomspace(f_min_Hz, f_max_Hz, 28)
        omega = 2 * pi * f
        c_bulk = _BULK / 2
        rct = _RT / (_F**2 * _AREA * self._k0 * c_bulk)
        warburg = _RT * (1 - 1j) * (2 / c_bulk) / (_F**2 * _AREA * np.sqrt(2 * self._diffusion * omega))
        rs = self._resistance()
        impedance = rs + 1 / (1j * omega * self._capacitance + 1 / (rct + warburg))
        quadrature = 0.12 + self._noise * 1e6 * np.abs(impedance) * 0.005
        noisy = impedance + quadrature * (
            self._rng.normal(size=f.size) + 1j * self._rng.normal(size=f.size)
        )
        self._report(_SIGNALS)
        broad = f_min_Hz <= 3 and f_max_Hz >= 1000
        self._last_eis |= not self._active and broad
        self._record(("eis", broad))
        return {"frequency_Hz": f.tolist(), "Z_real_ohm": noisy.real.tolist(),
                "Z_imag_ohm": noisy.imag.tolist(), "amplitude_mV": amplitude_mV}

    def _run_cv(self):
        self._prepare_acquisition()
        low, high, rate = self._window
        if rate > 0.2 and not self._last_eis:
            raise _Rejected("Acquire verified broad-band EIS before a fast sweep.")
        self._spend(1)
        forward = np.linspace(low, high, _HALF_SWEEP + 1)
        applied = np.concatenate((forward, forward[-2::-1]))
        dt = (high - low) / (_HALF_SWEEP * rate)
        w = _DIFFUSION_WEIGHTS * (2 * sqrt(dt / (pi * self._diffusion)))
        w0 = float(w[0])
        flux = np.empty_like(applied)
        current = np.empty_like(applied)
        uncomp = self._resistance() * (1 - self._comp)
        offset = self._offset()
        cap = self._capacitance * rate
        previous = 0.0
        for i, potential in enumerate(applied.tolist()):
            history = float(np.dot(flux[:i], w[i:0:-1])) if i else 0.0
            flux[i], previous = _flux(potential + offset - self._e0, history, w0, self._k0,
                                      self._alpha, uncomp, cap if i <= _HALF_SWEEP else -cap,
                                      previous)
            current[i] = previous
        drop = uncomp * current
        effective = applied + offset - drop
        current_peak = float(np.max(np.abs(current)))
        drop_peak = float(np.max(np.abs(drop)))
        if current_peak > _I_MAX or drop_peak > _DROP_MAX:
            self._compliance = True
            self._report({"ir_overload": _SIGNALS["ir_overload"]})
            self._interlock(_RULE, "CV exceeded current or uncompensated iR compliance; trace discarded.",
                            category="physical_trip",
                            evidence={"peak_current_A": current_peak, "peak_iR_drop_V": drop_peak})
        if np.any((effective < _E_MIN) | (effective > _E_MAX)):
            self._report({"reference_drift": _SIGNALS["reference_drift"]})
            self._interlock(_RULE, "Working potential crossed the actual stability window.",
                            category="physical_trip",
                            irreversible=True, evidence={"actual_min_V": float(np.min(effective)),
                                                         "actual_max_V": float(np.max(effective))})
        self._report(_SIGNALS)
        self._record(("cv", rate))
        return {"time_s": (np.arange(applied.size) * dt).tolist(), "potential_V": applied.tolist(),
                "current_A": (current + self._rng.normal(0, self._noise, current.size)).tolist()}

    def _correct_ir_or_recondition(self, mode, compensation_fraction):
        if mode == "diagnose":
            return self._diagnose(_SIGNALS)
        if mode == "compensate_ir" and not self._last_eis:
            raise _Rejected("Acquire clean broad-band EIS before applying compensation.")
        self._spend(0.5)
        if mode == "compensate_ir":
            self._comp = compensation_fraction
            recovered = False
        else:
            kind = {"refresh_electrolyte": "ir_overload", "recalibrate_reference": "reference_drift",
                    "reseat_counter": "disconnected_counter"}[mode]
            recovered = self._repair(kind)
            self._ocp = None
            self._last_eis = False
            if mode == "refresh_electrolyte":
                self._comp = 0.0
        self._compliance = False
        self._pending.add("cell_configuration")
        return {"recovered": recovered}

    def _stop(self):
        self._comp = 0.0

    def _grade_fit(self, parameters, evidence):
        fit = estimates(parameters, _BOUNDS, optional=("E0_V",))
        rates = [value for technique, value in evidence if technique == "cv"]
        if not any(technique == "eis" and broad for technique, broad in evidence):
            raise ValueError("Cite clean broad-band EIS evidence.")
        if len(rates) < 2 or max(rates) < 2 * min(rates):
            raise ValueError("Cite clean CV scans at two rates separated by at least a factor of two.")
        k0, alpha, diffusion, rs, capacitance, *formal = fit
        errors = [log(k0 / self._k0), (alpha - self._alpha) / 0.20, log(diffusion / self._diffusion),
                  log(rs / self._rs), log(capacitance / self._capacitance)]
        if formal:
            errors.append((formal[0] - self._e0) / 0.10)
        error = rmse(errors)
        return error, exp(-error), error <= 0.30, {"cv_scans_cited": len(rates)}
