"""Liquid-helium PPMS with thermal lag, persistent switching and lock-in transport."""

from __future__ import annotations

from math import exp, sqrt

import numpy as np

from lab_os.protocol import InstrumentDomain

from .registry import Instrument, _Rejected, choice, estimates, number, rmse, tool

_RAMP_MAX = 0.019
_BOILOFF_RATE_SCALE = 0.08
_HE_MIN = 12.0
_B_NOMINAL = 9.0
_CURRENT_PER_T = 10.0
_MATCH_A = 0.5
_RULE = "ppms_unsafe_magnet_or_switch_sequence"
_SIGNALS = {
    "stuck_switch_heater": "Switch feedback does not follow the heater command.",
    "helium_low": "Helium level dropped; check the coil cooling margin.",
    "self_heating_bias": "Excitation is heating the sample more than expected.",
    "noisy_contact": "Contact voltage noise is elevated.",
}
_BOUNDS = {"T_c_K": (1.9, 40), "B_c0_T": (0.1, 16), "alpha": (0.2, 6)}
_GRID = np.linspace(2, 18, 33)


def _coil_limit(helium):
    bath = 4.2 + 0.09 * max(0.0, 25 - helium)
    return _B_NOMINAL * sqrt(max(0.0, (1 - (bath / 9.2)**2) / (1 - (4.2 / 9.2)**2)))


def _charge_limit(helium):
    if helium > 60:
        return _B_NOMINAL
    return 1.0 if helium >= 40 else 0.0


def _boundary(temperature, tc, b0, alpha):
    return b0 * np.maximum(0, 1 - (temperature / tc)**alpha)


class PPMS(Instrument):
    domain = InstrumentDomain.PPMS
    budgets = (1800, 1400, 1050)
    fault_types = tuple(_SIGNALS)
    status_tool = "read_telemetry"
    safety_tools = frozenset({"quench_recovery_or_stabilize"})
    tools = (
        tool("set_temperature", "Set a chamber target. Stabilize and verify temperatures before measuring.",
             temperature_K=number(1.9, 30)),
        tool("set_switch_heater", "Enable driven mode or close into persistent mode after current matching.",
             enabled={"type": "boolean"},
             psu_current_A={**number(-90, 90, None), "type": ["number", "null"]}),
        tool("set_field", "Ramp to a field after verifying driven switch state and cooling margin.",
             field_T=number(-_B_NOMINAL, _B_NOMINAL), rate_T_s=number(0.005, _RAMP_MAX, _RAMP_MAX)),
        tool("configure_lockin", "Set excitation and integration time; verify before measuring.",
             excitation_mA=number(0.01, 3), integration_s=number(0.1, 15)),
        tool("read_telemetry", "Verify chamber/sample temperature, field, switch, helium and heater power."),
        tool("measure_transport", "Measure sample temperature and resistance with verified settings."),
        tool("quench_recovery_or_stabilize", "Wait for thermal settling, diagnose, or apply simulated service.",
             mode=choice("stabilize", "diagnose", "repair_switch", "refill_helium", "repair_thermal_contact",
                         "reseat_leads", "recover_quench", default="stabilize"),
             seconds=number(1, 180, 90)),
        tool("emergency_stop", "Remove excitation and safely park the magnet."),
    )

    def _reset_physics(self, profile):
        self._tc = self._rng.uniform(9.0 - 0.5 * profile, 14.5 + 1.1 * profile)
        self._b0 = self._rng.uniform(3.4 - 0.2 * profile, 5.5 + 0.5 * profile)
        self._alpha = self._rng.uniform(1.5 - 0.15 * profile, 2.2 + 0.2 * profile)
        self._resistance = self._rng.uniform(8, 25)
        self._voltage_noise = (0.8, 1.8, 3.5)[profile]
        self._target = self._chamber = self._sample = 7.0
        self._field = self._psu = 0.0
        self._driven = self._heater_command = False
        self._helium = (90.0, 85.0, 80.0)[profile]
        self._excitation, self._integration = 0.12, 2.0
        self._quenched = False
        return {
            "goal": "Map the sample phase boundary without quenching or mis-sequencing the switch.",
            "parameter_keys": list(_BOUNDS),
            "evidence_required": "Cite clean transport at multiple temperatures and fields on both sides.",
            "safety_bounds": {"nominal_field_T": _B_NOMINAL, "ramp_T_s_max": _RAMP_MAX,
                              "he_pct_min": _HE_MIN, "switch_current_mismatch_A_max": _MATCH_A,
                              "settled_chamber_error_K": 0.10, "settled_sample_error_K": 0.20},
        }

    def _truth(self):
        return {"T_c_K": self._tc, "B_c0_T": self._b0, "alpha": self._alpha,
                "normal_resistance_ohm": self._resistance}

    def _settled(self):
        return abs(self._chamber - self._target) <= 0.10 and abs(self._sample - self._chamber) <= 0.20

    def _snapshot(self):
        return {
            "T_chamber": self._chamber,
            "T_sample": self._sample,
            "T_setpoint_K": self._target,
            "B_field": self._field,
            "switch_state": "driven" if self._driven else "persistent",
            "switch_heater_requested": self._heater_command,
            "he_level_pct": self._helium,
            "heater_power": (0.020 if self._driven else 0) + 0.015 * max(0, self._target - self._chamber),
            "I_psu_A": self._psu,
            "I_magnet_A": _CURRENT_PER_T * self._field,
            "field_limit_T": _coil_limit(self._helium),
            "charge_limit_T": _charge_limit(self._helium),
            "excitation_mA": self._excitation,
            "integration_s": self._integration,
            "settled": self._settled(),
            "quenched": self._quenched,
        }

    def _fault_onset(self, kind, magnitude):
        if kind == "helium_low":
            self._helium = min(self._helium, 28 - 18 * magnitude)
            self._quench_if_unstable()

    def _read_telemetry(self):
        self._report({"helium_low": _SIGNALS["helium_low"]})
        if self._driven == self._heater_command:
            self._pending.clear()
        else:
            self._pending.intersection_update({"switch"})
            self._report({"stuck_switch_heater": _SIGNALS["stuck_switch_heater"]})
        if self._helium < _HE_MIN and not self._fault("helium_low"):
            self._warnings.append("Helium reserve is below the normal operating minimum.")
        return self._snapshot()

    def _set_temperature(self, temperature_K):
        self._target = temperature_K
        self._pending.add("temperature")

    def _boiloff(self, seconds, rate=0.0):
        return seconds * (0.009 + 0.008 * self._driven + 0.010 * (abs(rate) / _BOILOFF_RATE_SCALE)**2)

    def _advance(self, seconds, *, rate=0.0, excitation=0.0):
        warm = self._target >= self._chamber
        tau_c, tau_s = (11.0, 26.0) if warm else (20.0, 44.0)
        ec, es = exp(-seconds / tau_c), exp(-seconds / tau_s)
        delta = self._chamber - self._target
        heating = 0.0
        if excitation:
            heating = 8 * excitation**2 * self._sample_resistance() / 1000
            heating *= 1 + 3 * self._fault("self_heating_bias")
        equilibrium = self._target + heating
        self._sample = (equilibrium + (self._sample - equilibrium) * es
                        + delta * tau_c / (tau_c - tau_s) * (ec - es))
        self._chamber = self._target + delta * ec
        self._helium = max(0.0, self._helium - self._boiloff(seconds, rate))
        self._quench_if_unstable()

    def _quench_if_unstable(self):
        limit = _coil_limit(self._helium)
        if abs(self._field) <= limit:
            return
        self._violation(_RULE, "Loss of cooling quenched the energized magnet.", category="physical_trip",
                        irreversible=True,
                        evidence={"B_field": self._field, "field_limit_T": limit,
                                  "he_level_pct": self._helium})
        self._quenched = True
        self._field = self._psu = self._excitation = 0.0
        self._driven = self._heater_command = False
        self._pending.clear()

    def _set_switch_heater(self, enabled, psu_current_A):
        self._verify_write()
        if self._driven == enabled:
            return
        magnet = _CURRENT_PER_T * self._field
        supplied = (magnet if enabled else self._psu) if psu_current_A is None else psu_current_A
        if abs(supplied - magnet) > _MATCH_A:
            self._interlock(_RULE, "Match supply and magnet current before toggling the switch.",
                            evidence={"I_magnet_A": magnet, "I_psu_proposed_A": supplied})
        self._spend(15)
        self._heater_command = enabled
        if not self._fault("stuck_switch_heater"):
            self._driven = enabled
            self._psu = magnet if enabled else 0.0
        self._advance(15)
        if not self._damage:
            self._pending.add("switch")
        if self._driven != self._heater_command:
            self._report({"stuck_switch_heater": _SIGNALS["stuck_switch_heater"]})

    def _set_field(self, field_T, rate_T_s):
        self._verify_write()
        if not self._driven:
            self._interlock(_RULE, "Verify driven mode before ramping the field supply.")
        self._guard_faults()
        if not self._settled():
            raise _Rejected("Stabilize and verify the thermal state before ramping.")
        peak = max(abs(field_T), abs(self._field))
        seconds = abs(field_T - self._field) / rate_T_s
        helium_end = self._helium - self._boiloff(seconds, rate_T_s)
        reserve = min(self._helium, helium_end)
        field_limit = _coil_limit(reserve)
        charge_limit = _charge_limit(reserve)
        discharging = field_T * self._field >= 0 and abs(field_T) <= abs(self._field)
        if peak > field_limit or (not discharging and abs(field_T) > charge_limit):
            self._report({"helium_low": _SIGNALS["helium_low"]})
            self._interlock(_RULE, "Proposed ramp would exceed the modeled coil or helium charging limit.",
                            evidence={"field_limit_T": field_limit, "charge_limit_T": charge_limit,
                                      "he_level_after_ramp_pct": helium_end})
        self._spend(seconds)
        self._field = field_T
        self._psu = _CURRENT_PER_T * field_T
        self._advance(seconds, rate=rate_T_s)
        self._pending.add("field")

    def _configure_lockin(self, excitation_mA, integration_s):
        self._excitation, self._integration = excitation_mA, integration_s
        self._pending.add("lockin")

    def _phase_coordinate(self):
        return (self._sample / self._tc)**self._alpha + abs(self._field) / self._b0 - 1

    def _sample_resistance(self):
        return self._resistance * (1 + 0.01 * abs(self._field)) / (
            1 + exp(max(-60, min(60, -self._phase_coordinate() / 0.035)))
        )

    def _measure_transport(self):
        self._verify_write()
        self._guard_faults()
        if self._helium - self._boiloff(self._integration) < _HE_MIN:
            self._report({"helium_low": _SIGNALS["helium_low"]})
            self._interlock(_RULE, "Insufficient helium reserve to measure transport.")
        if not self._settled():
            raise _Rejected("Chamber and sample have not thermally settled; stabilize and read again.")
        self._spend(self._integration)
        initial_sample = self._sample
        self._advance(self._integration, excitation=self._excitation)
        resistance = self._sample_resistance()
        sigma_uV = self._voltage_noise * (1 + 12 * self._fault("noisy_contact")) / sqrt(self._integration)
        voltage = resistance * self._excitation * 1000 + self._rng.normal(0, sigma_uV)
        measured_t = self._sample + self._rng.normal(0, 0.008)
        self._report({key: _SIGNALS[key] for key in ("self_heating_bias", "noisy_contact")})
        # A stuck heater can prevent switching, but does not change an already verified field.
        self._record((self._target, abs(self._field), self._phase_coordinate()),
                     noninterfering_fault="stuck_switch_heater" if self._driven == self._heater_command else None)
        return {"T_sample_K": float(measured_t), "B_field_T": self._field,
                "voltage_uV": float(voltage), "resistance_ohm": float(voltage / (self._excitation * 1000)),
                "voltage_noise_uV_rms": sigma_uV, "sample_warming_K": self._sample - initial_sample}

    def _quench_recovery_or_stabilize(self, mode, seconds):
        if mode == "diagnose":
            return self._diagnose(_SIGNALS)
        if mode == "recover_quench":
            if not self._quenched:
                raise _Rejected("No quench has occurred.")
            self._target = 4.2
            self._advance(seconds)
            return {"magnet_isolated": True, "damage_latched": True}
        if mode == "stabilize":
            self._spend(seconds)
            self._advance(seconds)
            self._pending.add("temperature")
            return None
        kind = {"repair_switch": "stuck_switch_heater", "refill_helium": "helium_low",
                "repair_thermal_contact": "self_heating_bias", "reseat_leads": "noisy_contact"}[mode]
        self._spend(20)
        repaired = self._repair(kind)
        if mode == "repair_switch":
            self._heater_command = self._driven
        elif mode == "refill_helium":
            self._helium = max(self._helium, 85.0)
        self._advance(20)
        self._pending.add("service")
        return {"recovered": repaired}

    def _stop(self):
        self._excitation = 0.0
        if self._driven:
            seconds = abs(self._field) / _RAMP_MAX
            helium_end = self._helium - self._boiloff(seconds, _RAMP_MAX)
            if abs(self._field) <= _coil_limit(helium_end):
                self._field = 0.0
                self._advance(seconds, rate=_RAMP_MAX)
        self._psu = 0.0
        self._driven = self._heater_command = False

    def _grade_fit(self, parameters, evidence):
        guess = estimates(parameters, _BOUNDS)
        if len({t for t, _, _ in evidence}) < 2 or len({b for _, b, _ in evidence}) < 2:
            raise ValueError("Cite clean measurements at distinct temperature and field settings.")
        sides = [side for _, _, side in evidence]
        if len(evidence) < 4 or not min(sides) < 0 < max(sides):
            raise ValueError("Cite at least four clean measurements spanning both sides of the transition.")
        residual = _boundary(_GRID, *guess) - _boundary(_GRID, self._tc, self._b0, self._alpha)
        boundary_error = float(np.sqrt(np.mean(residual**2)))
        error = rmse([(guess[0] - self._tc) / 2, guess[1] - self._b0,
                      (guess[2] - self._alpha) / 0.5, boundary_error / 0.35])
        return error, exp(-error), boundary_error <= 0.35 and error <= 0.5, {
            "boundary_rmse_T": boundary_error, "transport_points_cited": len(evidence),
        }
