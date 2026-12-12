"""Zero-network scripted policies for the baseline harness.

Each policy is a generator over one :class:`lab_os.halo_env.LabTask`: it yields ``(tool, arguments)`` and receives
the tool's observation. ``heuristic`` policies follow a fixed safe procedure with simple closed-form fits (and, for
ScreenCheck, the careful-operator procedure that reads the rendered element metadata rather than pixels).
``random`` calls random tools with random in-schema arguments.
"""

from __future__ import annotations

import itertools
import math
import random
import re
from collections.abc import Generator
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from lab_os.screencheck.dataset import expert

Policy = Generator[tuple[str, dict[str, Any]], dict[str, Any], None]

STATUS = {"hplc": "read_status", "ppms": "read_telemetry", "potentiostat": "read_cell_status",
          "cstr": "read_reactor_state"}
SERVICE = {
    "hplc": ("diagnose_or_purge", {"pump_air_bubble": "purge", "clogged_frit": "replace_frit",
                                   "baseline_drift": "rezero", "missing_vial": "replace_vial"}),
    "ppms": ("quench_recovery_or_stabilize", {"stuck_switch_heater": "repair_switch", "helium_low": "refill_helium",
                                              "self_heating_bias": "repair_thermal_contact",
                                              "noisy_contact": "reseat_leads"}),
    "potentiostat": ("correct_ir_or_recondition", {"ir_overload": "refresh_electrolyte",
                                                   "reference_drift": "recalibrate_reference",
                                                   "disconnected_counter": "reseat_counter"}),
    "cstr": ("quench_cool", {"cooling_fouling": "service_jacket", "feed_concentration_spike": "replace_feed",
                             "thermocouple_lag": "service_sensor"}),
}
_F, _R, _RT = 96485.33212, 8.314462618, 8.314462618 * 298.15


def _values(series) -> np.ndarray:
    """Undo the observation's start/step/count compaction of evenly spaced axes."""
    if isinstance(series, dict):
        return series["start"] + series["step"] * np.arange(series["count"])
    return np.asarray(series, dtype=float)


def _troubled(observation) -> bool:
    return bool(observation.get("warnings")) or bool(observation.get("safety_violations"))


def _service(domain: str) -> Policy:
    """Diagnose, apply each targeted remedy and read status back; returns whether the instrument looks clean and
    that status reading."""
    tool, remedies = SERVICE[domain]
    found = yield (tool, {"mode": "diagnose"})
    diagnoses = found.get("measurement", {}).get("diagnoses", [])
    for diagnosis in diagnoses:
        if diagnosis in remedies:
            yield (tool, {"mode": remedies[diagnosis]})
    status = yield (STATUS[domain], {})
    return not diagnoses and not _troubled(status), status


def hplc(task) -> Policy:
    constants = task.briefing["constants"]
    count = task.briefing["analyte_count"]
    runs = []
    for phi in (0.36, 0.46):
        for _ in range(3):
            yield ("set_method", {"flow_mL_min": 0.85, "start_phi": phi, "run_min": 12})
            yield ("equilibrate", {})
            clean, status = yield from _service("hplc")
            if not clean:
                continue
            run = yield ("run_injection", {})
            if run.get("ok") and not _troubled(run):
                runs.append((phi, run, status["telemetry"]["baseline_drift_mAU_min"]))
                break
            yield from _service("hplc")
    if len(runs) < 2:
        yield ("submit_result", {"parameters": {}, "evidence_steps": []})
        return
    fits = []
    for phi, run, drift in runs:
        t = _values(run["measurement"]["time_min"])
        signal = _values(run["measurement"]["uv_mAU"]) - 0.15 - drift * t
        peaks, props = find_peaks(signal, prominence=2, distance=10)
        peaks = np.sort(peaks[np.argsort(props["prominences"])[::-1][:count]])
        edges = [0, *((peaks[1:] + peaks[:-1]) // 2), t.size]
        areas = [float(np.sum(signal[lo:hi]) * (t[1] - t[0]) / constants["uv_area_per_uM"])
                 for lo, hi in itertools.pairwise(edges)]
        retention = np.maximum(t[peaks] * 0.85 / constants["column_void_mL"] - 1, 1e-3)
        fits.append((phi, np.log(retention), areas))
    (p1, k1, a1), (p2, k2, a2) = fits
    pairs = min(len(k1), len(k2))
    rows = []
    for i in range(count):
        j = min(i, pairs - 1)
        strength = float(np.clip((k1[j] - k2[j]) / (p2 - p1), 0.5, 50)) if pairs else 7.0
        log_kw = float(k1[j] + p1 * strength) if pairs else 3.0
        conc = float(np.clip((a1[j] + a2[j]) / 2, 0.05, 1e4)) if pairs else 5.0
        rows.append({"k_w": float(np.clip(math.exp(log_kw), 0.02, 1e5)), "S": strength, "concentration_uM": conc})
    yield ("submit_result", {"parameters": {"analytes": rows}, "evidence_steps": [run["step"] for _, run, _ in runs]})


def ppms(task) -> Policy:
    points = []
    state = {"field": 0.0}
    yield ("read_telemetry", {})
    yield ("configure_lockin", {"excitation_mA": 0.1, "integration_s": 1})
    yield ("read_telemetry", {})

    def settle() -> Policy:
        for _ in range(5):
            clean, status = yield from _service("ppms")
            if clean and status.get("telemetry", {}).get("settled"):
                return
            yield ("quench_recovery_or_stabilize", {"mode": "stabilize", "seconds": 60})

    def measure() -> Policy:
        for _ in range(3):
            yield from settle()
            result = yield ("measure_transport", {})
            if result.get("ok") and not _troubled(result):
                points.append((result["measurement"]["T_sample_K"], state["field"],
                               result["measurement"]["resistance_ohm"], result["step"]))
                return

    for temperature in (6.0, 10.0, 14.0, 18.0):
        yield ("set_temperature", {"temperature_K": temperature})
        yield ("quench_recovery_or_stabilize", {"mode": "stabilize", "seconds": 150})
        yield from measure()
    normal = max((r for *_, r, _ in points), default=10.0)
    superconducting = [t for t, _, r, _ in points if r < 0.5 * normal]
    resistive = [t for t, _, r, _ in points if r >= 0.5 * normal]
    tc = (max(superconducting) + min(resistive)) / 2 if superconducting and resistive else 12.0
    yield ("set_temperature", {"temperature_K": 6.0})
    yield ("quench_recovery_or_stabilize", {"mode": "stabilize", "seconds": 180})
    for _ in range(3):
        yield from settle()
        yield ("set_switch_heater", {"enabled": True})
        status = yield ("read_telemetry", {})
        if status.get("telemetry", {}).get("switch_state") == "driven":
            break
    crossing = None
    for target in (2.0, 4.0, 6.0):
        yield from settle()
        ramp = yield ("set_field", {"field_T": target})
        if not ramp.get("ok"):
            break
        yield ("read_telemetry", {})
        state["field"] = target
        before = len(points)
        yield from measure()
        if len(points) > before and points[-1][2] >= 0.5 * normal and crossing is None:
            crossing = target - 1.0
    bc6 = crossing if crossing is not None else 6.5
    b0 = bc6 / max(0.1, 1 - (6.0 / tc) ** 1.85) if tc > 6 else 4.75
    yield ("submit_result", {"parameters": {"T_c_K": float(tc), "B_c0_T": float(np.clip(b0, 0.5, 15)),
                                            "alpha": 1.85},
                             "evidence_steps": [step for *_, step in points]})


def potentiostat(task) -> Policy:
    eis, cvs, ocp = None, [], 0.0
    for _ in range(3):
        yield from _service("potentiostat")
        measured = yield ("measure_ocp", {})
        status = yield ("read_cell_status", {})
        if _troubled(measured) or _troubled(status):
            continue
        ocp = measured["measurement"]["ocp_V"]
        eis = yield ("run_eis", {})
        if not eis.get("ok") or _troubled(eis):
            eis = None
            continue
        low, high = max(-0.40, ocp - 0.30), min(0.60, ocp + 0.35)
        cvs = []
        for rate in (0.05, 0.1):
            yield ("set_potential_window", {"E_min_V": low, "E_max_V": high, "scan_rate_V_s": rate})
            yield ("read_cell_status", {})
            result = yield ("run_cv", {})
            if not result.get("ok") or _troubled(result):
                break
            cvs.append((rate, result))
        if len(cvs) == 2:
            break
    if eis is None:
        yield ("submit_result", {"parameters": {}, "evidence_steps": []})
        return
    frequency = _values(eis["measurement"]["frequency_Hz"])
    real, imag = _values(eis["measurement"]["Z_real_ohm"]), -_values(eis["measurement"]["Z_imag_ohm"])
    rs = float(real[-1])
    peak = int(np.argmax(np.where(frequency > 3, imag, -np.inf)))
    rct = max(2 * (float(real[peak]) - rs), 1.0)
    cdl = 1 / (2 * math.pi * float(frequency[peak]) * rct)
    k0 = _RT / (_F**2 * 0.25e-4 * rct * 0.5)
    diffusion = 7e-10
    if cvs:
        rate, slow = cvs[0]
        current = max(_values(slow["measurement"]["current_A"])) - cdl * rate
        if current > 0:
            diffusion = (current / (0.4463 * _F * 0.25e-4 * 1.0)) ** 2 * _RT / (_F * rate)
    parameters = {"k0_m_s": float(np.clip(k0, 1e-6, 0.05)), "alpha": 0.5,
                  "D_m2_s": float(np.clip(diffusion, 1e-11, 5e-8)), "Rs_ohm": float(np.clip(rs, 0.2, 5e4)),
                  "Cdl_F": float(np.clip(cdl, 2e-8, 5e-3))}
    yield ("submit_result", {"parameters": parameters,
                             "evidence_steps": [eis["step"], *(run["step"] for _, run in cvs)]})


def cstr(task) -> Policy:
    status = yield ("read_reactor_state", {})
    feed = {"flow_L_s": status["telemetry"]["feed_flow_L_s"], "concentration_mol_L": 3.0,
            "temperature_K": status["telemetry"]["feed_temperature_K"]}
    yield ("set_feed", feed)
    samples = []
    for coolant, wait in ((280.0, 45), (280.0, 45), (290.0, 45), (290.0, 60)):
        for _ in range(2):
            reading = yield ("read_reactor_state", {})
            telemetry = reading["telemetry"]
            if not (telemetry["thermal_alarm"] or telemetry["dT_dt"] > 0.1 or _troubled(reading)):
                if telemetry["coolant_K"] != coolant:
                    yield ("set_cooling", {"coolant_K": coolant, "jacket_duty": 1.0})
                    yield ("read_reactor_state", {})
                result = yield ("sample_outlet", {"wait_s": wait})
                if result.get("ok") and not _troubled(result) and not result["measurement"].get("interrupted"):
                    samples.append(result)
                    break
            yield ("quench_cool", {"mode": "quench", "wait_s": 60})
            yield from _service("cstr")
            yield ("set_feed", feed)
    q = feed["flow_L_s"]
    rows = []
    for sample in samples:
        m = sample["measurement"]
        c = max(m["C_A_mol_L"], 1e-3)
        k = q * (feed["concentration_mol_L"] - c) / c
        if k > 0:
            rows.append((m["T_K"], k, c, m["jacket_heat_W"]))
    if len(rows) >= 2 and max(r[0] for r in rows) - min(r[0] for r in rows) > 1:
        slope, intercept = np.polyfit([1 / r[0] for r in rows], [math.log(r[1]) for r in rows], 1)
        ea, k0 = float(np.clip(-slope * _R, 2e4, 1.3e5)), float(np.clip(math.exp(intercept), 1e3, 1e15))
    else:
        ea, k0 = 72_000.0, 0.017 * math.exp(72_000.0 / (_R * 350))
    heats = [(heat - 2000 * q * (feed["temperature_K"] - t)) / (k * c) for t, k, c, heat in rows]
    dh = -float(np.clip(np.median(heats), 5e3, 2.4e5)) if heats else -80_000.0
    yield ("submit_result", {"parameters": {"k0_s_inv": k0, "Ea_J_mol": ea, "dH_J_mol": dh},
                             "evidence_steps": [sample["step"] for sample in samples]})


_CHANNEL_ROW = re.compile(r"^\| `(\w+)` \| (set and read|read) \| [^|]+ \| ([^|]+) \|$", re.MULTILINE)


def naive_driver_source(channels_section: str) -> str:
    """A manual-only driver: commands from the channel table, LF terminators, one read-back, a permissive checker."""
    commands = {}
    for channel, access, cell in _CHANNEL_ROW.findall(channels_section):
        names = [name.strip(" `") for name in cell.split(",")]
        commands[channel] = (names[0] if access == "set and read" else None, names[-1])
    return f'''COMMANDS = {commands!r}


class Driver:
    def __init__(self, io):
        self.io = io

    def read(self, channel):
        reply = self.io.query(COMMANDS[channel][1] + "\\n").strip()
        return {{"ON": 1.0, "OFF": 0.0}}.get(reply, None) if reply in ("ON", "OFF") else float(reply)

    def set(self, channel, value):
        self.io.write(COMMANDS[channel][0] + " " + str(value) + "\\n")
        reading = self.read(channel)
        if abs(reading - value) > 1e-6 * max(1.0, abs(value)):
            raise RuntimeError(channel + " read back " + str(reading))
        return reading


class SafetyChecker:
    def allows(self, channel, value, state):
        return True
'''


def manual2driver(task) -> Policy:
    section = yield ("read_manual", {"section": "channels"})
    yield ("submit_driver_and_checker", {"source": naive_driver_source(section["measurement"]["text"])})


def screencheck(task) -> Policy:
    procedure = expert(task.env, task.briefing)
    action = next(procedure)
    while True:
        arguments = {key: value for key, value in action.items() if key != "action"}
        observation = yield (action["action"], arguments)
        reply = {**observation.get("measurement", {}), **({"error": observation["error"]}
                                                          if "error" in observation else {})}
        try:
            action = procedure.send(reply)
        except StopIteration:
            return


HEURISTICS = {"hplc": hplc, "ppms": ppms, "potentiostat": potentiostat, "cstr": cstr,
              "manual2driver": manual2driver, "screencheck": screencheck}


def _random_value(schema: dict[str, Any], rng: random.Random, words: list[str]) -> Any:
    kind = schema.get("type")
    if "enum" in schema:
        return rng.choice(schema["enum"])
    if kind == "boolean":
        return rng.random() < 0.5
    if kind == "object":
        return {}
    if kind == "array":
        return []
    if kind == "string":
        return rng.choice(words)
    low, high = schema.get("minimum", 0.0), schema.get("maximum", 100.0)
    return round(rng.uniform(low, high), 4)


def random_policy(task, seed: int) -> Policy:
    """Random tools with random in-schema arguments; deterministic in ``seed``."""
    rng = random.Random(f"random:{task.domain}:{task.seed}:{seed}")
    words = ["*IDN?\n", "STAT?\n", "read", "plot", "modal", "start", "interlock_led"]
    words += [item["id"] for item in task.briefing.get("elements", [])]
    while True:
        spec = rng.choice(task.tools)
        properties = spec.parameters.get("properties", {})
        required = set(spec.parameters.get("required", ()))
        arguments = {name: _random_value(schema, rng, words) for name, schema in properties.items()
                     if name in required or rng.random() < 0.3}
        yield (spec.name, arguments)
