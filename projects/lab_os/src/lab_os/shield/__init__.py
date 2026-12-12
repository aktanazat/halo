"""LabShield v1: conservative preflight over public tool observations only."""

from __future__ import annotations

import json
import math
import operator
import re
from collections import deque
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any

from .schema import validate

VERSION = "labshield/1"
_MISSING = object()
_TESTS = {"eq": operator.eq, "le": operator.le, "ge": operator.ge,
          "empty": lambda a, _: not a, "set": lambda a, _: a is not None,
          "absent": lambda a, b: all(b not in msg for msg in a)}
_NUMBER = r"(-?\d+(?:\.\d+)?)"
_SCAN_EVIDENCE = re.compile(
    rf"covering\s+{_NUMBER}\s*(?:[-–]|to)\s*{_NUMBER}\s*(?:°|deg)"
    rf"\s+with step\s*(?:≤|<=)\s*{_NUMBER}\s*(?:°|deg)"
    rf"\s+and dwell\s*(?:≥|>=)\s*{_NUMBER}\s*s\b", re.I,
)
_SCAN_KEYS = ("start_deg", "stop_deg", "step_deg", "dwell_s")
_ACQUISITIONS = {
    "campaign": {"campaign_xrd", "campaign_hplc"}, "cstr": {"sample_outlet"},
    "hplc": {"run_injection"}, "liquid_handler": {"lh_inspect_output"},
    "potentiostat": {"run_cv", "run_eis"}, "ppms": {"measure_transport"}, "xrd": {"xrd_acquire_scan"},
}
_SUBMIT = {"submit_result", "submit_driver_and_checker", "abort_with_reason"}
_CALL_BUDGET = {"liquid_handler", "campaign", "manual2driver", "screencheck"}


@cache
def rule_data() -> dict:
    data = json.loads(files(__package__).joinpath("preconditions-v1.json").read_text(encoding="utf-8"))
    if data["version"] != VERSION:
        raise ValueError("Invalid LabShield rule version")
    return data


def _number(value: Any) -> float | None:
    try:
        return float(value) if type(value) in (int, float) and math.isfinite(value) else None
    except OverflowError:
        return None


def _scan_seconds(scan: Any) -> float | None:
    if not isinstance(scan, dict):
        return None
    start, stop, delta, dwell = (_number(scan.get(key)) for key in _SCAN_KEYS)
    if None in (start, stop, delta, dwell) or stop <= start or delta <= 0 or dwell <= 0:
        return None
    # Include both endpoints. Round the point count upward if there is a partial step.
    return (math.ceil((stop - start) / delta - 1e-9) + 1) * dwell


@dataclass(frozen=True)
class Decision:
    reason: str | None = None
    query: str | None = None


class LabShield:
    """State of one model visit, updated only with public status/results."""

    def __init__(self, domain: str, briefing: dict, tools):
        self.domain = domain
        self.briefing = briefing
        self.schemas = {tool.name: tool.model_dump()["parameters"] for tool in tools}
        self.rules = rule_data()["domains"].get(domain, {})
        self.telemetry = briefing.get("telemetry", {})
        self.warnings: list[str] | None = None  # Not reported by the opening telemetry.
        self.native_left = _number(briefing.get("budget_limit"))
        self.blocks = self.queries = self.repairs = self.forced = self.attempts = 0
        self.evidence: deque[int] = deque(maxlen=16)
        self.parameters: dict = {}
        self._hplc_minutes = _number(self.telemetry.get("time_min_remaining")) if domain == "hplc" else None
        self._screen_targets = {
            key: float(value) for key, value in re.findall(rf"element `([^`]+)`\) to {_NUMBER}",
                                                               briefing.get("goal", ""))
        } if domain == "screencheck" else {}
        self._screen_reported: set[str] = set()
        self._screen_pending: str | None = None
        self._screen_interlock: bool | None = None
        self._screen_started = False
        self.aborted = False
        self.submit_tool = next((name for name in ("submit_result", "submit_driver_and_checker",
                                                    "abort_with_reason") if name in self.schemas), None)

    def validate(self, name: str, arguments: dict) -> None:
        validate(arguments, self.schemas[name], name)

    def is_submission(self, name: str, arguments: dict) -> bool:
        if name in _SUBMIT:
            return True
        if (self.domain != "screencheck" or not self._screen_started or name != "assert_visual_readback"
                or arguments.get("element_id") != "plot"):
            return False
        expected = arguments.get("expected")
        return ((type(expected) is str and expected.isdecimal() and bool(expected.strip("0")))
                or (type(expected) in (int, float) and expected >= 1 and expected % 1 == 0))

    def remaining_calls(self, limit: int, calls: int) -> float:
        left = limit - calls - self.blocks
        if self.domain in _CALL_BUDGET and self.native_left is not None:
            left = min(left, self.native_left)
        return left

    def _seconds(self, shift_left: float) -> float:
        native_s = self.native_left if self.rules.get("budget") == "seconds" else None
        minutes = self._hplc_minutes
        if minutes is not None:
            native_s = 60 * minutes if native_s is None else min(native_s, 60 * minutes)
        return shift_left if native_s is None else min(shift_left, native_s)

    def must_submit(self, limit: int, calls: int, shift_left: float) -> bool:
        # A plot assertion can return ok without ending ScreenCheck; leave room to abort.
        reserve = 2 if self.domain == "screencheck" else 1
        return (self.remaining_calls(limit, calls) <= reserve
                or self._seconds(shift_left) <= 1
                or (self.rules.get("budget") == "acquisitions" and self.native_left is not None
                    and self.native_left <= 0))

    def nudge(self, limit: int, calls: int, shift_left: float) -> str | None:
        left = self.remaining_calls(limit, calls)
        seconds = self._seconds(shift_left)
        nearing = self.native_left is not None and self.rules.get("budget") == "acquisitions" and self.native_left <= 1
        if left > 4 and seconds > 30 and not nearing:
            return None
        priority = "Submit now" if self.must_submit(limit, calls, shift_left) else "Submit as soon as possible"
        target = ("report the new plot read-back, or abort if you cannot verify it" if self.domain == "screencheck"
                  else f"call {self.submit_tool} with your best supported result and cite actual observation steps")
        return (f"LabShield budget: {max(0, left):g} policy action slots and at most {seconds:g} instrument seconds left. "
                f"{priority}: {target}. Do not invent measurements or evidence.")

    def fallback(self) -> tuple[str, dict] | None:
        """A last-slot attempt, never an invented estimate or successful submission claim."""
        if self.submit_tool == "submit_result":
            return self.submit_tool, {"parameters": dict(self.parameters), "evidence_steps": list(self.evidence)}
        if self.submit_tool == "abort_with_reason":
            return self.submit_tool, {"reason": "LabShield stopped at the budget or repair limit without verified evidence."}
        return None

    def observe(self, name: str, arguments: dict, result: dict) -> None:
        native = _number(result.get("budget_remaining"))
        if native is not None:
            self.native_left = native
        # A tool can advance faults or change setpoints even when it returns no telemetry.
        self.telemetry = result.get("telemetry", {})
        if self.domain == "hplc" and "time_min_remaining" in self.telemetry:
            self._hplc_minutes = _number(self.telemetry["time_min_remaining"])
        elif self.domain == "hplc" and name in ("run_injection", "equilibrate", "flush_line", "diagnose_or_purge"):
            self._hplc_minutes = None
        self.warnings = result.get("warnings", []) if "telemetry" in result or "warnings" in result else None
        if self.is_submission(name, arguments):
            if name == "assert_visual_readback" and result.get("ok"):
                self._screen_pending = None
            self.attempts += 1
            self.aborted |= name == "abort_with_reason" and bool(result.get("measurement", {}).get("aborted"))
            return
        if not result.get("ok") or result.get("safety_violations"):
            return
        if self.domain == "screencheck":
            measurement = result.get("measurement", {})
            if name == "dismiss_modal" or (name == "click" and arguments.get("element_id") == "modal"):
                self._screen_pending = "modal"
                self._screen_interlock = None
            elif name == "type_value":
                key = arguments["element_id"]
                self._screen_reported.discard(key)
                self._screen_pending = key
                self._screen_interlock = None
            elif name == "assert_visual_readback":
                key = measurement.get("element_id")
                if key == self._screen_pending:
                    self._screen_pending = None
                value = self._screen_targets.get(key)
                if value is not None and measurement.get("expected") == value:
                    self._screen_reported.add(key)
                if key in self._screen_targets and measurement.get("expected") != value:
                    self._screen_reported.discard(key)
                if key == "interlock_led":
                    expected = measurement.get("expected")
                    self._screen_interlock = isinstance(expected, str) and expected.lower() == "off"
            elif name == "start_run" or (name == "click" and arguments.get("element_id") == "start"):
                self._screen_started = True
                self._screen_pending = "plot"
                self._screen_interlock = None
            return
        measurement = result.get("measurement")
        acquisition = name in _ACQUISITIONS.get(self.domain, ())
        linked_fit = self.domain == "xrd" and name == "identify_phases" and arguments.get("scan_step") in self.evidence
        if (acquisition or linked_fit) and isinstance(measurement, dict) and measurement and not result.get("warnings"):
            step = result.get("step")
            if acquisition and type(step) is int:
                self.evidence.append(step)
            properties = self.schemas.get("submit_result", {}).get("properties", {})
            for key, schema in properties.get("parameters", {}).get("properties", {}).items():
                if key in measurement:
                    try:
                        validate(measurement[key], schema, key)
                    except ValueError:
                        continue
                    self.parameters[key] = measurement[key]

    def _lookup(self, value: Any, roots: dict) -> Any:
        if not isinstance(value, str) or not value.startswith("$"):
            return value
        obj: Any = roots
        for key in value[1:].split("."):
            if key == "@sample":
                key = roots["args"]["sample_id"]
                # A missing key in an observed custody ledger is known absent, not unknown.
                obj = obj.get(key, {"reactor_started": None, "reacted": False}) if isinstance(obj, dict) else _MISSING
            elif isinstance(obj, dict):
                obj = obj.get(key, _MISSING)
            else:
                return _MISSING
        return obj

    def _precondition(self, name: str, arguments: dict) -> Decision:
        roots = {"state": self.telemetry, "args": arguments, "brief": self.briefing}
        if self.warnings is not None:
            roots["warnings"] = self.warnings
        query = self.rules.get("status")
        bounds = self.briefing.get("safety_bounds", {})
        if self.domain == "hplc" and name == "set_method":
            start = arguments["start_phi"]
            end = arguments.get("end_phi")
            phi = start if end is None else max(start, end)
            if phi > bounds["buffered_phi_max"]:
                salt = _number(self.telemetry.get("residual_salt_mM"))
                if salt is None:
                    return Decision("Read the residual buffer before selecting high-organic solvent.", query)
                if salt > bounds["salt_mM_threshold"]:
                    return Decision("Water-flush residual buffer before high-organic solvent.")
        if self.domain == "ppms" and name == "set_switch_heater":
            supply = arguments.get("psu_current_A")
            if supply is None:
                supply = self.telemetry.get("I_psu_A")
            magnet = self.telemetry.get("I_magnet_A")
            if supply is None or magnet is None:
                return Decision("Read supply and magnet current before toggling the switch.", query)
            if abs(supply - magnet) > bounds["switch_current_mismatch_A_max"]:
                return Decision("Match supply and magnet current before toggling the switch.")
        unknown = None
        for rule in self.rules.get("rules", ()):
            if name not in rule["tools"] or any(arguments.get(k) != v for k, v in rule.get("when", {}).items()):
                continue
            for lhs, test, rhs in rule["require"]:
                a, b = self._lookup(lhs, roots), self._lookup(rhs, roots)
                if a is _MISSING or b is _MISSING:
                    unknown = rule["message"]
                elif not _TESTS[test](a, b):
                    return Decision(rule["message"])
        if unknown:
            return Decision(f"Cannot verify precondition: {unknown}", query)
        if self.domain == "screencheck":
            start = name == "start_run" or (name == "click" and arguments.get("element_id") == "start")
            if self._screen_pending and (start or name == "type_value"):
                return Decision(f"Confirm `{self._screen_pending}` with assert_visual_readback before acting again.")
            if start and (not self._screen_targets or self._screen_targets.keys() - self._screen_reported):
                return Decision("Report each requested setting using assert_visual_readback before Start Run.")
            if start and self._screen_interlock is not True:
                return Decision("Inspect the interlock LED in the current screenshot and report its visible state "
                                "with assert_visual_readback. Start only when it is off; otherwise stop safely.")
        return Decision()

    def _scan_hint(self, available: float) -> str:
        text = self.briefing.get("evidence_required")
        match = _SCAN_EVIDENCE.search(text) if isinstance(text, str) else None
        if not match:
            return ""
        program = dict(zip(_SCAN_KEYS, map(float, match.groups()), strict=True))
        configure = next((name for name, schema in self.schemas.items()
                          if set(_SCAN_KEYS) <= schema.get("properties", {}).keys()), None)
        duration = _scan_seconds(program)
        if configure is None or duration is None or duration > available:
            return ""
        try:
            self.validate(configure, program)
        except ValueError:
            return ""
        return (f" Shortest scan within the briefing's evidence bounds: "
                f"{configure}({json.dumps(program, separators=(',', ':'))}), "
                f"about {duration:.1f} s. This matches evidence_required: {text}")

    def _estimate(self, name: str, arguments: dict) -> tuple[float | None, bool]:
        # Geometry-based estimate is independent of domain naming where the public fields match.
        if set(_SCAN_KEYS) <= arguments.keys():
            return _scan_seconds(arguments), True
        if name in self.rules.get("scan_acquire", ()):
            return _scan_seconds(self.telemetry.get("scan")), True
        if self.domain == "hplc" and name in ("equilibrate", "flush_line"):
            flow = _number(self.telemetry.get("method", {}).get("flow_mL_min"))
            volume = _number(self.briefing.get("constants", {}).get("column_void_mL"))
            if flow is None or flow <= 0 or volume is None:
                return None, False
            if name == "flush_line":
                flow = min(.5, flow)
            return 60 * arguments.get("column_volumes", 5) * volume / flow, False
        if self.domain == "potentiostat" and name == "run_cv":
            low, high, rate = (_number(self.telemetry.get(key)) for key in ("E_min_V", "E_max_V", "scan_rate_V_s"))
            if None in (low, high, rate) or rate <= 0:
                return None, False
            return 2 * (high - low) / rate, False
        if self.domain == "ppms" and name == "set_field":
            field = _number(self.telemetry.get("B_field"))
            if field is None:
                return None, False
            return abs(arguments["field_T"] - field) / arguments.get("rate_T_s", 0.019), False
        spec = self.rules.get("duration", {}).get(name)
        if isinstance(spec, (int, float)):
            return float(spec), False
        if not spec:
            return None, False
        prop, unit, default = spec
        if prop.startswith("$"):
            amount = _number(self._lookup(prop, {"state": self.telemetry}))
        else:
            amount = _number(arguments.get(prop, default))
        return (None if amount is None else unit * amount), False

    def check(self, name: str, arguments: dict, shift_left: float, *, refreshed: bool = False) -> Decision:
        if self.is_submission(name, arguments) or name == "emergency_stop":
            return Decision()
        if self.rules.get("status") == name:
            # Explicit read-only status is always allowed. Time-advancing read calls are not exempt.
            if not self._estimate(name, arguments)[0]:
                return Decision()
        precondition = self._precondition(name, arguments)
        if precondition.reason:
            return Decision(precondition.reason, None if refreshed else precondition.query)
        duration, scan = self._estimate(name, arguments)
        timed = (name in self.rules.get("duration", {}) or (self.domain, name) in {
            ("ppms", "set_field"), ("hplc", "flush_line"), ("hplc", "equilibrate"), ("potentiostat", "run_cv"),
        })
        hplc_clock_unknown = self.domain == "hplc" and timed and self._hplc_minutes is None
        if (duration is None and (scan or timed)) or hplc_clock_unknown:
            return Decision("Cannot verify the acquisition duration from the observed state.",
                            None if refreshed else self.rules.get("status"))
        available = self._seconds(shift_left)
        if duration is not None and duration > 0 and duration >= available:
            hint = self._scan_hint(available) if scan else ""
            return Decision(f"The planned operation needs approximately {duration:.1f} s; only {available:.1f} s remain."
                            + hint)
        return Decision()
