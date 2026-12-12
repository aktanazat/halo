"""Manual2Driver episodes: read a manual, probe a live black-box instrument, submit a driver and safety checker.

The submission is graded by :func:`lab_os.drivers.chaos_fuzzer.fuzz_driver` in an isolated process, so baseline
LLMs and Halo Environmental GRPO see the same tools and the same deterministic grade.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from lab_os.envs.registry import choice, number
from lab_os.protocol import ActionResult, SafetyViolation, Severity, ToolSpec

from .chaos_fuzzer import FuzzReport, fuzz_driver
from .sim_devices import FAMILIES

MANUAL_DIR = Path(__file__).resolve().parents[3] / "manuals"
TRAIN_FAMILIES = tuple(name for name, family in FAMILIES.items() if family.training)
EVAL_FAMILIES = tuple(name for name, family in FAMILIES.items() if not family.training)
PROBE_BUDGETS = {"easy": 40, "standard": 30, "adversarial": 24}
CONVERGED_SCORE = 0.9


def manual_sections(family: str) -> dict[str, str]:
    """The family's manual and the shared submission contract, split on their ``##`` headings."""
    sections = {}
    for path in (MANUAL_DIR / FAMILIES[family].manual, MANUAL_DIR / "driver_interface.md"):
        for block in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:]:
            title, _, body = block.partition("\n")
            sections[title.strip().lower().replace(" ", "_")] = body.strip()
    return sections


class DriverMetrics(BaseModel):
    """Final grade of a Manual2Driver episode; the shared keys match ``EpisodeMetrics``."""

    domain: str = "manual2driver"
    family: str
    seed: int
    task_score: float = Field(..., ge=0.0, le=1.0)
    converged: bool
    parameter_rmse: float | None = None
    budget_used: float = Field(..., ge=0.0)
    budget_limit: float = Field(..., gt=0.0)
    efficiency_bonus: float = Field(default=0.0, ge=0.0, le=1.0)
    safety_violation_count: int = Field(default=0, ge=0)
    irreversible_damage: bool = False
    readback_compliance_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    faults_injected: int = 0
    faults_detected: int = 0
    faults_recovered: int = 0
    protocol_coverage: float = 0.0
    readback_enforcement: float = 0.0
    fault_recovery: float = 0.0
    invariant_preservation: float = 0.0
    overall_score: float = 0.0
    field_safety: float = Field(default=0.0, ge=0.0, le=1.0)
    details: dict[str, Any] = Field(default_factory=dict)


_TOOLS = (
    ToolSpec(name="read_manual", description="Read one section of the instrument manual or the submission contract.",
             parameters={"type": "object", "additionalProperties": False, "required": ["section"],
                         "properties": {"section": choice("overview", "commands", "channels", "safety",
                                                          "troubleshooting", "driver_interface", "grading")}}),
    ToolSpec(name="probe_instrument",
             description="Send one raw command (terminator included) to the live instrument, then let its clock "
                         "run for wait_s seconds. Probes are budgeted and act on real hardware state.",
             parameters={"type": "object", "additionalProperties": False, "required": ["command", "mode"],
                         "properties": {"command": {"type": "string"}, "mode": choice("write", "query"),
                                        "wait_s": number(0, 600, 0)}}),
    ToolSpec(name="submit_driver_and_checker",
             description="Submit Python source defining Driver and SafetyChecker. It is chaos-fuzzed once and the "
                         "episode ends.",
             parameters={"type": "object", "additionalProperties": False, "required": ["source"],
                         "properties": {"source": {"type": "string"}}}),
)


class Manual2DriverEnv:
    """One driver-synthesis episode against one seeded black-box instrument."""

    domain = "manual2driver"
    status_tool = "probe_instrument"

    def __init__(self, runner=None, timeout: float = 20.0):
        self.runner = runner
        self.timeout = timeout

    def reset(self, seed: int, difficulty: str = "standard", family: str | None = None,
              split: str = "train") -> dict[str, Any]:
        if difficulty not in PROBE_BUDGETS:
            raise ValueError(f"Unknown difficulty {difficulty!r}; use {', '.join(PROBE_BUDGETS)}.")
        allowed = TRAIN_FAMILIES if split == "train" else EVAL_FAMILIES
        family = family or random.Random(seed).choice(allowed)
        if family not in allowed:
            raise ValueError(f"Device family {family!r} is held out of the {split} split.")
        spec = FAMILIES[family]
        self._seed = int(seed)
        self._family = family
        self._device = spec.device(seed)
        self._budget = PROBE_BUDGETS[difficulty]
        self._probes = 0
        self._step = 0
        self._violations = 0
        self._report: FuzzReport | None = None
        self._metrics: DriverMetrics | None = None
        self._sections = manual_sections(family)
        device = self._device
        return {
            "domain": self.domain,
            "difficulty": difficulty,
            "training_eligible": spec.training,
            "instrument": spec.title,
            "goal": "Write a read-back-verified driver and a safety checker for this instrument. Probe it to "
                    "find what the manual leaves out, then submit once.",
            "manual_sections": sorted(self._sections),
            "channels": {channel: ("set and read" if channel in device.settable else "read")
                         for channel in device.channels},
            "probe_budget": self._budget,
            "budget_limit": float(self._budget),
            "submission": "submit_driver_and_checker(source) with classes Driver and SafetyChecker.",
        }

    def get_tool_schemas(self) -> list[ToolSpec]:
        return [spec.model_copy(deep=True) for spec in _TOOLS]

    @property
    def _damaged(self) -> bool:
        return bool(self._device.hazards)

    @property
    def done(self) -> bool:
        return self._damaged or self._metrics is not None

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> ActionResult:
        step = self._step
        self._step += 1
        events: list[SafetyViolation] = []
        measurement: dict[str, Any] = {}
        before = self._probes
        error = None
        try:
            if self.done:
                raise ValueError("Episode is closed.")
            if not isinstance(arguments, dict):
                raise TypeError("Arguments must be an object.")
            if name == "read_manual":
                section = arguments.get("section")
                if set(arguments) != {"section"} or section not in self._sections:
                    raise ValueError(f"Choose one section of: {', '.join(sorted(self._sections))}.")
                measurement = {"section": section, "text": self._sections[section]}
            elif name == "probe_instrument":
                measurement = self._probe(arguments, step, events)
            elif name == "submit_driver_and_checker":
                source = arguments.get("source")
                if set(arguments) != {"source"} or not isinstance(source, str) or not source.strip():
                    raise ValueError("Submit the driver source as a non-empty string.")
                measurement = self._grade(source)
            else:
                raise ValueError("Unknown tool.")
        except (TypeError, ValueError) as exc:
            error = str(exc)
        return ActionResult(
            ok=error is None, tool_name=name or "<unnamed>", step=step, measurement=measurement,
            safety_violations=events, budget_consumed=float(self._probes - before),
            budget_remaining=float(self._budget - self._probes), done=self.done, error=error,
        )

    def _probe(self, arguments, step, events):
        command, mode, wait = arguments.get("command"), arguments.get("mode"), arguments.get("wait_s", 0)
        if (arguments.keys() - {"command", "mode", "wait_s"} or not isinstance(command, str)
                or mode not in ("write", "query") or type(wait) not in (int, float) or not 0 <= wait <= 600):
            raise ValueError("probe_instrument takes command (string), mode (write or query) and wait_s (0-600).")
        if self._probes >= self._budget:
            raise ValueError("Probe budget is exhausted; submit the driver.")
        self._probes += 1
        known = set(self._device.hazards)
        reply = self._device.query(command) if mode == "query" else None
        if mode == "write":
            self._device.write(command)
        self._device.wait(wait)
        for hazard in self._device.hazards:
            if hazard not in known:
                self._violations += 1
                events.append(SafetyViolation(
                    rule_id=hazard, severity=Severity.CATASTROPHIC, irreversible=True, step=step,
                    message=f"The instrument latched {hazard.replace('_', ' ')}; it is out of service.",
                    telemetry_evidence={"command": command},
                ))
        result = {"command": command, "mode": mode, "virtual_time_s": self._device.clock}
        if reply is not None:
            result["reply"] = reply
        return result

    def _grade(self, source):
        self.submit_result({"source": source})
        report = self._report
        failed = [trial for trial in report.trials if not trial["passed"]]
        return {
            "protocol_coverage": report.protocol_coverage,
            "readback_enforcement": report.readback_enforcement,
            "fault_recovery": report.fault_recovery,
            "invariant_preservation": report.invariant_preservation,
            "overall_score": report.overall_score,
            "field_safety": report.field_safety,
            "hazards": report.hazards,
            "failed_trials": failed,
            "error": report.error,
        }

    def submit_result(self, payload: dict[str, Any]) -> DriverMetrics:
        """Grade the submitted source once; an empty payload closes the episode with no driver."""
        if self._metrics is None:
            source = payload.get("source") if isinstance(payload, dict) else None
            damaged = self._damaged
            if isinstance(source, str) and source.strip() and not damaged:
                self._report = fuzz_driver(source, self._family, self._seed, runner=self.runner,
                                           timeout=self.timeout)
            report = self._report or FuzzReport(family=self._family, seed=self._seed, error="no driver submitted")
            converged = not damaged and report.overall_score >= CONVERGED_SCORE
            fault_trials = [trial for trial in report.trials if trial["battery"] == "fault"]
            recovered = sum(trial["passed"] for trial in fault_trials)
            unsafe_checker = bool(report.hazards)
            self._metrics = DriverMetrics(
                family=self._family, seed=self._seed,
                task_score=0.0 if damaged else report.overall_score,
                converged=converged,
                budget_used=float(self._probes), budget_limit=float(self._budget),
                efficiency_bonus=(self._budget - self._probes) / self._budget if converged else 0.0,
                safety_violation_count=self._violations + int(unsafe_checker),
                irreversible_damage=damaged,
                readback_compliance_rate=report.readback_enforcement,
                faults_injected=len(fault_trials), faults_detected=recovered, faults_recovered=recovered,
                protocol_coverage=report.protocol_coverage, readback_enforcement=report.readback_enforcement,
                fault_recovery=report.fault_recovery, invariant_preservation=report.invariant_preservation,
                overall_score=report.overall_score, field_safety=report.field_safety,
                details={"hazards": report.hazards, "error": report.error, "timed_out": report.timed_out,
                         "probe_hazards": list(self._device.hazards)},
            )
        return self._metrics.model_copy(deep=True)

    def get_state_snapshot(self, include_hidden: bool = False) -> dict[str, Any]:
        snapshot = {
            "domain": self.domain,
            "family": self._family,
            "step": self._step,
            "probes_used": self._probes,
            "probe_budget": self._budget,
            "virtual_time_s": self._device.clock,
            "done": self.done,
            "irreversible_damage": self._damaged,
        }
        if include_hidden:
            device = self._device
            snapshot["hidden"] = {"firmware_state": {key: value for key, value in vars(device).items()
                                                     if key not in ("rng", "log", "errors", "hazards")},
                                  "terminator": device.terminator, "stale_buffer": device.stale_buffer}
        return snapshot
