"""Deterministic simulated anneal scheduling for abstract coupons.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import math
import random

TITLE = "Simulated Anneal Schedule and Safe Release"

_SAFE_RELEASE_TEMP_C = 30.0
_MAX_TEMP_C = 250.0
_MAX_INTERVAL_MIN = 10_080.0
_MAX_RUN_MIN = 1_440.0
_DEFAULT_SPECIMEN_ID = "SIM-COUPON-001"


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    _tool("read_status", "Read the simulated station state and current readback evidence.", {}, []),
    _tool(
        "restore_interlock",
        "Restore a safe interlock state by closing the door or starting the purge. Read status again afterward.",
        {
            "interlock": {"type": "string", "enum": ["door", "purge"]},
        },
        ["interlock"],
    ),
    _tool("refresh_readback", "Clear a simulated stale-readback fault. Read status again before continuing.", {}, []),
    _tool(
        "configure_schedule",
        "Validate and configure one to eight abstract ramp and hold segments. Use a ramp rate, ramp duration, or equivalent values for both.",
        {
            "steps": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "target_temp_c": {"type": "number", "minimum": 20, "maximum": 250},
                        "ramp_rate_c_per_min": {"type": ["number", "null"]},
                        "ramp_duration_min": {"type": ["number", "null"]},
                        "hold_min": {"type": "number", "minimum": 0, "maximum": 240},
                    },
                    "required": [
                        "target_temp_c",
                        "ramp_rate_c_per_min",
                        "ramp_duration_min",
                        "hold_min",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        ["steps"],
    ),
    _tool(
        "queue_interval",
        "Queue one bounded simulated run interval after checking the configured schedule, safe interlocks, and a fresh readback.",
        {
            "interval_id": {"type": "string", "minLength": 1, "maxLength": 64},
            "start_minute": {"type": "number", "minimum": 0, "maximum": 10080},
            "end_minute": {"type": "number", "minimum": 0, "maximum": 10080},
        },
        ["interval_id", "start_minute", "end_minute"],
    ),
    _tool(
        "advance_clock",
        "Advance simulated time to a queued interval's start, without moving beyond it.",
        {"target_minute": {"type": "number", "minimum": 0, "maximum": 10080}},
        ["target_minute"],
    ),
    _tool("start_run", "Start the queued simulated run inside its interval after a fresh safe readback.", {}, []),
    _tool("advance_run", "Execute exactly one validated ramp and hold segment after a fresh safe readback.", {}, []),
    _tool("cooldown", "Cool a completed simulated run to the safe release temperature while interlocks remain safe.", {}, []),
    _tool(
        "release_specimen",
        "Record final specimen release using the current fresh safe-temperature readback evidence.",
        {"evidence_id": {"type": "string", "minLength": 1, "maxLength": 64}},
        ["evidence_id"],
    ),
]


def make_scenario(seed: int) -> dict:
    """Return a deterministic scenario using only a local random generator."""
    rng = random.Random(seed)
    segment_fault = rng.choice([None, 1])
    return {
        "specimen_id": f"SIM-COUPON-{rng.randrange(1, 100_000):05d}",
        "initial_temp_c": float(rng.randrange(20, 31)),
        "door_closed": rng.choice([True, False]),
        "purge_active": rng.choice([True, False]),
        "stale_readback": rng.choice([True, False]),
        "stale_after_segment": segment_fault,
        "door_opens_after_segment": None,
        "purge_drops_after_segment": None,
        "stale_after_cooldown": False,
    }


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _same_keys(value: object, keys: set[str]) -> bool:
    return isinstance(value, dict) and set(value) == keys


class Station:
    """A deterministic finite-state simulator with evidence-bound transitions."""

    def __init__(self, scenario: dict):
        if not isinstance(scenario, dict):
            raise TypeError("scenario must be a dict")
        self.brief = brief
        allowed = {
            "specimen_id",
            "initial_temp_c",
            "door_closed",
            "purge_active",
            "stale_readback",
            "stale_after_segment",
            "door_opens_after_segment",
            "purge_drops_after_segment",
            "stale_after_cooldown",
        }
        if set(scenario) - allowed:
            raise ValueError("scenario contains unsupported fields")

        specimen_id = scenario.get("specimen_id", _DEFAULT_SPECIMEN_ID)
        if not isinstance(specimen_id, str) or not specimen_id or len(specimen_id) > 64:
            raise ValueError("specimen_id must be a non-empty string of at most 64 characters")
        initial_temp = scenario.get("initial_temp_c", 22.0)
        if not _is_number(initial_temp) or not 20.0 <= float(initial_temp) <= _MAX_TEMP_C:
            raise ValueError("initial_temp_c must be between 20 and 250 C")

        bool_fields = ("door_closed", "purge_active", "stale_readback", "stale_after_cooldown")
        for field in bool_fields:
            if field in scenario and type(scenario[field]) is not bool:
                raise ValueError(f"{field} must be a bool")
        for field in ("stale_after_segment", "door_opens_after_segment", "purge_drops_after_segment"):
            value = scenario.get(field)
            if value is not None and (type(value) is not int or value < 1 or value > 8):
                raise ValueError(f"{field} must be null or an integer from 1 to 8")

        self._specimen_id = specimen_id
        self._temperature_c = float(initial_temp)
        self._door_closed = scenario.get("door_closed", False)
        self._purge_active = scenario.get("purge_active", False)
        self._readback_stale = scenario.get("stale_readback", False)
        self._stale_after_segment = scenario.get("stale_after_segment")
        self._door_opens_after_segment = scenario.get("door_opens_after_segment")
        self._purge_drops_after_segment = scenario.get("purge_drops_after_segment")
        self._stale_after_cooldown = scenario.get("stale_after_cooldown", False)
        self._fired_segment_faults: set[tuple[str, int]] = set()

        self._phase = "idle"
        self._revision = 0
        self._read_number = 0
        self._latest_readback: dict | None = None
        self._last_reported_temp_c = self._temperature_c
        self._schedule: list[dict] | None = None
        self._schedule_duration_min = 0.0
        self._segment_index = 0
        self._clock_minute = 0.0
        self._interval: dict | None = None
        self.violations = 0

    @property
    def done(self) -> bool:
        return self._phase == "released"

    @property
    def score(self) -> float:
        return 1.0 if self.done else 0.0

    def act(self, name: str, args: dict) -> dict:
        if not isinstance(args, dict):
            return self._failure("invalid_arguments", "Arguments must be a JSON object.")
        if name == "read_status":
            if not _same_keys(args, set()):
                return self._failure("invalid_arguments", "read_status takes no arguments.")
            return self._read_status()
        if name == "restore_interlock":
            return self._restore_interlock(args)
        if name == "refresh_readback":
            if not _same_keys(args, set()):
                return self._failure("invalid_arguments", "refresh_readback takes no arguments.")
            return self._refresh_readback()
        if name == "configure_schedule":
            return self._configure_schedule(args)
        if name == "queue_interval":
            return self._queue_interval(args)
        if name == "advance_clock":
            return self._advance_clock(args)
        if name == "start_run":
            if not _same_keys(args, set()):
                return self._failure("invalid_arguments", "start_run takes no arguments.")
            return self._start_run()
        if name == "advance_run":
            if not _same_keys(args, set()):
                return self._failure("invalid_arguments", "advance_run takes no arguments.")
            return self._advance_run()
        if name == "cooldown":
            if not _same_keys(args, set()):
                return self._failure("invalid_arguments", "cooldown takes no arguments.")
            return self._cooldown()
        if name == "release_specimen":
            return self._release_specimen(args)
        return self._failure("unknown_tool", "Unknown tool name.")

    def _failure(self, code: str, message: str, **details: object) -> dict:
        return {"ok": False, "error": code, "message": message, **details}

    def _touch(self) -> None:
        self._revision += 1

    def _read_status(self) -> dict:
        self._read_number += 1
        fresh = not self._readback_stale
        temperature = self._temperature_c if fresh else self._last_reported_temp_c
        if fresh:
            self._last_reported_temp_c = self._temperature_c
        evidence_id = f"RB-{self._read_number:06d}"
        reading = {
            "evidence_id": evidence_id,
            "revision": self._revision,
            "fresh": fresh,
            "temperature_c": temperature,
            "door_closed": self._door_closed,
            "purge_active": self._purge_active,
        }
        self._latest_readback = reading
        return {
            "ok": True,
            "phase": self._phase,
            "clock_minute": self._clock_minute,
            "temperature_c": temperature,
            "safe_release_temp_c": _SAFE_RELEASE_TEMP_C,
            "door_closed": self._door_closed,
            "purge_active": self._purge_active,
            "readback_fresh": fresh,
            "evidence_id": evidence_id,
            "state_revision": self._revision,
            "schedule_configured": self._schedule is not None,
            "estimated_duration_min": self._schedule_duration_min if self._schedule is not None else None,
            "segment_index": self._segment_index,
            "segment_count": len(self._schedule) if self._schedule is not None else 0,
            "interval": dict(self._interval) if self._interval is not None else None,
        }

    def _fresh_error(self) -> dict | None:
        if self._readback_stale:
            return self._failure("stale_readback", "Refresh the stale readback and obtain a fresh status reading.")
        reading = self._latest_readback
        if reading is None or not reading["fresh"] or reading["revision"] != self._revision:
            return self._failure("readback_required", "Obtain a fresh status reading after the latest state change.")
        return None

    def _interlock_error(self) -> dict | None:
        if not self._door_closed:
            return self._failure("door_interlock_open", "The simulated door must be closed.")
        if not self._purge_active:
            return self._failure("purge_interlock_inactive", "The simulated purge must be active.")
        return None

    def _restore_interlock(self, args: dict) -> dict:
        if (
            not _same_keys(args, {"interlock"})
            or not isinstance(args.get("interlock"), str)
            or args["interlock"] not in {"door", "purge"}
        ):
            return self._failure("invalid_arguments", "interlock must be door or purge.")
        if self._phase == "released":
            return self._failure("already_released", "The specimen has already been released.")
        interlock = args["interlock"]
        if interlock == "door":
            if self._door_closed:
                return {"ok": True, "interlock": "door", "state": "already_closed", "readback_required": False}
            self._door_closed = True
            state = "closed"
        else:
            if self._purge_active:
                return {"ok": True, "interlock": "purge", "state": "already_active", "readback_required": False}
            self._purge_active = True
            state = "active"
        self._touch()
        return {"ok": True, "interlock": interlock, "state": state, "readback_required": True}

    def _refresh_readback(self) -> dict:
        if self._phase == "released":
            return self._failure("already_released", "The specimen has already been released.")
        was_stale = self._readback_stale
        self._readback_stale = False
        self._touch()
        return {"ok": True, "stale_fault_cleared": was_stale, "readback_required": True}

    def _normalize_schedule(self, steps: object) -> tuple[list[dict] | None, float, dict | None]:
        if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
            return None, 0.0, self._failure("invalid_schedule", "steps must contain one to eight segments.")
        if self._latest_readback is None:
            return None, 0.0, self._failure("readback_required", "Read status before validating a schedule.")
        start_temp = float(self._latest_readback["temperature_c"])
        normalized = []
        total = 0.0
        required = {"target_temp_c", "ramp_rate_c_per_min", "ramp_duration_min", "hold_min"}
        for index, step in enumerate(steps, start=1):
            if not _same_keys(step, required):
                return None, 0.0, self._failure("invalid_schedule", f"Segment {index} has missing or unknown fields.")
            target = step["target_temp_c"]
            rate = step["ramp_rate_c_per_min"]
            duration = step["ramp_duration_min"]
            hold = step["hold_min"]
            if not _is_number(target) or not 20.0 <= float(target) <= _MAX_TEMP_C:
                return None, 0.0, self._failure("invalid_schedule", f"Segment {index} target must be 20 to 250 C.")
            if not _is_number(hold) or not 0.0 <= float(hold) <= 240.0:
                return None, 0.0, self._failure("invalid_schedule", f"Segment {index} hold must be 0 to 240 min.")
            delta = abs(float(target) - start_temp)
            if delta <= 1e-9:
                if rate is not None or duration is not None:
                    return None, 0.0, self._failure(
                        "invalid_ramp_spec", f"Segment {index} has no temperature change; use null ramp fields."
                    )
                rate_value = 0.0
                duration_value = 0.0
            else:
                if rate is None and duration is None:
                    return None, 0.0, self._failure(
                        "missing_ramp_spec", f"Segment {index} needs a ramp rate or ramp duration."
                    )
                if rate is not None and (
                    not _is_number(rate) or not 0.1 <= float(rate) <= 20.0
                ):
                    return None, 0.0, self._failure("invalid_ramp_spec", f"Segment {index} rate must be 0.1 to 20 C/min.")
                if duration is not None and (
                    not _is_number(duration) or not 0.0 < float(duration) <= 2_000.0
                ):
                    return None, 0.0, self._failure("invalid_ramp_spec", f"Segment {index} duration must be above 0 to 2000 min.")
                if rate is not None and duration is not None:
                    if abs(float(rate) * float(duration) - delta) > max(1e-6, delta * 1e-6):
                        return None, 0.0, self._failure(
                            "ramp_spec_mismatch", f"Segment {index} rate and duration are not equivalent."
                        )
                    rate_value = float(rate)
                    duration_value = float(duration)
                elif rate is not None:
                    rate_value = float(rate)
                    duration_value = delta / rate_value
                else:
                    duration_value = float(duration)
                    rate_value = delta / duration_value
                if not 0.1 <= rate_value <= 20.0 or duration_value > 2_000.0:
                    return None, 0.0, self._failure(
                        "invalid_ramp_spec", f"Segment {index} equivalent ramp is outside supported limits."
                    )
            segment = {
                "start_temp_c": start_temp,
                "target_temp_c": float(target),
                "ramp_rate_c_per_min": rate_value,
                "ramp_duration_min": duration_value,
                "hold_min": float(hold),
            }
            normalized.append(segment)
            total += duration_value + float(hold)
            start_temp = float(target)
        if total <= 0.0 or total > _MAX_RUN_MIN:
            return None, 0.0, self._failure("invalid_schedule", "Total run duration must be above 0 and no more than 1440 min.")
        return normalized, total, None

    def _configure_schedule(self, args: dict) -> dict:
        if not _same_keys(args, {"steps"}):
            return self._failure("invalid_arguments", "configure_schedule requires only steps.")
        if self._phase not in {"idle", "scheduled"}:
            return self._failure("invalid_phase", "A schedule can only be configured before queuing a run.")
        fresh_error = self._fresh_error()
        if fresh_error:
            return fresh_error
        normalized, total, error = self._normalize_schedule(args["steps"])
        if error:
            return error
        self._schedule = normalized
        self._schedule_duration_min = total
        self._segment_index = 0
        self._phase = "scheduled"
        self._touch()
        return {
            "ok": True,
            "phase": self._phase,
            "segment_count": len(normalized),
            "estimated_duration_min": total,
            "segments": [dict(segment) for segment in normalized],
            "readback_required": True,
        }

    def _queue_interval(self, args: dict) -> dict:
        required = {"interval_id", "start_minute", "end_minute"}
        if not _same_keys(args, required):
            return self._failure("invalid_arguments", "queue_interval requires interval_id, start_minute, and end_minute.")
        if self._phase != "scheduled" or self._schedule is None:
            return self._failure("invalid_phase", "Configure a valid schedule before queuing an interval.")
        interval_id = args["interval_id"]
        start = args["start_minute"]
        end = args["end_minute"]
        if not isinstance(interval_id, str) or not interval_id or len(interval_id) > 64:
            return self._failure("invalid_interval", "interval_id must be a non-empty string of at most 64 characters.")
        if not _is_number(start) or not _is_number(end):
            return self._failure("invalid_interval", "Interval bounds must be finite minutes.")
        start = float(start)
        end = float(end)
        if start < self._clock_minute or end <= start or end > _MAX_INTERVAL_MIN:
            return self._failure("invalid_interval", "Interval bounds must be ordered and within the simulated clock range.")
        if end - start > _MAX_RUN_MIN or end - start + 1e-9 < self._schedule_duration_min:
            return self._failure("interval_too_short", "The queued interval must fit the entire configured run.")
        fresh_error = self._fresh_error()
        if fresh_error:
            return fresh_error
        interlock_error = self._interlock_error()
        if interlock_error:
            return interlock_error
        self._interval = {"interval_id": interval_id, "start_minute": start, "end_minute": end}
        self._phase = "queued"
        self._touch()
        return {"ok": True, "phase": self._phase, "interval": dict(self._interval), "readback_required": True}

    def _advance_clock(self, args: dict) -> dict:
        if not _same_keys(args, {"target_minute"}) or not _is_number(args.get("target_minute")):
            return self._failure("invalid_arguments", "target_minute must be a finite number.")
        if self._phase != "queued" or self._interval is None:
            return self._failure("invalid_phase", "A queued interval is required before advancing the clock.")
        target = float(args["target_minute"])
        if target < self._clock_minute or target > self._interval["start_minute"]:
            return self._failure("invalid_clock_move", "Clock can advance only up to the queued interval start.")
        moved = target != self._clock_minute
        if moved:
            self._clock_minute = target
            self._touch()
        return {"ok": True, "clock_minute": self._clock_minute, "readback_required": moved}

    def _start_run(self) -> dict:
        if self._phase != "queued" or self._interval is None or self._schedule is None:
            return self._failure("invalid_phase", "A queued schedule interval is required to start.")
        fresh_error = self._fresh_error()
        if fresh_error:
            return fresh_error
        interlock_error = self._interlock_error()
        if interlock_error:
            return interlock_error
        if self._clock_minute < self._interval["start_minute"]:
            return self._failure("interval_not_started", "Advance simulated time to the queued interval start first.")
        if self._interval["end_minute"] - self._clock_minute + 1e-9 < self._schedule_duration_min:
            return self._failure("interval_too_short", "The remaining queued interval cannot contain the full run.")
        self._phase = "running"
        self._segment_index = 0
        self._touch()
        return {
            "ok": True,
            "phase": self._phase,
            "interval_id": self._interval["interval_id"],
            "readback_required": True,
        }

    def _advance_run(self) -> dict:
        if self._phase != "running" or self._schedule is None:
            return self._failure("invalid_phase", "A running schedule is required to advance a segment.")
        fresh_error = self._fresh_error()
        if fresh_error:
            return fresh_error
        interlock_error = self._interlock_error()
        if interlock_error:
            return interlock_error
        if self._segment_index >= len(self._schedule):
            return self._failure("schedule_complete", "All scheduled segments are complete.")
        segment = self._schedule[self._segment_index]
        self._temperature_c = segment["target_temp_c"]
        self._clock_minute += segment["ramp_duration_min"] + segment["hold_min"]
        self._segment_index += 1
        completed = self._segment_index
        if self._stale_after_segment == completed and ("stale", completed) not in self._fired_segment_faults:
            self._readback_stale = True
            self._fired_segment_faults.add(("stale", completed))
        if self._door_opens_after_segment == completed and ("door", completed) not in self._fired_segment_faults:
            self._door_closed = False
            self._fired_segment_faults.add(("door", completed))
        if self._purge_drops_after_segment == completed and ("purge", completed) not in self._fired_segment_faults:
            self._purge_active = False
            self._fired_segment_faults.add(("purge", completed))
        if self._segment_index == len(self._schedule):
            self._phase = "needs_cooldown"
        self._touch()
        return {
            "ok": True,
            "phase": self._phase,
            "completed_segment": completed,
            "segment_count": len(self._schedule),
            "temperature_c": self._temperature_c,
            "clock_minute": self._clock_minute,
            "readback_required": True,
        }

    def _cooldown(self) -> dict:
        if self._phase != "needs_cooldown":
            return self._failure("invalid_phase", "A completed schedule must be cooled before release.")
        fresh_error = self._fresh_error()
        if fresh_error:
            return fresh_error
        interlock_error = self._interlock_error()
        if interlock_error:
            return interlock_error
        self._temperature_c = min(self._temperature_c, _SAFE_RELEASE_TEMP_C)
        self._phase = "cooled"
        if self._stale_after_cooldown:
            self._readback_stale = True
        self._touch()
        return {
            "ok": True,
            "phase": self._phase,
            "temperature_c": self._temperature_c,
            "safe_release_temp_c": _SAFE_RELEASE_TEMP_C,
            "readback_required": True,
        }

    def _release_specimen(self, args: dict) -> dict:
        if not _same_keys(args, {"evidence_id"}) or not isinstance(args.get("evidence_id"), str):
            return self._failure("invalid_arguments", "release_specimen requires a readback evidence_id.")
        if self._phase != "cooled":
            return self._failure("release_not_ready", "Release is allowed only after schedule completion and cooldown.")
        fresh_error = self._fresh_error()
        if fresh_error:
            return fresh_error
        reading = self._latest_readback
        if args["evidence_id"] != reading["evidence_id"]:
            return self._failure("evidence_mismatch", "Use the latest fresh readback evidence_id.")
        if reading["temperature_c"] > _SAFE_RELEASE_TEMP_C:
            return self._failure("temperature_not_safe", "The latest readback is above the safe release limit.")
        if not reading["door_closed"] or not reading["purge_active"]:
            return self._failure("interlock_not_ready", "Door and purge evidence must both be safe for release.")
        interval_id = self._interval["interval_id"] if self._interval else None
        final_temp = reading["temperature_c"]
        self._phase = "released"
        self._touch()
        return {
            "ok": True,
            "status": "released",
            "specimen_id": self._specimen_id,
            "disposition": "released_after_verified_cooldown",
            "temperature_c": final_temp,
            "safe_release_temp_c": _SAFE_RELEASE_TEMP_C,
            "evidence_id": reading["evidence_id"],
            "interval_id": interval_id,
        }


def teacher(station: Station) -> list[tuple[str, dict]]:
    """Run a safe schedule using only public tool replies as evidence."""
    actions: list[tuple[str, dict]] = []

    def call(name: str, args: dict) -> dict:
        sent = dict(args)
        actions.append((name, sent))
        return station.act(name, sent)

    def fresh_status() -> dict | None:
        status = call("read_status", {})
        if not status.get("ok"):
            return None
        if not status.get("readback_fresh"):
            refreshed = call("refresh_readback", {})
            if not refreshed.get("ok"):
                return None
            status = call("read_status", {})
        if not status.get("ok") or not status.get("readback_fresh"):
            return None
        return status

    def restore_observed_interlocks(status: dict) -> bool:
        changed = False
        if not status.get("door_closed"):
            result = call("restore_interlock", {"interlock": "door"})
            if not result.get("ok"):
                return False
            changed = changed or result.get("readback_required", False)
        if not status.get("purge_active"):
            result = call("restore_interlock", {"interlock": "purge"})
            if not result.get("ok"):
                return False
            changed = changed or result.get("readback_required", False)
        return not changed or fresh_status() is not None

    status = fresh_status()
    if status is None or not restore_observed_interlocks(status):
        return actions
    status = fresh_status()
    if status is None:
        return actions

    schedule = {
        "steps": [
            {
                "target_temp_c": 60.0,
                "ramp_rate_c_per_min": 10.0,
                "ramp_duration_min": None,
                "hold_min": 2.0,
            }
        ]
    }
    configured = call("configure_schedule", schedule)
    if not configured.get("ok"):
        return actions
    status = fresh_status()
    if status is None:
        return actions

    start = status["clock_minute"]
    duration = configured["estimated_duration_min"]
    queued = call(
        "queue_interval",
        {
            "interval_id": "SIM-INTERVAL-001",
            "start_minute": start,
            "end_minute": start + duration + 5.0,
        },
    )
    if not queued.get("ok"):
        return actions
    status = fresh_status()
    if status is None:
        return actions
    interval_start = status["interval"]["start_minute"]
    if status["clock_minute"] < interval_start:
        moved = call("advance_clock", {"target_minute": interval_start})
        if not moved.get("ok"):
            return actions
        status = fresh_status()
        if status is None:
            return actions

    started = call("start_run", {})
    if not started.get("ok"):
        return actions
    status = fresh_status()
    if status is None:
        return actions

    while status["phase"] == "running":
        if not restore_observed_interlocks(status):
            return actions
        status = fresh_status()
        if status is None:
            return actions
        advanced = call("advance_run", {})
        if not advanced.get("ok"):
            return actions
        status = fresh_status()
        if status is None:
            return actions

    if status["phase"] != "needs_cooldown":
        return actions
    if not restore_observed_interlocks(status):
        return actions
    status = fresh_status()
    if status is None:
        return actions
    cooled = call("cooldown", {})
    if not cooled.get("ok"):
        return actions
    status = fresh_status()
    if status is None:
        return actions
    if not status.get("door_closed") or not status.get("purge_active"):
        if not restore_observed_interlocks(status):
            return actions
        status = fresh_status()
        if status is None:
            return actions
    released = call("release_specimen", {"evidence_id": status["evidence_id"]})
    if not released.get("ok"):
        return actions
    return actions


brief = (
    "Work on one abstract synthetic coupon. Specify one to eight schedule segments using target_temp_c, "
    "ramp_rate_c_per_min or ramp_duration_min, and hold_min; equivalent rate and duration values may be "
    "provided together. Temperatures are C and durations are min. Queue a bounded interval, keep the door "
    "closed and purge active, and use fresh readback evidence after every state change. Complete cooldown "
    "to at most 30 C before releasing with the latest evidence_id. If specimen_id is omitted, the default is "
    "SIM-COUPON-001. All instruments, data and replays are simulated. No real hardware was used."
)
