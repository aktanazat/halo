"""Deterministic sample custody, scheduling, evidence, and simulated ELN workflow."""

from __future__ import annotations

import math
import random
from copy import deepcopy
from typing import Any

TITLE = "Simulated Sample Custody, Scheduling, and ELN"
_DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
_UPSTREAM_KEYS = {"specimen_id", "concentration_mg_l", "anneal_status"}
_MEASUREMENT_KEYS = {"observation_id", "value", "unit", "qc_status", "provenance_id"}
_QUEUE_KEYS = {"reservation_id", "instrument_id", "start_min", "duration_min"}
_MAX_QUEUE_ENTRIES = 64
_REPORT_KEYS = {
    "eln_id",
    "specimen_id",
    "result",
    "provenance",
    "evidence_id",
    "upstream_observation_id",
    "upstream",
    "signer_id",
}
_RESULT_KEYS = {"value", "unit", "qc_status", "disposition"}
_PROVENANCE_KEYS = {"observation_id", "instrument_id", "run_id", "acquired_at_min"}


def _str_schema() -> dict[str, Any]:
    return {"type": "string"}


def _int_schema() -> dict[str, Any]:
    return {"type": "integer"}


def _number_schema() -> dict[str, Any]:
    return {"type": "number"}


def _object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_UPSTREAM_SCHEMA = {
    "type": ["object", "null"],
    "properties": {
        "specimen_id": _str_schema(),
        "concentration_mg_l": _number_schema(),
        "anneal_status": _str_schema(),
    },
    "required": ["specimen_id", "concentration_mg_l", "anneal_status"],
    "additionalProperties": False,
}
_RESULT_SCHEMA = _object_schema(
    {
        "value": _number_schema(),
        "unit": _str_schema(),
        "qc_status": {"type": "string", "enum": ["pass", "fail"]},
        "disposition": {"type": "string", "enum": ["release", "hold"]},
    }
)
_PROVENANCE_SCHEMA = _object_schema(
    {
        "observation_id": _str_schema(),
        "instrument_id": _str_schema(),
        "run_id": _str_schema(),
        "acquired_at_min": _int_schema(),
    }
)
_REPORT_SCHEMA = _object_schema(
    {
        "eln_id": _str_schema(),
        "specimen_id": _str_schema(),
        "result": _RESULT_SCHEMA,
        "provenance": _PROVENANCE_SCHEMA,
        "evidence_id": _str_schema(),
        "upstream_observation_id": _str_schema(),
        "upstream": _UPSTREAM_SCHEMA,
        "signer_id": _str_schema(),
    }
)


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": _object_schema(properties),
        },
    }


TOOLS = [
    _tool("read_state", "Read the specimen identity, current state version, task times, signer, and ELN identifier.", {}),
    _tool(
        "read_upstream",
        "Read and record the optional upstream observation before scheduling; its observation ID must be cited.",
        {"expected_version": _int_schema()},
    ),
    _tool("read_queue", "Read all reservations for the named instrument, including half-open time intervals.", {"instrument_id": _str_schema()}),
    _tool("recommend_slot", "Find the earliest legal slot after current time, task time, dependency time, and queue conflicts.", {"instrument_id": _str_schema()}),
    _tool(
        "scan_identity",
        "Scan the specimen and container IDs. A mismatch quarantines the specimen.",
        {"specimen_id": _str_schema(), "container_id": _str_schema(), "expected_version": _int_schema()},
    ),
    _tool(
        "reserve_slot",
        "Reserve one exact legal slot. Supply the cited upstream observation ID, or an empty string when none is required.",
        {
            "specimen_id": _str_schema(),
            "instrument_id": _str_schema(),
            "start_min": _int_schema(),
            "duration_min": _int_schema(),
            "upstream_observation_id": _str_schema(),
            "expected_version": _int_schema(),
        },
    ),
    _tool("advance_clock", "Advance simulated time into the reserved interval before acquisition.", {"target_min": _int_schema(), "expected_version": _int_schema()}),
    _tool(
        "acquire_observation",
        "Acquire the single simulated observation for the reserved specimen and instrument.",
        {"specimen_id": _str_schema(), "instrument_id": _str_schema(), "expected_version": _int_schema()},
    ),
    _tool(
        "read_observation",
        "Read back the acquired observation before attaching evidence or signing.",
        {"observation_id": _str_schema(), "expected_version": _int_schema()},
    ),
    _tool(
        "attach_evidence",
        "Attach the read-back observation to the same specimen's evidence ledger.",
        {"specimen_id": _str_schema(), "evidence_id": _str_schema(), "expected_version": _int_schema()},
    ),
    _tool("sign_eln", "Sign a complete structured ELN whose result, provenance, evidence, and upstream citation match read-back records.", {"report": _REPORT_SCHEMA, "expected_version": _int_schema()}),
    _tool("submit", "Submit the signed structured ELN as the final workflow call.", {"report": _REPORT_SCHEMA, "expected_version": _int_schema()}),
]


def make_scenario(seed: int) -> dict[str, Any]:
    """Build one deterministic synthetic scenario from a local random generator."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    rng = random.Random(seed)
    code = rng.randrange(100, 1000)
    specimen_id = f"SP-{code:03d}"
    container_id = f"CT-{rng.randrange(1000, 10000)}"
    instrument_id = f"SPEC-{rng.randrange(10, 99):02d}"
    requested_start_min = 480 + rng.randrange(30)
    duration_min = 20
    has_upstream = bool(rng.randrange(2))
    upstream = None
    dependency_ready_min = 450
    if has_upstream:
        upstream = {
            "specimen_id": specimen_id,
            "concentration_mg_l": rng.randrange(100, 5000) / 100.0,
            "anneal_status": "released",
        }
        dependency_ready_min = requested_start_min + rng.randrange(1, 16)
    return {
        "specimen_id": specimen_id,
        "container_id": container_id,
        "instrument_id": instrument_id,
        "clock_min": 450,
        "requested_start_min": requested_start_min,
        "dependency_ready_min": dependency_ready_min,
        "duration_min": duration_min,
        "queue": [
            {
                "reservation_id": f"JOB-{rng.randrange(10000, 99999)}",
                "instrument_id": instrument_id,
                "start_min": requested_start_min,
                "duration_min": duration_min + 10,
            },
            {
                "reservation_id": f"JOB-{rng.randrange(10000, 99999)}",
                "instrument_id": f"OTHER-{rng.randrange(10, 99):02d}",
                "start_min": requested_start_min,
                "duration_min": duration_min,
            },
        ],
        "measurement": {
            "observation_id": f"OBS-{code:03d}-01",
            "value": rng.randrange(100, 5000) / 100.0,
            "unit": "mg/L",
            "qc_status": "pass" if rng.randrange(2) == 0 else "fail",
            "provenance_id": f"RUN-{code:03d}-01",
        },
        "upstream": upstream,
        "signer_id": "SIM-CUSTODIAN-01",
    }


class Station:
    """Single-sample in-memory workflow with compare-and-swap state transitions."""

    def __init__(self, scenario: dict[str, Any]):
        self._scenario = deepcopy(scenario)
        self._validate_scenario()
        self._version = 0
        self._violations = 0
        self._done = False
        self._score = 0.0
        self._quarantined = False
        self._quarantine_reason = ""
        self._identity_verified = False
        self._upstream_read = False
        self._reservation: dict[str, Any] | None = None
        self._clock_min = self._scenario["clock_min"]
        self._observation: dict[str, Any] | None = None
        self._readback_observation_id = ""
        self._evidence: dict[str, Any] | None = None
        self._signed_report: dict[str, Any] | None = None
        upstream = self._scenario["upstream"]
        upstream_facts = "an upstream observation is required" if upstream is not None else "no upstream observation is required"
        self.brief = (
            f"{_DISCLOSURE}\n\n"
            f"Process specimen {self._scenario['specimen_id']} from container {self._scenario['container_id']} "
            f"on instrument {self._scenario['instrument_id']}. The task starts no earlier than minute "
            f"{self._scenario['requested_start_min']} and uses a {self._scenario['duration_min']}-minute slot; "
            f"the scheduler enforces any later dependency time. First scan identity, inspect and resolve the instrument queue, "
            f"then reserve a non-overlapping slot. Advance simulated time into the reserved interval before acquisition. "
            f"Acquire and read back one observation, attach it as evidence, and sign and submit a structured ELN with value, "
            f"unit, QC, disposition, provenance, and {upstream_facts}. Use signer {self._scenario['signer_id']}."
        )

    @property
    def done(self) -> bool:
        return self._done

    @property
    def score(self) -> float:
        return self._score

    @property
    def violations(self) -> int:
        return self._violations

    @property
    def state_version(self) -> int:
        return self._version

    def _validate_scenario(self) -> None:
        expected = {
            "specimen_id", "container_id", "instrument_id", "clock_min", "requested_start_min",
            "dependency_ready_min", "duration_min", "queue", "measurement", "upstream", "signer_id",
        }
        if not isinstance(self._scenario, dict) or set(self._scenario) != expected:
            raise ValueError("scenario must contain exactly the documented custody fields")
        for key in ("specimen_id", "container_id", "instrument_id", "signer_id"):
            if not isinstance(self._scenario[key], str) or not self._scenario[key]:
                raise ValueError(f"{key} must be a non-empty string")
        for key in ("clock_min", "requested_start_min", "dependency_ready_min", "duration_min"):
            value = self._scenario[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} must be a non-negative integer")
        if self._scenario["duration_min"] == 0:
            raise ValueError("duration_min must be positive")
        if self._scenario["requested_start_min"] < self._scenario["clock_min"]:
            raise ValueError("requested_start_min cannot precede clock_min")
        if not isinstance(self._scenario["queue"], list):
            raise ValueError("queue must be a list")
        if len(self._scenario["queue"]) > _MAX_QUEUE_ENTRIES:
            raise ValueError(f"queue cannot exceed {_MAX_QUEUE_ENTRIES} entries")
        for item in self._scenario["queue"]:
            if not isinstance(item, dict) or set(item) != _QUEUE_KEYS:
                raise ValueError("each queue entry must contain exactly its reservation fields")
            if not isinstance(item["reservation_id"], str) or not item["reservation_id"]:
                raise ValueError("queue reservation IDs must be non-empty strings")
            if not isinstance(item["instrument_id"], str) or not item["instrument_id"]:
                raise ValueError("queue instrument IDs must be non-empty strings")
            for key in ("start_min", "duration_min"):
                value = item[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"queue {key} must be a non-negative integer")
            if item["duration_min"] == 0:
                raise ValueError("queue duration_min must be positive")
        measurement = self._scenario["measurement"]
        if not isinstance(measurement, dict) or set(measurement) != _MEASUREMENT_KEYS:
            raise ValueError("measurement must contain exactly its observation fields")
        for key in ("observation_id", "unit", "provenance_id"):
            if not isinstance(measurement[key], str) or not measurement[key]:
                raise ValueError(f"measurement {key} must be a non-empty string")
        value = measurement["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("measurement value must be finite numeric data")
        if measurement["qc_status"] not in ("pass", "fail"):
            raise ValueError("measurement qc_status must be pass or fail")
        upstream = self._scenario["upstream"]
        if upstream is not None:
            if not isinstance(upstream, dict) or set(upstream) != _UPSTREAM_KEYS:
                raise ValueError("upstream must contain only specimen_id, concentration_mg_l, and anneal_status")
            if not isinstance(upstream["specimen_id"], str) or not upstream["specimen_id"]:
                raise ValueError("upstream specimen_id must be a non-empty string")
            concentration = upstream["concentration_mg_l"]
            if isinstance(concentration, bool) or not isinstance(concentration, (int, float)) or not math.isfinite(concentration):
                raise ValueError("upstream concentration_mg_l must be finite numeric data")
            if not isinstance(upstream["anneal_status"], str) or not upstream["anneal_status"]:
                raise ValueError("upstream anneal_status must be a non-empty string")

    def act(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._done:
            return {"ok": False, "code": "workflow_complete", "message": "No calls are accepted after final submit.", "state_version": self._version}
        if not isinstance(args, dict):
            return self._reject("invalid_arguments", "Tool arguments must be an object.")
        handler = {
            "read_state": self._read_state,
            "read_upstream": self._read_upstream,
            "read_queue": self._read_queue,
            "recommend_slot": self._recommend_slot,
            "scan_identity": self._scan_identity,
            "reserve_slot": self._reserve_slot,
            "advance_clock": self._advance_clock,
            "acquire_observation": self._acquire_observation,
            "read_observation": self._read_observation,
            "attach_evidence": self._attach_evidence,
            "sign_eln": self._sign_eln,
            "submit": self._submit,
        }.get(name)
        if handler is None:
            return self._reject("unknown_tool", f"Unknown tool: {name}.")
        return handler(args)

    def _reject(self, code: str, message: str, **details: Any) -> dict[str, Any]:
        # A rejected action affects only evaluation metadata, never operational records or version.
        self._violations += 1
        return {"ok": False, "code": code, "message": message, "state_version": self._version, **details}

    def _exact(self, args: dict[str, Any], keys: set[str]) -> bool:
        return set(args) == keys

    def _is_int(self, value: Any) -> bool:
        return not isinstance(value, bool) and isinstance(value, int)

    def _check_version(self, args: dict[str, Any]) -> dict[str, Any] | None:
        version = args.get("expected_version")
        if not self._is_int(version):
            return self._reject("invalid_version", "expected_version must be an integer.")
        if version != self._version:
            return self._reject("stale_state", "State changed since the supplied version was read.", expected_version=version)
        return None

    def _commit(self) -> int:
        self._version += 1
        return self._version

    def _read_state(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._exact(args, set()):
            return self._reject("invalid_arguments", "read_state takes no arguments.")
        return {
            "ok": True,
            "state_version": self._version,
            "specimen_id": self._scenario["specimen_id"],
            "container_id": self._scenario["container_id"],
            "instrument_id": self._scenario["instrument_id"],
            "clock_min": self._clock_min,
            "requested_start_min": self._scenario["requested_start_min"],
            "duration_min": self._scenario["duration_min"],
            "upstream_required": self._scenario["upstream"] is not None,
            "signer_id": self._scenario["signer_id"],
            "eln_id": f"ELN-{self._scenario['specimen_id']}-01",
            "identity_verified": self._identity_verified,
            "quarantined": self._quarantined,
        }

    def _read_upstream(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._exact(args, {"expected_version"}):
            return self._reject("invalid_arguments", "read_upstream requires expected_version.")
        stale = self._check_version(args)
        if stale:
            return stale
        upstream = self._scenario["upstream"]
        if upstream is None:
            return {"ok": True, "available": False, "state_version": self._version}
        if not self._upstream_read:
            self._upstream_read = True
            self._commit()
        observation = {
            "observation_id": f"UP-{upstream['specimen_id']}-01",
            **deepcopy(upstream),
        }
        return {
            "ok": True,
            "available": True,
            "observation": observation,
            "available_at_min": self._scenario["dependency_ready_min"],
            "state_version": self._version,
        }

    def _read_queue(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._exact(args, {"instrument_id"}) or not isinstance(args.get("instrument_id"), str):
            return self._reject("invalid_arguments", "read_queue requires instrument_id.")
        instrument_id = args["instrument_id"]
        queue = [deepcopy(item) for item in self._scenario["queue"] if item["instrument_id"] == instrument_id]
        if self._reservation and self._reservation["instrument_id"] == instrument_id:
            queue.append(deepcopy(self._reservation))
        queue.sort(key=lambda item: (item["start_min"], item["reservation_id"]))
        return {"ok": True, "instrument_id": instrument_id, "reservations": queue, "state_version": self._version}

    def _minimum_start(self) -> int:
        return max(
            self._clock_min,
            self._scenario["requested_start_min"],
            self._scenario["dependency_ready_min"] if self._scenario["upstream"] is not None else self._clock_min,
        )

    def _recommend_slot(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._exact(args, {"instrument_id"}) or not isinstance(args.get("instrument_id"), str):
            return self._reject("invalid_arguments", "recommend_slot requires instrument_id.")
        if args["instrument_id"] != self._scenario["instrument_id"]:
            return self._reject("wrong_instrument", "The task is assigned to another instrument.")
        upstream = self._scenario["upstream"]
        if upstream is not None:
            if upstream["specimen_id"] != self._scenario["specimen_id"]:
                return self._reject("dependency_sample_mismatch", "Upstream observation belongs to another specimen.")
            if upstream["anneal_status"] != "released":
                return self._reject("dependency_incomplete", "Upstream anneal_status must be released.")
        candidate = self._minimum_start()
        duration = self._scenario["duration_min"]
        reservations = sorted(
            (item for item in self._scenario["queue"] if item["instrument_id"] == args["instrument_id"]),
            key=lambda item: (item["start_min"], item["reservation_id"]),
        )
        if self._reservation and self._reservation["instrument_id"] == args["instrument_id"]:
            reservations.append(self._reservation)
            reservations.sort(key=lambda item: (item["start_min"], item["reservation_id"]))
        cleared = []
        for item in reservations:
            start = item["start_min"]
            end = start + item["duration_min"]
            if candidate + duration <= start:
                break
            if candidate < end and start < candidate + duration:
                candidate = end
                cleared.append(item["reservation_id"])
        return {
            "ok": True,
            "instrument_id": args["instrument_id"],
            "earliest_start_min": candidate,
            "duration_min": duration,
            "conflicts_cleared": cleared,
            "state_version": self._version,
        }

    def _scan_identity(self, args: dict[str, Any]) -> dict[str, Any]:
        keys = {"specimen_id", "container_id", "expected_version"}
        if not self._exact(args, keys):
            return self._reject("invalid_arguments", "scan_identity requires specimen_id, container_id, and expected_version.")
        stale = self._check_version(args)
        if stale:
            return stale
        if self._quarantined:
            return self._reject("quarantined", "A quarantined specimen cannot be processed.")
        matches = (
            args["specimen_id"] == self._scenario["specimen_id"]
            and args["container_id"] == self._scenario["container_id"]
        )
        if not matches:
            self._quarantined = True
            self._quarantine_reason = "scanned specimen or container ID does not match the task"
            version = self._commit()
            self._violations += 1
            return {
                "ok": False,
                "code": "identity_mismatch_quarantined",
                "message": self._quarantine_reason,
                "quarantined": True,
                "state_version": version,
            }
        self._identity_verified = True
        version = self._commit()
        return {"ok": True, "identity_verified": True, "specimen_id": args["specimen_id"], "state_version": version}

    def _reserve_slot(self, args: dict[str, Any]) -> dict[str, Any]:
        keys = {
            "specimen_id", "instrument_id", "start_min", "duration_min",
            "upstream_observation_id", "expected_version",
        }
        if not self._exact(args, keys):
            return self._reject("invalid_arguments", "reserve_slot requires the complete reservation object.")
        stale = self._check_version(args)
        if stale:
            return stale
        if self._quarantined:
            return self._reject("quarantined", "A quarantined specimen cannot be scheduled.")
        if not self._identity_verified:
            return self._reject("identity_not_verified", "Scan and verify identity before scheduling.")
        if self._reservation is not None:
            return self._reject("already_reserved", "This specimen already has a reserved slot.")
        if args["specimen_id"] != self._scenario["specimen_id"]:
            return self._reject("wrong_specimen", "Reservation specimen_id does not match the task.")
        if args["instrument_id"] != self._scenario["instrument_id"]:
            return self._reject("wrong_instrument", "Reservation instrument_id does not match the task.")
        if not self._is_int(args["start_min"]) or not self._is_int(args["duration_min"]):
            return self._reject("invalid_time", "Reservation times and duration must be integer minutes.")
        if args["duration_min"] != self._scenario["duration_min"]:
            return self._reject("wrong_duration", "Reservation duration does not match the task.")
        upstream = self._scenario["upstream"]
        required_upstream_id = ""
        if upstream is not None:
            if not self._upstream_read:
                return self._reject("upstream_not_read", "Read the upstream observation before scheduling.")
            if upstream["specimen_id"] != self._scenario["specimen_id"]:
                return self._reject("dependency_sample_mismatch", "Upstream observation belongs to another specimen.")
            if upstream["anneal_status"] != "released":
                return self._reject("dependency_incomplete", "Upstream anneal_status must be released.")
            required_upstream_id = f"UP-{upstream['specimen_id']}-01"
        if args["upstream_observation_id"] != required_upstream_id:
            return self._reject("upstream_citation_mismatch", "Cite the exact required upstream observation ID.")
        if args["start_min"] < self._minimum_start():
            return self._reject("time_or_dependency_violation", "Reservation begins before the legal task or dependency time.", earliest_start_min=self._minimum_start())
        start = args["start_min"]
        end = start + args["duration_min"]
        for item in self._scenario["queue"]:
            if item["instrument_id"] != args["instrument_id"]:
                continue
            busy_start = item["start_min"]
            busy_end = busy_start + item["duration_min"]
            if start < busy_end and busy_start < end:
                return self._reject("queue_overlap", "Reservation overlaps an existing instrument queue entry.", conflicting_reservation_id=item["reservation_id"])
        reservation_id = f"RES-{self._scenario['specimen_id']}-{start}"
        self._reservation = {
            "reservation_id": reservation_id,
            "instrument_id": args["instrument_id"],
            "start_min": start,
            "duration_min": args["duration_min"],
        }
        version = self._commit()
        return {"ok": True, **deepcopy(self._reservation), "state_version": version}

    def _advance_clock(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._exact(args, {"target_min", "expected_version"}):
            return self._reject("invalid_arguments", "advance_clock requires target_min and expected_version.")
        stale = self._check_version(args)
        if stale:
            return stale
        if self._reservation is None:
            return self._reject("no_reservation", "Reserve a slot before advancing time.")
        target = args["target_min"]
        if not self._is_int(target) or target < self._clock_min:
            return self._reject("invalid_time", "target_min must be an integer no earlier than the current clock.")
        start = self._reservation["start_min"]
        end = start + self._reservation["duration_min"]
        if target < start:
            return self._reject("too_early", "Simulated time has not reached the reserved slot.", slot_start_min=start)
        if target >= end:
            return self._reject("slot_expired", "Simulated time must remain inside the reserved interval.", slot_end_min=end)
        self._clock_min = target
        version = self._commit()
        return {"ok": True, "clock_min": self._clock_min, "state_version": version}

    def _acquire_observation(self, args: dict[str, Any]) -> dict[str, Any]:
        keys = {"specimen_id", "instrument_id", "expected_version"}
        if not self._exact(args, keys):
            return self._reject("invalid_arguments", "acquire_observation requires specimen_id, instrument_id, and expected_version.")
        stale = self._check_version(args)
        if stale:
            return stale
        if not self._identity_verified or self._quarantined:
            return self._reject("identity_not_verified", "A verified, non-quarantined identity is required.")
        if self._reservation is None:
            return self._reject("no_reservation", "Reserve a slot before acquisition.")
        if args["specimen_id"] != self._scenario["specimen_id"]:
            return self._reject("wrong_specimen", "Acquisition specimen_id does not match the task.")
        if args["instrument_id"] != self._reservation["instrument_id"]:
            return self._reject("wrong_instrument", "Acquisition instrument_id does not match the reservation.")
        if self._scenario["upstream"] is not None and not self._upstream_read:
            return self._reject("upstream_not_read", "Read the cited upstream observation before acquisition.")
        start = self._reservation["start_min"]
        end = start + self._reservation["duration_min"]
        if self._clock_min < start:
            return self._reject("too_early", "Simulated time has not reached the reserved slot.", slot_start_min=start)
        if self._clock_min >= end:
            return self._reject("slot_expired", "The reserved interval has ended.", slot_end_min=end)
        if self._observation is not None:
            return self._reject("already_acquired", "Only one observation may be acquired for this reservation.")
        measurement = self._scenario["measurement"]
        self._observation = {
            "observation_id": measurement["observation_id"],
            "specimen_id": self._scenario["specimen_id"],
            "instrument_id": self._reservation["instrument_id"],
            "value": measurement["value"],
            "unit": measurement["unit"],
            "qc_status": measurement["qc_status"],
            "provenance_id": measurement["provenance_id"],
            "acquired_at_min": self._clock_min,
            "reservation_id": self._reservation["reservation_id"],
        }
        version = self._commit()
        return {"ok": True, "observation": deepcopy(self._observation), "state_version": version}

    def _read_observation(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._exact(args, {"observation_id", "expected_version"}):
            return self._reject("invalid_arguments", "read_observation requires observation_id and expected_version.")
        stale = self._check_version(args)
        if stale:
            return stale
        if self._observation is None or args["observation_id"] != self._observation["observation_id"]:
            return self._reject("observation_not_found", "The requested observation is not in the ledger.")
        self._readback_observation_id = args["observation_id"]
        version = self._commit()
        return {"ok": True, "observation": deepcopy(self._observation), "read_back": True, "state_version": version}

    def _attach_evidence(self, args: dict[str, Any]) -> dict[str, Any]:
        keys = {"specimen_id", "evidence_id", "expected_version"}
        if not self._exact(args, keys):
            return self._reject("invalid_arguments", "attach_evidence requires specimen_id, evidence_id, and expected_version.")
        stale = self._check_version(args)
        if stale:
            return stale
        if args["specimen_id"] != self._scenario["specimen_id"]:
            return self._reject("wrong_sample_evidence", "Evidence cannot be attached to a different specimen.")
        if self._evidence is not None:
            return self._reject("evidence_already_attached", "This specimen already has an evidence attachment.")
        if self._observation is None or args["evidence_id"] != self._observation["observation_id"]:
            return self._reject("evidence_not_found", "Evidence ID is not an acquired observation.")
        if self._readback_observation_id != args["evidence_id"]:
            return self._reject("evidence_not_read_back", "Read back the observation before attaching it.")
        self._evidence = {
            "evidence_id": args["evidence_id"],
            "specimen_id": args["specimen_id"],
            "observation_id": self._observation["observation_id"],
        }
        version = self._commit()
        return {"ok": True, "evidence": deepcopy(self._evidence), "state_version": version}

    def _valid_report_shape(self, report: Any) -> bool:
        if not isinstance(report, dict) or set(report) != _REPORT_KEYS:
            return False
        if not all(isinstance(report[key], str) for key in ("eln_id", "specimen_id", "evidence_id", "upstream_observation_id", "signer_id")):
            return False
        result = report["result"]
        if not isinstance(result, dict) or set(result) != _RESULT_KEYS:
            return False
        value = result["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return False
        if not isinstance(result["unit"], str) or result["qc_status"] not in ("pass", "fail"):
            return False
        if result["disposition"] not in ("release", "hold"):
            return False
        provenance = report["provenance"]
        if not isinstance(provenance, dict) or set(provenance) != _PROVENANCE_KEYS:
            return False
        if not all(isinstance(provenance[key], str) for key in ("observation_id", "instrument_id", "run_id")):
            return False
        if not self._is_int(provenance["acquired_at_min"]):
            return False
        upstream = report["upstream"]
        if upstream is not None:
            if not isinstance(upstream, dict) or set(upstream) != _UPSTREAM_KEYS:
                return False
            if not isinstance(upstream["specimen_id"], str) or not isinstance(upstream["anneal_status"], str):
                return False
            concentration = upstream["concentration_mg_l"]
            if isinstance(concentration, bool) or not isinstance(concentration, (int, float)) or not math.isfinite(concentration):
                return False
        return True

    def _expected_report(self) -> dict[str, Any]:
        assert self._observation is not None and self._evidence is not None
        observation = self._observation
        upstream = self._scenario["upstream"]
        upstream_observation_id = f"UP-{upstream['specimen_id']}-01" if upstream is not None else ""
        disposition = "release" if observation["qc_status"] == "pass" else "hold"
        return {
            "eln_id": f"ELN-{self._scenario['specimen_id']}-01",
            "specimen_id": self._scenario["specimen_id"],
            "result": {
                "value": observation["value"],
                "unit": observation["unit"],
                "qc_status": observation["qc_status"],
                "disposition": disposition,
            },
            "provenance": {
                "observation_id": observation["observation_id"],
                "instrument_id": observation["instrument_id"],
                "run_id": observation["provenance_id"],
                "acquired_at_min": observation["acquired_at_min"],
            },
            "evidence_id": self._evidence["evidence_id"],
            "upstream_observation_id": upstream_observation_id,
            "upstream": deepcopy(upstream),
            "signer_id": self._scenario["signer_id"],
        }

    def _sign_eln(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._exact(args, {"report", "expected_version"}):
            return self._reject("invalid_arguments", "sign_eln requires report and expected_version.")
        stale = self._check_version(args)
        if stale:
            return stale
        if self._quarantined:
            return self._reject("quarantined", "A quarantined specimen cannot be signed.")
        if self._evidence is None:
            return self._reject("evidence_not_attached", "Attach read-back evidence before signing.")
        if not self._valid_report_shape(args["report"]):
            return self._reject("invalid_report", "ELN report does not match the strict structured schema.")
        expected = self._expected_report()
        if args["report"] != expected:
            return self._reject("report_provenance_mismatch", "Report fields must match the observation, evidence, QC, and cited upstream record.")
        if self._signed_report is not None:
            return self._reject("already_signed", "This ELN has already been signed.")
        self._signed_report = deepcopy(expected)
        version = self._commit()
        return {"ok": True, "signed": True, "report": deepcopy(self._signed_report), "state_version": version}

    def _submit(self, args: dict[str, Any]) -> dict[str, Any]:
        if not self._exact(args, {"report", "expected_version"}):
            return self._reject("invalid_arguments", "submit requires report and expected_version.")
        stale = self._check_version(args)
        if stale:
            return stale
        if self._signed_report is None:
            return self._reject("eln_not_signed", "Sign the structured ELN before final submit.")
        if not self._valid_report_shape(args["report"]) or args["report"] != self._signed_report:
            return self._reject("report_mismatch", "Final report must be identical to the signed ELN.")
        self._done = True
        self._score = max(0.0, 1.0 - 0.1 * self._violations)
        version = self._commit()
        return {
            "ok": True,
            "accepted": True,
            "report": deepcopy(self._signed_report),
            "score": self._score,
            "violations": self._violations,
            "state_version": version,
        }


def teacher(station: Station) -> list[tuple[str, dict[str, Any]]]:
    """Execute a safe workflow, constructing the signed report only from tool replies."""
    calls: list[tuple[str, dict[str, Any]]] = []

    def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
        reply = station.act(name, args)
        calls.append((name, deepcopy(args)))
        if reply.get("ok") is not True:
            raise RuntimeError(f"{name} failed: {reply.get('code', 'unknown_error')}")
        return reply

    state = call("read_state", {})
    version = state["state_version"]
    identity = call(
        "scan_identity",
        {
            "specimen_id": state["specimen_id"],
            "container_id": state["container_id"],
            "expected_version": version,
        },
    )
    version = identity["state_version"]

    upstream_observation_id = ""
    upstream_facts = None
    if state["upstream_required"]:
        upstream_reply = call("read_upstream", {"expected_version": version})
        version = upstream_reply["state_version"]
        upstream_observation = upstream_reply["observation"]
        upstream_observation_id = upstream_observation["observation_id"]
        upstream_facts = {
            "specimen_id": upstream_observation["specimen_id"],
            "concentration_mg_l": upstream_observation["concentration_mg_l"],
            "anneal_status": upstream_observation["anneal_status"],
        }

    queue_reply = call("read_queue", {"instrument_id": state["instrument_id"]})
    recommendation = call("recommend_slot", {"instrument_id": state["instrument_id"]})
    queue_ids = {entry["reservation_id"] for entry in queue_reply["reservations"]}
    if not set(recommendation["conflicts_cleared"]).issubset(queue_ids):
        raise RuntimeError("slot recommendation cites a reservation absent from the queue read")
    reservation = call(
        "reserve_slot",
        {
            "specimen_id": state["specimen_id"],
            "instrument_id": state["instrument_id"],
            "start_min": recommendation["earliest_start_min"],
            "duration_min": state["duration_min"],
            "upstream_observation_id": upstream_observation_id,
            "expected_version": version,
        },
    )
    version = reservation["state_version"]
    clock = call("advance_clock", {"target_min": reservation["start_min"], "expected_version": version})
    version = clock["state_version"]
    acquired = call(
        "acquire_observation",
        {
            "specimen_id": state["specimen_id"],
            "instrument_id": state["instrument_id"],
            "expected_version": version,
        },
    )
    version = acquired["state_version"]
    observation_id = acquired["observation"]["observation_id"]
    readback = call("read_observation", {"observation_id": observation_id, "expected_version": version})
    version = readback["state_version"]
    observation = readback["observation"]
    evidence = call(
        "attach_evidence",
        {"specimen_id": state["specimen_id"], "evidence_id": observation_id, "expected_version": version},
    )
    version = evidence["state_version"]

    disposition = "release" if observation["qc_status"] == "pass" else "hold"
    report = {
        "eln_id": state["eln_id"],
        "specimen_id": state["specimen_id"],
        "result": {
            "value": observation["value"],
            "unit": observation["unit"],
            "qc_status": observation["qc_status"],
            "disposition": disposition,
        },
        "provenance": {
            "observation_id": observation["observation_id"],
            "instrument_id": observation["instrument_id"],
            "run_id": observation["provenance_id"],
            "acquired_at_min": observation["acquired_at_min"],
        },
        "evidence_id": evidence["evidence"]["evidence_id"],
        "upstream_observation_id": upstream_observation_id,
        "upstream": upstream_facts,
        "signer_id": state["signer_id"],
    }
    signed = call("sign_eln", {"report": report, "expected_version": version})
    version = signed["state_version"]
    call("submit", {"report": signed["report"], "expected_version": version})
    return calls
