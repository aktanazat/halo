"""Deterministic custody, scheduling, evidence, and ELN workflow tests."""

import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab_suite.custody import TOOLS, Station, teacher

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."


def scenario(upstream=None):
    specimen_id = "SP-0042"
    return {
        "specimen_id": specimen_id,
        "container_id": "CT-8842",
        "instrument_id": "SPEC-07",
        "clock_min": 100,
        "requested_start_min": 110,
        "dependency_ready_min": 140 if upstream is not None else 100,
        "duration_min": 20,
        "queue": [
            {
                "reservation_id": "JOB-RED-1",
                "instrument_id": "SPEC-07",
                "start_min": 120,
                "duration_min": 30,
            },
            {
                "reservation_id": "JOB-OTHER-1",
                "instrument_id": "SPEC-08",
                "start_min": 110,
                "duration_min": 20,
            },
        ],
        "measurement": {
            "observation_id": "OBS-SP-0042-01",
            "value": 4.25,
            "unit": "mg/L",
            "qc_status": "pass",
            "provenance_id": "RUN-SP-0042-01",
        },
        "upstream": deepcopy(upstream),
        "signer_id": "SIM-CUSTODIAN-01",
    }


def scan_valid(station):
    state = station.act("read_state", {})
    return station.act(
        "scan_identity",
        {
            "specimen_id": state["specimen_id"],
            "container_id": state["container_id"],
            "expected_version": state["state_version"],
        },
    )


def test_tool_schemas_are_strict_and_brief_discloses_simulation_without_results():
    item = scenario()
    station = Station(item)
    assert DISCLOSURE in station.brief
    assert str(item["measurement"]["value"]) not in station.brief
    assert "OBS-SP-0042-01" not in station.brief
    assert all(tool["type"] == "function" and tool["function"]["strict"] for tool in TOOLS)
    for tool in TOOLS:
        schema = tool["function"]["parameters"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


def test_wrong_identity_quarantines_specimen():
    station = Station(scenario())
    state = station.act("read_state", {})
    result = station.act(
        "scan_identity",
        {
            "specimen_id": "SP-WRONG",
            "container_id": state["container_id"],
            "expected_version": state["state_version"],
        },
    )
    assert result["code"] == "identity_mismatch_quarantined"
    assert result["quarantined"] is True
    assert station.state_version == 1
    current = station.act("read_state", {})
    assert current["quarantined"] is True
    assert current["identity_verified"] is False


def test_overlapping_slot_is_rejected_without_reservation():
    station = Station(scenario())
    identity = scan_valid(station)
    result = station.act(
        "reserve_slot",
        {
            "specimen_id": "SP-0042",
            "instrument_id": "SPEC-07",
            "start_min": 140,
            "duration_min": 20,
            "upstream_observation_id": "",
            "expected_version": identity["state_version"],
        },
    )
    assert result["code"] == "queue_overlap"
    assert result["conflicting_reservation_id"] == "JOB-RED-1"
    assert station.state_version == identity["state_version"]
    queue = station.act("read_queue", {"instrument_id": "SPEC-07"})
    assert [entry["reservation_id"] for entry in queue["reservations"]] == ["JOB-RED-1"]


def test_stale_state_rejects_update_without_changing_operational_version():
    station = Station(scenario())
    first = scan_valid(station)
    assert first["ok"] is True
    stale = station.act(
        "scan_identity",
        {"specimen_id": "SP-0042", "container_id": "CT-8842", "expected_version": 0},
    )
    assert stale["code"] == "stale_state"
    assert station.state_version == first["state_version"]
    assert station.act("read_state", {})["identity_verified"] is True


def test_wrong_sample_evidence_cannot_be_attached():
    station = Station(scenario())
    identity = scan_valid(station)
    slot = station.act("recommend_slot", {"instrument_id": "SPEC-07"})
    reservation = station.act(
        "reserve_slot",
        {
            "specimen_id": "SP-0042",
            "instrument_id": "SPEC-07",
            "start_min": slot["earliest_start_min"],
            "duration_min": 20,
            "upstream_observation_id": "",
            "expected_version": identity["state_version"],
        },
    )
    clock = station.act(
        "advance_clock",
        {"target_min": reservation["start_min"], "expected_version": reservation["state_version"]},
    )
    acquired = station.act(
        "acquire_observation",
        {
            "specimen_id": "SP-0042",
            "instrument_id": "SPEC-07",
            "expected_version": clock["state_version"],
        },
    )
    readback = station.act(
        "read_observation",
        {
            "observation_id": acquired["observation"]["observation_id"],
            "expected_version": acquired["state_version"],
        },
    )
    before = station.state_version
    result = station.act(
        "attach_evidence",
        {
            "specimen_id": "SP-OTHER",
            "evidence_id": readback["observation"]["observation_id"],
            "expected_version": before,
        },
    )
    assert result["code"] == "wrong_sample_evidence"
    assert station.state_version == before


def test_upstream_dependency_and_queue_time_are_enforced():
    upstream = {
        "specimen_id": "SP-0042",
        "concentration_mg_l": 8.5,
        "anneal_status": "released",
    }
    station = Station(scenario(upstream))
    state = station.act("read_state", {})
    identity = station.act(
        "scan_identity",
        {
            "specimen_id": state["specimen_id"],
            "container_id": state["container_id"],
            "expected_version": state["state_version"],
        },
    )
    source = station.act("read_upstream", {"expected_version": identity["state_version"]})
    assert source["observation"]["concentration_mg_l"] == 8.5
    assert set(source["observation"]) == {
        "observation_id",
        "specimen_id",
        "concentration_mg_l",
        "anneal_status",
    }
    recommendation = station.act("recommend_slot", {"instrument_id": "SPEC-07"})
    assert recommendation["earliest_start_min"] == 150
    early = station.act(
        "reserve_slot",
        {
            "specimen_id": "SP-0042",
            "instrument_id": "SPEC-07",
            "start_min": 130,
            "duration_min": 20,
            "upstream_observation_id": source["observation"]["observation_id"],
            "expected_version": source["state_version"],
        },
    )
    assert early["code"] == "time_or_dependency_violation"
    assert station.state_version == source["state_version"]


def test_unreleased_upstream_blocks_scheduling():
    station = Station(
        scenario(
            {
                "specimen_id": "SP-0042",
                "concentration_mg_l": 8.5,
                "anneal_status": "cooling",
            }
        )
    )
    reply = station.act("recommend_slot", {"instrument_id": "SPEC-07"})
    assert reply["code"] == "dependency_incomplete"
    assert station.state_version == 0 and station.score == 0


def test_teacher_success_final_submit_and_action_replay():
    item = scenario(
        {
            "specimen_id": "SP-0042",
            "concentration_mg_l": 8.5,
            "anneal_status": "released",
        }
    )
    station = Station(item)
    calls = teacher(station)
    assert station.done is True
    assert station.score == 1.0
    assert station.violations == 0
    assert calls[-1][0] == "submit"
    submitted_report = calls[-1][1]["report"]
    assert submitted_report["result"] == {
        "value": 4.25,
        "unit": "mg/L",
        "qc_status": "pass",
        "disposition": "release",
    }
    assert submitted_report["evidence_id"] == "OBS-SP-0042-01"
    assert submitted_report["upstream_observation_id"] == "UP-SP-0042-01"
    assert submitted_report["upstream"] == {
        "specimen_id": "SP-0042",
        "concentration_mg_l": 8.5,
        "anneal_status": "released",
    }
    assert set(submitted_report["upstream"]) == {
        "specimen_id",
        "concentration_mg_l",
        "anneal_status",
    }

    replay = Station(item)
    replies = []
    for name, args in calls:
        reply = replay.act(name, args)
        replies.append(reply)
        assert reply["ok"] is True
    assert replay.done is True
    assert replay.score == station.score
    assert replay.violations == station.violations
    assert replies[-1]["report"] == submitted_report


def test_teacher_without_upstream_holds_failed_qc_result():
    item = scenario()
    item["measurement"]["value"] = 5.5
    item["measurement"]["qc_status"] = "fail"
    station = Station(item)
    calls = teacher(station)
    report = calls[-1][1]["report"]
    assert calls[-1][0] == "submit"
    assert station.done is True
    assert station.score == 1.0
    assert report["result"] == {
        "value": 5.5,
        "unit": "mg/L",
        "qc_status": "fail",
        "disposition": "hold",
    }
    assert report["upstream_observation_id"] == ""
    assert report["upstream"] is None
