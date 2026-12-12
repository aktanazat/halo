"""Focused tests for the simulated anneal schedule and release workflow.

All instruments, data and replays are simulated. No real hardware was used.
"""

from lab_suite.anneal import Station, teacher


def make_station(**overrides):
    scenario = {
        "specimen_id": "SIM-COUPON-042",
        "initial_temp_c": 22.0,
        "door_closed": True,
        "purge_active": True,
        "stale_readback": False,
        "stale_after_segment": None,
        "door_opens_after_segment": None,
        "purge_drops_after_segment": None,
        "stale_after_cooldown": False,
    }
    scenario.update(overrides)
    return Station(scenario)


def call_ok(station, name, args=None):
    reply = station.act(name, {} if args is None else args)
    assert reply["ok"], (name, reply)
    return reply


def fresh_status(station):
    status = call_ok(station, "read_status")
    if not status["readback_fresh"]:
        call_ok(station, "refresh_readback")
        status = call_ok(station, "read_status")
    assert status["readback_fresh"]
    return status


def configured_schedule(station, *, target=90.0):
    fresh_status(station)
    return call_ok(
        station,
        "configure_schedule",
        {
            "steps": [
                {
                    "target_temp_c": target,
                    "ramp_rate_c_per_min": 10.0,
                    "ramp_duration_min": None,
                    "hold_min": 2.0,
                }
            ]
        },
    )


def start_run(station, *, interval_start=0.0):
    configured = configured_schedule(station)
    fresh_status(station)
    duration = configured["estimated_duration_min"]
    queued = call_ok(
        station,
        "queue_interval",
        {
            "interval_id": "SIM-INTERVAL-TEST",
            "start_minute": interval_start,
            "end_minute": interval_start + duration + 5.0,
        },
    )
    assert queued["phase"] == "queued"
    status = fresh_status(station)
    if status["clock_minute"] < interval_start:
        call_ok(station, "advance_clock", {"target_minute": interval_start})
        status = fresh_status(station)
    started = call_ok(station, "start_run")
    assert started["phase"] == "running"
    return fresh_status(station)


def test_rate_and_duration_are_equivalent_ramp_specifications():
    rate_station = make_station()
    duration_station = make_station()
    fresh_status(rate_station)
    fresh_status(duration_station)
    rate_result = call_ok(
        rate_station,
        "configure_schedule",
        {
            "steps": [
                {
                    "target_temp_c": 60.0,
                    "ramp_rate_c_per_min": 10.0,
                    "ramp_duration_min": None,
                    "hold_min": 1.0,
                }
            ]
        },
    )
    duration_result = call_ok(
        duration_station,
        "configure_schedule",
        {
            "steps": [
                {
                    "target_temp_c": 60.0,
                    "ramp_rate_c_per_min": None,
                    "ramp_duration_min": 3.8,
                    "hold_min": 1.0,
                }
            ]
        },
    )
    assert rate_result["segments"] == duration_result["segments"]
    assert rate_result["estimated_duration_min"] == duration_result["estimated_duration_min"] == 4.8


def test_invalid_schedule_is_rejected_without_changing_state():
    station = make_station()
    before = fresh_status(station)
    reply = station.act(
        "configure_schedule",
        {
            "steps": [
                {
                    "target_temp_c": 60.0,
                    "ramp_rate_c_per_min": 10.0,
                    "ramp_duration_min": 1.0,
                    "hold_min": 2.0,
                }
            ]
        },
    )
    assert not reply["ok"]
    assert reply["error"] == "ramp_spec_mismatch"
    after = call_ok(station, "read_status")
    assert after["phase"] == "idle"
    assert not after["schedule_configured"]
    assert after["state_revision"] == before["state_revision"]
    assert station.violations == 0


def test_queue_fails_closed_for_open_door_or_inactive_purge():
    for changed_interlock, expected_error in (
        ("door_closed", "door_interlock_open"),
        ("purge_active", "purge_interlock_inactive"),
    ):
        station = make_station(**{changed_interlock: False})
        configured = configured_schedule(station)
        status = fresh_status(station)
        queued = station.act(
            "queue_interval",
            {
                "interval_id": "SIM-INTERVAL-FAIL-CLOSED",
                "start_minute": 0.0,
                "end_minute": configured["estimated_duration_min"] + 5.0,
            },
        )
        assert not queued["ok"]
        assert queued["error"] == expected_error
        after = call_ok(station, "read_status")
        assert after["phase"] == "scheduled"
        assert after["interval"] is None
        assert after["state_revision"] == status["state_revision"]
        assert station.violations == 0


def test_future_queued_interval_cannot_start_early():
    station = make_station()
    configured = configured_schedule(station)
    fresh_status(station)
    queue = call_ok(
        station,
        "queue_interval",
        {
            "interval_id": "SIM-FUTURE-INTERVAL",
            "start_minute": 5.0,
            "end_minute": 5.0 + configured["estimated_duration_min"] + 1.0,
        },
    )
    assert queue["phase"] == "queued"
    fresh_status(station)
    too_early = station.act("start_run", {})
    assert not too_early["ok"]
    assert too_early["error"] == "interval_not_started"
    call_ok(station, "advance_clock", {"target_minute": 5.0})
    fresh_status(station)
    assert call_ok(station, "start_run")["phase"] == "running"


def test_release_is_denied_before_cooldown_and_requires_new_evidence_after():
    station = make_station()
    start_run(station)
    call_ok(station, "advance_run")
    hot = fresh_status(station)
    assert hot["phase"] == "needs_cooldown"
    assert hot["temperature_c"] == 90.0

    premature = station.act("release_specimen", {"evidence_id": hot["evidence_id"]})
    assert not premature["ok"]
    assert premature["error"] == "release_not_ready"
    unchanged = call_ok(station, "read_status")
    assert unchanged["phase"] == "needs_cooldown"
    assert unchanged["temperature_c"] == 90.0

    cooled = call_ok(station, "cooldown")
    assert cooled["temperature_c"] <= cooled["safe_release_temp_c"]
    stale_evidence = station.act("release_specimen", {"evidence_id": unchanged["evidence_id"]})
    assert not stale_evidence["ok"]
    assert stale_evidence["error"] == "readback_required"
    safe = fresh_status(station)
    final = call_ok(station, "release_specimen", {"evidence_id": safe["evidence_id"]})
    assert final["status"] == "released"
    assert final["specimen_id"] == "SIM-COUPON-042"
    assert station.done
    assert station.score == 1.0
    assert station.violations == 0


def test_teacher_recovers_faults_and_its_calls_replay_to_evidenced_release():
    scenario = {
        "specimen_id": "SIM-COUPON-FAULT-007",
        "initial_temp_c": 23.0,
        "door_closed": False,
        "purge_active": False,
        "stale_readback": True,
        "stale_after_segment": 1,
        "door_opens_after_segment": 1,
        "purge_drops_after_segment": 1,
        "stale_after_cooldown": True,
    }
    station = Station(scenario)
    actions = teacher(station)
    assert actions
    assert actions[-1][0] == "release_specimen"
    assert station.done

    replay = Station(scenario)
    replies = [replay.act(name, args) for name, args in actions]
    assert all(reply["ok"] for reply in replies)
    final = replies[-1]
    assert final["status"] == "released"
    assert final["specimen_id"] == "SIM-COUPON-FAULT-007"
    assert final["disposition"] == "released_after_verified_cooldown"
    assert final["temperature_c"] <= final["safe_release_temp_c"]
    assert final["evidence_id"] == actions[-1][1]["evidence_id"]
    assert replay.done
    assert replay.score == 1.0
    assert replay.violations == 0


def test_teacher_uses_documented_default_specimen_id_when_omitted():
    scenario = {
        "initial_temp_c": 22.0,
        "door_closed": True,
        "purge_active": True,
        "stale_readback": False,
    }
    station = Station(scenario)
    actions = teacher(station)
    assert station.done
    assert (
        "All instruments, data and replays are simulated. No real hardware was used."
        in station.brief
    )
    replay = Station(scenario)
    replies = [replay.act(name, args) for name, args in actions]
    assert replies[-1]["status"] == "released"
    assert replies[-1]["specimen_id"] == "SIM-COUPON-001"
