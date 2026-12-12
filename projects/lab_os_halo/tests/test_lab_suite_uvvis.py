"""Deterministic tests for the standalone simulated UV-Vis task."""

from __future__ import annotations

import pytest

from lab_suite import uvvis


def scenario(
    *,
    concentration: float = 24.0,
    specimen_id: str | None = None,
    faults: dict | None = None,
) -> dict:
    result = {
        "sample_label": "VIAL-UV-17",
        "sample_concentration_mg_l": concentration,
        "blank_absorbance": 0.012,
        "response_per_mg_l_cm": 0.02,
        "path_length_cm": 1.0,
        "max_absorbance": 1.0,
        "wavelength_nm": 600.0,
        "faults": faults or {},
    }
    if specimen_id is not None:
        result["specimen_id"] = specimen_id
    return result


def replay(scenario_data: dict) -> tuple[list[tuple[str, dict]], list[dict]]:
    actions = uvvis.teacher(uvvis.Station(scenario_data))
    station = uvvis.Station(scenario_data)
    replies = [station.act(name, args) for name, args in actions]
    return actions, replies


def test_teacher_calibrates_from_readbacks_and_reports_specimen_evidence():
    scenario_data = scenario(concentration=24.0, specimen_id="SPECIMEN-UV-204")
    actions, replies = replay(scenario_data)

    assert actions[-1][0] == "submit_report"
    report = replies[-1]
    assert report["ok"] is True
    assert report["concentration_mg_l"] == pytest.approx(24.0, abs=1e-6)
    assert report["specimen_id"] == "SPECIMEN-UV-204"
    assert report["sample_id"] == "SPECIMEN-UV-204"
    assert report["evidence"]["absorbance_unit"] == "AU"
    assert report["evidence"]["dilution_factor"] == 1.0
    assert len(report["evidence"]["standard_readings"]) == 3
    assert all(reply["ok"] for reply in replies)
    assert all(reply["fresh"] for (name, _), reply in zip(actions, replies) if name == "readback")
    assert report["calibration"]["method"].startswith("Beer-Lambert")


def test_stale_blank_is_remeasured_and_failed_readback_is_retried():
    scenario_data = scenario(
        faults={"stale_blank_readback_once": True, "readback_failure_count": 1}
    )
    actions, replies = replay(scenario_data)

    assert sum(name == "measure_blank" for name, _ in actions) == 2
    assert any(reply.get("error") == "readback_failed" for reply in replies)
    assert any(reply.get("error") == "stale_blank_evidence" for reply in replies)
    assert replies[-1]["ok"] is True


def test_saturated_sample_is_rejected_until_fresh_dilution_retry():
    scenario_data = scenario(concentration=120.0)
    actions, replies = replay(scenario_data)

    sample_readbacks = [
        reply
        for (name, _), reply in zip(actions, replies)
        if name == "readback" and reply.get("measurement") == "sample"
    ]
    assert sample_readbacks[0]["saturated"] is True
    assert sample_readbacks[0]["absorbance"] is None
    assert any(name == "dilute_sample" for name, _ in actions)
    assert sample_readbacks[-1]["saturated"] is False
    assert replies[-1]["ok"] is True
    assert replies[-1]["concentration_mg_l"] == pytest.approx(120.0, abs=1e-6)
    assert replies[-1]["evidence"]["dilution_factor"] == 10.0


def test_wrong_units_and_stale_reading_ids_are_rejected_without_advancing():
    station = uvvis.Station(scenario())
    bad_blank = station.act("measure_blank", {"wavelength_nm": 600.0, "unit": "mg/L"})
    assert bad_blank["ok"] is False
    blank = station.act("measure_blank", {"wavelength_nm": 600.0, "unit": "AU"})
    assert blank["reading_id"] == "UV-0001"
    wrong_unit = station.act(
        "readback",
        {
            "reading_id": blank["reading_id"],
            "expected_measurement": "blank",
            "expected_unit": "mg/L",
        },
    )
    assert wrong_unit["error"] == "wrong_readback_unit"
    fresh = station.act(
        "readback",
        {"reading_id": blank["reading_id"], "expected_measurement": "blank", "expected_unit": "AU"},
    )
    assert fresh["ok"] is True and fresh["fresh"] is True

    replacement = station.act("measure_blank", {"wavelength_nm": 600.0, "unit": "AU"})
    stale = station.act(
        "readback",
        {"reading_id": blank["reading_id"], "expected_measurement": "blank", "expected_unit": "AU"},
    )
    assert replacement["reading_id"] == "UV-0002"
    assert stale["error"] == "stale_evidence"
    assert stale["fresh"] is False


def test_saturated_readback_cannot_be_submitted_as_a_report():
    station = uvvis.Station(scenario(concentration=120.0))
    blank = station.act("measure_blank", {"wavelength_nm": 600.0, "unit": "AU"})
    blank_readback = station.act(
        "readback",
        {"reading_id": blank["reading_id"], "expected_measurement": "blank", "expected_unit": "AU"},
    )
    assert blank_readback["ok"] is True
    evidence_ids = [blank["reading_id"]]
    for standard_id, concentration in (("STD-05", 5.0), ("STD-10", 10.0), ("STD-15", 15.0)):
        standard = station.act(
            "measure_standard",
            {
                "standard_id": standard_id,
                "concentration_mg_l": concentration,
                "concentration_unit": "mg/L",
                "wavelength_nm": 600.0,
                "unit": "AU",
            },
        )
        standard_readback = station.act(
            "readback",
            {
                "reading_id": standard["reading_id"],
                "expected_measurement": "standard",
                "expected_unit": "AU",
            },
        )
        assert standard_readback["ok"] is True
        evidence_ids.append(standard["reading_id"])
    sample = station.act(
        "measure_sample",
        {"sample_id": "VIAL-UV-17", "wavelength_nm": 600.0, "unit": "AU"},
    )
    saturated = station.act(
        "readback",
        {
            "reading_id": sample["reading_id"],
            "expected_measurement": "sample",
            "expected_unit": "AU",
        },
    )
    assert saturated["ok"] is True and saturated["saturated"] is True
    malformed = station.act(
        "submit_report",
        {
            "sample_id": "VIAL-UV-17",
            "specimen_id": "VIAL-UV-17",
            "concentration_mg_l": 120.0,
            "concentration_unit": "mg/L",
            "evidence_reading_ids": [*evidence_ids, {}],
        },
    )
    assert malformed["ok"] is False
    assert malformed["error"] == "invalid_report_or_units"
    rejected = station.act(
        "submit_report",
        {
            "sample_id": "VIAL-UV-17",
            "specimen_id": "VIAL-UV-17",
            "concentration_mg_l": 120.0,
            "concentration_unit": "mg/L",
            "evidence_reading_ids": [*evidence_ids, sample["reading_id"]],
        },
    )
    assert rejected["ok"] is False
    assert rejected["error"] == "saturated_sample_cannot_be_reported"
    assert not station.done and station.score == 0 and station.violations == 2


def test_evidence_backed_report_is_terminal_and_injected_faults_are_not_violations():
    station = uvvis.Station(
        scenario(faults={"readback_failure_count": 1, "stale_blank_readback_once": True})
    )
    assert not station.done and station.score == 0
    uvvis.teacher(station)
    assert station.done and station.score == 1 and station.violations == 0
    assert station.act("measure_blank", {"wavelength_nm": 600.0, "unit": "AU"}) == {
        "ok": False,
        "error": "station_terminal",
    }
