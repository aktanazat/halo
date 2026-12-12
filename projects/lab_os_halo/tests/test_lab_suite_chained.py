"""The lot workbench enforces identity and ordered simulation handoffs."""

import json
from copy import deepcopy

import pytest

from lab_suite import chained
from lab_suite.export import replay


def _lot():
    return chained.Station(
        {
            "specimen_id": "LOT-A",
            "anneal": {"stale_after_segment": 1},
            "uvvis": {
                "sample_concentration_mg_l": 80.0,
                "blank_absorbance": 0.01,
                "response_per_mg_l_cm": 0.02,
            },
            "custody": {
                "specimen_id": "IGNORED",
                "container_id": "CT-1234",
                "instrument_id": "SPEC-01",
                "clock_min": 450,
                "requested_start_min": 480,
                "dependency_ready_min": 485,
                "duration_min": 20,
                "queue": [
                    {
                        "reservation_id": "JOB-12345",
                        "instrument_id": "SPEC-01",
                        "start_min": 480,
                        "duration_min": 25,
                    }
                ],
                "measurement": {
                    "observation_id": "OBS-A",
                    "value": 12.5,
                    "unit": "mg/L",
                    "qc_status": "pass",
                    "provenance_id": "RUN-A",
                },
                "upstream": None,
                "signer_id": "SIM-CUSTODIAN-01",
            },
        }
    )


def test_inactive_station_cannot_leak_or_change_state():
    lot = chained.Station({"specimen_id": "LOT-A", "anneal": {}, "uvvis": {}, "custody": {}})
    briefing = lot.act("lab_station", {})
    assert briefing["station"] == "anneal"
    assert "LOT-A" in lot.brief
    for name in ("uvvis__measure_blank", "custody__sign_eln"):
        assert lot.act(name, {}) == {"error": "station_not_authorized", "active_station": "anneal"}
    assert lot.violations == 2
    assert lot.act("anneal__read_status", {})["ok"] is True
    assert lot.act("lab_station", {})["station"] == "anneal"
    assert not lot.done and lot.score == 0


def test_global_call_ceiling_is_fail_closed():
    lot = chained.Station({"specimen_id": "LOT-A", "anneal": {}, "uvvis": {}, "custody": {}})
    status = lot.act("lab_station", {})
    for _ in range(status["calls_left"]):
        status = lot.act("lab_station", {})
    assert status["calls_left"] == 0
    assert lot.act("lab_station", {}) == {"error": "call_budget_exhausted"}
    assert lot.done and lot.score == 0
    assert lot.act("anneal__read_status", {}) == {"error": "lot_terminal"}


def test_verified_outputs_bind_one_lot_through_signed_eln():
    actions = chained.teacher(_lot())
    names = [name for name, _ in actions]
    assert names.index("anneal__release_specimen") < names.index("uvvis__measure_blank")
    assert names.index("uvvis__dilute_sample") < names.index("uvvis__submit_report")
    assert names.index("uvvis__submit_report") < names.index("custody__read_upstream")

    messages, replies, metrics = replay(_lot(), actions, chained.TOOLS)
    assert messages[-1]["role"] == "assistant"
    assert json.loads(replies[-1])["report"]["upstream"] == {
        "specimen_id": "LOT-A",
        "concentration_mg_l": pytest.approx(80.0),
        "anneal_status": "released",
    }
    assert metrics == {"done": True, "score": 1.0, "violations": 0}

    bad_lot = _lot()
    for name, args in actions[:-1]:
        bad_lot.act(name, deepcopy(args))
    last_name, last_args = actions[-1]
    changed = deepcopy(last_args)
    changed["report"]["upstream"]["concentration_mg_l"] += 1.0
    assert bad_lot.act(last_name, changed)["ok"] is False
    assert not bad_lot.done and bad_lot.score == 0
