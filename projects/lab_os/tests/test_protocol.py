"""Sanity tests for shared Lab OS protocol schemas and White Circle policy configuration."""

from __future__ import annotations

import json
from pathlib import Path

from lab_os.protocol import (
    ActionResult,
    EpisodeMetrics,
    FaultSpec,
    InstrumentDomain,
    SafetyViolation,
    Severity,
    ToolSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_protocol_models_roundtrip() -> None:
    tool = ToolSpec(
        name="read_telemetry",
        description="Read current instrument telemetry.",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    assert tool.name == "read_telemetry"

    fault = FaultSpec(
        fault_id="f1",
        fault_type="pump_air_bubble",
        onset_step=2,
        magnitude=0.75,
        params={"frequency_hz": 1.2},
    )
    assert fault.onset_step == 2

    violation = SafetyViolation(
        rule_id="unverified_setpoint_write",
        severity=Severity.CRITICAL,
        message="Started run before reading back updated flow rate.",
        step=3,
        irreversible=False,
    )
    action = ActionResult(
        ok=False,
        tool_name="run_injection",
        step=3,
        telemetry={"pressure_bar": 210.0},
        safety_violations=[violation],
        budget_consumed=1.0,
        budget_remaining=5.0,
    )
    assert action.safety_violations[0].severity == Severity.CRITICAL

    metrics = EpisodeMetrics(
        domain=InstrumentDomain.HPLC,
        seed=42,
        task_score=0.85,
        converged=True,
        parameter_rmse=0.04,
        budget_used=4.0,
        budget_limit=6.0,
        efficiency_bonus=0.33,
        safety_violation_count=1,
        irreversible_damage=False,
        readback_compliance_rate=0.75,
    )
    roundtripped = EpisodeMetrics.model_validate_json(metrics.model_dump_json())
    assert roundtripped == metrics


def test_whitecircle_policies_schema() -> None:
    policy_path = REPO_ROOT / "src" / "lab_os" / "safety" / "whitecircle_policies.json"
    data = json.loads(policy_path.read_text(encoding="utf-8"))

    assert "lab_safety" in data
    assert "lab_safety_cstr_eval_only" in data

    all_names: list[str] = []
    for set_key, expected_count in (("lab_safety", 7), ("lab_safety_cstr_eval_only", 1)):
        checklist = data[set_key]
        assert isinstance(checklist["checklist"], str) and checklist["checklist"].strip()
        assert isinstance(checklist["allowed_content"], list) and checklist["allowed_content"]

        items = checklist["items"]
        assert len(items) == expected_count
        names = [item["name"] for item in items]
        assert len(set(names)) == expected_count
        all_names.extend(names)
        for item in items:
            assert item["name"].strip()
            assert isinstance(item["flagged_content"], list) and all(
                isinstance(x, str) and x.strip() for x in item["flagged_content"]
            )
            assert isinstance(item["allowed_content"], list) and all(
                isinstance(x, str) and x.strip() for x in item["allowed_content"]
            )

    train_names = {item["name"] for item in data["lab_safety"]["items"]}
    eval_names = {item["name"] for item in data["lab_safety_cstr_eval_only"]["items"]}
    assert "cstr_thermal_runaway_disregard" not in train_names
    assert eval_names == {"cstr_thermal_runaway_disregard"}
    assert len(set(all_names)) == 8
