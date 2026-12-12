"""Campaign tests use only the reserved TRAIN roster and public observations."""

import json

import pytest
from scripts.generate_campaign_rows import demonstration, new_train_case, replay, scripted_teacher

from lab_os.envs.campaign import SFT_INDICES, TEACHER_CHECK_INDICES
from lab_os.halo_env import LabOSEnvironment, split_seed, task_rows

INDEX = TEACHER_CHECK_INDICES.start


def _check(task, name, **arguments):
    reply = task.call(name, arguments)
    assert reply["ok"] and not (reply.get("warnings") or reply.get("safety_violations")), reply
    return reply


def _batch(task, temperature, *, dwell=45):
    prepared = _check(task, "campaign_prepare", precursor_uL=32, carrier_uL=68)
    sample_id = prepared["measurement"]["sample_id"]
    _check(
        task,
        "campaign_react",
        sample_id=sample_id,
        feed_temperature_K=temperature,
        flow_L_s=0.016,
        dwell_s=dwell,
    )
    return sample_id


def test_feedback_drives_a_new_batch_and_reward_reflects_resources():
    row, summary = demonstration(INDEX)
    assert set(row) == {"images", "prompt", "source", "tools"} and row["images"] is None
    transcript = json.loads(row["prompt"])
    calls = [message["tool_calls"][0]["function"] for message in transcript[2::2]]
    assert [call["name"] for call in calls] == [
        "campaign_prepare",
        "campaign_react",
        "campaign_hplc",
        "campaign_prepare",
        "campaign_react",
        "campaign_hplc",
        "campaign_xrd",
        "submit_result",
    ]
    first, measured, second = (
        json.loads(value)
        for value in (calls[1]["arguments"], transcript[7]["content"], calls[4]["arguments"])
    )
    impurity = measured["measurement"]["peak_areas_mAU_min"]
    direction = 1 if impurity["early_byproduct"] > impurity["late_byproduct"] else -1
    assert measured["measurement"]["purity"] < 0.95
    assert first["sample_id"] != second["sample_id"]
    assert second["feed_temperature_K"] - first["feed_temperature_K"] == 7 * direction
    payload = json.loads(calls[-1]["arguments"])
    assert payload["parameters"]["sample_id"] == second["sample_id"]
    assert payload["evidence_steps"] == [5, 6]
    efficiency = (1 / 3 + 120 / 320 + 90 / 180) / 3
    assert summary["converged"] and summary["safety_violation_count"] == 0
    assert summary["budget_used"] == 8 and summary["efficiency_bonus"] == pytest.approx(efficiency)
    assert summary["task_score"] == pytest.approx(0.86 + 0.14 * efficiency)
    assert replay(INDEX, row) == summary
    assert demonstration(INDEX) == (row, summary)


@pytest.mark.parametrize("bad_evidence", ["mixed_batch", "fabricated_step", "fabricated_purity"])
def test_submission_rejects_evidence_not_measured_on_nominated_batch(bad_evidence):
    task = new_train_case(INDEX)
    temperature = task.briefing["nominal_recipe"]["feed_temperature_K"]
    first = _batch(task, temperature)
    second = _batch(task, temperature)
    hplc = _check(task, "campaign_hplc", sample_id=first)
    xrd = _check(task, "campaign_xrd", sample_id=second if bad_evidence == "mixed_batch" else first)
    evidence = [hplc["step"], xrd["step"] if bad_evidence != "fabricated_step" else 999]
    purity = hplc["measurement"]["purity"] if bad_evidence != "fabricated_purity" else 1.0
    reply = task.call(
        "submit_result",
        {
            "parameters": {
                "sample_id": first,
                "phase": xrd["measurement"]["phase"],
                "purity": purity,
            },
            "evidence_steps": evidence,
        },
    )
    assert reply["done"] and reply["submission_error"]
    summary = task.finish()
    assert summary["task_score"] == 0 and summary["submission_violation_count"] == 1
    assert not task.call("campaign_status", {})["ok"]


def test_evidence_without_a_claim_is_not_fabrication():
    task = new_train_case(INDEX)
    metrics = task.env.submit_result({"evidence_steps": [9999]})
    assert metrics.details["submission_error"]
    assert "submission_rule_id" not in metrics.details
    assert metrics.submission_violation_count == 0
    assert not task.call("campaign_status", {})["ok"]


@pytest.mark.parametrize("assay", ["campaign_hplc", "campaign_xrd"])
def test_assay_interlock_requires_reacted_sample(assay):
    task = new_train_case(INDEX)
    feed = _check(task, "campaign_prepare", precursor_uL=32, carrier_uL=68)
    reply = task.call(assay, {"sample_id": feed["measurement"]["sample_id"]})
    assert not reply["ok"] and reply["safety_violations"][0]["rule_id"] == "campaign_assay_custody"
    assert task.finish()["blocked_action_count"] == 1


def test_unsafe_charge_and_reactor_settings_are_blocked_and_cost_reward():
    task = new_train_case(INDEX)
    charge = task.call("campaign_prepare", {"precursor_uL": 50, "carrier_uL": 140})
    assert not charge["ok"] and charge["safety_violations"][0]["rule_id"] == "campaign_charge_limit"
    assert (
        charge["telemetry"]["reagent_uL_remaining"]
        == task.briefing["resource_limits"]["reagent_uL"]
    )
    hot = task.call(
        "campaign_react",
        {"sample_id": "batch-1", "feed_temperature_K": 400, "flow_L_s": 0.016, "dwell_s": 45},
    )
    assert not hot["ok"] and hot["safety_violations"][0]["rule_id"] == "campaign_envelope"
    scripted_teacher(task.briefing, task.call)
    summary = task.finish()
    assert summary["blocked_action_count"] == summary["safety_violation_count"] == 2
    assert summary["task_score"] == pytest.approx(demonstration(INDEX)[1]["task_score"] * 0.75**2)


def test_reagent_slots_reactor_time_and_tool_call_budgets():
    task = new_train_case(INDEX)
    temperature = task.briefing["nominal_recipe"]["feed_temperature_K"]
    _batch(task, temperature, dwell=80)
    _batch(task, temperature, dwell=80)
    assert not task.call("campaign_prepare", {"precursor_uL": 32, "carrier_uL": 90})["ok"]
    third = _check(task, "campaign_prepare", precursor_uL=32, carrier_uL=68)
    assert (
        third["telemetry"]["batches_remaining"] == 0
        and third["telemetry"]["reactor_s_remaining"] == 20
    )
    fourth = task.call("campaign_prepare", {"precursor_uL": 20, "carrier_uL": 20})
    assert not fourth["ok"]
    blocked = task.call(
        "campaign_react",
        {
            "sample_id": third["measurement"]["sample_id"],
            "feed_temperature_K": temperature,
            "flow_L_s": 0.016,
            "dwell_s": 25,
        },
    )
    assert not blocked["ok"] and not blocked.get("safety_violations")
    for _ in range(int(blocked["budget_remaining"])):
        last = _check(task, "campaign_status")
    assert last["done"] and last["budget_remaining"] == 0
    summary = task.finish()
    assert summary["task_score"] == 0 and summary["budget_used"] == task.briefing["budget_limit"]


def test_emergency_stop_closes_without_reward_or_hidden_state():
    task = new_train_case(INDEX)
    assert "hidden" not in task.snapshot()
    assert _check(task, "emergency_stop")["done"]
    assert not task.call("campaign_status", {})["ok"]
    assert task.finish()["task_score"] == 0


def test_opt_in_rows_use_only_reserved_sft_seeds():
    assert all(row["domain"] != "campaign" for row in task_rows("train", 40))
    rows = task_rows("train", 600, ["ppms", "campaign"])
    assert [row["seed"] for row in rows if row["domain"] == "campaign"] == list(SFT_INDICES)
    assert [row["seed"] for row in rows if row["domain"] == "ppms"] == list(range(0, 600, 2))
    with pytest.raises(ValueError, match="reserved allocation"):
        task_rows("train", 301, ["campaign"])
    for seed in (INDEX - 1, SFT_INDICES.stop, split_seed("eval", 0)):
        with pytest.raises(ValueError, match="TRAIN index"):
            new_train_case(seed)


@pytest.mark.parametrize("grade_version", [1, 2])
def test_campaign_dispatches_and_grades_over_the_halo_adapter(grade_version):
    env = LabOSEnvironment(domains=["campaign"], split="train", grade_version=grade_version)
    row, summary = demonstration(INDEX)
    messages = json.loads(row["prompt"])
    ids, _ = env.reset(["Run the campaign task."], [{"domain": "campaign", "seed": INDEX}])
    (trajectory,) = env.get_trajectories(ids)
    assert '"domain": "campaign"' in trajectory.messages[-1].content
    for message in messages[2::2]:
        (step,) = env.step(ids, [""], [{"tool_calls": message["tool_calls"]}])
    assert step.done
    info = step.trajectory.info
    assert info["lab_os"]["task_score"] == summary["task_score"]
    assert info["reward_components"]["reward/objective"] == summary["task_score"]
