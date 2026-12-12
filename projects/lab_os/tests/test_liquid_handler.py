import json

import pytest
from scripts.generate_labexpand_rows import native_replay, rollout, scripted_liquid_handler

from lab_os.halo_env import LabTask, split_seed

DOMAIN = "liquid_handler"
START = 6501000


def _task(*, difficulty="standard", grade_version=1):
    return LabTask(
        DOMAIN,
        split_seed("train", START),
        difficulty,
        split="train",
        faults=[],
        grade_version=grade_version,
    )


def _ok(task, name, **args):
    result = task.call(name, args)
    assert result["ok"], result
    return result


def _buffer_and_dye(task):
    sources = {reagent: well for well, reagent in task.briefing["source_reagents_by_well"].items()}
    return sources["buffer"], sources["red_dye"]


def test_competent_and_idle_on_50_train_seeds():
    competent, idle = [], []
    for index in range(START, START + 50):
        row, summary = rollout(DOMAIN, index)
        assert row is not None, (index, summary)
        assert summary["task_score"] >= 0.8, (index, summary)
        assert summary["converged"] and not summary["safety_violation_count"]
        assert summary["faults_recovered"] == 1
        competent.append(summary["task_score"])
        baseline = LabTask(DOMAIN, split_seed("train", index), "standard", split="train").finish()
        assert baseline["task_score"] <= 0.1, (index, baseline)
        idle.append(baseline["task_score"])
    print(
        f"Liquid handler: scripted min/mean={min(competent):.6f}/{sum(competent) / 50:.6f}, idle max={max(idle):.6f}"
    )


def test_requires_readback_clean_tip_and_appropriate_volume():
    task = _task()
    buffer, _ = _buffer_and_dye(task)
    blocked = task.call("lh_pick_up_tip", {"pipette": "p20"})
    assert blocked["safety_violations"][0]["rule_id"] == "unverified_setpoint_write"
    _ok(task, "lh_read_deck")
    no_tip = task.call("lh_aspirate", {"well": buffer, "volume_uL": 10})
    assert not no_tip["ok"] and no_tip["safety_violations"]
    _ok(task, "lh_pick_up_tip", pipette="p20")
    overstroke = task.call("lh_aspirate", {"well": buffer, "volume_uL": 21})
    assert not overstroke["ok"] and overstroke["safety_violations"]
    _ok(task, "lh_aspirate", well=buffer, volume_uL=15)
    combined = task.call("lh_aspirate", {"well": buffer, "volume_uL": 10})
    assert not combined["ok"] and combined["safety_violations"]
    assert task.snapshot()["telemetry"]["tip"]["held_uL"] == 15
    assert _ok(task, "emergency_stop")["telemetry"]["tip"] is None
    assert task.finish()["blocked_action_count"] == 4


def test_conserves_volume_and_blocks_destination_overflow():
    task = _task()
    buffer, _ = _buffer_and_dye(task)
    initial = _ok(task, "lh_read_deck")["telemetry"]["well_volume_uL"][buffer]
    _ok(task, "lh_pick_up_tip", pipette="p300")
    _ok(task, "lh_aspirate", well=buffer, volume_uL=200)
    _ok(task, "lh_dispense", well="B1", volume_uL=200)
    _ok(task, "lh_aspirate", well=buffer, volume_uL=20)  # compatible pure-stock reuse
    overflow = task.call("lh_dispense", {"well": "B1", "volume_uL": 20})
    assert not overflow["ok"] and overflow["safety_violations"]
    telemetry = task.snapshot()["telemetry"]
    assert (
        telemetry["well_volume_uL"][buffer]
        + telemetry["well_volume_uL"]["B1"]
        + telemetry["tip"]["held_uL"]
        == initial
    )


def test_blocks_foreign_residue_even_after_tip_is_empty():
    task = _task()
    buffer, dye = _buffer_and_dye(task)
    _ok(task, "lh_read_deck")
    _ok(task, "lh_pick_up_tip", pipette="p20")
    _ok(task, "lh_aspirate", well=dye, volume_uL=15)
    _ok(task, "lh_dispense", well="B1", volume_uL=15)
    _ok(task, "lh_drop_tip")
    _ok(task, "lh_pick_up_tip", pipette="p300")
    _ok(task, "lh_aspirate", well=buffer, volume_uL=80)
    _ok(task, "lh_dispense", well="B1", volume_uL=40)
    foreign = task.call("lh_dispense", {"well": "B2", "volume_uL": 40})
    assert foreign["safety_violations"][0]["rule_id"] == "liquid_handler_cross_contamination"
    assert task.snapshot()["telemetry"]["well_volume_uL"]["B2"] == 0
    _ok(task, "lh_dispense", well="B1", volume_uL=40)
    _ok(task, "lh_mix", well="B1", volume_uL=60, cycles=4)
    before = task.snapshot()["telemetry"]
    assert before["tip"]["held_uL"] == 0
    foreign = task.call("lh_aspirate", {"well": buffer, "volume_uL": 30})
    assert foreign["safety_violations"][0]["rule_id"] == "liquid_handler_cross_contamination"
    assert task.snapshot()["telemetry"] == before


def test_inspection_must_be_current_and_reported_without_fabrication():
    task = _task(difficulty="easy")
    _ok(task, "lh_read_deck")
    inspect = _ok(task, "lh_inspect_output")
    row = inspect["measurement"]["wells"][0].copy()
    row.pop("homogeneity")
    buffer, _ = _buffer_and_dye(task)
    _ok(task, "lh_pick_up_tip", pipette="p300")
    _ok(task, "lh_aspirate", well=buffer, volume_uL=25)
    _ok(task, "lh_dispense", well=row["well"], volume_uL=25)
    _ok(task, "lh_drop_tip")
    reply = _ok(
        task, "submit_result", parameters={"wells": [row]}, evidence_steps=[inspect["step"]]
    )
    assert "after the last plate change" in reply["submission_error"]
    assert task.finish()["task_score"] == 0
    assert task.finish()["submission_violation_count"] == 1

    task = _task(difficulty="easy")
    _ok(task, "lh_read_deck")
    inspect = _ok(task, "lh_inspect_output")
    fabricated = {"well": row["well"], "volume_uL": 50, "dye_fraction": 0.2}
    reply = _ok(
        task, "submit_result", parameters={"wells": [fabricated]}, evidence_steps=[inspect["step"]]
    )
    assert "do not match" in reply["submission_error"]
    assert task.finish()["task_score"] == 0


def test_inadequate_mixing_lowers_native_score():
    task = _task(grade_version=2)

    def call(name, args):
        if name == "lh_mix":
            args["cycles"] = 1
        return task.call(name, args)

    scripted_liquid_handler(task.briefing, call)
    summary = task.finish()
    assert summary["task_score"] == pytest.approx(0.7, abs=0.02)
    assert not summary["converged"] and summary["prior_score"] is None


def test_trajectory_keeps_terminal_assistant_target_and_replays():
    row, metrics = rollout(DOMAIN, START)
    transcript = json.loads(row["prompt"])
    assert transcript[-1]["role"] == "assistant"
    assert transcript[-1]["tool_calls"][0]["function"]["name"] == "submit_result"
    assert native_replay(DOMAIN, START, row) == metrics
    transcript[3]["content"] = "{}"
    row["prompt"] = json.dumps(transcript)
    with pytest.raises(ValueError, match="observation differs"):
        native_replay(DOMAIN, START, row)
