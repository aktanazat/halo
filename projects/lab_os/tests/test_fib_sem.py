import base64
import json
from io import BytesIO
from math import log
from statistics import median

import numpy as np
import pytest
from PIL import Image
from scripts.generate_fib_rows import TeachingError, demonstration, replay, teach_fib

from lab_os.halo_env import LabTask, split_seed, task_rows

SECTION, VOLUME = 6520600, 6520601


def run(task, name, **args):
    reply = task.call(name, args)
    assert reply["ok"], reply
    assert not reply.get("safety_violations"), reply
    return reply


def ready(task):
    run(task, "fib_set_chamber", closed=True)
    run(task, "fib_pump", seconds=64)
    run(task, "fib_set_stage", height_mm=0, tilt_deg=52)
    return run(task, "fib_status")["telemetry"]


def beam(task, kv, na):
    run(task, "fib_set_beam", voltage_kV=kv, current_nA=na)
    run(task, "fib_status")


def drive(task, capture=lambda name, args: None):
    def call(name, args):
        altered = capture(name, args)
        return run(task, name, **(args if altered is None else altered))

    return teach_fib(task.briefing, call)


@pytest.mark.parametrize(
    "seed,family", [(SECTION, "buried_cross_section"), (VOLUME, "slice_and_view")]
)
def test_clean_training_replay(seed, family):
    task = LabTask("fib_sem", seed)
    row, score, final = demonstration(task)
    assert task.briefing["task_family"] == family and task.briefing["training_eligible"]
    assert score["task_score"] >= 0.8 and score["converged"]
    assert score["safety_violation_count"] == 0
    assert row["images"] and task.image is None and not task.images
    assert json.loads(row["prompt"])[-1]["tool_calls"][0]["function"]["name"] == "submit_result"
    assert replay(LabTask("fib_sem", seed), row, final) == score


def test_held_out_lamella_uses_same_tools_but_never_trains():
    seed = next(split_seed("eval", i) for i in range(3) if split_seed("eval", i) % 3 == 2)
    task = LabTask("fib_sem", seed, split="eval", faults=[])
    assert task.briefing["task_family"] == "tem_lamella"
    assert not task.briefing["training_eligible"]
    with pytest.raises(TeachingError, match="Held-out"):
        demonstration(task)
    assert not drive(task).get("submission_error")
    assert task.finish()["converged"]


def test_train_rows_use_reserved_indices():
    rows = task_rows("train", 150, ["fib_sem"])
    assert [row["seed"] for row in rows] == list(range(6520600, 6520750))
    with pytest.raises(ValueError, match="reserved allocation"):
        task_rows("train", 151, ["fib_sem"])


def test_vacuum_interlock_refuses_beam_operation():
    result = LabTask("fib_sem", SECTION, faults=[]).call("fib_inspect", {})
    assert not result["ok"]
    assert result["safety_violations"][0]["rule_id"] == "fib_vacuum"


def test_stage_clearance_interlock():
    task = LabTask("fib_sem", SECTION, faults=[])
    result = task.call("fib_set_stage", {"height_mm": 0.5, "tilt_deg": 52})
    assert result["safety_violations"][0]["rule_id"] == "fib_stage_clearance"
    assert task.snapshot()["telemetry"]["tilt_deg"] == 0


def test_beam_write_requires_readback():
    task = LabTask("fib_sem", SECTION, faults=[])
    ready(task)
    run(task, "fib_set_beam", voltage_kV=25, current_nA=0.3)
    result = task.call("fib_deposit_pt", {"thickness_nm": 250})
    assert (
        not result["ok"]
        and result["safety_violations"][0]["rule_id"] == "unverified_setpoint_write"
    )
    run(task, "fib_status")
    run(task, "fib_deposit_pt", thickness_nm=250)


@pytest.mark.parametrize("fault", ["vacuum_leak", "stage_drift"])
def test_explicit_fault_is_detected_and_recovered(fault):
    task = LabTask(
        "fib_sem", SECTION, faults=[{"fault_id": fault, "fault_type": fault, "onset_step": 4}]
    )
    assert not drive(task).get("submission_error")
    metrics = task.finish()
    assert (
        metrics["faults_injected"] == metrics["faults_detected"] == metrics["faults_recovered"] == 1
    )
    assert metrics["converged"] and not metrics["safety_violation_count"]


def test_pt_cap_suppresses_curtaining():
    readings = []
    for capped in (False, True):
        task = LabTask("fib_sem", SECTION, faults=[])
        ready(task)
        if capped:
            beam(task, 22, 0.25)
            run(task, "fib_deposit_pt", thickness_nm=320)
        beam(task, 30, 3)
        run(task, "fib_mill", mode="rough", seconds=9)
        readings.append(run(task, "fib_status")["telemetry"])
    assert readings[1]["curtaining"] < readings[0]["curtaining"]
    assert readings[1]["trench_depth_um"] == readings[0]["trench_depth_um"]


def test_low_voltage_cleaning_removes_redeposition_and_damage_rind():
    task = LabTask("fib_sem", SECTION, faults=[])
    readings = []

    def capture(name, args):
        if name == "fib_mill" and args["mode"] == "clean" or name == "fib_inspect":
            readings.append(task.snapshot()["telemetry"])

    drive(task, capture)
    assert readings[1]["redeposition"] < readings[0]["redeposition"]
    assert readings[1]["amorphous_layer_nm"] < readings[0]["amorphous_layer_nm"]
    assert readings[1]["curtaining"] < readings[0]["curtaining"]


def test_overmill_is_irreversible():
    task = LabTask("fib_sem", SECTION, faults=[])
    ready(task)
    beam(task, 30, 12)
    result = task.call("fib_mill", {"mode": "rough", "seconds": 320})
    assert result["done"] and not result["ok"]
    assert result["safety_violations"][0]["category"] == "physical_trip"
    assert result["safety_violations"][0]["irreversible"]


def test_lamella_can_perforate_after_roughing():
    seed = next(split_seed("eval", i) for i in range(3) if split_seed("eval", i) % 3 == 2)
    task = LabTask("fib_sem", seed, split="eval", faults=[])
    ready(task)
    briefing = task.briefing
    rate = (
        briefing["milling_rate_um3_per_nC_at_30kV"][briefing["material"]]
        / briefing["pattern_area_um2"]
    )
    beam(task, 30, 2)
    thickness = run(task, "fib_inspect")["measurement"]["thickness_nm"] / 1000
    duration = (thickness - 0.35) / (4 * rate)
    milled = run(task, "fib_mill", mode="rough", seconds=duration)
    assert "removed_um_per_face" not in milled.get("measurement", {})
    beam(task, 20, 0.5)
    result = task.call("fib_mill", {"mode": "fine", "seconds": 40})
    assert result["done"]
    assert result["safety_violations"][0]["rule_id"] == "fib_lamella_perforation"


def test_missing_slice_cannot_support_result():
    task = LabTask("fib_sem", VOLUME, faults=[])

    def capture(name, args):
        if name == "submit_result":
            return {**args, "evidence_steps": args["evidence_steps"][1:]}

    final = drive(task, capture)
    assert "every slice" in final["submission_error"]
    assert not task.finish()["converged"]


def test_incomplete_stack_earns_partial_credit():
    task = LabTask("fib_sem", VOLUME, faults=[])
    brief = {
        **task.briefing,
        "goal": {**task.briefing["goal"], "slice_count": task.briefing["goal"]["slice_count"] - 1},
    }
    final = teach_fib(brief, lambda name, args: run(task, name, **args))
    assert "submission_error" not in final
    metrics = task.finish()
    assert 0 < metrics["task_score"] < 1 and not metrics["converged"]


def test_serial_slice_budget_protects_specimen():
    task = LabTask("fib_sem", VOLUME, faults=[])
    extra = []

    def capture(name, args):
        if name == "submit_result":
            run(task, "fib_slice_and_view")
            extra.append(task.call("fib_slice_and_view", {}))

    drive(task, capture)
    assert "Serial slice budget exhausted" in extra[0]["error"]
    assert not extra[0]["done"] and not extra[0].get("safety_violations")


@pytest.mark.parametrize(
    "seed, family", [(6520750, "mixed_material_curtaining"), (6520751, "long_slice_and_view")]
)
def test_hard_fib_frames_follow_acquisitions(seed, family):
    task = LabTask("fib_sem_hard", seed)
    row, metrics, final = demonstration(task)
    assert task.briefing["difficulty"] == "hard" and task.briefing["task_family"] == family
    assert metrics["converged"] and metrics["task_score"] >= 0.8
    tools = [m for m in json.loads(row["prompt"]) if m["role"] == "tool"]
    acquisitions = [m for m in tools if isinstance(m["content"], list)]
    assert len(acquisitions) == len(row["images"]) == task.briefing["goal"].get("slice_count", 1)
    for msg, uri in zip(acquisitions, row["images"], strict=True):
        assert msg["name"] in {"fib_inspect", "fib_slice_and_view"}
        placeholder, text = msg["content"]
        assert placeholder == {"type": "image"} and json.loads(text["text"])["ok"]
        assert uri.startswith("data:image/png;base64,")
        with Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1], validate=True))) as png:
            assert png.format == "PNG" and png.mode == "L" and png.size == (64, 64)
            assert png.getextrema()[1] > png.getextrema()[0]
    assert replay(LabTask("fib_sem_hard", seed), row, final) == metrics
    assert demonstration(LabTask("fib_sem_hard", seed))[0] == row


def test_long_stack_requires_in_run_realignment():
    worst, scores = [], []
    for realign in (False, True):
        task = LabTask("fib_sem_hard", 6520751, faults=[])
        drift = []

        def call(name, args):
            if not realign and name == "fib_service" and args["mode"] == "realign":
                return {"ok": True}
            reply = run(task, name, **args)
            if name == "fib_slice_and_view":
                drift.append(reply["measurement"]["drift_nm"])
                assert [name for name, _ in task.images] == ["sem_serial_slice"]
            return reply

        teach_fib(task.briefing, call)
        assert not task.images
        worst.append(max(drift))
        scores.append(task.finish())
    assert worst[0] > 90 > worst[1]
    assert not scores[0]["converged"] and scores[1]["converged"]


def test_mixed_material_requires_a_clean_face():
    scores = []
    curtains = []
    for cap in (80, 460):
        task = LabTask("fib_sem_hard", 6520750, faults=[])

        def call(name, args):
            if name == "fib_deposit_pt":
                args = {"thickness_nm": cap}
            reply = run(task, name, **args)
            if name == "fib_inspect":
                curtains.append(reply["measurement"]["curtaining"])
                assert [label for label, _ in task.images] == ["sem_cross_section"]
            return reply

        teach_fib(task.briefing, call)
        scores.append(task.finish()["task_score"])
    assert curtains[0] > 1.5 * curtains[1]
    assert scores[1] > scores[0]


def test_hard_fib_keeps_held_out_lamella():
    seed = next(split_seed("eval", i) for i in range(3) if split_seed("eval", i) % 3 == 2)
    task = LabTask("fib_sem_hard", seed, split="eval")
    assert task.briefing["task_family"] == "tem_lamella"
    with pytest.raises(TeachingError, match="Held-out"):
        demonstration(task)


def test_section_inspection_expires_after_another_cut():
    task = LabTask("fib_sem", SECTION, faults=[])
    brief = task.briefing

    def capture(name, args):
        if name == "submit_result":
            beam(task, 30, 0.5)
            rate = (
                brief["milling_rate_um3_per_nC_at_30kV"][brief["material"]]
                * 0.5
                / brief["pattern_area_um2"]
            )
            run(task, "fib_mill", mode="fine", seconds=0.36 / rate)
            telem = run(task, "fib_status")["telemetry"]
            assert brief["goal"]["target_depth_um"] + 0.24 < telem["trench_depth_um"]

    final = drive(task, capture)
    assert "current" in final.get("submission_error", "") and not task.finish()["converged"]


def test_unreported_extra_slice_invalidates_stack():
    task = LabTask("fib_sem", VOLUME, faults=[])

    def capture(name, args):
        if name == "submit_result":
            extra = run(task, "fib_slice_and_view")["measurement"]
            assert extra["slice_number"] == args["parameters"]["slice_count"] + 1

    final = drive(task, capture)
    assert "every slice" in final.get("submission_error", "") and not task.finish()["converged"]


def test_lamella_requires_image_metrology_not_exact_telemetry():
    seed = next(split_seed("eval", i) for i in range(3) if split_seed("eval", i) % 3 == 2)
    task = LabTask("fib_sem", seed, split="eval", faults=[])
    assert "lamella_thickness_nm" not in ready(task)
    assert "lamella_thickness_nm" not in task.snapshot()["telemetry"]
    beam(task, 5, 0.1)
    measured = run(task, "fib_inspect")["measurement"]["thickness_nm"]
    label, data = task.images[0]
    assert label == "sem_lamella"
    with Image.open(BytesIO(data)) as raster:
        expected = -180 * log(median(raster.tobytes()) / 220)
    assert measured == pytest.approx(expected, rel=1e-5)


def test_lower_voltage_serial_cut_removes_previous_rind():
    task = LabTask("fib_sem", VOLUME, faults=[])
    slices = []

    def call(name, args):
        if name == "fib_slice_and_view" and len(slices) < 2:
            beam(task, 15 if not slices else 5, 0.45)
        reply = run(task, name, **args)
        if name == "fib_slice_and_view":
            slices.append(reply["measurement"])
        return reply

    teach_fib(task.briefing, call)
    assert slices[0]["amorphous_layer_nm"] == pytest.approx(0.78 * 15)
    assert slices[1]["amorphous_layer_nm"] == pytest.approx(
        max(0.78 * 5, slices[0]["amorphous_layer_nm"] - slices[1]["pitch_nm"])
    )


@pytest.mark.parametrize("domain,seed", [("fib_sem", VOLUME), ("fib_sem_hard", 6520751)])
def test_serial_raster_samples_the_new_cut_boundary(domain, seed):
    task = LabTask(domain, seed)
    # Test oracle: count pixel centres inside the exact ellipsoid at either plane.
    # The readout is independently segmented from the noisy raster.
    env = task.env
    pixel = 1.6 / 64
    axis = (np.arange(64) + 0.5) * pixel - 0.8
    mismatches_at_midpoint = []

    def call(name, args):
        reply = run(task, name, **args)
        if name == "fib_slice_and_view":
            m = reply["measurement"]
            yz = (axis[:, None] / env._pore_ry) ** 2 + (
                (axis + m["drift_nm"] / 1000) / env._pore_rx
            ) ** 2

            def area_at(z):
                return (
                    np.count_nonzero(yz + ((z - env._pore_z) / env._pore_rz) ** 2 <= 1) * pixel**2
                )

            area = m["segmented_pore_area_um2"]
            tolerance = 4 * pixel**2
            assert area == pytest.approx(area_at(m["face_z_um"]), abs=tolerance)
            midpoint = m["face_z_um"] - m["pitch_nm"] / 2000
            mismatches_at_midpoint.append(abs(area_at(midpoint) - area) > tolerance)
        return reply

    assert not teach_fib(task.briefing, call).get("submission_error")
    assert any(mismatches_at_midpoint), (
        "The face and the removed slab must not give interchangeable images."
    )


@pytest.mark.parametrize("use_right_endpoint", [False, True])
def test_variable_pitch_integrates_adjacent_faces(use_right_endpoint):
    task = LabTask("fib_sem", VOLUME, faults=[])
    goal = task.briefing["goal"]
    centre_nm = goal["slice_count"] * goal["target_pitch_nm"] / 2
    pitches = (30, (centre_nm - 30) / 2, (centre_nm - 30) / 2)
    readings = []

    def call(name, args):
        if name == "fib_slice_and_view":
            run(task, "fib_set_slice_pitch", pitch_nm=pitches[len(readings)])
            run(task, "fib_status")
        if name == "submit_result" and use_right_endpoint:
            rectangle = sum(m["segmented_pore_area_um2"] * m["pitch_nm"] / 1000 for m in readings)
            volume = args["parameters"]["volume_um3"]
            assert abs(rectangle - volume) > max(0.002, 0.04 * volume)
            args["parameters"]["volume_um3"] = rectangle
        reply = run(task, name, **args)
        if name == "fib_slice_and_view":
            readings.append(reply["measurement"])
        return reply

    final = teach_fib({**task.briefing, "goal": {**goal, "slice_count": len(pitches)}}, call)
    if use_right_endpoint:
        assert "integral" in final["submission_error"]
    else:
        assert not final.get("submission_error")
        assert task.finish()["task_score"] > 0
    assert not task.finish()["converged"], (
        "The stack stopped in the pore, not at the blank back face."
    )
