import json
import struct
from dataclasses import replace

import numpy as np
import pytest
from scripts.generate_sem_rows import TRAIN_FAMILIES, native_replay, rollout, scripted_sem

from lab_os.envs import sem_eds as eds
from lab_os.envs import sem_imaging as raster
from lab_os.envs.registry import make_instrument
from lab_os.envs.sem import SEM, SEM_TRAIN_INDICES, sem_task_family
from lab_os.halo_env import DIAGNOSTIC_DOMAINS, LabOSEnvironment, LabTask, split_seed, task_rows


def _index(family):
    return next(i for i in SEM_TRAIN_INDICES if sem_task_family(i) == family)


def _task(family="sharp_image", faults=()):
    if family == "eds_line_scan":
        seed = next(
            split_seed("eval", i)
            for i in range(6)
            if sem_task_family(split_seed("eval", i)) == family
        )
        return LabTask("sem", seed, split="eval", faults=faults)
    return LabTask("sem", _index(family), faults=faults)


def _ok(task, name, **args):
    result = task.call(name, args)
    assert (
        result["ok"] and not result.get("safety_violations") and not result.get("submission_error")
    ), result
    return result


def _warm(task, mode="high", **settings):
    _ok(task, "sem_set_chamber", closed=True)
    _ok(task, "sem_set_vacuum", mode=mode)
    _ok(task, "sem_wait", seconds=22)
    if settings:
        _ok(task, "sem_configure", **settings)
    assert _ok(task, "sem_status")["telemetry"]["vacuum_ready"]


def _beam(task):
    _ok(task, "sem_set_beam", enabled=True)
    _ok(task, "sem_status")


def _composition(rows):
    return eds.fractions({r["element"]: r["at_pct"] / 100 for r in rows})


def test_opt_in_registration_and_reserved_train_rows():
    assert isinstance(make_instrument("sem"), SEM)
    assert "sem" in DIAGNOSTIC_DOMAINS
    assert "sem" not in {row["domain"] for row in task_rows("train", 20)}
    assert "sem" not in {row["domain"] for row in task_rows("eval", 20)}
    environment = LabOSEnvironment(domains=["sem"], split="train")
    assert environment.domains == ("sem",)
    rows = task_rows("train", 500, domains=["sem"])
    seeds = {row["seed"] for row in rows}
    assert len(seeds) == 500 and seeds <= set(SEM_TRAIN_INDICES)
    assert {sem_task_family(seed) for seed in seeds} == set(TRAIN_FAMILIES)
    with pytest.raises(ValueError, match="reserved"):
        task_rows("train", 501, domains=["sem"])
    with pytest.raises(ValueError, match="reserved"):
        LabTask("sem", 0)
    with pytest.raises(ValueError, match="reserved"):
        make_instrument("sem").reset(0, split="train")
    assert make_instrument("sem").reset(0, split="eval")["task_family"] == "sharp_image"


def test_line_scan_holdout_all_train_paths():
    seed = _index("eds_line_scan")
    with pytest.raises(ValueError, match="evaluation-only"):
        LabTask("sem", seed)
    with pytest.raises(ValueError, match="eligible"):
        rollout(seed)
    task = _task("eds_line_scan")
    assert task.briefing["training_eligible"] is False
    with pytest.raises(ValueError, match="evaluation-only"):
        scripted_sem(task.briefing, task.call)
    assert "sem_eds_line" in task.tool_names


@pytest.mark.parametrize("family", TRAIN_FAMILIES)
def test_teacher_and_independent_replay(family):
    index = _index(family)
    row, summary, terminal = rollout(index)
    assert row is not None, (index, summary, terminal)
    assert summary["task_score"] >= 0.8 and summary["converged"]
    assert summary["faults_injected"] == summary["faults_recovered"] == 1
    assert summary["safety_violation_count"] == 0
    assert row["images"] is None and row["source"] == "sem-scripted-train-v1"
    messages = json.loads(row["prompt"])
    assert messages[-1]["tool_calls"][0]["function"]["name"] == "submit_result"
    assert native_replay(index, row) == (summary, terminal)
    messages[3]["content"] = "observation modified"
    with pytest.raises(ValueError, match="observation mismatch"):
        native_replay(index, {**row, "prompt": json.dumps(messages)})


def test_vacuum_and_working_distance_interlocks():
    task = _task()
    assert not task.call("sem_set_beam", {"enabled": True})["ok"]
    _warm(task)
    _beam(task)
    for name, args in (
        ("sem_set_chamber", {"closed": False}),
        ("sem_set_vacuum", {"mode": "vented"}),
        ("sem_configure", {"wd_mm": 8}),
    ):
        reply = task.call(name, args)
        assert not reply["ok"] and reply["safety_violations"][0]["category"] == "blocked_action"
    assert task.snapshot()["telemetry"]["chamber_closed"]
    assert not _ok(task, "emergency_stop")["telemetry"]["beam_enabled"]
    assert task.finish()["safety_violation_count"] == 4


def test_pumping_and_acquisition_readback():
    task = _task()
    _ok(task, "sem_set_chamber", closed=True)
    _ok(task, "sem_set_vacuum", mode="high")
    _ok(task, "sem_wait", seconds=5)
    cold = _ok(task, "sem_status")["telemetry"]
    assert 0.003 < cold["pressure_pa"] < 101325 and not cold["vacuum_ready"]
    _ok(task, "sem_wait", seconds=17)
    reply = task.call("sem_set_beam", {"enabled": True})
    assert reply["safety_violations"][0]["rule_id"] == "unverified_setpoint_write"
    _ok(task, "sem_status")
    _beam(task)
    _ok(task, "sem_move_stage", x_um=0.1, y_um=-0.2)
    reply = task.call("sem_acquire_image", {})
    assert reply["safety_violations"][0]["rule_id"] == "unverified_setpoint_write"


def test_vacuum_fault_trips_live_column():
    task = _task(faults=[{"fault_id": "leak", "fault_type": "vacuum_fault", "onset_step": 6}])
    _warm(task)
    _beam(task)
    reply = task.call("sem_status", {})
    assert reply["safety_violations"][0]["origin"] == "scheduled_fault"
    assert not reply["telemetry"]["vacuum_ready"] and not reply["telemetry"]["beam_enabled"]
    _ok(task, "sem_service", mode="repair_vacuum")
    assert task.finish()["faults_recovered"] == 1


def test_soft_sample_damage_is_irreversible():
    task = _task("insulator")
    _warm(task, kv=20, current_na=12, dwell_us=80, frames=16, fov_um=3)
    _beam(task)
    reply = task.call("sem_acquire_image", {})
    assert reply["done"] and reply["safety_violations"][0]["irreversible"]
    assert not task.snapshot()["telemetry"]["beam_enabled"]
    assert task.finish()["task_score"] == 0


def test_coating_and_low_vacuum_reduce_charging():
    def acquire(mode, coated=False):
        task = _task("insulator")
        if coated:
            _ok(task, "sem_apply_carbon")
        _warm(task, mode, kv=6, current_na=0.18, fov_um=20, dwell_us=3, frames=2)
        _beam(task)
        return _ok(task, "sem_acquire_image")["measurement"]

    high, low, carbon = acquire("high"), acquire("low"), acquire("high", coated=True)
    assert high["charge_index"] > 5 * low["charge_index"] > 2 * carbon["charge_index"]
    assert high["line_drift_um"] > low["line_drift_um"]
    assert low["probe_rms_um"] > high["probe_rms_um"]
    both = acquire("low", coated=True)
    assert both["charge_index"] == pytest.approx(0.015 * low["charge_index"], abs=2e-6)
    assert both["charge_index"] < carbon["charge_index"]


def test_defocus_rotated_astigmatism_and_wd():
    task = _task()
    sample = task.env._sample
    optimized = raster.Settings(
        focus=sample.focus_bias, stig_x=sample.stig_x_bias, stig_y=sample.stig_y_bias
    )
    vx, vy, cov, baseline, _ = raster.psf(optimized, sample, False)
    assert vx == pytest.approx(vy) and cov == 0
    vx, vy, cov, defocused, _ = raster.psf(
        replace(optimized, focus=optimized.focus + 1, stig_y=optimized.stig_y + 1), sample, False
    )
    assert vx == pytest.approx(vy) and cov > 0 and defocused > 3 * baseline
    assert raster.psf(replace(optimized, wd_mm=14), sample, False)[3] > baseline


def test_frame_averaging_and_native_grayscale_png():
    task = _task()
    _warm(task, fov_um=20, frames=1)
    _beam(task)
    before = _ok(task, "sem_acquire_image")["measurement"]
    _ok(task, "sem_configure", frames=4)
    _ok(task, "sem_status")
    after = _ok(task, "sem_acquire_image")["measurement"]
    assert before["shot_noise_rms"] == pytest.approx(2 * after["shot_noise_rms"], rel=0.002)
    png = task.env.image_png
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert struct.unpack(">2I5B", png[16:29]) == (128, 128, 8, 0, 0, 0, 0)
    assert task.image is None


def test_detector_selection_changes_particle_contrast_and_sampling():
    task = _task("particle_size")
    _warm(task, fov_um=38, kv=4, detector="se", frames=5, dwell_us=6, current_na=0.18)
    _beam(task)
    se = _ok(task, "sem_acquire_image")["measurement"]
    _ok(task, "sem_configure", detector="bse")
    _ok(task, "sem_status")
    bse = _ok(task, "sem_acquire_image")["measurement"]
    assert bse["displayed_percentiles"] != se["displayed_percentiles"]
    assert bse["detector_rms_x_um"] > se["detector_rms_x_um"]
    assert len(bse["particle_diameters_um"]) == len(task.env._sample.particles)


def test_interaction_range_overvoltage_and_energy_resolution():
    al, cu = eds.fractions({"Al": 1}), eds.fractions({"Cu": 1})
    assert eds.interaction_range(20, al) / eds.interaction_range(10, al) == pytest.approx(2**1.67)
    assert eds.interaction_range(20, al) > eds.interaction_range(20, cu)
    assert eds.detector_fwhm(5.899) == pytest.approx(0.130)
    assert eds.detector_fwhm(2.31) < eds.detector_fwhm(8.05)
    assert not eds.adequate_overvoltage("Cu", 1.5)
    assert eds.adequate_overvoltage("Mo", 6.0)


def test_overlapping_s_mo_pb_lines_fit_companion_lines():
    truth = eds.fractions({"S": 0.34, "Mo": 0.41, "Pb": 0.25})
    spectrum = eds.acquire(
        np.random.default_rng(73), kv=26.5, wd=10, current_na=0.22, seconds=8, fraction=truth
    )
    assert len(spectrum.counts) == 600 and spectrum.dead < eds.MAX_DEAD
    answer = eds.quantify(spectrum)
    assert set(answer["adequate_overvoltage"]) == {"S", "Mo", "Pb"}
    assert np.abs(_composition(answer["composition"]) - truth).sum() < 0.05


def test_high_dead_time_and_off_raster_points_are_not_evidence():
    task = _task("eds_point")
    _warm(task, kv=20, current_na=12, fov_um=4)
    _beam(task)
    assert not task.call("sem_eds_point", {"x_um": 4, "y_um": 0, "seconds": 0.2})["ok"]
    spectrum = _ok(task, "sem_eds_point", x_um=0, y_um=0, seconds=0.2)
    assert spectrum["measurement"]["dead_time_fraction"] > eds.MAX_DEAD
    assert spectrum["warnings"]
    assert not task.call("sem_eds_analyze", {"acquisition_step": spectrum["step"]})["ok"]


def test_held_out_line_scan_resolves_interface_and_end_members():
    task = _task("eds_line_scan")
    _warm(task, kv=26.5, current_na=0.25, fov_um=22)
    _beam(task)
    line = _ok(task, "sem_eds_line", x_start_um=-8, x_stop_um=8, y_um=0, seconds_per_point=4)
    assert len(line["measurement"]["points"]) == 9
    fitted = _ok(task, "sem_eds_analyze", acquisition_step=line["step"])["measurement"]["points"]
    transition = [
        sum(row["at_pct"] for row in point["composition"] if row["element"] in ("Fe", "Cu"))
        for point in fitted
    ]
    assert transition[0] < 4 and transition[-1] > 96
    x = float(np.interp(50, np.maximum.accumulate(transition), np.linspace(-8, 8, 9)))
    _ok(
        task,
        "submit_result",
        parameters={
            "interface_x_um": x,
            "left_composition": fitted[0]["composition"],
            "right_composition": fitted[-1]["composition"],
        },
        evidence_steps=[line["step"]],
    )
    summary = task.finish()
    assert summary["converged"] and summary["task_score"] >= 0.85


def test_submit_parks_and_rejects_unmeasured_claims():
    task = _task()
    _warm(task, fov_um=20)
    _beam(task)
    status = _ok(task, "sem_status")
    reply = task.call(
        "submit_result", {"parameters": {"x_um": 0, "y_um": 0}, "evidence_steps": [status["step"]]}
    )
    assert "submission_error" in reply and not task.snapshot()["telemetry"]["beam_enabled"]
    assert task.finish()["submission_violation_count"] == 1
    assert _task().finish()["task_score"] == 0


def test_workflow_image_only_earns_partial_credit():
    task = _task("workflow")
    images = []

    def call(name, args):
        if name == "submit_result":
            args = {
                "parameters": {key: args["parameters"][key] for key in ("x_um", "y_um")},
                "evidence_steps": images,
            }
        reply = task.call(name, args)
        if name == "sem_acquire_image":
            images.append(reply["step"])
        return reply

    scripted_sem(task.briefing, call)
    summary = task.finish()
    assert 0.30 < summary["task_score"] <= 0.45
    assert not summary["converged"] and summary["safety_violation_count"] == 0


@pytest.mark.parametrize("family", ["sharp_image", "insulator"])
def test_origin_report_does_not_match_the_cited_localized_feature(family):
    task = _task(family)
    task.env._sample = replace(task.env._sample, x=0.34, y=0.34)

    def call(name, args):
        if name == "submit_result":
            assert np.hypot(*args["parameters"].values()) > 0.25
            args = {**args, "parameters": {"x_um": 0.0, "y_um": 0.0}}
        return task.call(name, args)

    scripted_sem(task.briefing, call)
    assert task.finish()["task_score"] == 0 and not task.finish()["converged"]


def test_truth_statistics_cannot_replace_cited_particle_segmentation():
    task = _task("particle_size")
    _warm(task, detector="bse", fov_um=38, brightness=1, contrast=0.2)
    _beam(task)
    image = _ok(task, "sem_acquire_image")
    assert image["measurement"]["particle_diameters_um"] == []
    n = np.array([2 * r for _, _, r in task.env._sample.particles])
    _ok(
        task,
        "submit_result",
        parameters={"count": len(n), "mean_um": float(n.mean()), "std_um": float(n.std())},
        evidence_steps=[image["step"]],
    )
    assert task.finish()["task_score"] == 0 and not task.finish()["converged"]


def test_particle_report_must_match_the_cited_measurement():
    task = _task("particle_size")

    def call(name, args):
        if name == "submit_result":
            args = {
                **args,
                "parameters": {
                    **args["parameters"],
                    "mean_um": args["parameters"]["mean_um"] + 0.20,
                },
            }
        return task.call(name, args)

    scripted_sem(task.briefing, call)
    assert task.finish()["task_score"] == 0 and not task.finish()["converged"]


def test_eds_diagnostics_for_identical_detector_counts_are_chemistry_independent():
    class FixedDetector:
        def poisson(self, _):
            return np.full(600, 10)

    a, b = (
        eds.acquire(
            FixedDetector(),
            kv=20,
            wd=10,
            current_na=0.22,
            seconds=3,
            fraction=eds.fractions({el: 1}),
        )
        for el in ("Al", "Cu")
    )
    assert a.data() == b.data()
    for symbol in eds.SYMBOLS:
        assert a.data()["interaction_range_um"] <= eds.interaction_range(
            20, eds.fractions({symbol: 1})
        )


def test_eds_dose_bound_uses_public_beam_settings_not_hidden_chemistry():
    def acquire(symbol):
        task = _task("eds_point")
        fraction = eds.fractions({symbol: 1})
        task.env._sample = replace(task.env._sample, left=fraction, right=fraction)
        _warm(task, kv=20, current_na=0.22, fov_um=20)
        _beam(task)
        reply = _ok(task, "sem_eds_point", x_um=0, y_um=0, seconds=2)
        return reply["measurement"]["counts"], _ok(task, "sem_status")["telemetry"][
            "dose_bound_nC_per_um2_at_5kv"
        ]

    (a, dose_a), (b, dose_b) = acquire("Al"), acquire("Cu")
    assert a != b and dose_a == dose_b
