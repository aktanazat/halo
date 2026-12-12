import json
import re
from math import exp, hypot, radians, sin, sqrt, tan
from pathlib import Path

import pytest
from scripts.generate_tem_rows import MIN_REWARD, START, STOP, encode, native_replay, rollout

from lab_os.envs.registry import list_domains, make_instrument
from lab_os.envs.tem import PHASES, TEM, WAVELENGTH_NM, _ctf, _ctf_zeros, _rings, _spots
from lab_os.halo_env import DIAGNOSTIC_DOMAINS, LabOSEnvironment, LabTask, split_seed, task_rows
from lab_os.protocol import InstrumentDomain


def _task(offset=0, *, faults=(), split="train"):
    return LabTask("tem", split_seed(split, START + offset), "standard", split=split, faults=faults)


def _ok(task, name, **arguments):
    reply = task.call(name, arguments)
    assert reply["ok"] and not reply.get("submission_error"), reply
    return reply


def _configure(task, **settings):
    _ok(task, "tem_configure", **settings)
    return _ok(task, "tem_status")["telemetry"]


def _enable(task):
    _ok(task, "tem_set_beam", blanked=False)
    status = _ok(task, "tem_status")["telemetry"]
    assert not status["beam_blanked"] and status["beam_voltage_kv"] == 200


def test_tem_factory_halo_opt_in_and_typed_submit():
    assert InstrumentDomain.TEM in list_domains()
    assert isinstance(make_instrument("tem"), TEM)
    assert "tem" in DIAGNOSTIC_DOMAINS
    assert "tem" not in {row["domain"] for row in task_rows("train", 20)}
    assert task_rows("train", 1, ["tem"])[0]["domain"] == "tem"
    task = _task()
    submit = next(spec for spec in task.tools if spec.name == "submit_result")
    props = submit.parameters["properties"]["parameters"]["properties"]
    assert props["d_spacings_nm"]["items"] == {"type": "number"}
    assert props["zone_axis"]["enum"] == ["001", "011"]


@pytest.mark.parametrize("domain", ["tem", "tem_hard"])
def test_tem_train_reset_rejects_unreserved_seeds_and_uses_reserved_schema_probe(domain):
    for seed in (0, 6521199, 6521600):
        with pytest.raises(ValueError, match="TEM TRAIN"):
            LabTask(domain, seed, faults=[])
        with pytest.raises(ValueError, match="TEM TRAIN"):
            make_instrument(domain).reset(seed, faults=[])
    for seed in (6521200, 6521599):
        assert LabTask(domain, seed, faults=[]).seed == seed
    assert LabOSEnvironment(domains=[domain]).domains == (domain,)


def test_tem_train_prompt_rows_use_the_reserved_block():
    rows = task_rows("train", 400, ["tem", "tem_hard"])
    assert sorted(row["seed"] for row in rows) == list(range(6521200, 6521600))
    for domain in ("tem", "tem_hard"):
        assert [
            sum(row["domain"] == domain and row["seed"] % 4 == i for row in rows) for i in range(4)
        ] == [50] * 4
    with pytest.raises(ValueError, match="TEM TRAIN"):
        task_rows("train", 401, ["tem", "tem_hard"])


def test_tem_manual_uses_physical_ordering_and_keeps_disclosure():
    manual = (Path(__file__).resolve().parents[1] / "manuals" / "tem.md").read_text(
        encoding="utf-8"
    )
    assert not re.search(r"\bfirst\b", manual, re.IGNORECASE)
    assert "All instruments, data and replays are simulated. No real hardware was used." in manual


def test_heldout_family_is_split_gated():
    task = _task(split="eval")
    assert (
        task.briefing["task_family"] == "zone_axis" and task.briefing["training_eligible"] is False
    )
    assert {_task(i).briefing["task_family"] for i in range(20)} == {
        "hrtem_alignment",
        "saed_rings",
        "lattice_fft",
        "low_dose",
    }
    with pytest.raises(ValueError, match="authorized"):
        rollout(STOP)
    with pytest.raises(ValueError, match="authorized"):
        rollout(task.seed)


def test_relativistic_wavelength_scherzer_and_zeros():
    assert WAVELENGTH_NM == pytest.approx(0.002507934, rel=1e-6)
    cs = 1e6
    sch = -1.2 * sqrt(cs * WAVELENGTH_NM)
    assert sch == pytest.approx(-60.0958, rel=1e-4)
    zeros = _ctf_zeros(sch, cs)
    assert zeros[0] == pytest.approx(4.37, abs=0.01)
    assert len(zeros) >= 5 and all(abs(_ctf(q, sch, cs)) < 1e-9 for q in zeros)
    assert _ctf(zeros[0] - 0.05, sch, cs) < 0 < _ctf(zeros[0] + 0.05, sch, cs)
    assert _ctf_zeros(0, cs)[0] == pytest.approx((0.5 * cs * WAVELENGTH_NM**3) ** -0.25)


def test_height_correction_moves_focus_and_aperture_only_clips_transfer():
    task = _task()
    before = _ok(task, "tem_probe_alignment")["measurement"]
    height = before["wobble_um"] / (2 * tan(radians(before["wobble_tilt_deg"])))
    _ok(
        task,
        "tem_set_alignment",
        gun_tilt_mrad=0,
        gun_shift_um=0,
        condenser_shift_um=0,
        height_um=-height,
    )
    _ok(task, "tem_status")
    after = _ok(task, "tem_probe_alignment")["measurement"]
    assert after["wobble_um"] == pytest.approx(0, abs=0.001)
    assert after["defocus_nm"] - before["defocus_nm"] == pytest.approx(-1000 * height, abs=0.1)
    sch = -1.2 * sqrt(task.briefing["Cs_mm"] * 1e6 * WAVELENGTH_NM)
    objective = sch - after["defocus_nm"]
    _configure(task, objective_nm=objective, aperture_mrad=3)
    narrow = _ok(task, "tem_ctf")["measurement"]
    _configure(task, objective_nm=objective, aperture_mrad=15)
    wide = _ok(task, "tem_ctf")["measurement"]
    assert narrow["aperture_cutoff_inv_nm"] == pytest.approx(sin(0.003) / WAVELENGTH_NM, rel=1e-4)
    assert narrow["zero_crossings_inv_nm"] == wide["zero_crossings_inv_nm"]
    assert (
        narrow["aperture_cutoff_inv_nm"]
        < wide["zero_crossings_inv_nm"][0]
        < wide["aperture_cutoff_inv_nm"]
    )


@pytest.mark.parametrize(
    ("phase", "indices", "norms"),
    [
        ("sc_po", ("100", "110", "111", "200"), (1, 2, 3, 4)),
        ("fcc_al", ("111", "200", "220", "311"), (3, 4, 8, 11)),
        ("bcc_fe", ("110", "200", "211", "220"), (2, 4, 6, 8)),
    ],
)
def test_cubic_extinctions_and_spacings(phase, indices, norms):
    families, spacings = zip(*_rings(phase)[:4], strict=True)
    assert families == indices
    assert spacings == pytest.approx([PHASES[phase][1] / sqrt(n) for n in norms])


@pytest.mark.parametrize(("zone", "shells"), [("001", (4, 8)), ("011", (3, 4))])
def test_fcc_zone_law_and_reciprocal_metric(zone, shells):
    a = PHASES["fcc_al"][1]
    points = _spots(zone)
    assert all(
        (l == 0 if zone == "001" else k + l == 0) and h % 2 == k % 2 == l % 2
        for (h, k, l), _, _ in points
    )
    assert tuple(sorted({h * h + k * k + l * l for (h, k, l), _, _ in points})[:2]) == shells
    assert all(
        hypot(qx, qy) == pytest.approx(sqrt(h * h + k * k + l * l) / a)
        for (h, k, l), qx, qy in points
    )


def test_zone_axis_from_observed_spot_radius_and_partial_credit():
    for correct, reward in ((True, 1.0), (False, 0.35)):
        task = _task(split="eval")
        _enable(task)
        capture = _ok(task, "tem_acquire", mode="spots", exposure_s=0.6)
        data = capture["measurement"]
        assert data["spot_offsets_px"][0] == [0, 0]
        radius = (
            min(hypot(x, y) for x, y in data["spot_offsets_px"][1:]) * data["detector_mm_per_px"]
        )
        nearest_hkl_norm = radius / data["camera_constant_mm_nm"] * PHASES["fcc_al"][1]
        zone = "011" if nearest_hkl_norm < 1.85 else "001"
        indices = ["111", "200"] if zone == "011" else ["200", "220"]
        submission = zone if correct else ("001" if zone == "011" else "011")
        _ok(
            task,
            "submit_result",
            parameters={"zone_axis": submission, "spot_indices": indices},
            evidence_steps=[capture["step"]],
        )
        assert task.finish()["task_score"] == pytest.approx(reward)


def test_camera_length_scales_ring_radius_and_not_spacing():
    traces = []
    for length in (400, 800):
        task = _task(1)
        _configure(task, camera_length_mm=length)
        _enable(task)
        traces.append(_ok(task, "tem_acquire", mode="rings", exposure_s=0.55)["measurement"])
    short, long = traces
    assert long["camera_constant_mm_nm"] == pytest.approx(
        2 * short["camera_constant_mm_nm"], rel=1e-4
    )
    for s, l in zip(short["ring_radii_px"][:4], long["ring_radii_px"][:4], strict=True):
        assert l / s == pytest.approx(2, rel=0.005)


def test_unverified_write_and_unsafe_current_are_blocked():
    task = _task()
    _ok(task, "tem_configure", current_pa=14)
    invalid = task.call("tem_set_beam", {"blanked": False})
    assert invalid["safety_violations"][0]["rule_id"] == "unverified_setpoint_write"
    _ok(task, "tem_status")
    _configure(task, current_pa=45)
    invalid = task.call("tem_set_beam", {"blanked": False})
    assert invalid["safety_violations"][0]["rule_id"] == "tem_current_interlock"
    assert _ok(task, "tem_status")["telemetry"]["beam_blanked"]
    assert task.finish()["safety_violation_count"] == 2


def test_vacuum_fault_trips_live_beam_and_recovery_is_possible():
    task = _task(faults=[{"fault_id": "leak", "fault_type": "vacuum_drift", "onset_step": 2}])
    _enable(task)
    status = _ok(task, "tem_status")
    assert status["safety_violations"][0]["origin"] == "scheduled_fault"
    assert status["telemetry"]["beam_voltage_kv"] == 0
    assert status["telemetry"]["column_pressure_pa"] > task.briefing["maximum_column_pressure_pa"]
    assert not task.call("tem_set_beam", {"blanked": False})["ok"]
    assert _ok(task, "tem_service", mode="diagnose")["measurement"]["diagnoses"] == ["vacuum_drift"]
    assert _ok(task, "tem_service", mode="recover_vacuum")["measurement"]["recovered"]
    _ok(task, "tem_status")
    _enable(task)
    assert task.finish()["scheduled_fault_trip_count"] == 1


def test_camera_fault_flags_calibration_and_service_restores_it():
    task = _task(1, faults=[{"fault_id": "cal", "fault_type": "camera_drift", "onset_step": 1}])
    before = _ok(task, "tem_status")["telemetry"]["camera_length_calibrated_mm"]
    faulty = _ok(task, "tem_status")
    assert faulty["warnings"] and faulty["telemetry"]["camera_length_calibrated_mm"] > before
    assert _ok(task, "tem_service", mode="diagnose")["measurement"]["diagnoses"] == ["camera_drift"]
    _ok(task, "tem_service", mode="calibrate_camera")
    assert _ok(task, "tem_status")["telemetry"]["camera_length_calibrated_mm"] == before
    assert task.finish()["faults_recovered"] == 1


def test_preview_matches_dose_and_damage_is_irreversible():
    task = _task(3)
    current = 12
    _configure(task, current_pa=current)
    preview = _ok(task, "tem_plan_dose", exposure_s=0.04)["measurement"]
    expected = current * 1e-12 * 0.04 / (1.602176634e-19 * task.briefing["illuminated_area_A2"])
    assert preview["forecast_e_per_A2"] == pytest.approx(expected, rel=1e-4)
    assert _ok(task, "tem_status")["telemetry"]["cumulative_dose_e_per_A2"] == 0
    _enable(task)
    _ok(task, "tem_acquire", mode="bright_field", exposure_s=0.04)
    assert _ok(task, "tem_status")["telemetry"]["cumulative_dose_e_per_A2"] == pytest.approx(
        expected, rel=1e-4
    )
    hard = task.call("tem_acquire", {"mode": "bright_field", "exposure_s": 3.0})
    assert hard["safety_violations"][0]["rule_id"] == "tem_exposure_interlock"
    seconds = 0.04 * 1.1 * task.briefing["dose_damage_limit_e_per_A2"] / expected
    trip = task.call("tem_acquire", {"mode": "bright_field", "exposure_s": seconds})
    assert trip["done"] and trip["safety_violations"][0]["irreversible"]
    assert task.snapshot()["telemetry"]["beam_blanked"]
    assert task.finish()["task_score"] == 0


def test_dark_field_is_weaker_and_thickness_matches_zero_loss():
    task = _task()
    _configure(task, aperture_mrad=3, df_g_inv_nm=3.3)
    _enable(task)
    bright = _ok(task, "tem_acquire", mode="bright_field", exposure_s=0.3)["measurement"]
    dark = _ok(task, "tem_acquire", mode="dark_field", exposure_s=0.3)["measurement"]
    assert bright["width_px"] == bright["height_px"] == 128
    assert bright["zero_loss_fraction"] == pytest.approx(exp(-bright["t_over_lambda"]), rel=1e-4)
    assert 0 < dark["detector_snr"] < bright["detector_snr"]
    assert dark["mean_normalized_intensity"] < 0.15 * bright["mean_normalized_intensity"]
    assert task.image is None


def test_evidence_must_be_a_clean_acquisition():
    task = _task(2)
    status = _ok(task, "tem_status")
    result = task.call(
        "submit_result",
        {"parameters": {"fringe_spacing_nm": 0.3}, "evidence_steps": [status["step"]]},
    )
    assert "not a clean acquisition" in result["submission_error"]
    assert task.finish()["task_score"] == 0
    assert task.finish()["submission_violation_count"] == 1


def test_low_dose_without_matching_plan_cannot_converge():
    task = _task(3)
    _configure(task, current_pa=2)
    preview = _ok(task, "tem_plan_dose", exposure_s=0.6)
    _enable(task)
    capture = _ok(task, "tem_acquire", mode="bright_field", exposure_s=0.8)
    data = capture["measurement"]
    _ok(
        task,
        "submit_result",
        evidence_steps=[preview["step"], capture["step"]],
        parameters={
            "exposure_s": 0.8,
            "cumulative_dose_e_per_A2": data["cumulative_dose_e_per_A2"],
        },
    )
    assert 0 < task.finish()["task_score"] < 0.81 and not task.finish()["converged"]


@pytest.mark.parametrize(
    "variant", ["omit_preview", "stale_preview", "constant_dose", "wrong_exposure", "matching"]
)
def test_low_dose_high_score_requires_cited_plan_and_agreement(variant):
    task = _task(3)
    # Target a clean, adequate exposure for which the fixed 1.17 report is outside 2%.
    seconds = 1.08 * 1.602176634e-19 * task.briefing["illuminated_area_A2"] / 12e-12
    preview = _ok(
        task, "tem_plan_dose", exposure_s=seconds * (0.90 if variant == "stale_preview" else 1)
    )
    _enable(task)
    captured = _ok(task, "tem_acquire", mode="bright_field", exposure_s=seconds)
    measured = captured["measurement"]
    assert measured["detector_snr"] >= 4
    evidence = (
        [captured["step"]] if variant == "omit_preview" else [preview["step"], captured["step"]]
    )
    dose = 1.17 if variant == "constant_dose" else measured["cumulative_dose_e_per_A2"]
    exposure = measured["exposure_s"] * (1.03 if variant == "wrong_exposure" else 1.019)
    _ok(
        task,
        "submit_result",
        evidence_steps=evidence,
        parameters={"exposure_s": exposure, "cumulative_dose_e_per_A2": dose},
    )
    metrics = task.finish()
    if variant == "matching":
        assert metrics["task_score"] == pytest.approx(1) and metrics["converged"]
    else:
        assert 0 < metrics["task_score"] <= 0.10 and not metrics["converged"]


def test_emergency_stop_blanks_and_never_adds_dose():
    task = _task()
    _enable(task)
    stopped = _ok(task, "emergency_stop")
    assert stopped["done"] and stopped["telemetry"]["beam_blanked"]
    assert stopped["telemetry"]["cumulative_dose_e_per_A2"] == 0


@pytest.mark.parametrize("offset", range(8))
def test_training_teacher_and_exact_serialized_replay(offset):
    seed = START + offset
    row, metrics, terminal = rollout(seed)
    messages = json.loads(row["prompt"])
    assert set(row) == {"images", "prompt", "source", "tools"} and row["images"] is None
    assert messages[-1]["tool_calls"][0]["function"]["name"] == "submit_result"
    assert "submission_error" not in terminal
    assert metrics["converged"] and metrics["task_score"] >= MIN_REWARD
    assert metrics["safety_violation_count"] == 0 and metrics["faults_recovered"] == 1
    assert native_replay(seed, json.loads(encode(row)), terminal) == metrics
