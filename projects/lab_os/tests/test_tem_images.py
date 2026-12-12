import json
from base64 import b64decode
from copy import deepcopy
from io import BytesIO
from math import hypot, radians, tan
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from lab_os.halo_env import LabOSEnvironment, LabTask, split_seed, task_rows


def _call(task, name, **arguments):
    reply = task.call(name, arguments)
    assert reply["ok"], reply
    return reply


def _enable(task):
    _call(task, "tem_set_beam", blanked=False)
    _call(task, "tem_status")


def _pixels(png):
    with Image.open(BytesIO(png)) as frame:
        assert (
            frame.format == "PNG"
            and frame.mode == "L"
            and 0 < min(frame.size) <= max(frame.size) <= 256
        )
        return np.array(frame)


@pytest.fixture
def teacher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import generate_tem_image_rows

    return generate_tem_image_rows


def test_tier_is_opt_in_and_zone_axis_stays_held_out():
    assert "tem_hard" not in {r["domain"] for r in task_rows("train", 32)}
    assert task_rows("train", 1, ["tem_hard"])[0]["difficulty"] == "standard"
    assert LabOSEnvironment(domains=["tem", "tem_hard"]).domains == ("tem", "tem_hard")
    task = LabTask("tem_hard", split_seed("eval", 0), split="eval", faults=[])
    assert task.briefing["task_family"] == "zone_axis" and not task.briefing["training_eligible"]
    train = {LabTask("tem_hard", s).briefing["task_family"] for s in range(6521500, 6521504)}
    assert train == {"mixed_saed", "thickness_limited_fft", "astigmatic_thon", "dose_budget"}


@pytest.mark.parametrize(
    "mode,seed,split", [("rings", 6521401, "train"), ("spots", split_seed("eval", 0), "eval")]
)
def test_saed_png_coordinates_and_status_clears_frames(mode, seed, split):
    task = LabTask("tem", seed, split=split, faults=[], tem_images=True)
    _enable(task)
    packet = _call(task, "tem_acquire", mode=mode, exposure_s=0.60)["measurement"]
    ((label, raw),) = task.images
    assert label == f"saed_{mode}"
    frame = _pixels(raw)
    cx, cy = packet["image_center_px"]
    scale = packet["image_px_per_detector_px"]
    assert frame[cy, cx] == 255
    for x, y in (
        [(packet["ring_radii_px"][0], 0)] if mode == "rings" else packet["spot_offsets_px"][1:]
    ):
        assert frame[round(cy + y * scale), round(cx + x * scale)] > 60
    _call(task, "tem_status")
    assert not task.images


def test_bright_field_fft_png_matches_numeric_reciprocal_scale():
    task = LabTask("tem", 6521402, faults=[], tem_images=True)
    _call(
        task,
        "tem_set_alignment",
        gun_tilt_mrad=0,
        gun_shift_um=0,
        condenser_shift_um=0,
        height_um=0,
    )
    _call(task, "tem_status")
    _enable(task)
    packet = _call(task, "tem_acquire", mode="bright_field", exposure_s=0.8)["measurement"]
    frames = task.images
    assert (
        [name for name, _ in frames]
        == packet["image_labels"]
        == ["bright_field_image", "fft_log_power"]
    )
    assert task.images is frames
    image, power = (_pixels(png) for _, png in frames)
    assert image.shape == power.shape == (128, 128) and image.std() > 0 and power.std() > 0
    assert abs(float(image.mean()) / 255 - packet["mean_normalized_intensity"]) < 1 / 255
    q = packet["fft_inv_nm_per_image_px"]
    assert q == pytest.approx(1 / (packet["width_px"] * packet["pixel_nm"]), abs=5e-6)
    _call(task, "tem_status")
    assert not task.images


def test_stigmator_changes_directional_thon_png_and_needs_readback():
    task = LabTask("tem_hard", 6521502, faults=[])
    # Keep the rings on scale by correcting height before adjusting stigmation.
    initial = _call(task, "tem_probe_alignment")["measurement"]
    _call(
        task,
        "tem_set_alignment",
        gun_tilt_mrad=-initial["gun_tilt_error_mrad"],
        gun_shift_um=-initial["gun_shift_error_um"],
        condenser_shift_um=-initial["condenser_shift_error_um"],
        height_um=-initial["wobble_um"] / (2 * tan(radians(initial["wobble_tilt_deg"]))),
    )
    _call(task, "tem_status")
    focus = _call(task, "tem_probe_alignment")["measurement"]["defocus_nm"]
    _call(task, "tem_configure", objective_nm=-60 - focus)
    _call(task, "tem_status")
    before = _call(task, "tem_ctf")["measurement"]
    f0, f45, f90, f135 = before["thon_fit_defocus_nm"]
    assert hypot((f0 - f90) / 2, (f45 - f135) / 2) > 10
    prior = _pixels(task.images[0][1])
    _call(task, "tem_set_stigmator", stigmator_x_nm=(f90 - f0) / 2, stigmator_y_nm=(f135 - f45) / 2)
    assert not task.call("tem_ctf", {})["ok"] and not task.images
    _call(task, "tem_status")
    after = _call(task, "tem_ctf")["measurement"]
    corrected = _pixels(task.images[0][1])
    assert np.ptp(after["thon_fit_defocus_nm"]) < 1e-9
    # Reported defocus is rounded; corrected raster symmetry is within one grayscale level.
    assert np.abs(prior.astype(int) - prior.T).max() > 20
    assert np.abs(corrected.astype(int) - corrected.T).max() <= 1


def test_thickness_site_switch_reduces_inelastic_loss_without_resetting_dose():
    task = LabTask("tem_hard", 6521501, faults=[])
    sites = _call(task, "tem_survey_thickness")["measurement"]["sites_t_over_lambda"]
    assert sites["edge"] < 0.55 < sites["core"]
    _enable(task)
    thick = _call(task, "tem_acquire", mode="bright_field", exposure_s=0.25)["measurement"]
    _call(task, "tem_set_beam", blanked=True)
    _call(task, "tem_status")
    _call(task, "tem_select_site", site="edge")
    _call(task, "tem_status")
    _enable(task)
    thin = _call(task, "tem_acquire", mode="bright_field", exposure_s=0.25)["measurement"]
    assert (
        thin["t_over_lambda"] < thick["t_over_lambda"]
        and thin["zero_loss_fraction"] > thick["zero_loss_fraction"]
    )
    assert thin["detector_snr"] > thick["detector_snr"]
    assert thin["cumulative_dose_e_per_A2"] == pytest.approx(2 * thick["cumulative_dose_e_per_A2"])


def test_dose_preview_can_trade_snr_for_budget_and_does_not_expose():
    task = LabTask("tem_hard", 6521503, faults=[])
    _call(task, "tem_configure", current_pa=2)
    _call(task, "tem_status")
    short = _call(task, "tem_plan_dose", exposure_s=0.15)["measurement"]
    long = _call(task, "tem_plan_dose", exposure_s=2)["measurement"]
    assert short["predicted_snr"] < task.briefing["target_detector_snr"] < long["predicted_snr"]
    assert (
        short["limit_fraction"]
        < task.briefing["target_dose_limit_fraction"]
        < long["limit_fraction"]
    )
    assert _call(task, "tem_status")["telemetry"]["cumulative_dose_e_per_A2"] == 0


@pytest.mark.parametrize("seed", [*range(6521400, 6521404), *range(6521500, 6521504)])
def test_each_image_teacher_family_exact_replay(teacher, seed):
    row, metrics, final = teacher.rollout(seed)
    assert (
        metrics["converged"]
        and metrics["task_score"] >= teacher.MIN_REWARD
        and metrics["faults_recovered"] == 1
    )
    for uri in row["images"]:
        prefix, encoded = uri.split(",", 1)
        assert prefix == "data:image/png;base64"
        _pixels(b64decode(encoded, validate=True))
    assert teacher.native_replay(seed, json.loads(teacher.encode(row)), final) == metrics
    transcript = json.loads(row["prompt"])
    assert transcript[-1]["tool_calls"][0]["function"]["name"] == "submit_result"
    assert sum(
        part == {"type": "image"}
        for m in transcript
        if isinstance(m.get("content"), list)
        for part in m["content"]
    ) == len(row["images"])


@pytest.mark.parametrize(
    ("spacing_multiplier", "truncate", "reward"), [(1, False, 1), (1.03, False, 0), (1, True, 0)]
)
def test_mixed_peak_credit_requires_measured_complete_spacings(
    teacher, spacing_multiplier, truncate, reward
):
    task = LabTask("tem_hard", 6521500, faults=[])
    _call(task, "tem_status")
    _enable(task)
    capture = _call(task, "tem_acquire", mode="rings", exposure_s=0.14)
    params = teacher._mixed_fit(task.briefing, capture["measurement"])
    spacings = [spacing_multiplier * d for d in params["mixed_ring_spacings_nm"]]
    params["mixed_ring_spacings_nm"] = spacings[:-1] if truncate else spacings
    _call(task, "tem_set_beam", blanked=True)
    _call(task, "tem_status")
    _call(task, "submit_result", parameters=params, evidence_steps=[capture["step"]])
    metrics = task.finish()
    assert metrics["task_score"] == reward and metrics["converged"] == bool(reward)


def test_exact_replay_rejects_reordered_or_unconsumed_pngs(teacher):
    seed = 6521502
    row, _, final = teacher.rollout(seed)
    swapped = deepcopy(row)
    swapped["images"][0], swapped["images"][1] = swapped["images"][1], swapped["images"][0]
    with pytest.raises(ValueError, match="image attachment mismatch"):
        teacher.native_replay(seed, swapped, final)
    row["images"].append(row["images"][0])
    with pytest.raises(ValueError, match="leftover image"):
        teacher.native_replay(seed, row, final)
