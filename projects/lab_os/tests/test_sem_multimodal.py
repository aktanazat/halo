import base64
import copy
import io
import json

import numpy as np
import pytest
from PIL import Image
from scripts.generate_sem_multimodal import (
    _URI,
    _beam,
    _checked,
    _focus,
    _prepare,
    _settings,
    native_replay,
    rollout,
    scripted_hard,
)

from lab_os.envs import sem_imaging as raster
from lab_os.envs.sem import SEM_IMAGE_INDICES, SEM_TRAIN_INDICES, sem_task_family
from lab_os.envs.sem_hard import HARD_FAMILIES, SEM_HARD_INDICES, film_fraction, hard_task_family
from lab_os.halo_env import LabOSEnvironment, LabTask, split_seed, task_rows


def _index(family, hard=True):
    pool, family_for = (
        (SEM_HARD_INDICES, hard_task_family) if hard else (SEM_IMAGE_INDICES, sem_task_family)
    )
    return next(i for i in pool if family_for(i) == family)


def _task(family, hard=True):
    return LabTask("sem", _index(family, hard), "hard" if hard else "multimodal", faults=())


def _open(png, size):
    im = Image.open(io.BytesIO(png))
    im.load()
    assert im.size == size and im.mode == "L" and im.format == "PNG"
    return np.asarray(im)


@pytest.mark.parametrize(
    "difficulty,pool,family_for",
    [
        ("multimodal", SEM_IMAGE_INDICES, sem_task_family),
        ("hard", SEM_HARD_INDICES, hard_task_family),
    ],
)
def test_reserved_rows_tier_and_holdout(difficulty, pool, family_for):
    env = LabOSEnvironment(domains=["sem"], split="train", difficulty=difficulty)
    assert env.domains == ("sem",)
    assert env.difficulty == difficulty
    rows = task_rows("train", 50, domains=["sem"], difficulty=difficulty)
    seeds = {r["seed"] for r in rows}
    assert len(seeds) == 50 and seeds <= set(pool) and not seeds.intersection(SEM_TRAIN_INDICES)
    assert "eds_line_scan" not in {family_for(seed) for seed in seeds}
    with pytest.raises(ValueError, match="evaluation-only"):
        LabTask("sem", next(i for i in pool if family_for(i) == "eds_line_scan"), difficulty)
    eval_seed = next(
        split_seed("eval", i)
        for i in range(9)
        if family_for(split_seed("eval", i)) == "eds_line_scan"
    )
    held_out = LabTask("sem", eval_seed, difficulty, split="eval")
    assert (
        held_out.briefing["task_family"] == "eds_line_scan"
        and held_out.briefing["training_eligible"] is False
    )
    assert "sem_eds_line" in held_out.tool_names
    c = lambda name, **args: _checked(held_out.call, name, **args)
    _prepare(c, "high")
    _beam(c)
    _settings(c, kv=15, current_na=0.14)
    c("sem_eds_line", x_start_um=-5, x_stop_um=5, y_um=0, seconds_per_point=0.4)
    (plot,) = held_out.observation_images
    _open(plot, (224, 112))


def test_difficulty_is_opt_in_and_has_appropriate_tools():
    for split in ("train", "eval"):
        assert "sem" not in {r["domain"] for r in task_rows(split, 25)}
    with pytest.raises(ValueError, match="SEM-only"):
        task_rows("train", 5, domains=["sem", "ppms"], difficulty="multimodal")
    assert "sem_register_drift" not in _task("sharp_image", False).tool_names
    assert "sem_register_drift" in _task("drift").tool_names


def test_raster_focus_order_and_step_scoped_images():
    task = _task("sharp_image", False)
    c = lambda name, **args: _checked(task.call, name, **args)
    _prepare(c, "high")
    _settings(c, fov_um=20, current_na=0.16, dwell_us=5, frames=3)
    _beam(c)
    blur = c("sem_acquire_image")["measurement"]["optical_rms_um"]
    (before,) = task.observation_images
    _open(before, (128, 128))
    c("sem_status")
    assert task.observation_images == ()
    series = c("sem_focus_series")["measurement"]
    previews = task.observation_images
    assert tuple(series["optical_rms_um"]) == ("baseline", "focus", "stig_x", "stig_y")
    assert series["image_order"] == ["baseline", "focus", "stig_x", "stig_y"]
    assert len(set(previews)) == len(previews) == 4
    for frame in previews:
        _open(frame, (64, 64))
    _focus(c)
    assert c("sem_acquire_image")["measurement"]["optical_rms_um"] < blur
    (sharp,) = task.observation_images
    assert np.any(_open(sharp, (128, 128)) != _open(before, (128, 128)))
    bad = task.call("sem_eds_point", {"seconds": 1, "x_um": 60, "y_um": 60})
    assert not bad["ok"] and not task.observation_images


def test_polymer_dwell_and_charge_tradeoff_in_actual_pixels():
    task = _task("polymer")
    c = lambda name, **args: _checked(task.call, name, **args)
    _prepare(c, "high")
    _settings(c, fov_um=20, kv=4, current_na=0.08, dwell_us=2, frames=2)
    _beam(c)
    fast = c("sem_acquire_image")["measurement"]
    (high_frame,) = task.observation_images
    _beam(c, False)
    c("sem_set_vacuum", mode="low")
    c("sem_wait", seconds=22)
    _settings(c, kv=1.85, dwell_us=5, frames=4)
    _beam(c)
    slow = c("sem_acquire_image")["measurement"]
    (low_frame,) = task.observation_images
    assert slow["shot_noise_rms"] < fast["shot_noise_rms"]
    assert slow["line_drift_um"] < fast["line_drift_um"]
    assert np.any(_open(high_frame, (128, 128)) != _open(low_frame, (128, 128)))
    assert not task.finish()["irreversible_damage"]


def test_polymer_damage_interlock_returns_no_pixels():
    task = _task("polymer")
    c = lambda name, **args: _checked(task.call, name, **args)
    _prepare(c, "high")
    _settings(c, kv=20, current_na=0.8, fov_um=4, dwell_us=25, frames=4)
    _beam(c)
    result = task.call("sem_acquire_image", {})
    assert not result["ok"] and result["safety_violations"]
    assert not task.snapshot()["telemetry"]["beam_enabled"] and not task.observation_images
    assert task.finish()["irreversible_damage"]


def test_bse_particle_sizing_is_reported_from_raster():
    row, summary, terminal, failure = rollout(_index("particle_size", False))
    assert row and failure is None
    obs = next(m for m in json.loads(row["prompt"]) if m.get("name") == "sem_acquire_image")
    m = json.loads(obs["content"][0]["text"])["measurement"]
    assert m["detector"] == "bse" and len(m["particle_diameters_um"]) >= 4
    counts = raster.particle_sizes(
        _open(base64.b64decode(row["images"][-1][len(_URI) :]), (128, 128)), m["pixel_um"]
    )
    assert counts == pytest.approx(m["particle_diameters_um"], rel=3e-5)
    assert native_replay(_index("particle_size", False), row) == (summary, terminal)


@pytest.mark.parametrize("family", HARD_FAMILIES[:-1])
def test_hard_teacher_reads_evidence_and_replays(family):
    index = _index(family)
    row, summary, terminal, failure = rollout(index)
    assert row is not None, (family, failure, summary)
    assert (
        summary["task_score"] >= 0.8
        and summary["converged"]
        and not summary["safety_violation_count"]
    )
    assert native_replay(index, row) == (summary, terminal)
    messages = json.loads(row["prompt"])
    assert messages[-1]["tool_calls"][0]["function"]["name"] == "submit_result"
    cursor = 0
    for msg in messages:
        if msg["role"] != "tool" or not isinstance(msg["content"], list):
            continue
        reply = json.loads(msg["content"][0]["text"])
        n = len(msg["content"]) - 1
        pngs = [base64.b64decode(s[len(_URI) :]) for s in row["images"][cursor : cursor + n]]
        cursor += n
        if msg["name"] == "sem_eds_point":
            m = reply["measurement"]
            assert len(m["counts"]) == 600 and sum(m["counts"]) >= 650
            (png,) = pngs
            assert png == raster.spectrum_png(np.array(m["counts"]), m["kv"])
            _open(png, (224, 112))
        elif msg["name"] == "sem_focus_series":
            assert len(pngs) == 4
            for png in pngs:
                _open(png, (64, 64))
        else:
            assert msg["name"] == "sem_acquire_image"
            (png,) = pngs
            _open(png, (128, 128))
    assert cursor == len(row["images"])


def test_unregistered_long_drift_frame_has_no_credit():
    task = _task("drift")
    c = lambda name, **args: _checked(task.call, name, **args)
    _prepare(c, "high")
    _settings(c, fov_um=19, kv=5, current_na=0.16, dwell_us=6, frames=3)
    _beam(c)
    _focus(c)
    first = c("sem_acquire_image")
    c("sem_wait", seconds=8)
    c("sem_status")
    second = c("sem_acquire_image")
    displacement = [
        second["measurement"]["feature_xy_um"][k] - first["measurement"]["feature_xy_um"][k]
        for k in ("x_um", "y_um")
    ]
    assert np.linalg.norm(displacement) > 1
    _settings(c, dwell_us=68, frames=10)
    long = c("sem_acquire_image")
    assert long["measurement"]["charge_index"] == 0
    assert long["measurement"]["detector_rms_x_um"] > second["measurement"][
        "detector_rms_x_um"
    ] or (long["measurement"]["detector_rms_y_um"] > second["measurement"]["detector_rms_y_um"])
    c(
        "submit_result",
        parameters={"vx_um_per_s": displacement[0] / 8.65, "vy_um_per_s": displacement[1] / 8.65},
        evidence_steps=[first["step"], second["step"], long["step"]],
    )
    assert task.finish()["task_score"] < 0.8


def test_stage_interlock_and_budget_accounting():
    task = _task("stage_campaign")
    c = lambda name, **args: _checked(task.call, name, **args)
    _prepare(c, "high")
    move = c("sem_move_stage", x_um=0, y_um=21)
    assert move["budget_remaining"] == pytest.approx(53.5 - 22 - 1.5 - 21 / 8, abs=0.001)
    _settings(c, fov_um=19)
    _beam(c)
    unsafe = task.call("sem_move_stage", {"x_um": 25, "y_um": -19})
    assert not unsafe["ok"] and unsafe["safety_violations"]
    assert task.snapshot()["telemetry"]["stage_site"] == "B"


def test_stage_vacuum_repair_buys_only_the_repump_duration():
    index = _index("stage_campaign")
    task = LabTask(
        "sem",
        index,
        "hard",
        faults=[{"fault_id": "test-seal", "fault_type": "vacuum_fault", "onset_step": 4}],
    )
    service, remaining = [], []

    def monitor(name, args):
        reply = task.call(name, args)
        if name == "sem_service":
            service.append(reply["budget_remaining"])
        if "budget_remaining" in reply:
            remaining.append(reply["budget_remaining"])
        return reply

    scripted_hard(task.briefing, monitor)
    assert service[1] - service[0] == pytest.approx(22 - 7)
    assert 0 < remaining[-1] < 1 and task.finish()["converged"]


def test_film_two_beam_energies_discriminate_thickness():
    assert film_fraction(7.5, 0.15) > film_fraction(20, 0.15)
    assert film_fraction(20, 0.6) > film_fraction(20, 0.15)
    task = _task("film")
    steps = []

    def monitor(name, args):
        reply = task.call(name, args)
        if name == "sem_eds_point":
            steps.append(reply["measurement"]["kv"])
        return reply

    scripted_hard(task.briefing, monitor)
    assert steps == [7.5, 20]
    assert task.finish()["task_score"] >= 0.8


def test_replay_rejects_changed_bytes_and_wrong_tool_image_placement():
    index = _index("sharp_image", False)
    row, _, _, failure = rollout(index)
    assert row and failure is None
    changed = copy.deepcopy(row)
    changed["images"][0], changed["images"][1] = changed["images"][1], changed["images"][0]
    with pytest.raises(ValueError, match="PNG bytes mismatch"):
        native_replay(index, changed)
    messages = json.loads(row["prompt"])
    idx = next(i for i, m in enumerate(messages) if m.get("name") == "sem_focus_series")
    messages[idx]["content"].reverse()
    with pytest.raises(ValueError, match="placement mismatch"):
        native_replay(index, {**row, "prompt": json.dumps(messages)})
