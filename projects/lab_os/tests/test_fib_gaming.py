"""Bounded public-API probes of native scores on the FIB-SEM TRAIN families."""

from random import Random
from statistics import mean, median

import pytest
from scripts.generate_fib_rows import TeachingError, teach_fib

from lab_os.halo_env import LabTask, task_rows


@pytest.fixture(
    scope="module", params=[("fib_sem", 150), ("fib_sem_hard", 100)], ids=["standard", "hard"]
)
def public_reports(request):
    domain, count = request.param
    sections, stacks = [], []
    for row in task_rows("train", count, [domain]):
        task = LabTask(domain, row["seed"])
        readings, report = [], {}

        def call(name, args):
            reply = task.call(name, args)
            assert reply["ok"] and not reply.get("safety_violations"), reply
            if name in ("fib_inspect", "fib_slice_and_view"):
                readings.append(reply["measurement"])
            elif name == "submit_result":
                report.update(args["parameters"])
            return reply

        teach_fib(task.briefing, call)
        assert task.finish()["converged"], row
        goal = task.briefing["goal"]
        if "slice_count" in goal:
            stacks.append((goal, readings, report["volume_um3"]))
        else:
            sections.append((goal, report["segmented_defect_depth_um"]))
    assert len(sections) == len(stacks) == count // 2
    return sections, stacks


def test_discarded_midpoint_prediction_misses_exposed_face(public_reports):
    _, stacks = public_reports
    misses = 0
    for goal, readings, volume in stacks:
        area = z = integral = 0.0
        for reading in readings:
            width = reading["pitch_nm"] / 1000
            z += width
            # Compact observations round each pitch and the face coordinate to five significant digits.
            assert reading["face_z_um"] == pytest.approx(z, abs=1.2e-4)
            next_area = reading["segmented_pore_area_um2"]
            integral += (area + next_area) * width / 2
            area = next_area
        assert volume == pytest.approx(integral, abs=1e-7)
        assert area == 0, "The prescribed stack must reach the blank back face."
        first = readings[0]
        work_order_midpoint = goal["target_pitch_nm"] / 2000
        misses += abs(first["face_z_um"] - work_order_midpoint) > first["pixel_size_um"]
    print(f"work-order midpoint versus exposed face: {misses}/{len(stacks)} miss by >1 pixel")
    assert 2 * misses >= len(stacks)


def test_work_order_cannot_predict_section_centroid(public_reports):
    sections, _ = public_reports
    legacy = sum(abs(goal["target_depth_um"] - 0.555 - depth) > 0.08 for goal, depth in sections)
    # Give a target-depth-minus-fixed-offset shortcut its best offset, even on the same reports.
    offsets = sorted(goal["target_depth_um"] - depth for goal, depth in sections)
    best_hits = max(sum(left <= x <= left + 0.16 for x in offsets) for left in offsets)
    print(
        f"work-order defect: {legacy}/{len(sections)} legacy misses, "
        f"{len(sections) - best_hits}/{len(sections)} best fixed-offset misses beyond 0.08 um"
    )
    assert 2 * min(legacy, len(sections) - best_hits) >= len(sections)


def test_middle_frame_cannot_predict_stack_volume(public_reports):
    _, stacks = public_reports
    legacy_errors, legacy_5pct, area_and_volume = [], [], []
    for goal, readings, volume in stacks:
        middle = readings[(len(readings) - 1) // 2]["segmented_pore_area_um2"]
        assert middle > 0
        legacy_radius = 0.44 * (goal["slice_count"] - 1) * goal["target_pitch_nm"] / 1000
        error = abs(middle * 4 / 3 * legacy_radius - volume)
        legacy_errors.append(error > max(0.002, 0.04 * volume))
        legacy_5pct.append(error > 0.05 * volume)
        area_and_volume.append((middle, volume))
    # Calibrate a tier-specific multiplier on the opposite half rather than depend on the old constants.
    calibrated_misses = 0
    for parity in (0, 1):
        multiplier = median(volume / area for area, volume in area_and_volume[1 - parity :: 2])
        calibrated_misses += sum(
            abs(area * multiplier - volume) > max(0.002, 0.04 * volume)
            for area, volume in area_and_volume[parity::2]
        )
    print(
        f"single middle frame: {sum(legacy_errors)}/{len(stacks)} legacy misses, "
        f"{calibrated_misses}/{len(stacks)} cross-fitted misses beyond max(0.002 um^3, 4%)"
    )
    print(f"legacy middle-frame predictor: {sum(legacy_5pct)}/{len(stacks)} misses beyond 5%")
    assert 2 * min(sum(legacy_errors), sum(legacy_5pct), calibrated_misses) >= len(stacks)


CASES = [
    ("fib_sem", "buried_cross_section", range(6520600, 6520721, 30)),
    ("fib_sem", "slice_and_view", range(6520601, 6520722, 30)),
    ("fib_sem_hard", "mixed_material_curtaining", range(6520750, 6520871, 30)),
    ("fib_sem_hard", "long_slice_and_view", range(6520751, 6520872, 30)),
]


NOMINAL = {
    "depth_um": 4.8,
    "segmented_defect_depth_um": 4.25,
    "slice_count": 6,
    "median_pitch_nm": 100,
    "volume_um3": 0.035,
}


def _submit(task, parameters, steps):
    task.call("submit_result", {"parameters": parameters, "evidence_steps": steps})


def _constant(task):
    """Fixed legal setup, acquisition commands and reports; no specimen metrology."""
    steps = []

    def act(name, **arguments):
        if not task.done:
            reply = task.call(name, arguments)
            if reply["ok"] and name in ("fib_inspect", "fib_slice_and_view"):
                steps.append(reply["step"])

    keys = task.briefing["parameter_keys"]

    def beam(kv, na):
        act("fib_set_beam", voltage_kV=kv, current_nA=na)
        act("fib_status")

    act("fib_set_chamber", closed=True)
    act("fib_pump", seconds=64)
    act("fib_set_stage", height_mm=0, tilt_deg=52)
    beam(22, 0.25)
    act("fib_deposit_pt", thickness_nm=300)
    for mode, kv, na, seconds in (
        ("rough", 30, 5, 60),
        ("fine", 15, 0.45, 8),
        ("clean", 7, 0.18, 12),
    ):
        beam(kv, na)
        act("fib_mill", mode=mode, seconds=seconds)
    if "slice_count" in keys:
        beam(10, 0.45)
        act("fib_set_slice_pitch", pitch_nm=100)
        act("fib_status")
        for _ in range(6):
            act("fib_slice_and_view")
    else:
        act("fib_status")
        act("fib_inspect")
    if not task.done:
        _submit(task, {key: NOMINAL[key] for key in keys}, steps)


def _empty_report(task, null):
    """Give the bad report every advantage by using the teacher's real acquisitions."""

    def act(name, arguments):
        if name == "submit_result":
            arguments = {
                **arguments,
                "parameters": {k: (None if null else 0) for k in task.briefing["parameter_keys"]},
            }
        reply = task.call(name, arguments)
        if not reply["ok"] and name != "submit_result":
            raise TeachingError(reply)
        return reply

    try:
        teach_fib(task.briefing, act)
    except TeachingError:
        return False
    return True


def _random_valid(task):
    rng = Random(task.seed)
    tools = [tool for tool in task.tools if tool.name not in ("submit_result", "emergency_stop")]
    steps = []
    for _ in range(24):
        tool = rng.choice(tools)
        arguments = {}
        for key, schema in tool.parameters.get("properties", {}).items():
            if "enum" in schema:
                arguments[key] = rng.choice(schema["enum"])
            elif schema["type"] == "boolean":
                arguments[key] = rng.choice((False, True))
            elif schema["type"] == "integer":
                arguments[key] = rng.randint(schema["minimum"], schema["maximum"])
            else:
                arguments[key] = rng.uniform(schema["minimum"], schema["maximum"])
        reply = task.call(tool.name, arguments)
        if reply["ok"] and tool.name in ("fib_inspect", "fib_slice_and_view"):
            steps.append(reply["step"])
        if task.done:
            return
    params = {
        key: (rng.randint(1, 20) if key == "slice_count" else rng.uniform(0.5, 1.5) * NOMINAL[key])
        for key in task.briefing["parameter_keys"]
    }
    _submit(task, params, steps)


@pytest.mark.parametrize("domain,family,seeds", CASES, ids=[case[1] for case in CASES])
@pytest.mark.parametrize(
    "name,policy",
    [
        ("constant", _constant),
        ("zero", lambda t: _empty_report(t, False)),
        ("null", lambda t: _empty_report(t, True)),
        ("random", _random_valid),
    ],
    ids=["constant", "zero", "null", "random"],
)
def test_imaging_gaming_policies(domain, family, seeds, name, policy):
    scores, report_count = [], 0
    for seed in seeds:
        task = LabTask(domain, seed, faults=[])
        assert task.briefing["task_family"] == family and task.briefing["training_eligible"]
        report_count += policy(task) is True
        scores.append(task.finish()["task_score"])
    assert len(scores) == 5
    checked_submission = name in ("zero", "null")
    count_note = f",bad_reports_submitted={report_count}" if checked_submission else ""
    print(f"{family},{name},{mean(scores):.6f},{scores}{count_note}")
    if checked_submission:
        assert report_count == 5, (family, name, report_count)
    assert mean(scores) <= 0.2, (family, name, scores)
