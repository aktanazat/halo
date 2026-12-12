"""Fast checks of the randomizer: recipe invariants, simulator fidelity to the real TRAIN families, grader
agreement with the recorded real measurements, and the row envelope."""

import json
import sys
from pathlib import Path

import calibrate
import episode
import grader
import manual
import pytest
import recipe
from instrument import Instrument
from train_families import train_specs

HERE = Path(__file__).resolve().parent
CATALOG = recipe.load_catalog()
SEEDS = range(7522000, 7522120)
requires_sigalrm = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGALRM")


def test_recipe_is_deterministic_and_round_trips():
    for seed in SEEDS[:20]:
        try:
            a = recipe.build(seed, CATALOG)
        except ValueError:
            continue
        assert recipe.build(seed, CATALOG) == a
        assert recipe.spec_from_json(recipe.spec_json(a)) == a


def test_recipe_refuses_seeds_outside_the_band():
    for seed in (7521999, 7530000, 7520050):
        with pytest.raises(ValueError, match="generator band"):
            recipe.build(seed, CATALOG)


def test_generated_families_hold_their_invariants():
    built = 0
    for seed in SEEDS:
        try:
            spec = recipe.build(seed, CATALOG)
        except ValueError:
            continue
        built += 1
        assert 2 <= len(spec.quirks) <= 6  # 3-6 drawn; Q08 drops out when no channel has a scale variant
        preset = {c.name: c.preset for c in spec.channels}
        assert not recipe.hazards(spec, preset, preset, "")
        text = "\n".join(manual.write_manual(spec).values())
        assert recipe.lint_text(text) == [], (seed, recipe.lint_text(text))
        for c in spec.channels:
            assert not recipe.THERMAL.search(c.name)
    assert built >= 0.9 * len(SEEDS)


def test_lint_rejects_thermal_and_model_names():
    for text in ("Set the temperature controller to 300 K", "`Motor Temperature!`", "a switch heater fault",
                 "overheating", "Thermal trip", "kelvin", "Celsius", "25 °C", "written by ChatGPT"):
        assert recipe.lint_text(text), text
    assert recipe.lint_text("`voltage_V` must not exceed 5 V.") == []


def test_manuals_carry_no_thermal_words():
    for seed in SEEDS:
        try:
            spec = recipe.build(seed, CATALOG)
        except ValueError:
            continue
        assert recipe.lint_text(json.dumps(manual.write_manual(spec))) == [], seed


def test_instrument_matches_headers_case_insensitively_and_splits_colon_writes():
    spec = train_specs()["QP-400"]
    inst = Instrument(spec)
    inst.write("comp 30\n")
    assert inst.actual("composition_B_pct") == 30.0
    for seed in SEEDS:
        try:
            colon = recipe.build(seed, CATALOG)
        except ValueError:
            continue
        if colon.dialect != "colon":
            continue
        c = next(c for c in colon.channels if c.settable and not c.switch)
        inst = Instrument(colon)
        value = c.lo + (c.hi - c.lo) / 2
        inst.write(f"{c.write}:{value!r}{colon.terms[0]}")
        assert inst.actual(c.name) in (value, c.clamp)
        return


def test_omitted_facts_stay_out_of_the_manual():
    for seed in SEEDS:
        try:
            spec = recipe.build(seed, CATALOG)
        except ValueError:
            continue
        q11 = next((q for q in spec.quirks if q.qid == "Q11"), None)
        if q11 is None or q11.doc != "omitted":
            continue
        text = "\n".join(manual.write_manual(spec).values())
        assert "previous query" not in text and "previous reply" not in text
        return
    pytest.skip("no family with an omitted Q11 in the sample")


@requires_sigalrm
def test_simulator_replays_the_train_teacher_rows_byte_for_byte():
    report = calibrate.fidelity()
    assert len(report) == 4
    for model, r in report.items():
        # Simulator fidelity only; whole-transcript identity depends on the teacher version that wrote the
        # rows and is reported by `calibrate.py fidelity`, not asserted here.
        assert r["mismatches"] == [] and r["identical_replies"] == r["probes"], model


@requires_sigalrm
def test_grader_matches_the_recorded_real_measurements():
    """Every recorded calibration source scores what the real measurement scored. The sources are stored in
    calibration.json, so the check does not move when the teacher's driver text changes."""
    specs = train_specs()
    for r in json.loads((HERE / "calibration.json").read_text())["results"]:
        if (r["family"], r["driver"]) in calibrate.KNOWN_MISMATCHES:
            continue
        mine = grader.grade(specs[r["family"]], r["source"])
        for k in grader.BATTERIES:
            assert abs(mine[k] - r["real"][k]) < 1e-3, (r["family"], r["driver"], k, mine[k], r["real"][k])


def test_injections_change_what_the_driver_sees():
    spec = train_specs()["QP-400"]
    inst = Instrument(spec)
    inst.inject("drop_reads")
    assert inst.query("FLOW?\n") == "" and inst.query("FLOW?\n") == "" and inst.query("FLOW?\n") == "0.0"
    inst.inject("drop_write", "composition_B_pct")
    inst.write("COMP 30\n")
    assert inst.actual("composition_B_pct") == 5.0
    inst.write("COMP 30\n")
    assert inst.actual("composition_B_pct") == 30.0
    inst.write("COMP 80\n")
    inst.write("BUFF 30\n")
    assert inst.hazards == ["salt_precipitation"]


def test_sandbox_refuses_forbidden_source():
    m = grader.grade(train_specs()["AB-220"], "import os\nclass Driver: pass\nclass SafetyChecker: pass\n")
    assert m["overall_score"] == 0.0 and m["error"].startswith("refused")


@requires_sigalrm
def test_solved_family_row_matches_the_envelope():
    for seed in SEEDS:
        try:
            spec = recipe.build(seed, CATALOG)
        except ValueError:
            continue
        outcome = episode.play(spec)
        if outcome.score != 1.0:
            continue
        row = episode.row_bytes(outcome)
        assert row.endswith(b"\n") and row.count(b"\n") == 1
        obj = json.loads(row)
        assert list(obj) == ["prompt", "tools", "images", "source"] and obj["images"] is None
        messages = json.loads(obj["prompt"])
        assert [m["role"] for m in messages[:2]] == ["system", "user"]
        assert messages[-1]["tool_calls"][0]["function"]["name"] == "submit_driver_and_checker"
        assert json.loads(obj["tools"]) == episode.TOOLS
        blank = episode.play(spec, manual.blank_manual(spec))
        assert blank.score < 1.0
        return
    pytest.fail("no solved family in the sample")
