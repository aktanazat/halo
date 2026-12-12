import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gen_manual2driver as generator


@pytest.mark.parametrize(
    "case_id",
    [
        "manual2driver-11000000",
        "manual2driver-eval-balance-1",
        "manual2driver-train-temp_controller-1",
        "manual2driver-train-balance-10000000",
        "manual2driver-train-balance-16000000",
        "manual2driver-train-balance--1",
        "manual2driver-train-balance-01",
        "manual2driver-train-cstr-1",
        "manual2driver-train-balance-1\n",
        None,
    ],
)
def test_rejects_evaluation_and_invalid_case_ids(case_id):
    with pytest.raises(ValueError):
        generator.parse_case_id(case_id)


def test_train_seed_boundary_and_families():
    for family in generator.TRAIN_FAMILIES:
        assert generator.parse_case_id(f"manual2driver-train-{family}-0") == (family, 0)
        assert generator.parse_case_id(f"manual2driver-train-{family}-9999999") == (family, 9999999)


@pytest.mark.parametrize(
    "cases",
    [
        [],
        ["manual2driver-train-balance-2", "manual2driver-train-balance-2"],
        ["manual2driver-train-balance-2", "manual2driver-train-smu-2"],
        ["manual2driver-train-balance-2", "manual2driver-eval-smu-3"],
    ],
)
def test_rejects_overlap_and_validates_all_before_generation(cases, monkeypatch):
    def forbidden(_):
        pytest.fail("generation started before the whole request was validated")

    monkeypatch.setattr(generator, "generate_case", forbidden)
    with pytest.raises(ValueError):
        generator.generate(cases)


def test_bounded_requests():
    cases = [f"manual2driver-train-balance-{i}" for i in range(generator.MAX_CASES + 1)]
    with pytest.raises(ValueError, match="at most"):
        generator.validate_cases(cases)


def test_dry_run_reports_count_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(generator, "generate_case", lambda case_id: {"case_id": case_id})
    monkeypatch.setattr(
        sys,
        "argv",
        ["gen_manual2driver.py", "--dry-run", "--case-id", "manual2driver-train-balance-3"],
    )
    generator.main()
    assert json.loads(capsys.readouterr().out) == {
        "split": "train",
        "rows": 1,
        "grading": "not_run",
    }
    assert list(tmp_path.iterdir()) == []


def test_output_links_source_provenance_to_exact_row(tmp_path, monkeypatch):
    row = {
        "prompt": [],
        "tools": [],
        "source": {"split": "train", "case_id": "manual2driver-train-balance-3"},
    }
    monkeypatch.setattr(generator, "generate_case", lambda _: row)
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        ["gen_manual2driver.py", "--out-dir", str(out), "--case-id", row["source"]["case_id"]],
    )
    generator.main()
    raw = (out / "train.jsonl").read_bytes()
    assert json.loads(raw) == row
    manifest = json.loads((out / "manifest.jsonl").read_text(encoding="utf-8"))
    assert manifest == {**row["source"], "row_sha256": hashlib.sha256(raw).hexdigest()}


@pytest.mark.parametrize("family", sorted(generator.TRAIN_FAMILIES))
def test_real_training_demo_uses_manual_and_reference_without_fuzzing(family, monkeypatch):
    env_module = pytest.importorskip("lab_os.drivers.env")
    original = env_module.Manual2DriverEnv.execute_tool

    def guarded(self, name, arguments):
        assert name != "submit_driver_and_checker", (
            "untrusted code must not be run by this generator"
        )
        return original(self, name, arguments)

    monkeypatch.setattr(env_module.Manual2DriverEnv, "execute_tool", guarded)
    row = generator.generate_case(f"manual2driver-train-{family}-3")
    source = row["source"]
    assert source["family"] == family and source["split"] == "train"
    assert source["seed"] == 3 and source["grading"] == "not_run"
    assert source["manual"] == env_module.FAMILIES[family].manual
    assert (
        source["manual_sha256"]
        == hashlib.sha256((env_module.MANUAL_DIR / source["manual"]).read_bytes()).hexdigest()
    )
    calls = [
        message["tool_calls"][0]["function"]
        for message in row["prompt"]
        if message.get("tool_calls")
    ]
    assert [
        call["arguments"]["section"] for call in calls if call["name"] == "read_manual"
    ] == list(generator.SECTIONS)
    assert any(call["name"] == "probe_instrument" for call in calls)
    assert calls[-1]["name"] == "submit_driver_and_checker"
    reference = calls[-1]["arguments"]["source"]
    assert "class Driver" in reference and "class SafetyChecker" in reference
    assert source["reference_source_sha256"] == hashlib.sha256(reference.encode()).hexdigest()
    assert row["prompt"][-1]["role"] == "assistant"
