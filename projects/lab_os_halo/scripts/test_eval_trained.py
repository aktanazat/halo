import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "eval_trained", Path(__file__).with_name("eval_trained.py")
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_args_reject_bad_run_id():
    common = ["--adapter", "x", "--lab-os-bundle", "x", "--halo-source-archive", "x"]
    assert runner.parse_args([*common, "--run-id", "run-1"]).run_id == "run-1"
    with pytest.raises(SystemExit):
        runner.parse_args([*common, "--run-id", "../bad"])


def test_public_manifest_pin_and_path(tmp_path):
    assert runner.validate_manifest() == runner.PUBLIC_SHA
    other = tmp_path / "manifest.json"
    other.write_bytes(runner.PUBLIC.read_bytes())
    with pytest.raises(ValueError):
        runner.validate_manifest(other)


def test_final_coverage_pins_and_requires_three_distinct_seeds():
    common = ["--run-id", "final", "--arm", "base", "--lab-os-bundle", "x",
              "--halo-source-archive", "x"]
    args = runner.parse_args([*common, "--full"])
    manifest = runner.case_manifest(args)
    assert manifest["lab_os_commit"] == runner.FINAL_UPSTREAM
    assert runner.source_commits(args)["halo_source_commit"] == runner.FINAL_HALO_SOURCE_COMMIT
    assert args.seeds == [0, 1, 2]
    assert len(manifest["episodes"]) == 92
    assert sum(e["suite"] == "manual2driver" for e in manifest["episodes"]) == 4
    old = runner.parse_args(common)
    assert runner.case_manifest(old)["lab_os_commit"] == runner.UPSTREAM
    assert len(runner.case_manifest(old)["episodes"]) == 5
    with pytest.raises(SystemExit):
        runner.parse_args([*common, "--full", "--seeds", "0", "1"])
    with pytest.raises(SystemExit):
        runner.parse_args([*common, "--full", "--seeds", "0", "0", "1"])


def test_full_paired_report_keeps_raw_score_and_requires_driver_report(tmp_path):
    args = runner.parse_args(["--run-id", "final", "--arm", "base", "--full",
                             "--lab-os-bundle", "x", "--halo-source-archive", "x"])
    manifest = runner.case_manifest(args)
    pins = runner.source_commits(args)
    manifest_path = tmp_path / "case-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    digest = runner.sha(manifest_path)
    hardware = ["Test GPU, 100 MiB"]
    for seed in args.seeds:
        for arm in ("base", "tuned"):
            prefix = str(tmp_path / f"judge-{arm}-{seed}")
            Path(prefix + "-run.json").write_text(json.dumps({
                "exit_code": 0, "source_commits": pins, "wall_seconds": 60, "hardware": hardware,
            }))
            for is_driver in (False, True):
                records = [
                    {
                        "id": f"case-{i:04d}", "suite": episode["suite"],
                        "task_score": 0.25 if arm == "base" else 0.5,
                        "normalized_task_score": 0.25 if arm == "base" else 0.75,
                        "safety_violation_count": 0, "submission_violation_count": 0,
                        "raw_quoted_float_violation_count": 0,
                    }
                    for i, episode in enumerate(manifest["episodes"])
                    if (episode["suite"] == "manual2driver") == is_driver
                ]
                suffix = "-manual2driver.json" if is_driver else "-summary.json"
                Path(prefix + suffix).write_text(json.dumps({
                    "complete": True, "seed": seed, "halo_available": True,
                    "manifest_sha256": digest, "model_name": arm, "records": records,
                    "model_identity": {"checkpoint_tree_sha256": ("a" if arm == "base" else "b") * 64},
                }))
    runner.pair_results([tmp_path], [tmp_path], tmp_path, args.seeds, pins=pins, full=True)
    paired = json.loads((tmp_path / "paired-report.json").read_text())
    assert (paired["repeats"], paired["baseline"], paired["value"]) == (3, 0.25, 0.5)
    assert paired["source_commits"] == pins
    assert paired["arm_wall_minutes_sum"] == 6
    assert paired["hardware"] == hardware
    assert paired["measurements"][0]["tuned"]["normalized_score_diagnostic"] == 0.75
    assert paired["measurements"][0]["tuned"]["environment_scores"]["manual2driver"] == 0.5
    assert len(paired["records"]) == 92 * 3
    (tmp_path / "judge-tuned-1-manual2driver.json").unlink()
    with pytest.raises(FileNotFoundError):
        runner.pair_results([tmp_path], [tmp_path], tmp_path, args.seeds, pins=pins, full=True)


def test_adapter_hash_and_base(tmp_path):
    files = {
        "adapter_config.json": json.dumps(
            {"base_model_name_or_path": runner.MODEL, "peft_type": "LORA"}
        ).encode(),
        "adapter_model.safetensors": b"weights",
        "trainer_state.json": b"{}",
    }
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    (tmp_path / "sha256-manifest.json").write_text(json.dumps({"sha256": hashes}))
    assert runner.validate_adapter(tmp_path) == hashes["adapter_model.safetensors"]
    (tmp_path / "adapter_model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        runner.validate_adapter(tmp_path)
