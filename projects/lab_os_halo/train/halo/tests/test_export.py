"""Adapter output must be complete, hashed and published without replacement."""

import hashlib
import importlib.util
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "halo_publish_adapter", Path(__file__).parents[1] / "publish_adapter.py"
)
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)
smoke_spec = importlib.util.spec_from_file_location(
    "halo_smoke_export", Path(__file__).parents[1] / "smoke_export.py"
)
smoke_export = importlib.util.module_from_spec(smoke_spec)
smoke_spec.loader.exec_module(smoke_export)
verify_spec = importlib.util.spec_from_file_location(
    "halo_verify_roundtrip", Path(__file__).parents[1] / "verify_roundtrip.py"
)
verifier = importlib.util.module_from_spec(verify_spec)
verify_spec.loader.exec_module(verifier)


def test_adapter_manifest_and_no_overwrite(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
        (checkpoint / name).write_bytes(name.encode())
    output = tmp_path / "adapter"
    publisher.publish(checkpoint, output)
    manifest = json.loads((output / "sha256-manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        publisher.publish(checkpoint, output)
    assert (output / "adapter_model.safetensors").read_bytes() == b"adapter_model.safetensors"

def test_published_adapter_is_accepted_by_eval_trained(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": "google/gemma-4-26B-A4B-it",
        "peft_type": "LORA",
    }))
    (checkpoint / "adapter_model.safetensors").write_bytes(b"weights")
    (checkpoint / "trainer_state.json").write_text("{}")
    output = tmp_path / "adapter"
    publisher.publish(checkpoint, output)
    evaluator_spec = importlib.util.spec_from_file_location(
        "eval_trained", Path(__file__).parents[3] / "scripts" / "eval_trained.py"
    )
    evaluator = importlib.util.module_from_spec(evaluator_spec)
    evaluator_spec.loader.exec_module(evaluator)
    assert evaluator.validate_adapter(output) == hashlib.sha256(b"weights").hexdigest()
    (output / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        evaluator.validate_adapter(output)


def test_interruption_before_link_leaves_no_final(tmp_path, monkeypatch):
    source, destination = tmp_path / "source", tmp_path / "adapter_model.safetensors"
    source.write_bytes(b"weights")

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted before publish")

    monkeypatch.setattr(publisher.os, "link", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        publisher.publish_bytes(source, destination)
    assert not destination.exists()


def test_tree_hash_is_deterministic_and_detects_changes(tmp_path):
    trees = [tmp_path / "a", tmp_path / "b"]
    for tree in trees:
        tree.mkdir()
        (tree / "weights").write_bytes(b"identical")
        (tree / "config.json").write_text("{}")
    assert smoke_export.tree_hash(trees[0]) == smoke_export.tree_hash(trees[1])
    (trees[1] / "weights").write_bytes(b"changed")
    assert smoke_export.tree_hash(trees[0]) != smoke_export.tree_hash(trees[1])


def test_roundtrip_verifies_archive_and_adapter_bytes(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
        (checkpoint / name).write_bytes(name.encode())
    output = tmp_path / "adapter"
    publisher.publish(checkpoint, output)
    archive = tmp_path / "outputs.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(output, arcname="src/runpod-output/adapter")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert verifier.verify(archive, digest)["archive_sha256"] == digest
    with pytest.raises(ValueError, match="archive SHA-256 mismatch"):
        verifier.verify(archive, "0" * 64)


def test_merge_probe_cleanup_failure_is_nonfatal(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HALO_SOURCE_ROOT", str(tmp_path / "halo-src"))
    (tmp_path / "runpod-output/merge-probe").mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "smoke_export", smoke_export)
    probe_spec = importlib.util.spec_from_file_location(
        "halo_expert_merge_probe", Path(__file__).parents[1] / "expert_merge_probe.py"
    )
    probe = importlib.util.module_from_spec(probe_spec)
    probe_spec.loader.exec_module(probe)

    temporary_root = tmp_path / "container-tmp"
    temporary_root.mkdir()

    def successful_command(*args, **kwargs):
        (temporary_root / "merged").mkdir(exist_ok=True)

    def fail_cleanup(*args, **kwargs):
        raise OSError("cleanup blocked")

    monkeypatch.setattr(probe.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * 1024**3))
    monkeypatch.setattr(probe.tempfile, "mkdtemp", lambda **_: str(temporary_root))
    monkeypatch.setattr(probe.subprocess, "run", successful_command)
    monkeypatch.setattr(probe, "tree_hash", lambda *args, **kwargs: ("a" * 64, {}))
    monkeypatch.setattr(probe.shutil, "rmtree", fail_cleanup)
    monkeypatch.setattr(sys, "argv", ["expert_merge_probe.py", "--max-seconds", "60"])
    probe.main()
    receipt = json.loads((tmp_path / "runpod-output/merge-probe/receipt.json").read_text())
    assert receipt["status"] == "failed"
    assert "cleanup blocked" in receipt["cleanup_error"]
    assert json.loads(capsys.readouterr().out)["status"] == "failed"


def test_insufficient_tmp_space_skips_merge(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runpod-output/merge-probe").mkdir(parents=True)
    monkeypatch.setitem(sys.modules, "smoke_export", smoke_export)
    probe_spec = importlib.util.spec_from_file_location(
        "halo_expert_merge_probe_space", Path(__file__).parents[1] / "expert_merge_probe.py"
    )
    probe = importlib.util.module_from_spec(probe_spec)
    probe_spec.loader.exec_module(probe)
    monkeypatch.setattr(probe.shutil, "disk_usage", lambda _: SimpleNamespace(free=1))
    monkeypatch.setattr(sys, "argv", ["expert_merge_probe.py", "--max-seconds", "60"])
    probe.main()
    receipt = json.loads((tmp_path / "runpod-output/merge-probe/receipt.json").read_text())
    assert receipt["status"] == "skipped"
    assert "require 60 GiB" in receipt["reason"]
    assert json.loads(capsys.readouterr().out)["status"] == "skipped"
