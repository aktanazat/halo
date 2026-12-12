"""Pinned merge provenance, archive integrity, dtype and deadline coverage."""

import hashlib
import importlib.util
import io
import json
import os
import sys
import tarfile
import types
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "halo_merge_export", Path(__file__).parents[1] / "merge_export.py"
)
merge_export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge_export)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def training_inputs(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    content = {
        "adapter_config.json": json.dumps({"base_model_name_or_path": merge_export.BASE}).encode(),
        "adapter_model.safetensors": b"training weights",
        "trainer_state.json": b"{}",
    }
    hashes = {name: sha(data) for name, data in content.items()}
    for name, data in content.items():
        (adapter / name).write_bytes(data)
    (adapter / "sha256-manifest.json").write_text(json.dumps({"sha256": hashes}))
    archive = tmp_path / "training.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in {
            **content,
            "sha256-manifest.json": json.dumps({"sha256": hashes}).encode(),
        }.items():
            member = tarfile.TarInfo("src/runpod-output/adapter/" + name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return adapter, archive, sha(archive.read_bytes()), hashes["adapter_model.safetensors"]


def call_merge(tmp_path, adapter, archive, archive_hash, adapter_hash):
    merge_export.merge(
        adapter,
        archive,
        archive_hash,
        adapter_hash,
        tmp_path / "merged",
        tmp_path / "receipt.json",
        "halo@sha256:" + "a" * 64,
        10,
        1,
        "b" * 40,
        "c" * 64,
    )


def test_pinned_script_mismatch_stops_before_merge(tmp_path, monkeypatch):
    script = tmp_path / merge_export.MERGE_PATH
    script.parent.mkdir(parents=True)
    marker = tmp_path / "executed"
    script.write_text(f"open({str(marker)!r}, 'w').write('ran')")
    monkeypatch.setenv("HALO_SOURCE_ROOT", str(tmp_path))
    monkeypatch.setattr(merge_export, "MERGE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="merge script SHA-256 mismatch"):
        call_merge(tmp_path, tmp_path / "missing", tmp_path / "missing.tar.gz", "0" * 64, "0" * 64)
    assert not marker.exists()
    assert not (tmp_path / "receipt.json").exists()


@pytest.mark.parametrize("root", [None, ""])
def test_source_root_is_required(tmp_path, monkeypatch, root):
    if root is None:
        monkeypatch.delenv("HALO_SOURCE_ROOT", raising=False)
    else:
        monkeypatch.setenv("HALO_SOURCE_ROOT", root)
    with pytest.raises(ValueError, match="HALO_SOURCE_ROOT is required"):
        call_merge(tmp_path, tmp_path / "missing", tmp_path / "missing.tar.gz", "0" * 64, "0" * 64)


def test_wrapper_pin_does_not_require_git_directory(tmp_path, monkeypatch):
    wrapper = tmp_path / merge_export.WRAPPER_PATH
    wrapper.parent.mkdir(parents=True)
    wrapper.write_bytes(b"committed wrapper bytes")
    monkeypatch.setattr(merge_export, "__file__", str(wrapper))
    expected = sha(wrapper.read_bytes())
    assert merge_export.committed_wrapper("b" * 40, expected) == ("b" * 40, expected)
    with pytest.raises(ValueError, match="differs from pinned source"):
        merge_export.committed_wrapper("b" * 40, "0" * 64)


def test_training_archive_independent_pin_and_bytes(tmp_path):
    adapter, archive, archive_hash, adapter_hash = training_inputs(tmp_path)
    assert merge_export.verify_adapter(adapter, archive, archive_hash, adapter_hash) == adapter_hash
    with pytest.raises(ValueError, match="archive SHA-256 mismatch"):
        merge_export.verify_adapter(adapter, archive, "0" * 64, adapter_hash)
    with pytest.raises(ValueError, match="independent adapter"):
        merge_export.verify_adapter(adapter, archive, archive_hash, "0" * 64)
    (adapter / "adapter_config.json").write_text("modified")
    with pytest.raises(ValueError, match="training adapter SHA-256 mismatch"):
        merge_export.verify_adapter(adapter, archive, archive_hash, adapter_hash)


@pytest.mark.skipif(os.name != "posix", reason="requires rename of an open file")
def test_training_archive_hash_and_tar_use_same_descriptor(tmp_path, monkeypatch):
    adapter, archive, archive_hash, adapter_hash = training_inputs(tmp_path)
    original_open = tarfile.open

    def swap_path(*args, **kwargs):
        archive.rename(tmp_path / "original.tar.gz")
        archive.write_bytes(b"replaced archive")
        return original_open(*args, **kwargs)

    monkeypatch.setattr(merge_export.tarfile, "open", swap_path)
    assert merge_export.verify_adapter(adapter, archive, archive_hash, adapter_hash) == adapter_hash


def recovery_inputs(tmp_path, *, step=24, manifest_step=None, state_step=None, marker=None):
    adapter = tmp_path / "recovery"
    adapter.mkdir()
    content = {
        "adapter_config.json": json.dumps({"base_model_name_or_path": merge_export.BASE}).encode(),
        "adapter_model.safetensors": b"recovered weights",
        "trainer_state.json": json.dumps(
            {"global_step": step if state_step is None else state_step}
        ).encode(),
    }
    hashes = {name: sha(data) for name, data in content.items()}
    manifest = json.dumps(
        {"step": step if manifest_step is None else manifest_step, "sha256": hashes}
    ).encode()
    content["sha256-manifest.json"] = manifest
    content["COMPLETE"] = marker if marker is not None else (sha(manifest) + "\n").encode()
    archive = tmp_path / "training.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in content.items():
            (adapter / name).write_bytes(data)
            member = tarfile.TarInfo(
                f"src/runpod-output/checkpoint-exports/checkpoint-{step}/{name}"
            )
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return adapter, archive, sha(archive.read_bytes()), hashes["adapter_model.safetensors"]


def test_recovery_leaf_requires_matching_archive_manifest_and_step(tmp_path):
    args = recovery_inputs(tmp_path)
    assert merge_export.verify_adapter(*args, checkpoint_step=24) == args[3]
    with pytest.raises(ValueError, match="training receipt and independent adapter"):
        merge_export.verify_adapter(args[0], args[1], args[2], "0" * 64, checkpoint_step=24)
    with pytest.raises(ValueError, match="missing or unexpected"):
        merge_export.verify_adapter(*args, checkpoint_step=25)


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"manifest_step": 25}, "manifest step mismatch"),
        ({"state_step": 25}, "trainer step mismatch"),
        ({"marker": b"0" * 64 + b"\n"}, "completion marker mismatch"),
    ],
)
def test_recovery_leaf_rejects_inconsistent_evidence(tmp_path, overrides, error):
    args = recovery_inputs(tmp_path, **overrides)
    with pytest.raises(ValueError, match=error):
        merge_export.verify_adapter(*args, checkpoint_step=24)


def test_recovery_leaf_rejects_modified_extracted_manifest_and_marker(tmp_path):
    args = recovery_inputs(tmp_path)
    (args[0] / "COMPLETE").write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="completion marker differs"):
        merge_export.verify_adapter(*args, checkpoint_step=24)


def test_receipt_contains_exact_sorted_tree_and_verified_provenance(tmp_path, monkeypatch):
    adapter, archive, archive_hash, adapter_hash = training_inputs(tmp_path)
    source = tmp_path / "source"
    script = source / merge_export.MERGE_PATH
    script.parent.mkdir(parents=True)
    script.write_bytes(b"pinned script")
    monkeypatch.setenv("HALO_SOURCE_ROOT", str(source))
    monkeypatch.setattr(merge_export, "MERGE_SHA256", sha(script.read_bytes()))
    monkeypatch.setattr(merge_export, "committed_wrapper", lambda *_args: ("b" * 40, "c" * 64))
    monkeypatch.setattr(merge_export.importlib.metadata, "version", lambda _: "1.2.3")
    monkeypatch.setattr(merge_export, "verify_bf16", lambda output: None)
    commands = []

    def fake_merge(command, timeout, kill_after):
        commands.append((command, timeout, kill_after))
        output = Path(command[command.index("--output_dir") + 1])
        output.mkdir()
        (output / "z.json").write_bytes(b"z")
        (output / "a.safetensors").write_bytes(b"a")

    monkeypatch.setattr(merge_export, "run_merge", fake_merge)
    call_merge(tmp_path, adapter, archive, archive_hash, adapter_hash)
    receipt = json.loads((tmp_path / "receipt.json").read_text())

    expected = [
        {"path": "a.safetensors", "size": 1, "file_sha256": sha(b"a")},
        {"path": "z.json", "size": 1, "file_sha256": sha(b"z")},
    ]
    tree_hash = sha(
        "".join(f"{item['file_sha256']}  {item['path']}\n" for item in expected).encode()
    )
    assert receipt == {
        "schema": "merge_receipt.v1",
        "files": expected,
        "merged_tree_sha256": tree_hash,
        "output_manifest_sha256": tree_hash,
        "base_model": merge_export.BASE,
        "base_revision": merge_export.REVISION,
        "adapter_sha256": adapter_hash,
        "labos_commit": "b" * 40,
        "wrapper_path": merge_export.WRAPPER_PATH,
        "wrapper_sha256": "c" * 64,
        "halo_commit": "14a6ce3199ce22005bd683e8f60c67391637b4bc",
        "merge_script_path": merge_export.MERGE_PATH,
        "merge_code_sha256": sha(script.read_bytes()),
        "image": "halo@sha256:" + "a" * 64,
        "torch_version": "1.2.3",
        "transformers_version": "1.2.3",
        "peft_version": "1.2.3",
        "dtype": "bf16",
    }
    command, timeout, kill_after = commands[0]
    assert command[1] == str(script)
    assert command[command.index("--base_revision") + 1] == merge_export.REVISION
    assert command[command.index("--dtype") + 1] == "bfloat16"
    assert "--streaming" in command
    assert (timeout, kill_after) == (10, 1)


def test_tree_manifest_refuses_nested_files_and_symlinks(tmp_path):
    (tmp_path / "nested").mkdir()
    with pytest.raises(ValueError, match="invalid merged output entry"):
        merge_export.tree_manifest(tmp_path)


@pytest.mark.parametrize(
    "dtype,accepted", [("BF16", True), ("F32", False), ("F16", False), ("F8_E4M3", False)]
)
def test_streaming_dtype_is_verified(tmp_path, monkeypatch, dtype, accepted):
    (tmp_path / "model.safetensors").write_bytes(b"fake")

    class FakeSafeOpen:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def keys(self):
            return ["weight", "index"]

        def get_slice(self, name):
            return types.SimpleNamespace(get_dtype=lambda: dtype if name == "weight" else "I64")

    monkeypatch.setitem(
        sys.modules, "safetensors", types.SimpleNamespace(safe_open=lambda *a, **k: FakeSafeOpen())
    )
    if accepted:
        merge_export.verify_bf16(tmp_path)
    else:
        with pytest.raises(ValueError, match="not bf16"):
            merge_export.verify_bf16(tmp_path)


@pytest.mark.skipif(os.name != "posix", reason="process-group enforcement requires POSIX")
def test_timeout_kills_process_group_without_new_session(tmp_path):
    info = tmp_path / "process.json"
    # Deliver the real GNU timeout alarm after the child has installed its TERM handler.
    code = (
        "import json, os, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pid, group, session = os.getpid(), os.getpgrp(), os.getsid(0)\n"
        f"with open({str(info)!r}, 'w') as stream:\n"
        "    json.dump([pid, group, session], stream)\n"
        "if os.getppid() == group:\n"
        "    os.kill(group, signal.SIGALRM)\n"
        "time.sleep(30)\n"
    )
    with pytest.raises(TimeoutError, match="deadline"):
        merge_export.run_merge([sys.executable, "-c", code], 2, 0.03)
    pid, group, session = json.loads(info.read_text())
    assert pid != group
    assert session == os.getsid(0)
    with pytest.raises(ProcessLookupError):
        os.killpg(group, 0)
