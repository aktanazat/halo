"""Deadline recovery exports only immutable, verified adapter checkpoints."""

import importlib.util
import json
import os
import re
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "checkpoint_recovery.py"
spec = importlib.util.spec_from_file_location("halo_checkpoint_recovery", MODULE_PATH)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def checkpoint(root, step):
    path = root / f"checkpoint-{step}"
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text("{}")
    (path / "adapter_model.safetensors").write_bytes(b"saved adapter")
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    return path


def private_snapshot(tmp_path, step=4):
    private = tmp_path / "private"
    recovery.publish(checkpoint(tmp_path / "raw", step), private, tmp_path / "private-staging")
    return private / f"checkpoint-{step}"


# The Run A uploader selects these literal paths, plus the runner's log.
SELECTORS = (
    "runpod-output/checkpoint-exports",
    "runpod-output/recovery-receipt.json",
    "runpod-output/run-metadata.json",
    "runpod-output/gpu-memory.csv",
)
FINAL_PATHS = ("log.txt", "rc", "deadman.log", "out", *(f"src/{name}" for name in SELECTORS))


def archive(root, relatives, destination):
    """Mirror the runner's final upload: fixed names, collected recursively, links refused."""

    def checked(path):
        mode = os.lstat(path).st_mode
        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise ValueError(f"unsafe output: {os.path.relpath(path, root)}")

    def keep(info):
        checked(root / info.name)
        return info

    with tarfile.open(destination, "w:gz") as tar:
        for relative in relatives:
            path = root / relative
            if path.is_symlink() or path.exists():
                checked(path)
                tar.add(path, arcname=relative, recursive=True, filter=keep)
    with tarfile.open(destination, "r:gz") as tar:
        return tar.getnames()


def layout(tmp_path, separate):
    """Collected output plus the intermediate staging directory, which is never archived."""
    root = tmp_path / ("ws" if separate else "job")
    staging = tmp_path / "job/src/runpod-work/checkpoint-staging/intermediate"
    return root, root / "out", staging, (("out",) if separate else FINAL_PATHS)


PUBLISH_CHILD = """
import importlib.util, os, pathlib, shutil, sys, time
module, source, output, staging, step, mode, flag = sys.argv[1:8]
spec = importlib.util.spec_from_file_location("child_recovery", module)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)
real_rename = os.rename


def stall():
    pathlib.Path(flag).write_text("stalled")
    time.sleep(600)


def copy(src, dst, **kwargs):
    data = pathlib.Path(src).read_bytes()
    if pathlib.Path(src).name == "adapter_model.safetensors":
        pathlib.Path(dst).write_bytes(data[: len(data) // 2])
        stall()
    pathlib.Path(dst).write_bytes(data)


def rename(src, dst):
    if pathlib.Path(dst).parent.name == "ckpt-ready":
        stall()
    real_rename(src, dst)


if mode == "copy":
    recovery.shutil.copyfile = copy
else:
    recovery.os.rename = rename
recovery.publish_intermediate(
    pathlib.Path(source), pathlib.Path(output), int(step), pathlib.Path(staging)
)
"""


def kill_mid_publication(tmp_path, source, output, staging, step, mode):
    """SIGKILL a publisher that stalls part-way through the copy or just before its marker."""
    flag = tmp_path / f"stalled-{mode}"
    command = [sys.executable, "-c", PUBLISH_CHILD, str(MODULE_PATH)]
    command += [str(source), str(output), str(staging), str(step), mode, str(flag)]
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as child:
        deadline = time.monotonic() + 15
        while not flag.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        stalled = flag.exists()
        child.kill()
        error = child.stderr.read().decode()
    assert stalled, f"publisher never stalled: {error}"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups and pgrep")
def test_killed_detached_rank_recovers_only_completed_export_and_log(tmp_path, monkeypatch):
    source = tmp_path / "raw"
    private = tmp_path / "runpod-work/checkpoint-exports"
    published = tmp_path / "runpod-output/checkpoint-exports"
    staging = tmp_path / "runpod-work/checkpoint-staging"
    assert recovery.publish(checkpoint(source, 10), private, staging) == 10
    partial = source / "checkpoint-20"
    partial.mkdir()
    (partial / "adapter_config.json").write_text("{}")
    script = tmp_path / "scripts/training/sft.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        "import pathlib, sys, time\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "while True:\n"
        "    (p / 'adapter_model.safetensors').write_bytes(b'partial')\n"
        "    time.sleep(0.05)\n"
    )
    rank = subprocess.Popen([sys.executable, str(script), str(partial)], start_new_session=True)
    reaper = threading.Thread(target=rank.wait, daemon=True)
    reaper.start()
    try:
        until = time.monotonic() + 5
        while not (partial / "adapter_model.safetensors").exists() and time.monotonic() < until:
            time.sleep(0.02)
        assert (partial / "adapter_model.safetensors").exists()
        monkeypatch.setattr(
            recovery, "time", SimpleNamespace(monotonic=time.monotonic, sleep=reaper.join)
        )
        assert recovery.fence(re.escape(str(script)), term_seconds=0.3, total_seconds=4)
        reaper.join(timeout=2)
        assert rank.returncode is not None and rank.returncode != 0
        with pytest.raises(ValueError, match="incomplete checkpoint"):
            recovery.publish(partial, private, staging)
        assert [step for step, _ in recovery.release(private, published, fenced=True)] == [10]
        assert [step for step, _ in recovery.committed(published)] == [10]
        log = tmp_path / "log.txt"
        log.write_text("training cut at deadline\n")
        archive = tmp_path / "outputs.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(log, arcname="log.txt")
            tar.add(published, arcname="src/runpod-output/checkpoint-exports")
        with tarfile.open(archive, "r:gz") as tar:
            names = tar.getnames()
            assert tar.extractfile("log.txt").read() == b"training cut at deadline\n"
            assert any(name.endswith("checkpoint-10/COMPLETE") for name in names)
            assert not any("checkpoint-20" in name for name in names)
            assert not any("checkpoint-staging" in name for name in names)
        assert recovery.verify(published / "checkpoint-10") == 10
    finally:
        if rank.poll() is None:
            rank.kill()
        reaper.join(timeout=2)


def test_tampering_invalidates_manifest_and_completion(tmp_path):
    published = tmp_path / "exports"
    recovery.publish(checkpoint(tmp_path / "raw", 4), published, tmp_path / "staging")
    (published / "checkpoint-4/adapter_model.safetensors").write_bytes(b"corrupt")
    assert recovery.committed(published) == []
    with pytest.raises(ValueError, match="checkpoint file invalid"):
        recovery.verify(published / "checkpoint-4")


def test_intermediate_publication_is_verified_atomic_and_immutable(tmp_path):
    source = private_snapshot(tmp_path)
    output = tmp_path / "out"
    staging = tmp_path / "intermediate-staging"
    recovery.publish_intermediate(source, output, 4, staging)
    assert recovery.verify(output / "checkpoints/4") == 4
    assert (output / "ckpt-ready/4").read_bytes() == b""
    assert list(staging.iterdir()) == []
    tree = output / "checkpoints/4"
    published = {path.name: path.read_bytes() for path in tree.iterdir()}
    with pytest.raises(ValueError, match="already exists"):
        recovery.publish_intermediate(source, output, 4, staging)
    assert {path.name: path.read_bytes() for path in tree.iterdir()} == published
    assert (output / "ckpt-ready/4").read_bytes() == b""
    (source / "adapter_model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint file invalid"):
        recovery.publish_intermediate(source, output, 5, staging)
    assert not (output / "ckpt-ready/5").exists()
    assert not (output / "checkpoints/5").exists()
    assert list(staging.iterdir()) == []


def test_failed_copy_cleans_staging_and_leaves_output_untouched(tmp_path, monkeypatch):
    source = private_snapshot(tmp_path)
    output = tmp_path / "out"
    staging = tmp_path / "intermediate-staging"
    copied = []

    def flaky(src, dst, **kwargs):
        if copied:
            raise OSError("disk full")
        copied.append(dst)
        Path(dst).write_bytes(Path(src).read_bytes())

    monkeypatch.setattr(recovery.shutil, "copyfile", flaky)
    with pytest.raises(OSError, match="disk full"):
        recovery.publish_intermediate(source, output, 4, staging)
    assert copied
    assert list(staging.iterdir()) == []
    assert not any(path.is_file() for path in output.rglob("*"))


@pytest.mark.parametrize("separate", [False, True], ids=["legacy_output", "separate_root"])
def test_sigkill_mid_copy_exposes_no_partial_bytes_to_final_archive(tmp_path, separate):
    source = private_snapshot(tmp_path)
    root, output, staging, relatives = layout(tmp_path, separate)
    kill_mid_publication(tmp_path, source, output, staging, 4, "copy")

    # The interrupted copy exists, but only in staging, outside the collected output.
    partial = list(staging.glob("checkpoint-4-*/adapter_model.safetensors"))
    assert len(partial) == 1
    assert 0 < partial[0].stat().st_size < len(b"saved adapter")
    assert sorted(path.relative_to(output).as_posix() for path in output.rglob("*")) == [
        "checkpoints",
        "ckpt-ready",
    ]
    names = archive(root, relatives, tmp_path / "final.tar.gz")
    assert sorted(name for name in names if name.startswith("out")) == [
        "out",
        "out/checkpoints",
        "out/ckpt-ready",
    ]
    assert not any("adapter_model" in name or "checkpoint-4-" in name for name in names)


@pytest.mark.parametrize("separate", [False, True], ids=["legacy_output", "separate_root"])
def test_sigkill_before_marker_keeps_verified_tree_unadvertised(tmp_path, separate):
    source = private_snapshot(tmp_path)
    root, output, staging, relatives = layout(tmp_path, separate)
    kill_mid_publication(tmp_path, source, output, staging, 4, "marker")

    published = output / "checkpoints/4"
    assert recovery.verify(published) == 4
    assert list((output / "ckpt-ready").iterdir()) == []
    # The marker's temporary file and every tree temporary live only in staging.
    assert len(list(staging.glob("ckpt-ready-4-*"))) == 1
    assert not list(staging.glob("checkpoint-4-*"))
    final = tmp_path / "final.tar.gz"
    names = archive(root, relatives, final)
    assert "out/checkpoints/4/COMPLETE" in names
    assert [name for name in names if name.startswith("out/ckpt-ready")] == ["out/ckpt-ready"]
    assert not any("ckpt-ready-4-" in name or "checkpoint-4-" in name for name in names)
    with tarfile.open(final) as tar:
        tar.extractall(tmp_path / "extracted", filter="data")
    assert recovery.verify(tmp_path / "extracted/out/checkpoints/4") == 4

    # A retry refuses to touch the published tree, which keeps its bytes and identity.
    before = {path.name: path.read_bytes() for path in published.iterdir()}
    inode = published.stat().st_ino
    with pytest.raises(ValueError, match="already exists"):
        recovery.publish_intermediate(source, output, 4, staging)
    assert {path.name: path.read_bytes() for path in published.iterdir()} == before
    assert published.stat().st_ino == inode
    assert list((output / "ckpt-ready").iterdir()) == []


def test_intermediate_staging_must_be_outside_collected_output(tmp_path):
    source = private_snapshot(tmp_path)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="outside the collected output"):
        recovery.publish_intermediate(source, output, 4, output / "checkpoints/.pending")
    assert not output.exists()


def test_intermediate_staging_must_share_a_filesystem(tmp_path, monkeypatch):
    source = private_snapshot(tmp_path)
    output = tmp_path / "out"
    staging = tmp_path / "intermediate-staging"
    monkeypatch.setattr(
        recovery, "_device", lambda path: 2 if Path(path).name == "ckpt-ready" else 1
    )
    with pytest.raises(ValueError, match="share a filesystem"):
        recovery.publish_intermediate(source, output, 4, staging)
    assert list(staging.iterdir()) == []
    assert not any(path.is_file() for path in output.rglob("*"))


@pytest.mark.parametrize("linked", ["checkpoints", "ckpt-ready", "staging"])
def test_intermediate_refuses_symlinked_directories(tmp_path, linked):
    source = private_snapshot(tmp_path)
    output = tmp_path / "out"
    output.mkdir()
    staging = tmp_path / "intermediate-staging"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link = staging if linked == "staging" else output / linked
    try:
        link.symlink_to(elsewhere, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")
    with pytest.raises(ValueError, match="symlink"):
        recovery.publish_intermediate(source, output, 4, staging)
    assert list(elsewhere.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_intermediate_worker_respects_opt_in_limit(tmp_path):
    checkpoint(tmp_path / "runpod-output/checkpoints", 10)
    checkpoint(tmp_path / "runpod-output/checkpoints", 20)
    supervisor = Path(__file__).resolve().parents[1] / "run_a_recover.py"
    env = {
        **os.environ,
        "HALO_INTERMEDIATE_COLLECTIONS_MAX": "1",
        "HALO_INTERMEDIATE_OUTPUT": str(tmp_path / "out"),
    }
    worker = subprocess.Popen(
        [sys.executable, str(supervisor), "--snapshot-worker"],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 10
        marker = tmp_path / "out/ckpt-ready/10"
        second = tmp_path / "runpod-work/checkpoint-exports/checkpoint-20/COMPLETE"
        while (not marker.exists() or not second.exists()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.read_bytes() == b""
        assert second.exists()
        assert recovery.verify(tmp_path / "out/checkpoints/10") == 10
        assert not (tmp_path / "out/ckpt-ready/20").exists()
        assert not list((tmp_path / "runpod-work/checkpoint-staging/intermediate").iterdir())
    finally:
        worker.terminate()
        worker.wait(timeout=5)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_intermediate_failure_never_stops_private_snapshots(tmp_path):
    checkpoint(tmp_path / "runpod-output/checkpoints", 10)
    checkpoint(tmp_path / "runpod-output/checkpoints", 20)
    collected = tmp_path / "out"
    (collected / "checkpoints").mkdir(parents=True)
    (collected / "checkpoints/10").write_text("sentinel")
    supervisor = Path(__file__).resolve().parents[1] / "run_a_recover.py"
    env = {
        **os.environ,
        "HALO_INTERMEDIATE_COLLECTIONS_MAX": "1",
        "HALO_INTERMEDIATE_OUTPUT": str(collected),
    }
    worker = subprocess.Popen(
        [sys.executable, str(supervisor), "--snapshot-worker"],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    try:
        private = tmp_path / "runpod-work/checkpoint-exports"
        deadline = time.monotonic() + 10
        while not (private / "checkpoint-20/COMPLETE").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert worker.poll() is None
        assert recovery.verify(private / "checkpoint-10") == 10
        assert recovery.verify(private / "checkpoint-20") == 20
        failure = tmp_path / "runpod-work/checkpoint-staging/intermediate-failure.txt"
        assert "already exists" in failure.read_text()
        assert (collected / "checkpoints/10").read_text() == "sentinel"
        assert not (collected / "checkpoints/20").exists()
        assert not list((collected / "ckpt-ready").glob("*"))
    finally:
        worker.terminate()
        worker.wait(timeout=5)


def test_failed_fence_and_invalid_snapshots_never_reach_selector(tmp_path):
    private = tmp_path / "runpod-work/checkpoint-exports"
    selected = tmp_path / "runpod-output/checkpoint-exports"
    recovery.publish(checkpoint(tmp_path / "raw", 4), private, tmp_path / "staging")
    assert recovery.release(private, selected, fenced=False) == []
    assert not selected.exists()
    assert (private / "checkpoint-4/COMPLETE").is_file()
    (private / "checkpoint-4/adapter_model.safetensors").write_bytes(b"corrupt")
    assert recovery.release(private, selected, fenced=True) == []
    assert not selected.exists()


def run_supervisor(tmp_path, monkeypatch, fenced):
    """Reach the supervisor deadline after observing real worker publication."""
    root = tmp_path / "job"
    src = root / "src"
    src.mkdir(parents=True)
    checkpoint_dir = src / "runpod-output/checkpoints/checkpoint-10"
    checkpoint_dir.mkdir(parents=True)
    trainer = (
        'cd "$1" && '
        "printf '{}' > adapter_config.json && "
        "printf 'saved adapter' > adapter_model.safetensors && "
        "printf '{\"global_step\": 10}' > trainer_state.json && exec sleep 30"
    )
    (root / "log.txt").write_text("training log\n")
    monkeypatch.chdir(src)
    monkeypatch.setitem(sys.modules, "checkpoint_recovery", recovery)
    supervisor_path = Path(__file__).resolve().parents[1] / "run_a_recover.py"
    supervisor_spec = importlib.util.spec_from_file_location("halo_supervisor", supervisor_path)
    supervisor = importlib.util.module_from_spec(supervisor_spec)
    supervisor_spec.loader.exec_module(supervisor)
    monkeypatch.setattr(supervisor, "fence", lambda: fenced)
    staging = src / "runpod-work/checkpoint-staging"
    private = src / "runpod-work/checkpoint-exports/checkpoint-10/COMPLETE"
    intermediate = os.environ.get("HALO_INTERMEDIATE_OUTPUT")
    elapsed = 0

    def reach_deadline(_interval):
        nonlocal elapsed
        limit = time.monotonic() + 10
        while time.monotonic() < limit:
            if private.is_file() and (
                intermediate is None
                or (Path(intermediate) / "ckpt-ready/10").is_file()
                or recovery.intermediate_failure(staging)
            ):
                elapsed = 3
                return
            time.sleep(0.005)
        elapsed = 3  # Let the supervisor reap its children before assertions run.

    monkeypatch.setattr(
        supervisor, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=reach_deadline)
    )
    command = ["sh", "-c", trainer, "sh", str(checkpoint_dir)]
    monkeypatch.setattr(
        sys,
        "argv",
        [str(supervisor_path), "--max-seconds", "3", "--", *command],
    )
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        result = supervisor.main()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return result, root, src


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("fenced", [True, False])
def test_supervisor_recovery_with_selected_outputs(tmp_path, monkeypatch, fenced):
    monkeypatch.setenv("HALO_INTERMEDIATE_COLLECTIONS_MAX", "0")
    monkeypatch.delenv("HALO_INTERMEDIATE_OUTPUT", raising=False)
    result, root, src = run_supervisor(tmp_path, monkeypatch, fenced)

    assert result == (124 if fenced else 1)
    output = src / "runpod-output"
    receipt = json.loads((output / "recovery-receipt.json").read_text())
    assert receipt["training_deadline_reached"] is True
    assert receipt["recovered_step"] == (10 if fenced else None)
    assert receipt["intermediate"]["status"] == "not_requested"
    exports = output / "checkpoint-exports"
    if fenced:
        assert recovery.verify(exports / "checkpoint-10") == 10
    else:
        assert exports.is_dir() and not list(exports.iterdir())
        assert recovery.verify(src / "runpod-work/checkpoint-exports/checkpoint-10") == 10

    final = tmp_path / "selected.tar.gz"
    names = archive(root, FINAL_PATHS, final)
    with tarfile.open(final, "r:gz") as tar:
        assert tar.extractfile("log.txt").read() == b"training log\n"
    assert "src/runpod-output/recovery-receipt.json" in names
    assert any(name.endswith("checkpoint-10/COMPLETE") for name in names) == fenced
    assert any(name.endswith("checkpoint-10/sha256-manifest.json") for name in names) == fenced
    assert not any("checkpoints/" in name or "checkpoint-staging" in name for name in names)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("blocked", [False, True], ids=["published", "blocked"])
def test_intermediate_status_never_withholds_a_fenced_final_snapshot(
    tmp_path, monkeypatch, blocked
):
    # The collected output is the legacy output directory, which the final upload archives
    # recursively, so nothing incomplete may ever be visible there.
    collected = tmp_path / "job/out"
    monkeypatch.setenv("HALO_INTERMEDIATE_COLLECTIONS_MAX", "1")
    monkeypatch.setenv("HALO_INTERMEDIATE_OUTPUT", str(collected))
    if blocked:
        (collected / "checkpoints").mkdir(parents=True)
        (collected / "checkpoints/10").write_text("sentinel")
    result, root, src = run_supervisor(tmp_path, monkeypatch, True)

    # Optional collection is reported on its own; the verified final snapshot survives.
    assert result == 124
    receipt = json.loads((src / "runpod-output/recovery-receipt.json").read_text())
    assert receipt["training_deadline_reached"] is True
    assert receipt["status"] == "recovered"
    assert receipt["reason"] is None
    assert receipt["recovered_step"] == 10
    assert receipt["snapshot_worker_exited_unexpectedly"] is False
    collection = receipt["intermediate"]
    assert collection["requested"] == 1
    exports = src / "runpod-output/checkpoint-exports"
    assert recovery.verify(exports / "checkpoint-10") == 10
    assert not list((src / "runpod-work/checkpoint-staging/intermediate").iterdir())

    names = archive(root, FINAL_PATHS, tmp_path / "final.tar.gz")
    assert "src/runpod-output/checkpoint-exports/checkpoint-10/COMPLETE" in names
    assert not any("pending" in name or "checkpoint-staging" in name for name in names)
    assert not any("checkpoint-10-" in name or "ckpt-ready-10-" in name for name in names)
    if blocked:
        assert collection["status"] == "incomplete"
        assert collection["markers"] == 0
        assert "already exists" in collection["reason"]
        assert (collected / "checkpoints/10").read_text() == "sentinel"
        assert not (collected / "ckpt-ready/10").exists()
        assert "out/ckpt-ready/10" not in names
    else:
        assert collection["status"] == "published"
        assert collection["markers"] == 1
        assert collection["reason"] is None
        assert recovery.verify(collected / "checkpoints/10") == 10
        assert "out/checkpoints/10/COMPLETE" in names
        assert "out/ckpt-ready/10" in names
