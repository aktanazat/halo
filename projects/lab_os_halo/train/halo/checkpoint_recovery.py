"""Publish immutable, verified adapter snapshots outside the trainer's rotation tree."""

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")
PATTERN = r"[s]cripts/training/sft[.]py|[t]orchrun"
INTERMEDIATE_OUTPUT = "/workspace/out"
INTERMEDIATE_FAILURE = "intermediate-failure.txt"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(directory: Path) -> int:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("invalid checkpoint directory")
    manifest_bytes = (directory / "sha256-manifest.json").read_bytes()
    if (directory / "COMPLETE").read_text().strip() != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError("checkpoint completion marker mismatch")
    manifest = json.loads(manifest_bytes)
    hashes = manifest["sha256"]
    if set(hashes) != set(FILES):
        raise ValueError("checkpoint manifest file set mismatch")
    for name in FILES:
        path = directory / name
        if path.is_symlink() or not path.is_file() or file_hash(path) != hashes[name]:
            raise ValueError(f"checkpoint file invalid: {name}")
    step = manifest["step"]
    if type(step) is not int or step < 1:
        raise ValueError("invalid checkpoint step")
    if json.loads((directory / "trainer_state.json").read_text())["global_step"] != step:
        raise ValueError("checkpoint trainer step mismatch")
    return step


def publish(source: Path, published: Path, staging: Path) -> int:
    match = re.fullmatch(r"checkpoint-(\d+)", source.name)
    if not match or source.is_symlink() or not source.is_dir():
        raise ValueError("invalid source checkpoint")
    step = int(match.group(1))
    target = published / source.name
    if target.exists():
        if verify(target) != step:
            raise ValueError("published checkpoint step mismatch")
        return step
    marker = source / "trainer_state.json"
    if marker.is_symlink() or not marker.is_file():
        raise ValueError("incomplete checkpoint: trainer_state.json")
    marker_before = marker.stat()
    marker_bytes = marker.read_bytes()
    if json.loads(marker_bytes).get("global_step") != step:
        raise ValueError("checkpoint trainer step mismatch")
    published.mkdir(parents=True, exist_ok=True)
    staging.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f"checkpoint-{step}-", dir=staging))
    try:
        hashes = {}
        for name in FILES:
            src = source / name
            if src.is_symlink() or not src.is_file():
                raise ValueError(f"incomplete checkpoint: {name}")
            before = src.stat()
            with src.open("rb") as reader, (temporary / name).open("xb") as writer:
                digest = hashlib.sha256()
                for block in iter(lambda: reader.read(1024 * 1024), b""):
                    writer.write(block)
                    digest.update(block)
                writer.flush()
                os.fsync(writer.fileno())
            after = src.stat()
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            ):
                raise ValueError(f"checkpoint changed during copy: {name}")
            hashes[name] = digest.hexdigest()
        marker_after = marker.stat()
        if (
            marker.is_symlink()
            or (
                marker_before.st_dev,
                marker_before.st_ino,
                marker_before.st_size,
                marker_before.st_mtime_ns,
            )
            != (
                marker_after.st_dev,
                marker_after.st_ino,
                marker_after.st_size,
                marker_after.st_mtime_ns,
            )
            or marker.read_bytes() != marker_bytes
        ):
            raise ValueError("checkpoint completion marker changed during copy")
        if hashes["trainer_state.json"] != hashlib.sha256(marker_bytes).hexdigest():
            raise ValueError("checkpoint completion marker copy mismatch")
        state = json.loads((temporary / "trainer_state.json").read_text())
        if state.get("global_step") != step:
            raise ValueError("checkpoint trainer step mismatch")
        data = (
            json.dumps({"step": step, "sha256": hashes}, sort_keys=True, indent=2).encode() + b"\n"
        )
        (temporary / "sha256-manifest.json").write_bytes(data)
        (temporary / "COMPLETE").write_text(hashlib.sha256(data).hexdigest() + "\n")
        verify(temporary)
        os.rename(temporary, target)
        return step
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def committed(published: Path) -> list[tuple[int, Path]]:
    results = []
    if not published.exists():
        return results
    for directory in published.iterdir():
        if not re.fullmatch(r"checkpoint-\d+", directory.name):
            continue
        try:
            step = verify(directory)
            if directory.name == f"checkpoint-{step}":
                results.append((step, directory))
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return sorted(results)


def release(private: Path, output: Path, *, fenced: bool) -> list[tuple[int, Path]]:
    """Expose only verified, immutable snapshots after all writers have stopped."""
    if not fenced:
        return []
    snapshots = committed(private)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise ValueError(f"checkpoint output already exists: {output}")
    if not snapshots:
        return []
    temporary = Path(tempfile.mkdtemp(prefix=".checkpoint-release-", dir=output.parent))
    moved = []
    try:
        for step, source in snapshots:
            destination = temporary / source.name
            os.rename(source, destination)
            moved.append((step, source, destination))
        os.rename(temporary, output)
    except BaseException:
        for _, source, destination in reversed(moved):
            os.rename(destination, source)
        raise
    finally:
        if temporary.exists():
            temporary.rmdir()
    return [(step, output / source.name) for step, source, _ in moved]


def intermediate_staging(staging: Path) -> Path:
    """Holds every in-progress intermediate byte; never under the collected output."""
    return staging / "intermediate"


def intermediate_failure(staging: Path) -> str | None:
    """Why the worker stopped intermediate publication, or None while it has not."""
    try:
        return (staging / INTERMEDIATE_FAILURE).read_text().strip() or "unspecified failure"
    except FileNotFoundError:
        return None


def _device(path: Path) -> int:
    return os.stat(path).st_dev


def _real_directory(path: Path) -> Path:
    """Create ``path`` if needed and refuse a symlink, which could redirect a rename."""
    if path.is_symlink():
        raise ValueError(f"intermediate directory must not be a symlink: {path.name}")
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"intermediate path is not a real directory: {path.name}")
    return path


def prepare_intermediate(output: Path, staging: Path) -> tuple[Path, Path, Path]:
    """Return (trees, markers, staging) after proving renames between them are atomic.

    ``staging`` must be a real directory outside ``output`` on the same filesystem as
    both publication directories; otherwise a rename would copy or fail part-way.
    """
    if staging.resolve().is_relative_to(output.resolve()):
        raise ValueError("intermediate staging must be outside the collected output")
    staging = _real_directory(staging)
    destination = _real_directory(output / "checkpoints")
    ready = _real_directory(output / "ckpt-ready")
    device = _device(staging)
    if _device(destination) != device or _device(ready) != device:
        raise ValueError("intermediate staging must share a filesystem with the collected output")
    return destination, ready, staging


def _refuse_existing(*published: Path) -> None:
    if any(os.path.lexists(path) for path in published):
        raise ValueError("intermediate checkpoint already exists")


def publish_intermediate(source: Path, output: Path, step: int, staging: Path) -> None:
    """Expose a verified snapshot under ``output`` and then its empty ready marker.

    A consumer may archive ``output`` recursively and cannot tell a half-copied tree from
    a whole one, so every in-progress byte, including the marker's temporary file, lives
    in ``staging``. Each ``os.rename`` into ``output`` is then an atomic same-filesystem
    rename, and a SIGKILL at any point leaves only whole verified trees there. A tree
    without its marker is complete but unadvertised. A published tree or marker is never
    replaced, repaired or removed.
    """
    if not 1 <= step <= 999999999 or verify(source) != step:
        raise ValueError("invalid intermediate checkpoint step")
    destination, ready, staging = prepare_intermediate(output, staging)
    target = destination / str(step)
    marker = ready / str(step)
    _refuse_existing(target, marker)
    temporary = marker_tmp = None
    try:
        temporary = Path(tempfile.mkdtemp(prefix=f"checkpoint-{step}-", dir=staging))
        fd, marker_path = tempfile.mkstemp(prefix=f"ckpt-ready-{step}-", dir=staging)
        marker_tmp = Path(marker_path)
        os.close(fd)
        for name in (*FILES, "sha256-manifest.json", "COMPLETE"):
            path = source / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"invalid intermediate checkpoint file: {name}")
            shutil.copyfile(path, temporary / name)
        if verify(temporary) != step:
            raise ValueError("intermediate checkpoint verification failed")
        _refuse_existing(target, marker)
        os.rename(temporary, target)
        os.rename(marker_tmp, marker)
    finally:
        if temporary is not None and temporary.exists():
            shutil.rmtree(temporary)
        if marker_tmp is not None:
            marker_tmp.unlink(missing_ok=True)


def snapshot_worker(
    checkpoints: Path,
    private: Path,
    staging: Path,
    intermediate: Path | None = None,
    limit: int = 0,
) -> None:
    """Continuously publish behind the output boundary; parent controls the deadline."""
    seen = set()
    published_count = 0
    collecting = intermediate is not None
    while True:
        for path in sorted(checkpoints.glob("checkpoint-*")):
            if path.name in seen:
                continue
            try:
                step = publish(path, private, staging)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if collecting and published_count < limit:
                try:
                    publish_intermediate(
                        private / path.name, intermediate, step, intermediate_staging(staging)
                    )
                except Exception as exc:  # noqa: BLE001 - optional side channel, see below
                    # Any failure here, including an unforeseen exception type, must leave
                    # the worker alive: final recovery depends on the private snapshots it
                    # keeps writing. Record why, and make no further attempts.
                    collecting = False
                    reason = f"step {step}: {type(exc).__name__}: {exc}"
                    print(f"Intermediate checkpoint publication stopped: {reason}", flush=True)
                    try:
                        staging.mkdir(parents=True, exist_ok=True)
                        (staging / INTERMEDIATE_FAILURE).write_text(reason + "\n")
                    except OSError:
                        pass
                else:
                    published_count += 1
            seen.add(path.name)
            print(f"Published private immutable adapter checkpoint at step {step}", flush=True)
        time.sleep(0.5)


def fence(pattern: str = PATTERN, term_seconds: float = 20, total_seconds: float = 30) -> bool:
    """Fence matching rank writers, including ranks that started a new session."""
    start = time.monotonic()
    while True:
        try:
            result = subprocess.run(
                ["pgrep", "-f", pattern], capture_output=True, text=True, check=False, timeout=2
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        if result.returncode not in (0, 1):
            return False
        pids = {int(pid) for pid in result.stdout.split()} - {os.getpid(), os.getppid()}
        if not pids:
            return True
        elapsed = time.monotonic() - start
        if elapsed >= total_seconds:
            return False
        sig = signal.SIGTERM if elapsed < term_seconds else signal.SIGKILL
        for pid in pids:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
            except PermissionError:
                return False
        time.sleep(0.1)
