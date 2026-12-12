"""Run Halo with immutable adapter snapshots and a bounded pre-collection fence."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from checkpoint_recovery import (
    INTERMEDIATE_FAILURE,
    INTERMEDIATE_OUTPUT,
    committed,
    fence,
    intermediate_failure,
    release,
    snapshot_worker,
)


def intermediate_receipt(
    intermediate: Path | None, staging: Path, private: Path, limit: int
) -> dict:
    """Describe optional collection on its own; it never gates final snapshot recovery."""
    if intermediate is None:
        return {"status": "not_requested", "requested": 0, "markers": 0, "reason": None}
    markers = len(list((intermediate / "ckpt-ready").glob("[0-9]*")))
    stopped = intermediate_failure(staging)
    reason = None
    if stopped is not None:
        reason = f"intermediate checkpoint publication stopped: {stopped}"
    elif markers < min(len(committed(private)), limit):
        reason = "intermediate checkpoint publication incomplete"
    status = "incomplete" if reason else "published" if markers else "none_due"
    return {"status": status, "requested": limit, "markers": markers, "reason": reason}


def main() -> int:
    output = Path("runpod-output")
    private = Path("runpod-work/checkpoint-exports")
    staging = Path("runpod-work/checkpoint-staging")
    checkpoints = output / "checkpoints"
    raw_limit = os.environ.get("HALO_INTERMEDIATE_COLLECTIONS_MAX", "0")
    if raw_limit not in {"0", "1", "2", "3"}:
        raise SystemExit("HALO_INTERMEDIATE_COLLECTIONS_MAX must be 0, 1, 2, or 3")
    limit = int(raw_limit)
    # Literal collection root watched outside the legacy SM_BENCH_OUTPUT archive; the
    # override exists so tests can inject a path.
    intermediate = (
        Path(os.environ.get("HALO_INTERMEDIATE_OUTPUT", INTERMEDIATE_OUTPUT)) if limit else None
    )
    if sys.argv[1:] == ["--snapshot-worker"]:
        snapshot_worker(checkpoints, private, staging, intermediate, limit)
        return 0
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-seconds", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if args.max_seconds <= 0 or not command:
        parser.error("a positive training budget and command are required")

    output.mkdir(parents=True, exist_ok=True)
    if intermediate is not None:
        # A failure record left by an earlier run must not describe this one.
        (staging / INTERMEDIATE_FAILURE).unlink(missing_ok=True)
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    started = time.monotonic()
    child = subprocess.Popen(command, process_group=0)
    worker = subprocess.Popen([sys.executable, __file__, "--snapshot-worker"], process_group=0)
    while (
        child.poll() is None
        and worker.poll() is None
        and not stopping
        and time.monotonic() - started < args.max_seconds
    ):
        time.sleep(0.2)
    # On normal completion, allow the worker to finish publishing the final save,
    # but never extend the training budget. On a cutoff, only prior commits count.
    while (
        child.poll() == 0
        and worker.poll() is None
        and not stopping
        and time.monotonic() - started < args.max_seconds
    ):
        ready = {
            path.name
            for path in checkpoints.glob("checkpoint-*")
            if (path / "trainer_state.json").is_file()
        }
        done = {path.name for path in private.glob("checkpoint-*") if (path / "COMPLETE").is_file()}
        markers = list((intermediate / "ckpt-ready").glob("[0-9]*")) if intermediate else []
        stopped = intermediate is not None and intermediate_failure(staging) is not None
        if ready <= done and (not limit or stopped or len(markers) >= min(len(done), limit)):
            break
        time.sleep(0.2)
    worker_failed = worker.poll() is not None
    timed_out = child.poll() is None
    deadline_reached = timed_out and time.monotonic() - started >= args.max_seconds
    if timed_out:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    # Never expose worker output while it might still be writing. SIGKILL also
    # prevents a slow copy or cleanup from overrunning the training deadline.
    try:
        os.killpg(worker.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        worker.wait(timeout=2)
        worker_stopped = True
    except subprocess.TimeoutExpired:
        worker_stopped = False
    fenced = fence()
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            fenced = False
    fenced = fenced and worker_stopped
    reason = "rank or snapshot fence failed" if not fenced else None
    # Optional collection is reported on its own and must never withhold final
    # snapshots: only the fence (and the release itself) decides whether they are exposed.
    collection = intermediate_receipt(intermediate, staging, private, limit)
    try:
        snapshots = release(private, output / "checkpoint-exports", fenced=fenced)
    except (OSError, ValueError) as exc:
        snapshots = []
        reason = f"checkpoint release failed: {exc}"
    if not snapshots and reason is None:
        reason = "no committed checkpoint"
    (output / "checkpoint-exports").mkdir(exist_ok=True)
    receipt = {
        "status": "recovered" if snapshots and reason is None else "unavailable",
        "reason": reason,
        "recovered_step": snapshots[-1][0] if snapshots and reason is None else None,
        "training_deadline_reached": deadline_reached,
        "training_returncode": child.returncode,
        "snapshot_worker_exited_unexpectedly": worker_failed,
        "intermediate": collection,
    }
    (output / "recovery-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt), flush=True)
    if reason is not None or worker_failed:
        return 1
    if timed_out:
        return 124
    return child.returncode if child.returncode is not None and child.returncode >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
