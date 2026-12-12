"""Controller-side live loss feed for a Halo run on RunPod: pod -> local mirror -> Azure Blob.

Run this on the laptop next to ``runpod_run.py`` for as long as the run lives. The pod never holds
a Blob credential, so this process reads the guest's ``runpod-output/loss.csv`` (written by
``live_loss.py``) over the run's own SSH key and pinned host key, validates it, refreshes a local
mirror every poll and uploads it under the configured blob prefix as
``<prefix>/runpod/<run_id>/live/loss.csv`` once the step count has advanced by
``--upload-every-steps`` (default 50) since the last upload,
and once more when the runner reports the run ended. Each upload mints a short-lived single-blob
``cw`` user-delegation SAS with the runner's own ``blob_sas``, is read back through a separate
``r`` SAS and is recorded as ``readback: verified`` in ``live-loss-upload.json`` next to the mirror
only when the bytes match. No SAS or other credential is printed, stored or passed on a command
line. Training never waits on this process; if it stops, training and the final output collection
are unaffected.

    python train/halo/live_loss_sync.py --run-id RUN_ID --mirror PATH/loss.csv --runner PATH/runpod_run.py --blob-prefix PREFIX
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HEADER = "step,loss,lr,time"
HOST = re.compile(
    r"(?:\[(?P<bracketed>[0-9A-Za-z.:-]+)\]:(?P<port>[0-9]{1,5})"
    r"|(?P<plain>[0-9A-Za-z.:-]+))"
)
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
STEP = re.compile(r"[1-9][0-9]{0,9}")
TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z")
# Guest files stay far below this: one short row per logged step.
MAX_BYTES = 1 << 20
BLOB_VERSION = "2021-12-02"


def say(message: str) -> None:
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{now} live-loss-sync: {message}", flush=True)


def parse_loss_csv(text: str) -> list[tuple[int, float, float, str]]:
    """Strictly parse the guest file; raise ValueError on anything but complete, ordered rows."""
    if not text.endswith("\n"):
        raise ValueError("missing final newline")
    lines = text.split("\n")[:-1]
    if not lines or lines[0] != HEADER:
        raise ValueError("unexpected header")
    rows, last = [], 0
    for number, line in enumerate(lines[1:], start=2):
        fields = line.split(",")
        if len(fields) != 4 or not STEP.fullmatch(fields[0]) or not TIME.fullmatch(fields[3]):
            raise ValueError(f"line {number} is malformed")
        step = int(fields[0])
        if step < last:
            raise ValueError(f"line {number} step goes backwards")
        loss, lr = float(fields[1]), float(fields[2])
        if not math.isfinite(lr) or lr < 0:
            raise ValueError(f"line {number} learning rate is not a finite non-negative number")
        rows.append((step, loss, lr, fields[3]))
        last = step
    return rows


def pod_endpoint(known_hosts: Path) -> tuple[str, int]:
    """The single pod the runner pinned for this run, read from its own known_hosts file."""
    endpoints = set()
    for line in known_hosts.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        match = HOST.fullmatch(line.split()[0])
        if match is None:
            raise ValueError("unsupported known_hosts entry")
        host = match["bracketed"] or match["plain"]
        port = int(match["port"] or 22)
        if not 0 < port < 65536:
            raise ValueError("invalid pinned SSH port")
        endpoints.add((host, port))
    if len(endpoints) != 1:
        raise ValueError("known_hosts does not pin exactly one pod")
    return endpoints.pop()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def load_runner(path: Path):
    spec = importlib.util.spec_from_file_location("runpod_run_live_loss", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Sync:
    def __init__(self, runner, run_id: str, mirror: Path, every: int, blob_prefix: str):
        self.runner = runner
        self.run_id = run_id
        self.run_dir = runner.RUNS / run_id
        self.mirror = mirror
        self.status_path = mirror.with_name("live-loss-upload.json")
        self.blob = f"{blob_prefix.rstrip('/')}/runpod/{run_id}/live/loss.csv"
        runner.blob_name(self.blob)
        self.every = every
        self.data = b""
        self.step = 0
        self.uploaded_step = 0
        self.uploaded_sha = None

    def receipt(self) -> dict:
        try:
            value = json.loads((self.run_dir / "receipt.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    def pull(self) -> bytes | None:
        """Read the guest file over the run's SSH key; only the pinned host key is trusted."""
        try:
            host, port = pod_endpoint(self.run_dir / "known_hosts")
        except (OSError, ValueError) as error:
            say(f"waiting for the pinned pod endpoint: {type(error).__name__}")
            return None
        if not (self.run_dir / "id_ed25519").is_file():
            say("waiting for the run's SSH key")
            return None
        remote = self.runner.Remote(self.run_dir, host, port)
        strict = remote.base.index("StrictHostKeyChecking=accept-new")
        remote.base[strict] = "StrictHostKeyChecking=yes"
        command = f"head -c {MAX_BYTES + 1} -- {self.runner.REMOTE}/src/runpod-output/loss.csv"
        try:
            result = remote.run(command, timeout=60)
        except (OSError, subprocess.SubprocessError) as error:
            say(f"pull failed: {type(error).__name__}")
            return None
        if result.returncode:
            say(f"pull found no loss.csv yet (ssh exit {result.returncode})")
            return None
        return result.stdout

    def accept(self, data: bytes, source: str) -> None:
        try:
            if len(data) > MAX_BYTES:
                raise ValueError("file is larger than 1 MiB")
            rows = parse_loss_csv(data.decode("utf-8"))
        except ValueError as error:  # UnicodeDecodeError is a ValueError
            say(f"{source} rejected: {error}")
            return
        step = rows[-1][0] if rows else 0
        if step < self.step:
            say(f"{source} rejected: step {step} is behind accepted step {self.step}")
            return
        if data == self.data:
            return
        try:
            atomic_write(self.mirror, data)
        except OSError as error:
            say(f"mirror write failed: {type(error).__name__}")
            return
        self.data, self.step = data, step
        say(f"mirror at step {step} ({len(rows)} rows) from {source}")

    def upload(self, final: bool) -> None:
        sha = hashlib.sha256(self.data).hexdigest()
        if not self.step or sha == self.uploaded_sha:
            return
        if not final and self.step - self.uploaded_step < self.every:
            return
        try:
            self.put(self.data)
            if self.get() != self.data:
                raise RuntimeError("readback differs from the uploaded bytes")
        except urllib.error.HTTPError as error:
            say(f"upload failed: HTTP {error.code}")
            return
        except (urllib.error.URLError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            say(f"upload failed: {type(error).__name__}: {error}")
            return
        self.uploaded_step, self.uploaded_sha = self.step, sha
        status = {
            "schema": "live-loss-upload/1",
            "run_id": self.run_id,
            "blob": self.blob,
            "uploaded_step": self.step,
            "size": len(self.data),
            "sha256": sha,
            "final": final,
            "uploaded_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "readback": "verified",
        }
        try:
            atomic_write(self.status_path, (json.dumps(status, indent=2) + "\n").encode())
        except OSError as error:
            say(f"status write failed: {type(error).__name__}")
        say(f"uploaded step {self.step} to {self.blob}, readback verified")

    def put(self, data: bytes) -> None:
        url = self.runner.blob_sas(self.blob, "cw", 600, mint_timeout=120)
        try:
            request = urllib.request.Request(
                url,
                data=data,
                method="PUT",
                headers={
                    "x-ms-blob-type": "BlockBlob",
                    "x-ms-version": BLOB_VERSION,
                    "Content-Type": "text/csv; charset=utf-8",
                },
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 201:
                    raise RuntimeError(f"unexpected HTTP status {response.status}")
        finally:
            del url

    def get(self) -> bytes:
        url = self.runner.blob_sas(self.blob, "r", 600, mint_timeout=120)
        try:
            request = urllib.request.Request(url, headers={"x-ms-version": BLOB_VERSION})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read(MAX_BYTES + 1)
        finally:
            del url

    def finish(self) -> None:
        """Prefer the file the runner collected (complete) over the last SSH pull, then upload."""
        collected = self.run_dir / "outputs" / "src" / "runpod-output" / "loss.csv"
        if collected.is_file():
            self.accept(collected.read_bytes(), "collected outputs")
        if not self.step:
            say("no loss rows were accepted; nothing to upload")
        self.upload(final=True)

    def complete(self) -> bool:
        return bool(self.step) and self.uploaded_sha == hashlib.sha256(self.data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mirror", type=Path, required=True, help="local loss.csv to keep fresh")
    parser.add_argument("--runner", type=Path, required=True, help="path to runpod_run.py")
    parser.add_argument("--blob-prefix", required=True, help="blob prefix for live loss output")
    parser.add_argument("--poll-seconds", type=int, default=120)
    parser.add_argument("--upload-every-steps", type=int, default=50)
    parser.add_argument("--max-seconds", type=int, default=6 * 3600)
    parser.add_argument("--once", action="store_true", help="pull once, then upload as final")
    args = parser.parse_args(argv)
    if not RUN_ID.fullmatch(args.run_id):
        parser.error("invalid --run-id")
    if args.poll_seconds < 15 or args.upload_every_steps < 1:
        parser.error("--poll-seconds must be at least 15 and --upload-every-steps at least 1")
    sync = Sync(
        load_runner(args.runner),
        args.run_id,
        args.mirror,
        args.upload_every_steps,
        args.blob_prefix,
    )
    say(f"watching {args.run_id}; mirror {args.mirror}; blob {sync.blob}")
    deadline = time.monotonic() + args.max_seconds
    try:
        while True:
            ended = bool(sync.receipt().get("ended_at"))
            if not ended or args.once:
                pulled = sync.pull()
                if pulled is not None:
                    sync.accept(pulled, "ssh pull")
            if args.once or ended:
                sync.finish()
                break
            sync.upload(final=False)
            if time.monotonic() >= deadline:
                say("max-seconds reached; uploading the last accepted file")
                sync.upload(final=True)
                break
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        say("interrupted; uploading the last accepted file")
        sync.upload(final=True)
        return 130
    return 0 if sync.complete() else 1


if __name__ == "__main__":
    sys.exit(main())
