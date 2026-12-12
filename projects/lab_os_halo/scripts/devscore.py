#!/usr/bin/env python3
"""Prepare a same-job paired development checkpoint ranking on RunPod.

All instruments, data and replays are simulated. No real hardware was used.
CSTR episodes were excluded from the audited training datasets.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
MODEL = "/tmp/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
HALO_SHA = "599994818438d6a84590a616b9e50661ef9de52b54273972ac63b4ed8f094fb4"
BUNDLE_SHA = "d65574c9130014adc681d04ba9a2812120416274f0ab9b8b4be8dc306d5d38d5"
SENSITIVE = re.compile(r"sig=|sv=20|token|secret|password", re.IGNORECASE)


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest(value):
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("expected a lowercase SHA-256")
    return value


def run(argv, env):
    with subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            if not SENSITIVE.search(line):
                print(line, end="", flush=True)
        return proc.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter-blob", required=True, help="vault/path of a slim checkpoint archive")
    parser.add_argument("--archive-sha256", required=True, type=digest)
    parser.add_argument("--checkpoint-step", required=True, type=int)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ref", required=True, help="committed 40-character labos SHA")
    parser.add_argument("--lab-os-bundle", required=True, type=Path)
    parser.add_argument("--halo-source-archive", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path, help="hardened runpod_run.py")
    parser.add_argument("--preflight", required=True, type=Path, help="current evals/runpod/preflight.py")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", args.run_id):
        parser.error("invalid run ID")
    if not re.fullmatch(r"[0-9a-f]{40}", args.ref):
        parser.error("--ref must be a full lowercase commit SHA")
    if args.checkpoint_step < 1:
        parser.error("--checkpoint-step must be positive")
    if sha(args.lab_os_bundle) != BUNDLE_SHA or sha(args.halo_source_archive) != HALO_SHA:
        raise ValueError("Lab OS bundle or Halo source archive does not match its pin")
    manifest = ROOT / "research/devscore/manifest.json"
    manifest_hash = sha(manifest)
    # The runner archives the specified commit, not the working tree. Reject a
    # local manifest which differs from that commit before spending any money.
    committed = subprocess.check_output(["git", "show", f"{args.ref}:research/devscore/manifest.json"], cwd=ROOT)
    if hashlib.sha256(committed).hexdigest() != manifest_hash:
        raise ValueError("working manifest differs from pinned commit")
    data = [
        {"path": str(args.lab_os_bundle.resolve()), "sha256": BUNDLE_SHA, "dest": "inputs/lab-os.bundle"},
        {"path": str(args.halo_source_archive.resolve()), "sha256": HALO_SHA, "dest": "inputs/halo-source.tar.gz"},
    ]
    blob_inputs = [{"blob": args.adapter_blob, "sha256": args.archive_sha256, "dest": "inputs/adapter.tar.gz"}]
    worker = ["python", "scripts/devscore_worker.py", "--manifest", "research/devscore/manifest.json", "--manifest-sha256", manifest_hash, "--lab-os-bundle", "inputs/lab-os.bundle", "--halo-source-archive", "inputs/halo-source.tar.gz", "--base-dir", MODEL, "--code-sha", args.ref, "--image-digest", IMAGE]
    assertion = "from lab_os.halo_env import HALO_AVAILABLE; assert HALO_AVAILABLE"
    canary = worker + ["--arm", "base", "--halo-check", assertion, "--episodes", "1", "--out", "eval/devscore/canary"]
    base = worker + ["--arm", "base", "--matrix", "--out", "eval/devscore/base"]
    tuned = worker + ["--arm", "tuned", "--matrix", "--out", "eval/devscore/tuned", "--adapter", "inputs/adapter.tar.gz", "--archive-sha256", args.archive_sha256, "--checkpoint-step", str(args.checkpoint_step), "--cached-base", "eval/devscore/base/devscore.json"]
    import shlex
    fetch = "import sys; from huggingface_hub import snapshot_download; snapshot_download('google/gemma-4-26B-A4B-it', revision='4d7ae4984b7db7de8f8457170b3f1a419ee76d52', token=False, local_dir=sys.argv[1], ignore_patterns=['*.bin','*.pt','*.pth','*.onnx'])"
    shell = "df -h /tmp /workspace; set -eu; python -c 'import shutil; assert shutil.disk_usage(\"/tmp\").free >= 150 * 1024**3'; export HF_HOME=/tmp/huggingface HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN= LABOS_KEEP_EPISODES=1; "
    shell += "for n in 1 2 3; do python -c " + shlex.quote(fetch) + " " + shlex.quote(MODEL) + " && break; [ $n -lt 3 ] || exit 1; done; "
    shell += shlex.join(canary) + "; " + shlex.join(base) + "; " + shlex.join(tuned)
    spec = {"kind": "eval", "labels": {"project": "labos", "purpose": "devscore", "seed": "0"}, "prefetch_seconds": 900, "run_id": args.run_id, "repo": str(ROOT), "ref": args.ref, "image": IMAGE, "custom_image_mode": True, "compute": "gpu", "gpu": "H200", "gpu_count": 1, "cloud": "secure", "boot_deadman": True, "boot_deadman_seconds": 9300, "ssh_boot_limit_seconds": 900, "prestart_allowance_seconds": 900, "timeout_seconds": 7200, "max_cost_usd": 20, "capacity_wait_seconds": 300, "disk_gb": 400, "blob_write_only": True, "data": data, "blob_inputs": blob_inputs, "command": ["python", "train/halo/image_env.py", "bash", "-c", shell], "outputs": ["eval/devscore"], "small_results": ["eval/devscore/base/devscore.json", "eval/devscore/tuned/devscore.json", "eval/devscore/tuned/devscore-paired.json"], "notes": "preliminary, public self-test subset, 20 cases, seed 0; documented seed ranges only; CSTR reported separately."}
    args.out_dir.mkdir(parents=True, exist_ok=False)
    spec_path = args.out_dir.resolve() / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.autocrlf", GIT_CONFIG_VALUE_0="false")
    status = run([sys.executable, str(args.preflight), "--spec", str(spec_path)], env)
    if status:
        return status
    command = [sys.executable, str(args.runner), "run", "--spec", str(spec_path), "--out-dir", str(args.out_dir.resolve() / "results")]
    status = run(command + ["--dry-run"], env)
    if status or args.dry_run:
        return status
    status = run(command, env)
    if status:
        return status
    result = json.loads((args.out_dir / "results/src/eval/devscore/tuned/devscore-paired.json").read_text(encoding="utf-8"))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
