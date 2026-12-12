"""Run the non-Manual2Driver frozen paired suites on one bounded RunPod pod."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import site
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = Path("D:/dev/tools/runpod/runpod_run.py")
UPSTREAM = "d5855c499ed4e601e1377a991d942e25f4689545"
SUITES = ("hplc", "ppms", "potentiostat", "cstr", "screencheck")


def load_runner():
    spec = importlib.util.spec_from_file_location("runpod_runner", RUNNER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("RunPod runner unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lifetime_seconds(max_usd, hourly):
    if not math.isfinite(max_usd) or not math.isfinite(hourly) or min(max_usd, hourly) <= 0:
        raise ValueError("budget and hourly rate must be positive and finite")
    raw_seconds = max_usd * 3600 / hourly
    seconds = math.floor(raw_seconds - max(600, 0.10 * raw_seconds))
    if seconds < 60:
        raise ValueError("budget does not cover the safety margin")
    return seconds


def plan(args, runner):
    catalog = runner.gpu_catalog(True, args.gpu_count)
    price = runner.price_plan(
        {
            "cloud": "secure",
            "compute": "gpu",
            "gpu": args.gpu,
            "gpu_count": args.gpu_count,
            "disk_gb": args.disk_gb,
            "timeout_seconds": 60,
        },
        catalog,
    )
    hourly = price["hourly_upper_usd"]
    lifetime = lifetime_seconds(args.max_usd, hourly)
    safety = max(600, 0.10 * args.max_usd * 3600 / hourly)
    return {
        "gpu": args.gpu,
        "gpu_count": args.gpu_count,
        "cloud": "secure",
        "hourly_usd": hourly,
        "lifetime_seconds": lifetime,
        "safety_seconds": safety,
        "projected_usd": (lifetime + safety) * hourly / 3600,
        "suites": SUITES,
        "manifest": args.manifest,
        "manifest_sha256": args.manifest_sha256,
        "output_blob": f"vault/runpod/{args.run_id}/outputs.tar.gz",
        "warning": "Estimated only; deadmen and watchdog do not guarantee provider billing.",
    }


def _cuda_library_path(env):
    directories = [
        str(path)
        for root in site.getsitepackages()
        for path in sorted((Path(root) / "nvidia").glob("*/lib"))
        if path.is_dir()
    ]
    if env.get("LD_LIBRARY_PATH"):
        directories.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(directories)


def _wait_ready(servers, urls, timeout):
    deadline = time.monotonic() + timeout
    for process, (arm, url) in zip(servers, urls, strict=True):
        while True:
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"{arm} server failed to start")
            try:
                with urllib.request.urlopen(url, timeout=2) as response:
                    if arm in {item["id"] for item in json.load(response)["data"]}:
                        break
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(2)


def guest(args):
    def extract(archive, dest):
        dest.mkdir()
        with tarfile.open(archive, "r:gz") as tar:
            for item in tar:
                if not (item.isfile() or item.isdir()):
                    raise ValueError("archive has a link or special file")
            tar.extractall(dest, filter="data")

    def child(root, relative):
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_dir():
            raise ValueError("invalid checkpoint subdirectory")
        return path

    manifest = (ROOT / args.manifest).resolve()
    if (
        not manifest.is_relative_to(ROOT)
        or hashlib.sha256(manifest.read_bytes()).hexdigest() != args.manifest_sha256
    ):
        raise ValueError("Manifest path or digest mismatch")
    work = Path(tempfile.mkdtemp(prefix="pair-"))
    servers = []
    try:
        extract(Path("inputs/tuned.tar.gz"), work / "tuned")
        tuned = child(work / "tuned", args.tuned_subdir)
        subprocess.run(
            ["git", "clone", "--no-checkout", "inputs/lab-os.bundle", str(work / "lab-os")],
            check=True,
        )
        checkout = work / "lab-os"
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", UPSTREAM], check=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--break-system-packages",
                "vllm==0.25.0",
                "transformers==5.8.1",
                "numpy>=2.0",
                "scipy>=1.14",
                "pydantic>=2.9",
                "pillow>=10.0",
                "jsonschema",
            ],
            check=True,
        )
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        sys.path.insert(0, str(ROOT / "train/sft/runpod"))
        from native_train import verified_snapshot

        base, _ = verified_snapshot(work / "base")
        # Keep trained weight shards and their index; copy only serving metadata.
        for item in base.iterdir():
            if item.is_file() and (
                item.name in {"config.json", "generation_config.json"}
                or item.name.startswith(
                    ("tokenizer", "processor", "preprocessor", "special_tokens", "chat_template")
                )
            ):
                shutil.copy2(item, tuned / item.name)
        count = args.gpu_count // 2
        readiness_deadline = time.monotonic() + args.startup_seconds
        for index, (arm, model) in enumerate((("base", base), ("tuned", tuned))):
            env = os.environ.copy()
            _cuda_library_path(env)
            env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
            env["CUDA_VISIBLE_DEVICES"] = ",".join(
                str(i) for i in range(index * count, (index + 1) * count)
            )
            command = [
                "vllm",
                "serve",
                str(model),
                "--served-model-name",
                arm,
                "--host",
                "127.0.0.1",
                "--port",
                str(8000 + index),
                "--dtype",
                "bfloat16",
                "--max-model-len",
                "65536",
                "--tensor-parallel-size",
                str(count),
                "--gpu-memory-utilization",
                "0.92",
                "--max-num-seqs",
                "32",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "gemma4",
                "--reasoning-parser",
                "gemma4",
                "--generation-config",
                "vllm",
                "--override-generation-config",
                '{"top_p":1.0}',
                "--enforce-eager",
                "--limit-mm-per-prompt",
                '{"image":60,"video":0,"audio":0}',
                "--skip-mm-profiling",
                "--uvicorn-log-level",
                "warning",
            ]
            servers.append(subprocess.Popen(command, env=env))
        _wait_ready(
            servers,
            [
                (arm, f"http://127.0.0.1:{8000 + index}/v1/models")
                for index, arm in enumerate(("base", "tuned"))
            ],
            max(0, readiness_deadline - time.monotonic()),
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{checkout}:{checkout / 'src'}:{ROOT / 'evals/modal'}"
        subprocess.run(
            [
                sys.executable,
                "research/holdout/paired_eval.py",
                "--manifest",
                args.manifest,
                "--manifest-sha256",
                args.manifest_sha256,
                "--base",
                "http://127.0.0.1:8000/v1,base",
                "--tuned",
                "http://127.0.0.1:8001/v1,tuned",
                "--seeds",
                "0",
                "1",
                "2",
                "--suites",
                *SUITES,
                "--endpoint-top-p-pinned",
                "--screencheck-native-tools",
                "--workers-per-arm",
                "16",
                "--resume",
                "--out",
                "eval",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [sys.executable, "research/holdout/report.py", "eval", "--out", "eval/report"],
            env=env,
            check=True,
        )
    finally:
        for process in servers:
            process.terminate()
        for process in servers:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        shutil.rmtree(work)


def main(argv=None, runner=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--guest", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--gpu", required=True)
    p.add_argument("--gpu-count", type=int, required=True)
    p.add_argument("--max-usd", type=float, default=12.0)
    p.add_argument("--disk-gb", type=int, default=200)
    p.add_argument("--run-id", required=True)
    p.add_argument("--ref", required=True, help="Committed LabOS revision containing this script")
    p.add_argument("--tuned-blob", required=True, help="Merged checkpoint archive Blob name")
    p.add_argument("--tuned-sha256", required=True)
    p.add_argument("--tuned-subdir", required=True)
    p.add_argument("--lab-os-bundle", required=True)
    p.add_argument("--lab-os-sha256", required=True)
    p.add_argument("--startup-seconds", type=int, default=1200)
    p.add_argument("--manifest", default="research/holdout/final_holdout.json")
    p.add_argument(
        "--manifest-sha256",
        default="0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d",
    )
    args = p.parse_args(argv)
    if args.gpu_count < 2 or args.gpu_count > 8 or args.gpu_count % 2:
        p.error("gpu-count must be an even number from 2 to 8")
    if args.startup_seconds <= 0:
        p.error("startup-seconds must be positive")
    if args.guest:
        guest(args)
        return 0
    runner = runner or load_runner()
    result = plan(args, runner)
    print(json.dumps(result, indent=2))
    if args.dry_run:
        return 0
    command = ["python3", "evals/runpod/serve_pair.py", "--guest", *sys.argv[1:]]
    spec = {
        "run_id": args.run_id,
        "repo": str(ROOT),
        "ref": args.ref,
        "cloud": "secure",
        "gpu": args.gpu,
        "gpu_count": args.gpu_count,
        "disk_gb": args.disk_gb,
        "timeout_seconds": result["lifetime_seconds"],
        "max_cost_usd": args.max_usd,
        "boot_deadman": True,
        "command": command,
        "outputs": ["eval"],
        "blob_inputs": [
            {"blob": args.tuned_blob, "sha256": args.tuned_sha256, "dest": "inputs/tuned.tar.gz"},
        ],
        "data": [
            {
                "path": args.lab_os_bundle,
                "sha256": args.lab_os_sha256,
                "dest": "inputs/lab-os.bundle",
            }
        ],
    }
    with tempfile.TemporaryDirectory(prefix="runpod-spec-") as tmp:
        path = Path(tmp) / "spec.json"
        path.write_text(json.dumps(spec), encoding="utf-8")
        return subprocess.call([sys.executable, str(RUNNER_PATH), "run", "--spec", str(path)])


if __name__ == "__main__":
    raise SystemExit(main())
