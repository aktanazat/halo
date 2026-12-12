"""Serve a pinned Gemma 4 checkpoint (base, merged or LoRA adapter) and score it with one command.

One invocation serves the base model and/or the tuned model, each behind a local OpenAI-compatible vLLM
server, runs the harness against it, and tears the server down::

    python -m evals.serve_eval --arm both --adapter-repo ORG/NAME --adapter-revision <40-hex> --seeds 0 1 2 \
        --out /tmp/lab_os_eval

Every model input is pinned to a full 40-character commit; moving refs such as ``main`` are refused.
The tuned model is always served as MERGED weights. An adapter is merged first with Halo's
``scripts/after_training/merge_peft_adapters.py`` (streaming, pinned base revision), because vLLM cannot serve
expert LoRA with ``--enable-lora``. ``--merged-model`` skips the merge for a published merged checkpoint.

The exit status is nonzero when a server does not become ready, a merge fails, any episode errors or no
episode is graded. ``--dry-run`` prints the resolved plan and runs nothing.

CPU check without a GPU: ``tests/test_serve_eval.py`` drives the full path with a stub server and stub merge.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

BASE_MODEL = "google/gemma-4-26B-A4B-it"
BASE_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MERGE_SCRIPT = "scripts/after_training/merge_peft_adapters.py"
MERGE_SCRIPT_SHA256 = "12d02f984a12645bae049f7ee38713fe173239386600d5c5631afed631c868ba"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "sha256-manifest.json")
PEFT_TYPES = {"LORA", "LORA_WITH_EP_EXPERT_LORA"}
METADATA_PREFIXES = ("tokenizer", "processor", "preprocessor", "special_tokens", "chat_template")
METADATA_FILES = ("config.json", "generation_config.json")
SERVED_NAMES = {"base": "lab-os-base", "tuned": "lab-os-tuned"}
API_KEY_ENV = "LAB_OS_EVAL_API_KEY"  # deliberately unset: nothing sends a key to the local server
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
REPO_ROOT = Path(__file__).resolve().parents[3]
LAB_OS_ROOT = Path(__file__).resolve().parents[1]


class ServeEvalError(RuntimeError):
    """A pinning, integrity, merge or server failure; the message says which."""


def require_revision(value: str | None, what: str) -> str:
    text = (value or "").strip().lower()
    if not HEX40.fullmatch(text):
        raise ServeEvalError(f"{what} must be a full 40-hex commit, not {value!r} (moving refs are refused)")
    return text


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_adapter(adapter: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    """Check the adapter directory against its config and sha256 manifest; return the config."""
    if not adapter.is_dir():
        raise ServeEvalError(f"adapter directory not found: {adapter}")
    for name in ADAPTER_FILES:
        if not (adapter / name).is_file():
            raise ServeEvalError(f"adapter is missing {name}")
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") != BASE_MODEL:
        raise ServeEvalError(f"adapter base is {config.get('base_model_name_or_path')!r}, expected {BASE_MODEL}")
    if config.get("peft_type") not in PEFT_TYPES:
        raise ServeEvalError(f"unsupported peft_type {config.get('peft_type')!r}")
    manifest = json.loads((adapter / "sha256-manifest.json").read_text()).get("sha256")
    if not isinstance(manifest, dict) or not {"adapter_config.json", "adapter_model.safetensors"} <= manifest.keys():
        raise ServeEvalError("sha256-manifest.json must hash adapter_config.json and adapter_model.safetensors")
    for name, want in manifest.items():
        path = adapter / name
        if not path.is_file() or file_sha256(path) != want:
            raise ServeEvalError(f"sha256 mismatch for adapter file {name}")
    weights = manifest["adapter_model.safetensors"]
    if expected_sha256 and weights != expected_sha256.lower():
        raise ServeEvalError("adapter_model.safetensors does not match --adapter-sha256")
    return config


def verify_merge_script(halo_root: Path) -> Path:
    script = halo_root / MERGE_SCRIPT
    if not script.is_file():
        raise ServeEvalError(f"Halo merge script not found: {script}")
    if file_sha256(script) != MERGE_SCRIPT_SHA256:
        raise ServeEvalError(f"{MERGE_SCRIPT} differs from the pinned digest {MERGE_SCRIPT_SHA256}")
    return script


def copy_serving_metadata(base_snapshot: Path, merged: Path) -> list[str]:
    """Copy config, generation config, tokenizer and processor files from the pinned base snapshot."""
    copied = []
    for path in sorted(base_snapshot.iterdir()):
        if path.is_file() and (path.name in METADATA_FILES or path.name.startswith(METADATA_PREFIXES)):
            shutil.copyfile(path, merged / path.name)
            copied.append(path.name)
    if "config.json" not in copied:
        raise ServeEvalError(f"base snapshot has no config.json: {base_snapshot}")
    return copied


def check_servable(model_dir: Path) -> None:
    if not (model_dir / "config.json").is_file():
        raise ServeEvalError(f"{model_dir} has no config.json")
    if not any(model_dir.glob("*.safetensors")):
        raise ServeEvalError(f"{model_dir} has no safetensors weights")
    if any(model_dir.glob("adapter_model*")):
        raise ServeEvalError(f"{model_dir} holds an adapter, not merged weights")


def vllm_argv(vllm_bin: str, model: Path, name: str, port: int, tensor_parallel: int, extra: list[str]) -> list[str]:
    """Flags proven on Gemma 4 26B-A4B (bf16, native tool calls, reasoning parser, bounded image prompts)."""
    return [
        *shlex.split(vllm_bin), "serve", str(model),
        "--served-model-name", name, "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--max-model-len", "65536",
        "--tensor-parallel-size", str(tensor_parallel), "--gpu-memory-utilization", "0.92",
        "--max-num-seqs", "32", "--enable-auto-tool-choice", "--tool-call-parser", "gemma4",
        "--reasoning-parser", "gemma4", "--generation-config", "vllm",
        "--override-generation-config", '{"top_p":1.0}', "--enforce-eager",
        "--limit-mm-per-prompt", '{"image":60,"video":0,"audio":0}', "--skip-mm-profiling",
        "--uvicorn-log-level", "warning", *extra,
    ]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def poll_models(base_url: str, name: str, timeout: float, alive: Callable[[], bool]) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not alive():
            raise ServeEvalError("the model server exited before it was ready")
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=5) as response:
                ids = [row.get("id") for row in json.load(response).get("data", [])]
            if name in ids:
                return
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(0.5)
    raise ServeEvalError(f"server did not list {name!r} on {base_url}/models within {timeout:.0f}s")


class Server:
    """One server process in its own process group, always torn down."""

    def __init__(self, argv: list[str], log: Path, env: dict[str, str]):
        self.argv, self.log, self.env = argv, log, env
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> Self:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("wb") as stream:
            kwargs: dict[str, Any] = {"stdout": stream, "stderr": subprocess.STDOUT, "env": self.env}
            if os.name == "posix":
                kwargs["start_new_session"] = True
            self.proc = subprocess.Popen(self.argv, **kwargs)
        return self

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _signal(self, kill: bool) -> None:
        proc = self.proc
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL if kill else signal.SIGTERM)
            elif kill:
                proc.kill()
            else:
                proc.terminate()
        except ProcessLookupError:
            pass

    def __exit__(self, *exc: object) -> None:
        if self.proc is None:
            return
        for kill in (False, True):
            self._signal(kill)
            try:
                self.proc.wait(timeout=20)
                break
            except subprocess.TimeoutExpired:
                continue


def _hf_download(repo: str, revision: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo, revision=revision))


@dataclass
class Deps:
    """Side-effect seams; tests replace them, production uses the defaults."""

    download: Callable[[str, str], Path] = field(default=_hf_download)
    run: Callable[..., subprocess.CompletedProcess] = field(default=subprocess.run)
    server: Callable[[list[str], Path, dict[str, str]], Server] = field(default=Server)
    ready_timeout: float = 1800.0


def snapshot(ref: str, revision: str, deps: Deps) -> Path:
    """A local directory is used as is (its revision is a provenance label); a repo id is fetched at the pin."""
    path = Path(ref)
    return path if path.is_dir() else deps.download(ref, revision)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=("tuned", "base", "both"), default="both")
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--base-revision", default=BASE_REVISION)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--adapter-repo", help="HF repo id or local directory of the LoRA adapter")
    src.add_argument("--merged-model", help="HF repo id or local directory of a merged bf16 checkpoint")
    p.add_argument("--adapter-revision", help="40-hex commit of the adapter or merged repo (provenance label if local)")
    p.add_argument("--adapter-sha256", help="expected sha256 of adapter_model.safetensors")
    p.add_argument("--halo-root", type=Path, default=REPO_ROOT, help="Halo checkout holding the merge script")
    p.add_argument("--merge-dir", type=Path, help="where the merged weights are written (default OUT/merged)")
    p.add_argument("--vllm-bin", default="vllm", help="vLLM launcher, split like a shell command")
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--vllm-arg", action="append", default=[], help="extra vllm serve argument (repeatable)")
    p.add_argument("--ready-timeout", type=float, default=1800.0)
    p.add_argument("--base-url", help="attach to a running OpenAI-compatible server instead of spawning one")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=4, help="episodes per suite and seed (default harness)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true", help="print the plan as JSON and run nothing")
    p.add_argument("harness", nargs=argparse.REMAINDER,
                   help="after --: a custom harness command; {base_url} {model} {out} {seeds} are substituted")
    args = p.parse_args(argv)
    args.harness = args.harness[1:] if args.harness[:1] == ["--"] else args.harness
    if args.arm in ("tuned", "both") and not (args.adapter_repo or args.merged_model):
        p.error("the tuned arm needs --adapter-repo or --merged-model")
    if args.base_url and args.arm == "both":
        p.error("--base-url attaches to one server; choose --arm tuned or --arm base")
    return args


def harness_argv(args: argparse.Namespace, name: str, base_url: str, out: Path) -> list[str]:
    if args.harness:
        subs = {"base_url": base_url, "model": name, "out": str(out), "seeds": " ".join(map(str, args.seeds))}
        return [part.format(**subs) for part in args.harness]
    return [
        sys.executable, "-m", "evals.run_baselines", "--policy", "openai", "--model", name, "--base-url", base_url,
        "--api-key-env", API_KEY_ENV, "--vision", "--seeds", *map(str, args.seeds), "--episodes", str(args.episodes),
        "--workers", str(args.workers), "--out", str(out),
    ]


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Validate pins and describe the run; touches no network and no disk beyond reading local adapter files."""
    plan: dict[str, Any] = {
        "base": {"model": args.base_model, "revision": require_revision(args.base_revision, "--base-revision")},
        "arms": [], "seeds": args.seeds, "out": str(args.out),
    }
    arms = ["base", "tuned"] if args.arm == "both" else [args.arm]
    for arm in arms:
        entry: dict[str, Any] = {"arm": arm, "served_name": SERVED_NAMES[arm]}
        if arm == "tuned":
            ref = args.adapter_repo or args.merged_model
            entry["source"] = "adapter" if args.adapter_repo else "merged"
            entry["ref"] = ref
            entry["revision"] = require_revision(args.adapter_revision, "--adapter-revision")
        plan["arms"].append(entry)
    return plan


def prepare_model(entry: dict[str, Any], args: argparse.Namespace, base_snapshot: Path, deps: Deps) -> Path:
    if entry["arm"] == "base":
        return base_snapshot
    source = snapshot(entry["ref"], entry["revision"], deps)
    if entry["source"] == "merged":
        check_servable(source)
        return source
    validate_adapter(source, args.adapter_sha256)
    script = verify_merge_script(args.halo_root)
    merged = args.merge_dir or args.out / "merged"
    if merged.exists() and any(merged.iterdir()):
        raise ServeEvalError(f"merge directory is not empty: {merged}")
    cmd = [sys.executable, str(script), "--adapter_dir", str(source), "--output_dir", str(merged),
           "--base_revision", args.base_revision, "--dtype", "bfloat16", "--streaming"]
    result = deps.run(cmd, cwd=args.halo_root, env={**os.environ, "PYTHONPATH": str(args.halo_root)})
    if result.returncode != 0:
        raise ServeEvalError(f"adapter merge failed with exit {result.returncode}")
    entry["metadata_copied"] = copy_serving_metadata(base_snapshot, merged)
    check_servable(merged)
    entry["merged_dir"] = str(merged)
    return merged


def run_arm(entry: dict[str, Any], args: argparse.Namespace, base_snapshot: Path | None, deps: Deps) -> int:
    out = args.out / entry["arm"]
    name = entry["served_name"]
    if args.base_url:  # the attached server already serves the pinned weights; nothing is fetched or merged
        return deps.run(harness_argv(args, name, args.base_url, out), cwd=LAB_OS_ROOT.parents[1],
                        env=_harness_env()).returncode
    model_dir = prepare_model(entry, args, base_snapshot, deps)
    port = free_port()
    base_url = f"http://127.0.0.1:{port}/v1"
    argv = vllm_argv(args.vllm_bin, model_dir, name, port, args.tensor_parallel_size, args.vllm_arg)
    env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    with deps.server(argv, args.out / f"server-{entry['arm']}.log", env) as server:
        poll_models(base_url, name, deps.ready_timeout, server.alive)
        return deps.run(harness_argv(args, name, base_url, out), cwd=LAB_OS_ROOT.parents[1],
                        env=_harness_env()).returncode


def _harness_env() -> dict[str, str]:
    paths = [str(LAB_OS_ROOT / "src"), str(LAB_OS_ROOT)]
    existing = os.environ.get("PYTHONPATH")
    return {**os.environ, "PYTHONPATH": os.pathsep.join([*paths, *([existing] if existing else [])])}


def run(args: argparse.Namespace, deps: Deps | None = None) -> int:
    deps = deps or Deps(ready_timeout=args.ready_timeout)
    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    base_snapshot = None if args.base_url else snapshot(args.base_model, plan["base"]["revision"], deps)
    status = 0
    for entry in plan["arms"]:
        try:
            code = run_arm(entry, args, base_snapshot, deps)
        except ServeEvalError as error:
            print(f"{entry['arm']}: {error}", file=sys.stderr)
            code = 2
        entry["exit"] = code
        status = status or code
    (args.out / "serve_eval_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return status


def main(argv: list[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except ServeEvalError as error:
        print(f"serve_eval: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
