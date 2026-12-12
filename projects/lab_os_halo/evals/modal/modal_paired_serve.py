"""Serve a base checkpoint and one LoRA in the same isolated vLLM engine on Modal."""

from __future__ import annotations

import io
import json
import tarfile
import time
from pathlib import Path

import modal
from modal.stream_type import StreamType

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
BASE_URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = Path("D:/dev/repos/lab-os")
PILOT = Path("D:/dev/scratch/labos-SFTTraces/screencheck_pilot/sft_train.jsonl")
SCRATCH = Path("D:/dev/scratch/labos-LoraServe")
TIMEOUT = 1800
app = modal.App("paired-serve")

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.25.0", "transformers==5.8.1", "scipy>=1.14")
    .env(
        {
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": "/upstream:/upstream/src",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )
)

HEALTH = r"""
import json, sys, time, urllib.error, urllib.request
start = time.monotonic()
while time.monotonic() - start < 900:
    try:
        with urllib.request.urlopen(sys.argv[1] + '/v1/models', timeout=2) as response:
            names = {x['id'] for x in json.load(response)['data']}
        if {'base', 'tuned'} <= names:
            print('READY', flush=True)
            break
    except (TimeoutError, urllib.error.URLError):
        time.sleep(5)
else:
    raise SystemExit('Both served model names did not become ready')
"""

SMOKE = r"""
import json, time, urllib.request
with open('/smoke-prompts.json', encoding='utf-8') as f:
    prompts = json.load(f)
records = []
for index, messages in enumerate(prompts):
    for model in ('base', 'tuned'):
        payload = {'model': model, 'messages': messages, 'temperature': 0, 'top_p': 1,
                   'max_tokens': 256, 'seed': 0}
        request = urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
        elapsed = time.monotonic() - start
        choice = result['choices'][0]
        tokens = result['usage']['completion_tokens']
        records.append({'prompt': index, 'model': model, 'message': choice['message'],
                        'finish_reason': choice['finish_reason'], 'completion_tokens': tokens,
                        'seconds': elapsed, 'tokens_per_second': tokens / elapsed})
matched = all(records[i]['message'] == records[i+1]['message'] and
              records[i]['finish_reason'] == records[i+1]['finish_reason']
              for i in (0, 2))
print(json.dumps({'matched': matched, 'records': records}), flush=True)
if not matched:
    raise SystemExit('Greedy outputs differed')
"""


def smoke_fixture() -> Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    prompts = []
    with PILOT.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            messages = []
            for message in row["messages"]:
                if message["role"] == "assistant":
                    break
                content = message["content"]
                if isinstance(content, list):
                    content = [
                        {"type": "image_url", "image_url": {"url": item["image"]}}
                        if "image" in item
                        else {"type": "text", "text": item["text"]}
                        for item in content
                    ]
                messages.append({"role": message["role"], "content": content})
            if any(
                isinstance(m["content"], list)
                and any(x["type"] == "image_url" for x in m["content"])
                for m in messages
            ):
                prompts.append(messages)
            if len(prompts) == 2:
                break
    if len(prompts) != 2:
        raise ValueError("Expected two train-split image prompts")
    path = SCRATCH / "smoke-prompts.json"
    path.write_text(json.dumps(prompts), encoding="utf-8")
    return path


@app.local_entrypoint()
def main(adapter: str, mode: str = "smoke", out: str = "", timeout_seconds: int = 0) -> None:
    """Run a bounded smoke or a paired evaluation in one private Sandbox."""
    adapter_path = Path(adapter).resolve()
    if (
        not (adapter_path / "adapter_config.json").is_file()
        or not (adapter_path / "adapter_model.safetensors").is_file()
    ):
        raise SystemExit("Adapter directory must contain PEFT config and safetensors")
    if mode not in ("smoke", "paired"):
        raise SystemExit("mode must be smoke or paired")
    if mode == "paired" and (not out or Path(out).exists()):
        raise SystemExit("paired requires a new output directory")
    if mode == "smoke" and timeout_seconds not in (0, TIMEOUT):
        raise SystemExit("Smoke has a fixed 1800-second Sandbox timeout")
    if mode == "paired" and timeout_seconds <= 0:
        raise SystemExit("Paired evaluation requires an explicitly authorized --timeout-seconds")
    lifetime = TIMEOUT if mode == "smoke" else timeout_seconds
    run_image = image.add_local_dir(adapter_path, "/adapter")
    if mode == "smoke":
        run_image = run_image.add_local_file(smoke_fixture(), "/smoke-prompts.json")
    else:
        run_image = (
            run_image.add_local_dir(
                UPSTREAM, "/upstream", ignore=["**/__pycache__", "**/.pytest_cache"]
            )
            .add_local_file(ROOT / "research/holdout/paired_eval.py", "/paired_eval.py")
            .add_local_file(ROOT / "research/holdout/final_holdout.json", "/final_holdout.json")
            .add_local_file(ROOT / "research/holdout/final_holdout.sha256", "/final_holdout.sha256")
        )
    server = (
        "vllm",
        "serve",
        MODEL,
        "--revision",
        REVISION,
        "--served-model-name",
        "base",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "65536",
        "--gpu-memory-utilization",
        "0.92",
        "--max-num-seqs",
        "6",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--generation-config",
        "vllm",
        "--enforce-eager",
        "--limit-mm-per-prompt",
        json.dumps({"image": 60, "video": 0, "audio": 0}),
        "--skip-mm-profiling",
        "--uvicorn-log-level",
        "warning",
        "--enable-lora",
        "--lora-modules",
        "tuned=/adapter",
        "--max-lora-rank",
        "64",
    )
    print(f"App: {app.app_id}; Sandbox timeout: {lifetime}s", flush=True)
    started = time.monotonic()
    sandbox = modal.Sandbox.create(
        *server,
        image=run_image,
        app=app,
        timeout=lifetime,
        gpu="A100-80GB",
        cpu=(4, 8),
        memory=(32768, 65536),
    )
    print(f"Sandbox: {sandbox.object_id}", flush=True)
    try:
        ready = sandbox.exec(
            "python",
            "-c",
            HEALTH,
            BASE_URL,
            timeout=920,
            stdout=StreamType.STDOUT,
            stderr=StreamType.STDOUT,
        )
        if status := ready.wait():
            raise SystemExit(f"Server readiness failed: {status}; inspect sandbox logs")
        print(
            f"Startup seconds from Sandbox creation: {time.monotonic() - started:.3f}", flush=True
        )
        sandbox.set_outbound_policy(
            modal.OutboundPolicy(routes=[modal.OutboundRoute.any().block()])
        )
        if mode == "smoke":
            process = sandbox.exec(
                "python",
                "-c",
                SMOKE,
                timeout=780,
                stdout=StreamType.STDOUT,
                stderr=StreamType.STDOUT,
            )
        else:
            process = sandbox.exec(
                "python",
                "/paired_eval.py",
                "--manifest",
                "/final_holdout.json",
                "--manifest-sha256",
                "0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d",
                "--base",
                BASE_URL + "/v1,base",
                "--tuned",
                BASE_URL + "/v1,tuned",
                "--endpoint-top-p-pinned",
                "--out",
                "/tmp/results",
                stdout=StreamType.STDOUT,
                stderr=StreamType.STDOUT,
            )
        if status := process.wait():
            raise SystemExit(f"{mode} exited {status}")
        if mode == "paired":
            archive = sandbox.exec("tar", "-czf", "-", "-C", "/tmp/results", ".", text=False)
            raw = archive.stdout.read()
            if status := archive.wait():
                raise SystemExit(f"Artifact collection exited {status}")
            destination = Path(out)
            destination.mkdir(parents=True, exist_ok=False)
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
                members = tar.getmembers()
                if not all(m.isdir() or m.isfile() for m in members):
                    raise ValueError("Unexpected link or special file in results")
                tar.extractall(destination, members=members, filter="data")
    finally:
        sandbox.terminate(wait=True)
