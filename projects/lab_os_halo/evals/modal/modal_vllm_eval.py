"""Run the held-out BF16 baseline in one ephemeral, credential-free Modal Sandbox."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

import modal
from modal.stream_type import StreamType

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
WORKERS = 6
MAX_TURNS = 60
MAX_TOKENS = 4096
GPU = "A100-80GB"
TIMEOUT = 65 * 60
NATIVE_TIMEOUT = 1150
UPSTREAM_COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8000"
SUITES = ("hplc", "ppms", "potentiostat", "cstr", "manual2driver", "screencheck")
app = modal.App("gemma4-bf16-eval")

BASE_IMAGE = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0", "transformers==5.8.1", "scipy>=1.14")
    .env(
        {
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTHONPATH": "/labos:/labos/src",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )
)
image = BASE_IMAGE.add_local_dir(
    ROOT / "src" / "lab_os", "/labos/src/lab_os", ignore=["**/__pycache__"]
).add_local_dir(ROOT / "manuals", "/labos/manuals")
for name in ("__init__.py", "run_baselines.py", "policies.py"):
    image = image.add_local_file(ROOT / "evals" / name, f"/labos/evals/{name}")

SERVER = (
    "vllm",
    "serve",
    MODEL,
    "--revision",
    REVISION,
    "--served-model-name",
    MODEL,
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
    str(WORKERS),
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "gemma4",
    "--reasoning-parser",
    "gemma4",
    "--generation-config",
    "vllm",
    "--enforce-eager",
    "--limit-mm-per-prompt",
    json.dumps({"image": MAX_TURNS, "video": 0, "audio": 0}),
    "--skip-mm-profiling",
    "--uvicorn-log-level",
    "warning",
)

HEALTH_CHECK = """\
import json
import sys
import time
import urllib.error
import urllib.request

url, model = sys.argv[1:]
for _ in range(144):
    try:
        with urllib.request.urlopen(url + '/health', timeout=2):
            break
    except (TimeoutError, urllib.error.URLError):
        time.sleep(5)
else:
    raise SystemExit('vLLM did not become healthy within the startup allowance')
with urllib.request.urlopen(url + '/v1/models', timeout=5) as response:
    assert model in {entry['id'] for entry in json.load(response)['data']}
"""


def run_harness(
    sandbox: modal.Sandbox, *, smoke: bool, directory: Path, native_screencheck: bool = False
) -> None:
    phase = "native-screencheck" if native_screencheck else "smoke" if smoke else "full"
    remote_dir = f"/tmp/labos-{phase}"
    print(f"Running {phase} inside Modal", flush=True)
    harness = sandbox.exec(
        "python",
        "-u",
        *(
            ["/screencheck_native_tools.py", "--screencheck-native-tools"]
            if native_screencheck
            else ["-m", "evals.run_baselines"]
        ),
        "--policy",
        "openai",
        "--model",
        MODEL,
        "--base-url",
        BASE_URL + "/v1",
        "--api-key-env",
        "LABOS_UNUSED_API_KEY",
        "--vision",
        "--difficulty",
        "standard",
        "--temperature",
        "0.0",
        "--max-tokens",
        str(MAX_TOKENS),
        "--max-turns",
        str(MAX_TURNS),
        "--suites",
        *(("screencheck",) if smoke or native_screencheck else SUITES),
        "--seeds",
        *(("0",) if smoke else ("0", "1", "2")),
        "--episodes",
        "1" if smoke else "2",
        "--workers",
        "1" if smoke else str(WORKERS),
        "--out",
        remote_dir,
        stdout=StreamType.STDOUT,
        stderr=StreamType.STDOUT,
    )
    if status := harness.wait():
        raise SystemExit(f"{phase} harness exited {status}")

    archive = sandbox.exec("tar", "-czf", "-", "-C", remote_dir, ".", text=False)
    raw = archive.stdout.read()
    if status := archive.wait():
        raise SystemExit(f"Collecting {phase} artifacts exited {status}")
    directory.mkdir(parents=True, exist_ok=False)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        members = tar.getmembers()
        if not all(m.isdir() or m.isfile() for m in members):
            raise ValueError("Unexpected link or special file in benchmark artifacts")
        tar.extractall(directory, members=members, filter="data")

    result = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    overall = result["overall"]
    expected = 6 if native_screencheck else 1 if smoke else 36
    if overall["errored"] or overall["episodes"] != expected:
        raise SystemExit(
            f"{phase} not gradeable: {overall['episodes']}/{expected} graded; "
            f"{overall['errored']} endpoint errors. Artifacts: {directory}"
        )


@app.local_entrypoint()
def main(out: str) -> None:
    """Use modal run (not deploy or detach); out must not already exist."""
    out_path = Path(out).resolve()
    smoke_path = out_path.with_name(out_path.name + "-smoke")
    for path in (out_path, smoke_path):
        if path.exists():
            raise SystemExit(f"Refusing to overwrite {path}")
    if not out_path.parent.is_dir():
        raise SystemExit(f"Missing output parent {out_path.parent}")

    print(f"Ephemeral Modal app: {app.app_id}", flush=True)
    sandbox = modal.Sandbox.create(
        *SERVER,
        image=image,
        app=app,
        timeout=TIMEOUT,
        gpu=GPU,
        cpu=(4, 8),
        memory=(32768, 65536),
    )
    print(f"Sandbox: {sandbox.object_id}; GPU: {GPU}; lifetime cap: {TIMEOUT}s", flush=True)
    try:
        ready = sandbox.exec(
            "python",
            "-c",
            HEALTH_CHECK,
            BASE_URL,
            MODEL,
            timeout=15 * 60,
            stdout=StreamType.STDOUT,
            stderr=StreamType.STDOUT,
        )
        if status := ready.wait():
            raise SystemExit(f"vLLM readiness probe exited {status}; inspect sandbox logs")
        # No egress once checkpoint loading finishes, before any model-generated driver runs.
        sandbox.set_outbound_policy(
            modal.OutboundPolicy(routes=[modal.OutboundRoute.any().block()])
        )
        run_harness(sandbox, smoke=True, directory=smoke_path)
        run_harness(sandbox, smoke=False, directory=out_path)
    finally:
        sandbox.terminate(wait=True)


@app.local_entrypoint()
def native_screencheck(out: str) -> None:
    """Run only the six original ScreenCheck episodes using native function calls."""
    out_path = Path(out).resolve()
    if out_path.exists() or not out_path.parent.is_dir():
        raise SystemExit(f"Need a new output directory with an existing parent: {out_path}")
    upstream = Path(__file__).resolve().parents[3] / "lab-os"
    with tempfile.TemporaryDirectory(prefix="screencheck-") as tmp:
        archive = subprocess.check_output(
            [
                "git",
                "-C",
                str(upstream),
                "archive",
                UPSTREAM_COMMIT,
                "src/lab_os",
                "evals/__init__.py",
                "evals/run_baselines.py",
                "evals/policies.py",
                "manuals",
            ]
        )
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp, filter="data")
        run_image = BASE_IMAGE.add_local_dir(tmp, "/labos").add_local_file(
            Path(__file__).with_name("screencheck_native_tools.py"), "/screencheck_native_tools.py"
        )
        print(f"Ephemeral Modal app: {app.app_id}", flush=True)
        # At public A100, non-preemptible CPU/RAM rates, resource limits plus the provider lifetime
        # cap bound compute to the approved amount. The cached image, no volumes, and limited artifact egress
        # leave the remainder of the authorized cap. Never retry this entrypoint automatically.
        sandbox = modal.Sandbox.create(
            *SERVER,
            image=run_image,
            app=app,
            timeout=NATIVE_TIMEOUT,
            gpu=GPU,
            cpu=(4, 8),
            memory=(32768, 65536),
        )
        print(
            f"Sandbox: {sandbox.object_id}; GPU: {GPU}; lifetime cap: {NATIVE_TIMEOUT}s", flush=True
        )
        try:
            ready = sandbox.exec(
                "python",
                "-c",
                HEALTH_CHECK,
                BASE_URL,
                MODEL,
                timeout=12 * 60,
                stdout=StreamType.STDOUT,
                stderr=StreamType.STDOUT,
            )
            if status := ready.wait():
                raise SystemExit(f"vLLM readiness probe exited {status}; inspect sandbox logs")
            sandbox.set_outbound_policy(
                modal.OutboundPolicy(routes=[modal.OutboundRoute.any().block()])
            )
            run_harness(sandbox, smoke=False, directory=out_path, native_screencheck=True)
        finally:
            sandbox.terminate(wait=True)
