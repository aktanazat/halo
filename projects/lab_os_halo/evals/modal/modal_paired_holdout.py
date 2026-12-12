"""Plan or launch a bounded paired merged-checkpoint holdout.

Dry-run requires no Modal account or GPU. Live mode uses two authenticated
Sandbox Connect endpoints via credential-holding evaluator Sidecars. The
evaluator sees only their private bridge addresses and has no network egress.
Connect endpoints are public HTTPS addresses protected by bearer tokens, not
private IP endpoints. The untested transport requires a separate approved
security and connectivity validation before any GPU launch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = Path("D:/dev/repos/lab-os")
MANIFEST = ROOT / "research/holdout/final_holdout.json"
CHECKSUM = MANIFEST.with_suffix(".sha256")
EVALUATOR = ROOT / "research/holdout/paired_eval.py"
WRAPPER = ROOT / "evals/modal/screencheck_native_tools.py"
MANIFEST_SHA256 = "0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d"
UPSTREAM_COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
UPSTREAM_IMAGE_PATH = "/upstream"
DRIVER_ASSETS = (
    "manuals/driver_interface.md",
    "manuals/magnet_psu_cmp90.md",
    "manuals/hplc_pump_qp400.md",
    "manuals/smu_psm2450.md",
    "manuals/balance_mt_xs204.md",
    "manuals/temp_controller_tc336.md",
    "src/lab_os/drivers/env.py",
    "src/lab_os/drivers/sim_devices.py",
    "src/lab_os/drivers/chaos_fuzzer.py",
)


def verify_driver_assets(checkout: Path) -> None:
    """Assert pinned driver manuals and simulator/fuzzer fixtures are tracked and mounted."""
    subprocess.run(
        ["git", "-C", str(checkout), "ls-files", "--error-unmatch", "--", *DRIVER_ASSETS],
        capture_output=True,
        check=True,
    )
    if any(
        not (checkout / name).is_file() or (checkout / name).is_symlink() for name in DRIVER_ASSETS
    ):
        raise ValueError("Manual2Driver manuals or simulator/fuzzer fixtures are missing")
    if UPSTREAM_IMAGE_PATH != "/upstream":
        raise ValueError("Manual2Driver assets are not mapped to the evaluator's /upstream root")


def verify_inputs(upstream: Path) -> dict:
    raw = MANIFEST.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != MANIFEST_SHA256:
        raise ValueError("Frozen manifest differs from independently pinned SHA-256")
    if CHECKSUM.read_text(encoding="utf-8").split() != [digest, MANIFEST.name]:
        raise ValueError("Adjacent checksum does not match frozen manifest")
    manifest = json.loads(raw)
    if (
        manifest["lab_os_commit"] != UPSTREAM_COMMIT
        or len(manifest["episodes"]) != 92
        or manifest["max_turns"] != 60
        or manifest["difficulty"] != "standard"
        or manifest["sampling"] != {"temperature": 0, "top_p": None, "max_tokens": 4096}
    ):
        raise ValueError("Manifest does not match the frozen holdout contract")
    if any(episode["episode_seed"] == 42 for episode in manifest["episodes"]):
        raise ValueError("Train smoke seed overlaps the frozen holdout")
    head = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=all"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if head.lower() != UPSTREAM_COMMIT or status.strip():
        raise ValueError("Upstream must be the pinned, unmodified checkout")
    verify_driver_assets(upstream)
    evaluator = EVALUATOR.read_text(encoding="utf-8")
    if "--screencheck-native-tools" not in evaluator or "screencheck_native_tools" not in evaluator:
        raise ValueError("Paired evaluator does not implement the native ScreenCheck wrapper")
    if not WRAPPER.is_file():
        raise ValueError("Native ScreenCheck wrapper is missing")
    return manifest


def server_command(model: str, name: str, *, revision: str | None = None) -> list[str]:
    command = ["vllm", "serve", model]
    if revision:
        command += ["--revision", revision]
    return command + [
        "--served-model-name",
        name,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "65536",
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
        json.dumps({"image": 60, "video": 0, "audio": 0}),
        "--skip-mm-profiling",
        "--uvicorn-log-level",
        "warning",
    ]


def tuned_mount_plan(checkpoint_volume: str, cache_volume: str, staging_path: str | None):
    """Return Volume-name mount plan and base cache path without duplicate Volumes."""
    mounts = {"/checkpoint": (checkpoint_volume, "/" + staging_path if staging_path else None)}
    if checkpoint_volume == cache_volume:
        if staging_path:
            raise ValueError("A staged checkpoint cannot share its Volume with the HF cache")
        return mounts, "/checkpoint/huggingface"
    mounts["/hf-cache"] = (cache_volume, "/huggingface")
    return mounts, "/hf-cache"


def evaluator_command(base_url: str, tuned_url: str, workers: int, max_tokens: int) -> list[str]:
    return [
        "python",
        "/paired_eval.py",
        "--manifest",
        "/final_holdout.json",
        "--manifest-sha256",
        MANIFEST_SHA256,
        "--base",
        base_url + "/v1,base",
        "--tuned",
        tuned_url + "/v1,tuned",
        "--seeds",
        "0",
        "1",
        "2",
        "--suites",
        "screencheck",
        "--endpoint-top-p-pinned",
        "--screencheck-native-tools",
        "--workers-per-arm",
        str(workers),
        "--max-tokens",
        str(max_tokens),
        "--resume",
        "--out",
        "/results",
    ]


def stub_wiring(
    base: list[str], tuned: list[str], evaluator: list[str], workers: int, max_tokens: int
) -> None:
    """Validate planned commands using fake endpoints, without contacting Modal."""
    if base[:3] != ["vllm", "serve", MODEL] or tuned[:3] != [
        "vllm",
        "serve",
        "/checkpoint/" + CHECKPOINT_SENTINEL,
    ]:
        raise ValueError("Stub server checkpoint wiring is incorrect")
    if (
        base[3:5] != ["--revision", REVISION]
        or base[5:] != tuned[3:][:1] + ["base"] + tuned[3:][2:]
    ):
        raise ValueError("Stub server flags differ between arms")

    def value(command: list[str], flag: str) -> str:
        if command.count(flag) != 1:
            raise ValueError(f"Stub expected one {flag}")
        return command[command.index(flag) + 1]

    stubs = {"http://127.0.0.1:18000/v1": "base", "http://127.0.0.1:18001/v1": "tuned"}
    for arm in ("base", "tuned"):
        endpoint, separator, model = value(evaluator, "--" + arm).partition(",")
        if not separator or stubs.get(endpoint) != model or model != arm:
            raise ValueError(f"Stub could not route {arm} to its model")
    for flag, expected in (
        ("--manifest", "/final_holdout.json"),
        ("--out", "/results"),
        ("--workers-per-arm", str(workers)),
        ("--max-tokens", str(max_tokens)),
        ("--suites", "screencheck"),
    ):
        if value(evaluator, flag) != expected:
            raise ValueError(f"Incorrect evaluator {flag}")
    if (
        evaluator[:2] != ["python", "/paired_eval.py"]
        or evaluator[evaluator.index("--seeds") + 1 : evaluator.index("--seeds") + 4]
        != ["0", "1", "2"]
        or any(
            evaluator.count(flag) != 1
            for flag in (
                "--seeds",
                "--screencheck-native-tools",
                "--endpoint-top-p-pinned",
                "--resume",
            )
        )
    ):
        raise ValueError("Stub evaluator wiring is incorrect")
    if evaluator[evaluator.index("--suites") + 2] != "--endpoint-top-p-pinned":
        raise ValueError("Only the ScreenCheck frozen subset is authorized")


CHECKPOINT_SENTINEL = "stub-merged"

# Sidecars accept only inference calls and never return their bearer token.
# They connect to a fixed HTTPS origin, with redirects and arbitrary headers disabled.
PROXY = r"""
import http.client, os, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
target = urllib.parse.urlsplit(os.environ["TARGET"])
assert target.scheme == "https" and target.hostname and not target.query and not target.fragment
token = os.environ["TOKEN"]
timeout = int(os.environ["REQUEST_TIMEOUT"])
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self): self.forward()
    def do_POST(self): self.forward()
    def forward(self):
        if (self.command, self.path) not in {("GET", "/v1/models"), ("POST", "/v1/chat/completions")}:
            self.send_error(404); return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 0 or size > 67108864:
                self.send_error(413); return
            body = self.rfile.read(size) if self.command == "POST" else None
            conn = http.client.HTTPSConnection(target.hostname, target.port or 443, timeout=timeout)
            conn.request(self.command, target.path.rstrip("/") + self.path, body=body,
                         headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            self.send_response(response.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            conn.close()
        except Exception:
            self.send_error(502)
ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
"""

HEALTH = r"""
import json, sys, time, urllib.request
end = time.monotonic() + int(sys.argv[2])
while time.monotonic() < end:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as r:
            if sys.argv[1] in {x["id"] for x in json.load(r)["data"]}:
                break
    except Exception:
        pass
    time.sleep(2)
else:
    raise SystemExit("Model readiness timed out")
"""

# One real train-split image and native tool request. Never log model content.
# This executes once in the fresh tuned model container and has no retry.
TRAIN_SMOKE = r"""
import json, sys
finish, parsed = None, False
try:
    import base64, urllib.request
    import jsonschema
    from lab_os.halo_env import LabTask
    from lab_os.screencheck.env import SYSTEM_PROMPT
    from screencheck_native_tools import NativeScreenCheckTransport
    task = LabTask("screencheck", 42, "standard", split="train")
    if not task.briefing["training_eligible"]: raise ValueError("not a training case")
    prompt = SYSTEM_PROMPT.replace(
        'Reply with exactly one JSON object per turn: {"action": <name>, ...arguments}.',
        'Make exactly one function call per turn. Do not output a JSON action as text.', 1)
    tools = [{"type": "function", "function": {"name": spec.name, "description": spec.description,
                                                "parameters": spec.parameters}} for spec in task.tools]
    body = {"model": "tuned", "temperature": 0, "top_p": 1.0, "seed": 42, "max_tokens": 4096,
            "tools": tools, "tool_choice": "auto", "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                     base64.b64encode(task.image).decode("ascii")}},
                    {"type": "text", "text": "Task: " + task.briefing["goal"] + "\nElements: " +
                     ", ".join(e["id"] for e in task.briefing["elements"]) + ", modal."}]}]}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=int(sys.argv[1])) as response:
        choice = json.load(response)["choices"][0]
    finish = choice["finish_reason"]
    if finish not in ("tool_calls", "stop", "length", "content_filter"):
        finish = "unexpected"
    action, reason = NativeScreenCheckTransport._action(choice["message"].get("tool_calls"))
    if finish != "tool_calls" or reason: raise ValueError("native parser failed")
    name = action.pop("action")
    schema = next(spec.parameters for spec in task.tools if spec.name == name)
    jsonschema.validate(action, schema)
    parsed = True
except BaseException:
    print(json.dumps({"smoke": "failed", "finish_reason": finish, "parsed": parsed}), flush=True)
    sys.exit(1)
print(json.dumps({"smoke": "passed", "finish_reason": finish, "parsed": parsed}), flush=True)
"""

# Canonical tree digest: sorted POSIX relative UTF-8 file names; for each file,
# SHA-256 receives an 8-byte big-endian name length, name, 8-byte big-endian
# file size, and the 32-byte SHA-256 digest of its contents. Symlinks are refused.
# Verification happens before vLLM can read the checkpoint.
CHECKPOINT_GATE = r"""
import hashlib, json, os, pathlib, sys
root = pathlib.Path(sys.argv[1])
cursor = pathlib.Path("/checkpoint")
for part in root.relative_to(cursor).parts:
    cursor = cursor / part
    if cursor.is_symlink():
        raise SystemExit("Checkpoint path contains a symlink")
expected = sys.argv[2]
files = []
def fail(error): raise error
for directory, dirs, names in os.walk(root, followlinks=False, onerror=fail):
    for name in dirs + names:
        p = pathlib.Path(directory) / name
        if p.is_symlink():
            raise SystemExit("Checkpoint symlinks are not supported")
    for name in names:
        p = pathlib.Path(directory) / name
        if not p.is_file():
            raise SystemExit("Checkpoint contains a non-regular file")
        files.append(p)
if not root.is_dir() or not files:
    raise SystemExit("Checkpoint directory is missing or empty")
tree = hashlib.sha256()
for p in sorted(files, key=lambda x: x.relative_to(root).as_posix()):
    name = p.relative_to(root).as_posix().encode("utf-8")
    size = p.stat().st_size
    content = hashlib.sha256()
    with p.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            content.update(block)
    tree.update(len(name).to_bytes(8, "big"))
    tree.update(name)
    tree.update(size.to_bytes(8, "big"))
    tree.update(content.digest())
if tree.hexdigest() != expected:
    raise SystemExit("Merged checkpoint SHA-256 tree digest mismatch")
cache_root = pathlib.Path(os.environ["BASE_CACHE"])
base = cache_root / "hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
names = ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json",
         "tokenizer_config.json", "chat_template.jinja")
for name in names:
    source = base / name
    if not source.is_file() or not source.resolve().is_relative_to(cache_root.resolve()):
        raise SystemExit("Pinned base cache file is missing or outside the cache")
index = root / "model.safetensors.index.json"
if not index.is_file():
    raise SystemExit("Tuned safetensors index is missing")
weight_map = json.loads(index.read_text()).get("weight_map")
if not isinstance(weight_map, dict) or not weight_map:
    raise SystemExit("Tuned safetensors index is empty")
weights = set(weight_map.values())
if any(not isinstance(name, str) or pathlib.PurePosixPath(name).name != name
       or not name.endswith(".safetensors") or not (root / name).is_file() for name in weights):
    raise SystemExit("Tuned safetensors index references invalid or missing files")
if weights != {p.name for p in root.glob("*.safetensors") if p.is_file()}:
    raise SystemExit("Tuned safetensors files do not match their index")
serving = pathlib.Path("/tmp/merged-serving")
serving.mkdir()
for name in names:
    (serving / name).symlink_to(base / name)
for name in sorted(weights | {index.name}):
    (serving / name).symlink_to(root / name)
command = sys.argv[3:]
if command[:3] != ["vllm", "serve", str(root)]:
    raise SystemExit("Unexpected tuned server command")
command[2] = str(serving)
os.execvp(command[0], command)
"""

# Import only the requested checkpoint subtree from a RunPod output archive.
# The secret is available only to this short-lived CPU sandbox, never to model
# or evaluator sandboxes. No URL, token, or exception text is printed.
BLOB_IMPORT = r"""
import hashlib, os, pathlib, re, sys, tarfile, urllib.parse, urllib.request
try:
    uri, expected, subtree, archive_cap, expanded_cap, timeout = sys.argv[1:]
    archive_cap, expanded_cap, timeout = int(archive_cap), int(expanded_cap), int(timeout)
    sas = os.environ["AZURE_STORAGE_SAS_TOKEN"].lstrip("?")
    fields = urllib.parse.parse_qs(sas, strict_parsing=True)
    if (fields.get("sp") != ["r"] or fields.get("sr") != ["b"] or
        fields.get("spr") != ["https"] or
        any(len(fields.get(k, [])) != 1 for k in ("sig", "se", "skoid", "sktid", "skt", "ske", "sks", "skv"))):
        raise ValueError("not a single-blob HTTPS read-only user-delegation SAS")
    root = pathlib.Path("/stage")
    if any(root.iterdir()):
        raise ValueError("staging path is not empty")
    archive = root / "download.tar.gz"
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs): raise ValueError("redirect")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    request = urllib.request.Request(uri + "?" + sas, headers={"x-ms-version": "2021-12-02", "Accept-Encoding": "identity"})
    digest = hashlib.sha256()
    with opener.open(request, timeout=timeout) as response:
        length = response.headers.get_all("Content-Length", [])
        if response.status != 200 or len(length) != 1 or not re.fullmatch(r"[0-9]+", length[0]):
            raise ValueError("invalid response")
        length = int(length[0])
        if not 0 < length <= archive_cap:
            raise ValueError("archive size exceeds limit")
        count = 0
        with archive.open("xb") as out:
            while block := response.read(8 * 1024 * 1024):
                count += len(block)
                if count > length:
                    raise ValueError("oversized response")
                out.write(block)
                digest.update(block)
        if count != length or digest.hexdigest() != expected:
            raise ValueError("archive digest mismatch")
    # Drop the SAS before parsing untrusted archive content.
    del sas, fields, request, opener
    os.environ.pop("AZURE_STORAGE_SAS_TOKEN", None)
    model = root / "model"
    model.mkdir()
    prefix = pathlib.PurePosixPath(subtree)
    seen, total, files, rc_ok = set(), 0, [], False
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = pathlib.PurePosixPath(member.name)
            if (member.name.startswith("/") or "\\" in member.name or
                ".." in name.parts or not (member.isdir() or member.isfile())):
                raise ValueError("unsafe archive entry")
            if name == pathlib.PurePosixPath("rc") and member.isfile() and member.size <= 16:
                rc_ok = tar.extractfile(member).read() in (b"0", b"0\n")
            if name == prefix:
                if not member.isdir():
                    raise ValueError("checkpoint root is not a directory")
                continue
            if prefix not in name.parents:
                continue
            relative = name.relative_to(prefix)
            if relative in seen:
                raise ValueError("duplicate checkpoint entry")
            seen.add(relative)
            destination = model.joinpath(*relative.parts)
            if member.isdir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                total += member.size
                if total > expanded_cap:
                    raise ValueError("expanded checkpoint exceeds limit")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, destination.open("xb") as out:
                    while block := source.read(8 * 1024 * 1024):
                        out.write(block)
                if destination.stat().st_size != member.size:
                    raise ValueError("truncated checkpoint file")
                files.append(destination)
    if not rc_ok or not files or not (model / "config.json").is_file():
        raise ValueError("archive lacks successful run or merged checkpoint")
    tree = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(model).as_posix()):
        name = path.relative_to(model).as_posix().encode("utf-8")
        content = hashlib.sha256()
        with path.open("rb") as source:
            while block := source.read(8 * 1024 * 1024):
                content.update(block)
        tree.update(len(name).to_bytes(8, "big"))
        tree.update(name)
        tree.update(path.stat().st_size.to_bytes(8, "big"))
        tree.update(content.digest())
    archive.unlink()
    print(tree.hexdigest(), flush=True)
except BaseException:
    print("Blob import or verification failed", file=sys.stderr)
    sys.exit(1)
"""


def launch(args, max_tokens: int) -> None:
    # Import lazily so dry-run never contacts Modal or requires its SDK.
    import modal
    from modal.stream_type import StreamType

    app = modal.App.lookup("paired-merged-holdout", create_if_missing=True)
    server_image = modal.Image.from_id(args.server_image_id)
    proxy_image = modal.Image.from_id(args.proxy_image_id)
    volume = modal.Volume.from_name(
        args.staging_volume if args.blob_uri else args.volume, create_if_missing=False
    )
    cache = modal.Volume.from_name(args.hf_cache_volume, create_if_missing=False)
    results = modal.Volume.from_name(args.results_volume, create_if_missing=False)
    sandboxes = []
    try:
        checkpoint_path = args.checkpoint
        checkpoint_digest = args.checkpoint_sha256
        if args.blob_uri:
            importer = modal.Sandbox.create(
                "python",
                "-c",
                BLOB_IMPORT,
                args.blob_uri,
                args.blob_sha256,
                args.blob_checkpoint,
                str(args.blob_max_bytes),
                str(args.blob_unpacked_max_bytes),
                str(args.request_timeout_seconds),
                app=app,
                image=modal.Image.from_id(args.eval_image_id),
                cpu=(1, 2),
                memory=(2048, 4096),
                timeout=args.blob_timeout_seconds,
                volumes={"/stage": volume.with_mount_options(sub_path="/" + args.staging_path)},
                secrets=[
                    modal.Secret.from_name(
                        args.blob_secret, required_keys=["AZURE_STORAGE_SAS_TOKEN"]
                    )
                ],
                outbound_policy=modal.OutboundPolicy(
                    routes=[
                        modal.OutboundRoute.tls(domains=[urlsplit(args.blob_uri).hostname]),
                        modal.OutboundRoute.any().block(),
                    ]
                ),
            )
            try:
                if importer.wait():
                    raise RuntimeError("Blob importer failed")
                checkpoint_digest = importer.stdout.read().strip()
                if not re.fullmatch(r"[0-9a-f]{64}", checkpoint_digest):
                    raise RuntimeError("Blob importer returned invalid checkpoint digest")
            finally:
                importer.terminate(wait=True)
            checkpoint_path = "model"
        # Create a clean shallow checkout with no local Git config or untracked files.
        with tempfile.TemporaryDirectory(prefix="paired-") as tmp:
            checkout = Path(tmp) / "upstream"
            subprocess.run(["git", "init", str(checkout)], check=True, capture_output=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(checkout),
                    "fetch",
                    "--depth=1",
                    args.upstream.resolve().as_uri(),
                    UPSTREAM_COMMIT,
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run(
                ["git", "-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"],
                check=True,
                capture_output=True,
            )
            verify_driver_assets(checkout)
            server_image = server_image.add_local_dir(
                checkout, UPSTREAM_IMAGE_PATH, ignore=[]
            ).add_local_file(WRAPPER, "/screencheck_native_tools.py")
            eval_image = (
                modal.Image.from_id(args.eval_image_id)
                .apt_install("git")
                .add_local_dir(checkout, UPSTREAM_IMAGE_PATH, ignore=[])
                .add_local_file(EVALUATOR, "/paired_eval.py")
                .add_local_file(WRAPPER, "/screencheck_native_tools.py")
                .add_local_file(MANIFEST, "/final_holdout.json")
                .add_local_file(CHECKSUM, "/final_holdout.sha256")
            )
            for arm, model, revision in (
                ("base", MODEL, REVISION),
                ("tuned", "/checkpoint/" + checkpoint_path, None),
            ):
                command = server_command(model, arm, revision=revision)
                env = {
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_HUB_DISABLE_TELEMETRY": "1",
                    "VLLM_NO_USAGE_STATS": "1",
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "PYTHONPATH": "/:/upstream:/upstream/src",
                }
                if arm == "base":
                    mounts = {"/hf-cache": cache.with_mount_options(sub_path="/huggingface")}
                    env["HF_HOME"] = "/hf-cache"
                else:
                    checkpoint_name = args.staging_volume if args.blob_uri else args.volume
                    plan, env["BASE_CACHE"] = tuned_mount_plan(
                        checkpoint_name,
                        args.hf_cache_volume,
                        args.staging_path if args.blob_uri else None,
                    )
                    volumes_by_name = {checkpoint_name: volume, args.hf_cache_volume: cache}
                    mounts = {
                        path: volumes_by_name[name].with_mount_options(
                            read_only=True, **({"sub_path": sub_path} if sub_path else {})
                        )
                        for path, (name, sub_path) in plan.items()
                    }
                    command = ["python", "-c", CHECKPOINT_GATE, model, checkpoint_digest, *command]
                started = time.monotonic()
                sandbox = modal.Sandbox.create(
                    *command,
                    app=app,
                    image=server_image,
                    gpu=args.gpu,
                    cpu=(4, 8),
                    memory=(32768, 65536),
                    volumes=mounts,
                    timeout=args.server_timeout_seconds,
                    env=env,
                )
                sandboxes.append(sandbox)
                print(f"{arm} Sandbox: {sandbox.object_id}", flush=True)
                remaining = math.floor(args.startup_timeout_seconds - (time.monotonic() - started))
                if remaining <= 0:
                    raise RuntimeError(f"{arm} model did not become ready within startup deadline")
                version = sandbox.exec(
                    "python",
                    "-c",
                    "import vllm,transformers; assert vllm.__version__=='0.25.0' and transformers.__version__=='5.8.1'",
                    timeout=remaining,
                    stdout=StreamType.STDOUT,
                    stderr=StreamType.STDOUT,
                )
                if version.wait():
                    raise RuntimeError(f"{arm} image does not match pinned server versions")
                remaining = math.floor(args.startup_timeout_seconds - (time.monotonic() - started))
                if remaining <= 0:
                    raise RuntimeError(f"{arm} model did not become ready within startup deadline")
                ready = sandbox.exec(
                    "python",
                    "-c",
                    HEALTH,
                    arm,
                    str(remaining),
                    timeout=remaining,
                    stdout=StreamType.STDOUT,
                    stderr=StreamType.STDOUT,
                )
                if ready.wait():
                    raise RuntimeError(f"{arm} model did not become ready")
                if time.monotonic() - started > args.startup_timeout_seconds:
                    raise RuntimeError(f"{arm} model exceeded startup deadline")
                print(f"{arm} ready_seconds={time.monotonic() - started:.3f}", flush=True)
                sandbox.set_outbound_policy(
                    modal.OutboundPolicy(routes=[modal.OutboundRoute.any().block()])
                )
            smoke = sandboxes[1].exec(
                "python",
                "-c",
                TRAIN_SMOKE,
                str(args.smoke_timeout_seconds),
                timeout=args.smoke_timeout_seconds,
                stdout=StreamType.STDOUT,
                stderr=StreamType.STDOUT,
            )
            if smoke.wait():
                raise RuntimeError(
                    "Fresh tuned native tool smoke failed; no evaluator or retry will run"
                )
            credentials = [sandbox.create_connect_token(port=8000) for sandbox in sandboxes]
            evaluator = modal.Sandbox.create(
                "sleep",
                str(args.eval_timeout_seconds),
                app=app,
                image=eval_image,
                timeout=args.eval_timeout_seconds,
                cpu=(4, 8),
                memory=(8192, 16384),
                volumes={"/results": results.with_mount_options(sub_path="/" + args.results_path)},
                outbound_policy=modal.OutboundPolicy(routes=[modal.OutboundRoute.any().block()]),
                env={
                    "PYTHONPATH": "/upstream:/upstream/src",
                    "NO_PROXY": "base-proxy,tuned-proxy,localhost,127.0.0.1",
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                },
            )
            sandboxes.append(evaluator)
            identity = json.dumps(
                {
                    "manifest_sha256": MANIFEST_SHA256,
                    "upstream_commit": UPSTREAM_COMMIT,
                    "base_revision": REVISION,
                    "checkpoint_volume": args.staging_volume if args.blob_uri else args.volume,
                    "checkpoint": checkpoint_path,
                    "checkpoint_tree_sha256": checkpoint_digest,
                    "blob_uri": args.blob_uri,
                    "blob_sha256": args.blob_sha256,
                    "blob_checkpoint": args.blob_checkpoint,
                    "server_image_id": args.server_image_id,
                    "eval_image_id": args.eval_image_id,
                    "proxy_image_id": args.proxy_image_id,
                    "vllm_version": "0.25.0",
                    "transformers_version": "5.8.1",
                    "gpu": args.gpu,
                    "base_server_command": server_command(MODEL, "base", revision=REVISION),
                    "tuned_server_command": server_command(
                        "/checkpoint/" + checkpoint_path, "tuned"
                    ),
                    "evaluator_sha256": hashlib.sha256(EVALUATOR.read_bytes()).hexdigest(),
                    "wrapper_sha256": hashlib.sha256(WRAPPER.read_bytes()).hexdigest(),
                    "max_tokens": max_tokens,
                    "workers_per_arm": args.workers_per_arm,
                },
                sort_keys=True,
            )
            identity_process = evaluator.exec(
                "python",
                "-c",
                r"""
import pathlib, sys
p = pathlib.Path("/results/run-identity.json")
value = sys.argv[1]
if p.exists():
    if p.read_text() != value:
        raise SystemExit("Resume identity mismatch")
else:
    if any(p.parent.iterdir()):
        raise SystemExit("Existing results lack a run identity; refusing unsafe resume")
    with p.open("x") as f:
        f.write(value)
""",
                identity,
                timeout=args.request_timeout_seconds,
                stdout=StreamType.STDOUT,
                stderr=StreamType.STDOUT,
            )
            if identity_process.wait():
                raise RuntimeError("Results volume identity check failed")
            for arm, credential in zip(("base", "tuned"), credentials):
                parsed = urlsplit(credential.url)
                if (
                    parsed.scheme != "https"
                    or not parsed.hostname
                    or parsed.username
                    or parsed.password
                ):
                    raise RuntimeError("Unexpected Sandbox Connect URL")
                evaluator._experimental_sidecars.create(
                    "python",
                    "-c",
                    PROXY,
                    name=arm + "-proxy",
                    image=proxy_image,
                    secrets=[
                        modal.Secret.from_dict(
                            {
                                "TARGET": credential.url,
                                "TOKEN": credential.token,
                                "REQUEST_TIMEOUT": str(args.request_timeout_seconds),
                            }
                        )
                    ],
                    outbound_domain_allowlist=[parsed.hostname],
                )
            ready = evaluator.exec(
                "python",
                "-c",
                r"""
import sys, time, urllib.request
end = time.monotonic() + int(sys.argv[1])
for name in ("base", "tuned"):
    while time.monotonic() < end:
        try:
            with urllib.request.urlopen("http://" + name + "-proxy:8000/v1/models", timeout=5) as r:
                if r.status == 200: break
        except Exception: time.sleep(2)
    else: raise SystemExit("Proxy readiness timed out")
""",
                str(args.startup_timeout_seconds),
                timeout=args.startup_timeout_seconds + 5,
                stdout=StreamType.STDOUT,
                stderr=StreamType.STDOUT,
            )
            if ready.wait():
                raise RuntimeError("Private proxy readiness failed")
            process = evaluator.exec(
                *evaluator_command(
                    "http://base-proxy:8000",
                    "http://tuned-proxy:8000",
                    args.workers_per_arm,
                    max_tokens,
                ),
                timeout=args.eval_timeout_seconds,
                stdout=StreamType.STDOUT,
                stderr=StreamType.STDOUT,
            )
            status = process.wait()
            print(
                f"Evaluation exit status: {status}; results volume: {args.results_volume}/{args.results_path}",
                flush=True,
            )
            if status:
                raise RuntimeError("Evaluator failed; committed partial results may be resumed")
    finally:
        for sandbox in reversed(sandboxes):
            try:
                sandbox.terminate(wait=True)
            except Exception as exc:  # noqa: BLE001 - terminate every remaining sandbox
                print(f"Sandbox termination failed for {sandbox.object_id}: {exc}", flush=True)


def positive_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return result


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--volume", help="Existing private Modal checkpoint Volume")
    source.add_argument(
        "--blob-uri", help="Unsigned HTTPS RunPod output archive URI in <private-storage>"
    )
    parser.add_argument("--checkpoint", help="Volume-relative merged HF checkpoint directory")
    parser.add_argument(
        "--checkpoint-sha256",
        help="Canonical checkpoint tree SHA-256, required for live Volume source",
    )
    parser.add_argument("--blob-sha256", help="SHA-256 of the complete RunPod output archive")
    parser.add_argument(
        "--blob-checkpoint",
        help="Archive-relative checkpoint directory, normally src/<output>/merged-bf16",
    )
    parser.add_argument(
        "--blob-secret", help="Existing Modal Secret containing AZURE_STORAGE_SAS_TOKEN"
    )
    parser.add_argument(
        "--staging-volume", help="Existing private Modal Volume for imported checkpoint"
    )
    parser.add_argument(
        "--staging-path", help="Empty, dedicated relative Volume directory for this import"
    )
    parser.add_argument(
        "--blob-max-bytes", type=positive_int, help="Maximum compressed archive size"
    )
    parser.add_argument(
        "--blob-unpacked-max-bytes", type=positive_int, help="Maximum selected checkpoint size"
    )
    parser.add_argument(
        "--blob-timeout-seconds", type=positive_int, help="CPU import sandbox lifetime"
    )
    parser.add_argument(
        "--blob-hourly-usd", type=positive_float, help="Upper hourly rate for importer CPU and RAM"
    )
    parser.add_argument(
        "--hf-cache-volume",
        default="screencheck-lora-smoke",
        help="Existing private Volume for the base model's persistent HF cache",
    )
    parser.add_argument("--server-timeout-seconds", type=positive_int, required=True)
    parser.add_argument("--startup-timeout-seconds", type=positive_int, required=True)
    parser.add_argument("--eval-timeout-seconds", type=positive_int, required=True)
    parser.add_argument("--request-timeout-seconds", type=positive_int, required=True)
    parser.add_argument(
        "--smoke-timeout-seconds",
        type=positive_int,
        required=True,
        help="One-shot fresh tuned ScreenCheck train-split smoke deadline",
    )
    parser.add_argument("--workers-per-arm", type=int, default=16, choices=range(16, 33))
    parser.add_argument("--gpu", choices=("A100-80GB", "H100"), default="A100-80GB")
    parser.add_argument("--results-volume", help="Existing private results Volume")
    parser.add_argument(
        "--results-path", help="Dedicated volume-relative run directory; reused on resume"
    )
    parser.add_argument(
        "--server-image-id", help="Prebuilt CUDA image ID with vLLM 0.25.0 and Transformers 5.8.1"
    )
    parser.add_argument(
        "--eval-image-id", help="Prebuilt Python image ID with Git, NumPy and SciPy"
    )
    parser.add_argument("--proxy-image-id", help="Prebuilt Python image ID with CA certificates")
    parser.add_argument(
        "--authorize-live", action="store_true", help="Attest separate capped launch authorization"
    )
    parser.add_argument(
        "--accept-unverified-transport",
        action="store_true",
        help="Attest review of untested sidecar and authenticated public Connect endpoints",
    )
    parser.add_argument(
        "--server-hourly-usd",
        type=positive_float,
        required=True,
        help="Authorized upper hourly rate per server, including maximum CPU and RAM",
    )
    parser.add_argument(
        "--eval-hourly-usd",
        type=positive_float,
        required=True,
        help="Authorized upper hourly evaluator rate, including CPU and RAM",
    )
    parser.add_argument(
        "--proxy-budget-usd",
        type=positive_float,
        required=True,
        help="Additional reserved proxy allowance; sidecars share evaluator CPU and RAM",
    )
    parser.add_argument(
        "--ancillary-budget-usd",
        type=positive_float,
        required=True,
        help="Reserved allowance for image build, transfer, storage and other charges",
    )
    parser.add_argument("--max-spend-usd", type=positive_float, required=True)
    args = parser.parse_args()

    def safe_relative(value: str | None) -> bool:
        return bool(
            value
            and not value.startswith("/")
            and "\\" not in value
            and all(part not in ("", ".", "..") for part in value.split("/"))
        )

    if args.volume:
        if (
            not args.volume.strip()
            or not safe_relative(args.checkpoint)
            or any(
                (
                    args.blob_sha256,
                    args.blob_checkpoint,
                    args.blob_secret,
                    args.staging_volume,
                    args.staging_path,
                    args.blob_max_bytes,
                    args.blob_unpacked_max_bytes,
                    args.blob_timeout_seconds,
                    args.blob_hourly_usd,
                )
            )
        ):
            parser.error("Volume source requires a safe checkpoint path and no Blob-only options")
    else:
        parsed = urlsplit(args.blob_uri)
        components = parsed.path.split("/")[1:]
        if (
            parsed.scheme != "https"
            or parsed.netloc != "<private-storage>"
            or parsed.query
            or parsed.fragment
            or not parsed.path.startswith("/vault/")
            or not re.fullmatch(r"/[A-Za-z0-9._/-]+", parsed.path)
            or any(not part or ".." in part or part.startswith("-") for part in components)
            or len(parsed.path) > 512
        ):
            parser.error(
                "Blob URI must be an unsigned HTTPS URI in the existing vault account with a safe Blob name"
            )
        if (
            not re.fullmatch(r"[0-9a-f]{64}", args.blob_sha256 or "")
            or not safe_relative(args.blob_checkpoint)
            or not safe_relative(args.staging_path)
            or not all(
                (
                    args.blob_secret,
                    args.staging_volume,
                    args.blob_max_bytes,
                    args.blob_unpacked_max_bytes,
                    args.blob_timeout_seconds,
                    args.blob_hourly_usd,
                )
            )
            or args.checkpoint
            or args.checkpoint_sha256
        ):
            parser.error(
                "Blob source requires archive SHA-256, archive checkpoint path, secret, staging volume/path, byte limits, timeout and importer rate; no Volume checkpoint options"
            )
    checkpoint = PurePosixPath("model" if args.blob_uri else args.checkpoint)
    if args.startup_timeout_seconds >= args.server_timeout_seconds:
        parser.error("Startup timeout must be shorter than the server lifetime")
    if args.smoke_timeout_seconds >= args.server_timeout_seconds:
        parser.error("Smoke timeout must be shorter than the server lifetime")
    if args.max_spend_usd > 5:
        parser.error("This runner's per-launch ceiling cannot exceed the approved ceiling including smoke")
    max_tokens = 4096
    if args.mode == "live":
        if not all(
            (
                args.results_volume,
                args.results_path,
                args.server_image_id,
                args.eval_image_id,
                args.proxy_image_id,
                args.authorize_live,
                args.accept_unverified_transport,
            )
        ):
            parser.error(
                "Live mode requires existing results volume/path, three prebuilt image IDs, authorization and transport acknowledgment"
            )
        if args.volume and not re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_sha256 or ""):
            parser.error(
                "Volume checkpoint tree digest must be 64 lowercase hexadecimal characters"
            )
        result_path = PurePosixPath(args.results_path)
        if result_path.is_absolute() or not result_path.parts or ".." in result_path.parts:
            parser.error("Results path must be a safe volume-relative directory")
        if args.results_volume == (args.staging_volume if args.blob_uri else args.volume):
            parser.error("Results must use a separate Volume from the private checkpoint")
        if args.blob_uri and args.staging_volume == args.hf_cache_volume:
            parser.error("Blob staging must use a separate Volume from the base cache")
    manifest = verify_inputs(args.upstream)
    stub_wiring(
        server_command(MODEL, "base", revision=REVISION),
        server_command("/checkpoint/" + CHECKPOINT_SENTINEL, "tuned"),
        evaluator_command(
            "http://127.0.0.1:18000", "http://127.0.0.1:18001", args.workers_per_arm, max_tokens
        ),
        args.workers_per_arm,
        max_tokens,
    )
    max_compute = (
        2 * args.server_timeout_seconds * args.server_hourly_usd
        + args.eval_timeout_seconds * args.eval_hourly_usd
        + (args.blob_timeout_seconds or 0) * (args.blob_hourly_usd or 0)
    ) / 3600
    budget = max_compute + args.proxy_budget_usd + args.ancillary_budget_usd
    # This is a token-volume illustration, not a measured lower throughput bound.
    screen_episodes = sum(episode["suite"] == "screencheck" for episode in manifest["episodes"])
    if not screen_episodes:
        raise ValueError("Frozen manifest contains no ScreenCheck episodes")
    tokens_per_arm = (
        screen_episodes * 3 * manifest["max_turns"] * manifest["sampling"]["max_tokens"]
    )
    slow_hours = tokens_per_arm * (1 / 5.14 + 1 / 2.96) / 3600
    fast_hours = tokens_per_arm * (1 / 14.25 + 1 / 8.85) / 3600
    plan = {
        "mode": args.mode,
        "manifest_sha256": MANIFEST_SHA256,
        "upstream_commit": UPSTREAM_COMMIT,
        "dry_run_stub": "passed command wiring only; no server or evaluator was run",
        "images": "nvidia/cuda:12.9.0-devel-ubuntu22.04; Python 3.12; vllm 0.25.0; transformers 5.8.1; scipy >=1.14",
        "server_resources": {
            "gpu": args.gpu,
            "cpu_request_limit": [4, 8],
            "memory_mib_request_limit": [32768, 65536],
        },
        "evaluator_environment": {"PYTHONPATH": "/upstream:/upstream/src"},
        "sampling": {
            "temperature": 0,
            "top_p": 1.0,
            "manifest_max_tokens": 4096,
            "effective_max_tokens": max_tokens,
            "token_cap_evidence": "Prior persisted usage lacks completion-token counts; p99.9 is unavailable.",
        },
        "model_containers": [
            server_command(MODEL, "base", revision=REVISION),
            server_command("/checkpoint/" + str(checkpoint), "tuned"),
        ],
        "private_volume": args.staging_volume if args.blob_uri else args.volume,
        "checkpoint_mount": "/checkpoint",
        "blob_source": (
            {
                "uri": args.blob_uri,
                "archive_sha256": args.blob_sha256,
                "archive_checkpoint": args.blob_checkpoint,
                "staging_path": args.staging_path,
                "compressed_max_bytes": args.blob_max_bytes,
                "checkpoint_max_bytes": args.blob_unpacked_max_bytes,
            }
            if args.blob_uri
            else None
        ),
        "base_hf_cache": {
            "volume": args.hf_cache_volume,
            "volume_sub_path": "/huggingface",
            "mount": "/hf-cache",
            "HF_HOME": "/hf-cache",
        },
        "checkpoint_tree_sha256": args.checkpoint_sha256,
        "checkpoint_digest_contract": "Before loading tuned weights, hash all regular files in sorted POSIX-relative-name order: SHA-256 of each name's 8-byte big-endian byte length, UTF-8 name, 8-byte big-endian file size, and 32-byte SHA-256 content digest. Symlinks are refused.",
        "evaluator_mounts": {
            UPSTREAM_IMAGE_PATH: str(args.upstream),
            "/paired_eval.py": str(EVALUATOR),
            "/screencheck_native_tools.py": str(WRAPPER),
            "/final_holdout.json": str(MANIFEST),
            "/final_holdout.sha256": str(CHECKSUM),
        },
        "driver_assets": {
            "planned_mount": UPSTREAM_IMAGE_PATH,
            "ignore_patterns": [],
            "tracked_files": list(DRIVER_ASSETS),
        },
        "evaluator_command_stub_endpoints": evaluator_command(
            "http://127.0.0.1:18000", "http://127.0.0.1:18001", args.workers_per_arm, max_tokens
        ),
        "timeouts_seconds": {
            "each_server": args.server_timeout_seconds,
            "readiness": args.startup_timeout_seconds,
            "evaluator": args.eval_timeout_seconds,
            "request": args.request_timeout_seconds,
            "smoke": args.smoke_timeout_seconds,
            "blob_import": args.blob_timeout_seconds,
        },
        "compute_ceiling_if_rates_and_timeouts_hold_usd": max_compute,
        "proxy_allowance_usd": args.proxy_budget_usd,
        "with_ancillary_allowance_usd": budget,
        "authorized_max_usd": args.max_spend_usd,
        "rate_context": "Obtain current rates and authorization before launch.",
        "illustrative_token_assumptions": {
            "frozen_manifest_episodes": 92,
            "screencheck_episodes": screen_episodes,
            "seeds": 3,
            "arms": 2,
            "turns_per_episode": 60,
            "output_tokens_per_turn": 4096,
            "sequential_completion_hours_at_slow_observed_rates": slow_hours,
            "sequential_completion_hours_at_fast_observed_rates": fast_hours,
            "startup_seconds_observed": 324.917,
            "caveat": "325 s includes image build and provisioning in one prior smoke, not a bound; observed base/tuned 5.14/2.96 and 14.25/8.85 tokens/s were two 36-token requests including processing. Full-length generation, tool calls, retries, input processing and multi-turn behavior may differ.",
        },
        "budget_caveat": "Conditional estimate only: rates must include maximum allocated resources, and provider lifetimes must be enforced. Ancillary allowance is not a provider cap; builds, storage, transfers, delayed billing and other charges may exceed it. No finite cost or completion guarantee without strict time and billing limits.",
        "security": "Evaluator egress is blocked and its proxy addresses are private. Fixed-destination Sidecars hold Connect tokens; model endpoints are public HTTPS protected by bearer tokens. This beta transport is untested and needs review before live use.",
        "resume": "Results use a separate Volume and per-arm episode checkpoints; background commits can lag, so abrupt termination can lose recent records. Blob resumes must use a new empty staging path and re-import the same archive. Never run concurrent writers on the same results path.",
    }
    print(json.dumps(plan, indent=2))
    if budget > args.max_spend_usd:
        raise SystemExit("Conditional budget exceeds supplied maximum; launch is not authorized")
    if args.mode == "live":
        launch(args, max_tokens)


if __name__ == "__main__":
    main()
