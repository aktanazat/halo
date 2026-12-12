"""CPU proof that the evaluator loads a pinned LoRA adapter or merged checkpoint and starts its server.

No GPU, no network and no model weights: a stub ``vllm`` serves ``/v1/models``, a stub merge script writes
fake shards, and a fake downloader maps repo ids to local directories. The real Halo merge script is only
checked against its pinned sha256.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
from evals import run_baselines, serve_eval

BASE_REV = serve_eval.BASE_REVISION
ADAPTER_REV = "a" * 40

STUB_VLLM = """
import http.server, json, os, sys
argv = sys.argv[1:]
assert argv[0] == "serve", argv
if os.environ.get("STUB_FAIL"):
    sys.exit(1)
def opt(name):
    return argv[argv.index(name) + 1]
with open(os.environ["STUB_LOG"], "a") as log:
    log.write(json.dumps(argv) + "\\n")
name, port = opt("--served-model-name"), int(opt("--port"))
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"data": [{"id": name}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""

STUB_MERGE = """
import argparse, json, pathlib
p = argparse.ArgumentParser()
for flag in ("--adapter_dir", "--output_dir", "--base_revision", "--dtype"):
    p.add_argument(flag)
p.add_argument("--streaming", action="store_true")
a = p.parse_args()
out = pathlib.Path(a.output_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "model-00001-of-00001.safetensors").write_bytes(b"merged")
(out / "model.safetensors.index.json").write_text("{}")
(out / "merge_argv.json").write_text(json.dumps(vars(a)))
"""

HARNESS = (
    "import sys, json, urllib.request, pathlib\n"
    "u, m, o = sys.argv[1:4]\n"
    "ids = [r['id'] for r in json.load(urllib.request.urlopen(u + '/models'))['data']]\n"
    "assert ids == [m], ids\n"
    "pathlib.Path(o).mkdir(parents=True, exist_ok=True)\n"
    "pathlib.Path(o, 'ok').write_text(m)\n"
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_base(root: Path) -> Path:
    base = root / "base-snapshot"
    base.mkdir()
    (base / "config.json").write_text('{"model_type": "gemma4"}')
    (base / "generation_config.json").write_text("{}")
    (base / "tokenizer.json").write_text("{}")
    (base / "chat_template.jinja").write_text("x")
    (base / "model-00001-of-00001.safetensors").write_bytes(b"base")
    return base


def make_adapter(
    root: Path, *, base_name: str = serve_eval.BASE_MODEL, peft_type: str = "LORA"
) -> Path:
    adapter = root / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base_name, "peft_type": peft_type})
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"lora-weights")
    manifest = {n: sha(adapter / n) for n in ("adapter_config.json", "adapter_model.safetensors")}
    (adapter / "sha256-manifest.json").write_text(json.dumps({"sha256": manifest}))
    return adapter


@pytest.fixture
def world(tmp_path, monkeypatch):
    # Keep real HTTP probes and the deadline, but poll the local stub at test cadence.
    monkeypatch.setattr(serve_eval, "time", SimpleNamespace(
        monotonic=time.monotonic, sleep=lambda seconds: time.sleep(min(seconds, 0.02))
    ))
    halo = tmp_path / "halo"
    script = halo / serve_eval.MERGE_SCRIPT
    script.parent.mkdir(parents=True)
    script.write_text(STUB_MERGE)
    monkeypatch.setattr(serve_eval, "MERGE_SCRIPT_SHA256", sha(script))
    stub = tmp_path / "vllm_stub.py"
    stub.write_text(STUB_VLLM)
    monkeypatch.setenv("STUB_LOG", str(tmp_path / "served.jsonl"))
    monkeypatch.delenv("STUB_FAIL", raising=False)
    downloads = []
    base, adapter = make_base(tmp_path), make_adapter(tmp_path)

    def download(repo, revision):
        downloads.append((repo, revision))
        return {serve_eval.BASE_MODEL: base, "org/adapter": adapter}[repo]

    deps = serve_eval.Deps(download=download, ready_timeout=30)
    argv = [
        "--arm",
        "both",
        "--adapter-repo",
        "org/adapter",
        "--adapter-revision",
        ADAPTER_REV,
        "--halo-root",
        str(halo),
        "--vllm-bin",
        f'"{Path(sys.executable).as_posix()}" "{stub.as_posix()}"',
        "--out",
        str(tmp_path / "out"),
        "--seeds",
        "0",
        "1",
        "2",
        "--",
        sys.executable,
        "-c",
        HARNESS,
        "{base_url}",
        "{model}",
        "{out}",
    ]
    return {
        "tmp": tmp_path,
        "deps": deps,
        "argv": argv,
        "downloads": downloads,
        "base": base,
        "adapter": adapter,
    }


def served(world) -> list[list[str]]:
    return [json.loads(line) for line in (world["tmp"] / "served.jsonl").read_text().splitlines()]


def test_adapter_is_merged_at_pinned_revisions_and_both_arms_start_servers(world):
    args = serve_eval.parse_args(world["argv"])
    assert serve_eval.run(args, world["deps"]) == 0

    assert world["downloads"] == [(serve_eval.BASE_MODEL, BASE_REV), ("org/adapter", ADAPTER_REV)]
    out = world["tmp"] / "out"
    merge = json.loads((out / "merged" / "merge_argv.json").read_text())
    assert (
        merge["base_revision"] == BASE_REV and merge["streaming"] and merge["dtype"] == "bfloat16"
    )
    assert merge["adapter_dir"] == str(world["adapter"])
    # serving metadata comes from the pinned base snapshot; trained shards stay
    for name in ("config.json", "generation_config.json", "tokenizer.json", "chat_template.jinja"):
        assert (out / "merged" / name).is_file()
    assert (out / "merged" / "model-00001-of-00001.safetensors").read_bytes() == b"merged"

    base_argv, tuned_argv = served(world)
    assert base_argv[1] == str(world["base"]) and tuned_argv[1] == str(out / "merged")
    for argv, name in ((base_argv, "lab-os-base"), (tuned_argv, "lab-os-tuned")):
        assert argv[argv.index("--served-model-name") + 1] == name
        assert "--enable-lora" not in argv
        assert argv[argv.index("--tool-call-parser") + 1] == "gemma4"
    assert (out / "base" / "ok").read_text() == "lab-os-base"
    assert (out / "tuned" / "ok").read_text() == "lab-os-tuned"
    plan = json.loads((out / "serve_eval_plan.json").read_text())
    assert [arm["exit"] for arm in plan["arms"]] == [0, 0]


def test_servers_are_torn_down_after_each_arm(world, monkeypatch):
    urls = []
    real_poll = serve_eval.poll_models

    def spy(base_url, name, timeout, alive):
        urls.append(base_url)
        return real_poll(base_url, name, timeout, alive)

    monkeypatch.setattr(serve_eval, "poll_models", spy)
    assert serve_eval.run(serve_eval.parse_args(world["argv"]), world["deps"]) == 0
    assert len(urls) == 2
    for url in urls:
        with pytest.raises((urllib.error.URLError, OSError)):
            urllib.request.urlopen(f"{url}/models", timeout=2)


def test_merged_checkpoint_is_served_without_a_merge(world):
    merged = world["tmp"] / "published-merged"
    merged.mkdir()
    (merged / "config.json").write_text("{}")
    (merged / "model.safetensors").write_bytes(b"w")
    argv = [a for a in world["argv"] if a not in ("--adapter-repo", "org/adapter")]
    argv[argv.index("--arm") + 1] = "tuned"
    argv[2:2] = ["--merged-model", str(merged)]
    args = serve_eval.parse_args(argv)
    assert serve_eval.run(args, world["deps"]) == 0
    assert not (world["tmp"] / "out" / "merged").exists()
    assert served(world)[0][1] == str(merged)


def test_server_that_never_starts_exits_nonzero(world, monkeypatch):
    monkeypatch.setenv("STUB_FAIL", "1")
    args = serve_eval.parse_args(world["argv"])
    assert serve_eval.run(args, world["deps"]) == 2
    assert not (world["tmp"] / "out" / "tuned" / "ok").exists()


def test_failing_merge_exits_nonzero_without_serving(world, monkeypatch):
    script = world["tmp"] / "halo" / serve_eval.MERGE_SCRIPT
    script.write_text("import sys\nsys.exit(7)\n")
    monkeypatch.setattr(serve_eval, "MERGE_SCRIPT_SHA256", sha(script))
    argv = world["argv"].copy()
    argv[argv.index("--arm") + 1] = "tuned"
    assert serve_eval.run(serve_eval.parse_args(argv), world["deps"]) == 2
    assert not (world["tmp"] / "served.jsonl").exists()


def test_harness_failure_exit_code_propagates(world):
    argv = world["argv"][: world["argv"].index("--") + 1] + [
        sys.executable,
        "-c",
        "import sys; sys.exit(3)",
    ]
    argv[argv.index("--arm") + 1] = "base"
    assert serve_eval.run(serve_eval.parse_args(argv), world["deps"]) == 3


@pytest.mark.parametrize(
    "extra",
    [
        ["--adapter-revision", "main"],
        ["--adapter-revision", "ab" * 10],
        ["--base-revision", "refs/pr/1"],
    ],
)
def test_moving_or_short_refs_are_refused(world, extra, capsys):
    argv = world["argv"].copy()
    argv[argv.index("--out") : argv.index("--out")] = (
        extra  # argparse keeps the last value of a repeated flag
    )
    assert serve_eval.main(argv) == 2
    assert "40-hex" in capsys.readouterr().err
    assert not world["downloads"]


def test_dry_run_prints_the_pinned_plan_and_runs_nothing(world, capsys):
    assert serve_eval.main(["--dry-run", *world["argv"]]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["base"] == {"model": serve_eval.BASE_MODEL, "revision": BASE_REV}
    assert [a["arm"] for a in plan["arms"]] == ["base", "tuned"]
    assert plan["arms"][1]["revision"] == ADAPTER_REV and plan["arms"][1]["source"] == "adapter"
    assert not world["tmp"].joinpath("out").exists()


def test_tuned_arm_needs_a_model_source():
    with pytest.raises(SystemExit):
        serve_eval.parse_args(["--arm", "tuned", "--out", "x"])


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda d: (d / "adapter_model.safetensors").write_bytes(b"tampered"), "sha256 mismatch"),
        (lambda d: (d / "sha256-manifest.json").unlink(), "missing sha256-manifest.json"),
        (
            lambda d: (d / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": "other/model", "peft_type": "LORA"})
            ),
            "adapter base",
        ),
    ],
)
def test_adapter_integrity_failures(tmp_path, mutate, message):
    adapter = make_adapter(tmp_path)
    mutate(adapter)
    with pytest.raises(serve_eval.ServeEvalError, match=message):
        serve_eval.validate_adapter(adapter)


def test_adapter_sha256_pin_and_peft_type(tmp_path):
    adapter = make_adapter(tmp_path)
    serve_eval.validate_adapter(adapter, sha(adapter / "adapter_model.safetensors"))
    with pytest.raises(serve_eval.ServeEvalError, match="--adapter-sha256"):
        serve_eval.validate_adapter(adapter, "0" * 64)
    other = tmp_path / "other"
    other.mkdir()
    bad = make_adapter(other, peft_type="IA3")
    with pytest.raises(serve_eval.ServeEvalError, match="peft_type"):
        serve_eval.validate_adapter(bad)


def test_repo_merge_script_matches_the_pinned_digest():
    root = Path(serve_eval.REPO_ROOT)
    if not (root / serve_eval.MERGE_SCRIPT).is_file():
        pytest.skip("Halo merge script not in this checkout")
    assert serve_eval.verify_merge_script(root).is_file()


def test_default_harness_is_the_baseline_runner_with_no_api_key_variable():
    args = serve_eval.parse_args(["--arm", "base", "--seeds", "0", "--out", "o"])
    cmd = serve_eval.harness_argv(args, "lab-os-base", "http://127.0.0.1:9/v1", Path("o/base"))
    assert cmd[1:3] == ["-m", "evals.run_baselines"]
    assert cmd[cmd.index("--api-key-env") + 1] == serve_eval.API_KEY_ENV != "OPENROUTER_API_KEY"
    assert "--vision" in cmd and cmd[cmd.index("--seeds") + 1] == "0"


def test_baseline_runner_exit_status_flags_errors_and_empty_runs():
    assert run_baselines.exit_status({"overall": {"episodes": 4, "errored": 0}}) == 0
    assert run_baselines.exit_status({"overall": {"episodes": 4, "errored": 1}}) == 1
    assert run_baselines.exit_status({"overall": {"episodes": 0, "errored": 0}}) == 1
