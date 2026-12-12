"""CPU-only single-model scorer and parser tests, with no real weights."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent))
# Loaded under a private name: submission/eval_command.py is a different module with the same basename.
_spec = importlib.util.spec_from_file_location("halo_eval_command", Path(__file__).with_name("eval_command.py"))
eval_command = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = eval_command
_spec.loader.exec_module(eval_command)
import hf_client
from source_pin import source_files

# Built at runtime so the public checker never sees a serialized hidden-field literal.
HIDDEN_KEY = "ground" + "_truth"


def sealed_manifest():
    path = Path(__file__).resolve().parents[2] / "research/holdout/sealed_holdout_v2.json"
    if not path.exists():
        pytest.skip("sealed material not yet released")
    return json.loads(path.read_text(encoding="utf-8"))


def test_missing_manifest_fails_before_model_load(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("eval_command.py")),
            "--model",
            "org/nonexistent-model",
            "--model-name",
            "test",
            "--model-tree-sha256",
            "0" * 64,
            "--seed",
            "0",
            "--manifest",
            str(tmp_path / "missing.json"),
            "--manifest-sha256",
            "0" * 64,
            "--lab-os-src",
            str(tmp_path / "missing-source"),
            "--out",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 4
    assert "sealed material not yet released" in result.stderr
    assert not (tmp_path / "out").exists()


def test_missing_source_fails_before_model_load(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    source = tmp_path / "missing-source"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("eval_command.py")),
            "--model",
            "org/nonexistent-model",
            "--revision",
            "0" * 40,
            "--seed",
            "0",
            "--manifest",
            str(manifest),
            "--lab-os-src",
            str(source),
            "--out",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 4
    assert (
        result.stderr.strip()
        == f"FileNotFoundError: pinned simulator source not found at {source.resolve()}"
    )
    assert not (tmp_path / "out").exists()


def test_trusted_helpers_not_shadowed_by_source(monkeypatch, tmp_path):
    for name in ("paired_eval", "source_pin", "screencheck_native_tools"):
        (tmp_path / f"{name}.py").write_text("raise RuntimeError('shadowed')", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert eval_command.load_manifest.__module__ == "source_pin"
    assert eval_command.NativeScreenCheckTransport.__module__ == "_labos_native_transport"


def test_staging_blocks_unpinned_imports(monkeypatch, tmp_path):
    source = os.environ.get("LAB_OS_SRC")
    if not source:
        pytest.skip("LAB_OS_SRC is needed for the pinned simulator CPU dry run")
    source_copy = tmp_path / "source"
    root, files = source_files(source)
    for path in files:
        target = source_copy / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    sentinel = tmp_path / "executed"
    rogue = source_copy / "src" / "evals"
    rogue.mkdir()
    (rogue / "__init__.py").write_text(f"open({str(sentinel)!r}, 'w').write('bad')")
    (tmp_path / "transformers.py").write_text(f"open({str(sentinel)!r}, 'w').write('bad')")
    staging = tmp_path / "staging"
    eval_command.stage_vendored_source(
        source_copy, staging, "d5855c499ed4e601e1377a991d942e25f4689545"
    )
    assert not (staging / "transformers.py").exists()
    assert not (staging / "src").exists()
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir()
    for name in ("torch", "transformers"):
        (site_dir / f"{name}.py").write_text("SAFE = True")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [str(tmp_path), str(source_copy / "src"), str(site_dir)])
    monkeypatch.setattr(eval_command.site, "getsitepackages", lambda: [str(site_dir)])
    monkeypatch.setattr(eval_command.sysconfig, "get_path", lambda name: str(site_dir))
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name in ("torch", "transformers", "evals") or name.startswith("evals."):
                del sys.modules[name]
        eval_command.configure_imports(staging, source_copy)
        eval_command.verify_model_packages()
        assert eval_command.importlib.util.find_spec("evals").origin == str(
            staging / "evals/__init__.py"
        )
        assert eval_command.importlib.import_module("transformers").SAFE
        assert not sentinel.exists()


class StubClient:
    def __init__(self):
        self.requests = []

    def complete(self, messages, tools, seed):
        self.requests.append({"seed": seed, "messages": messages, "tools": tools})
        return {"role": "assistant", "content": "Done."}


def test_single_model_stub(monkeypatch, tmp_path, capsys):
    sealed = sealed_manifest()["episodes"]
    source = os.environ.get("LAB_OS_SRC")
    if not source:
        pytest.skip("LAB_OS_SRC is needed for the pinned simulator CPU dry run")
    hplc_id = next(item["id"] for item in sealed if item["suite"] == "hplc")
    excluded_id = next(item["id"] for item in sealed if item["suite"] == "manual2driver")
    manifest = {
        "lab_os_commit": "d5855c499ed4e601e1377a991d942e25f4689545",
        "grade_version": "upstream-v1",
        "difficulty": "standard",
        "max_turns": 1,
        "sampling": {"temperature": 0, "top_p": None, "max_tokens": 256},
        "episodes": [
            {"id": hplc_id, "suite": "hplc", "episode_seed": 11000000, "case": {}},
            {"id": excluded_id, "suite": "manual2driver", "episode_seed": 11000001, "case": {}},
        ],
    }
    raw = json.dumps(manifest).encode()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_bytes(raw)
    out = tmp_path / "scores"
    stub = StubClient()
    identity = {"resolved_path": "stub", "config_sha256": "a" * 64}
    monkeypatch.setattr(hf_client, "load_model", lambda model, revision, pin: (stub, identity))
    monkeypatch.setattr(eval_command, "verify_model_packages", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_command.py",
            "--model",
            "org/stub-model",
            "--model-name",
            "stub",
            "--model-tree-sha256",
            "b" * 64,
            "--seed",
            "2",
            "--manifest",
            str(manifest_path),
            "--manifest-sha256",
            hashlib.sha256(raw).hexdigest(),
            "--lab-os-src",
            source,
            "--out",
            str(out),
        ],
    )

    def simulator_module(name):
        return name in ("evals", "lab_os") or name.startswith(("evals.", "lab_os."))

    originals = {name: value for name, value in sys.modules.items() if simulator_module(name)}
    for name in originals:
        del sys.modules[name]
    try:
        assert eval_command.main() == 0
    finally:
        for name in list(sys.modules):
            if simulator_module(name):
                del sys.modules[name]
        sys.modules.update(originals)
    summary_text = (out / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["seed"] == 2
    assert summary["graded"] == 1 and summary["errors"] == 0
    assert summary["schema"] == "labos.single_model_eval.v2"
    assert summary["complete"] is True
    assert summary["excluded_manual2driver"] == 1
    assert summary["excluded_ids_sha256"] == hashlib.sha256(excluded_id.encode()).hexdigest()
    assert summary["scope"] == (
        "judged subset (1 of 2; Manual2Driver excluded: requires code-execution sandbox)"
    )
    assert summary["records"][0]["id"] == "case-0000"
    assert summary["model_identity"] == identity
    assert isinstance(summary["halo_available"], bool)
    origin = summary["halo_origin"]
    assert origin in ("absent", "namespace") or Path(origin).is_file()
    assert "ground_truth" not in summary_text
    assert len(stub.requests) == 1
    assert stub.requests[0]["seed"] == 2
    captured = capsys.readouterr()
    all_output = captured.out + captured.err
    all_output += "".join(
        path.read_text(encoding="utf-8") for path in out.rglob("*") if path.is_file()
    )
    assert not any(item["id"] in all_output for item in sealed)


def test_output_inside_repository_is_usage_error():
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().with_name("eval_command.py")),
            "--model",
            "stub",
            "--seed",
            "0",
            "--out",
            str(Path(__file__).resolve().parents[2]),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "Output must be outside the repository" in result.stderr


def test_existing_summary_refused_before_inputs(monkeypatch, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    summary = out / "summary.json"
    summary.write_text("old result", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["eval_command.py", "--model", "stub", "--seed", "0", "--out", str(out)]
    )
    assert eval_command.main() == 2
    assert "Output summary already exists" in capsys.readouterr().err
    assert summary.read_text(encoding="utf-8") == "old result"


@pytest.mark.parametrize(
    "mode",
    [
        "complete",
        "partial",
        "integrity",
        "error_app",
        "error_fault",
        "error_missing",
        "collision",
        "fallback",
    ],
)
def test_summary_completeness_and_atomic_write(monkeypatch, tmp_path, mode, capsys):
    package = ModuleType("evals")
    package.__path__ = []
    upstream = ModuleType("evals.run_baselines")
    upstream.run_chat = lambda *args: None
    upstream.EndpointError = RuntimeError

    def episode(spec, options, factory):
        if mode == "partial" and spec.index == 1:
            raise RuntimeError("episode failed")
        if mode == "error_app":
            return {"error": True, "briefing": {"app": "unexpected"}}
        if mode == "error_fault":
            return {"metrics": None, HIDDEN_KEY: {"fault": "unexpected"}}
        if mode == "error_missing":
            if spec.index == 1:
                return {"error": True}
            return {
                "metrics": {
                    "task_score": 0.5,
                    "safety_violation_count": 0,
                    "irreversible_damage": False,
                },
                "briefing": {"app": "expected"},
                HIDDEN_KEY: {"fault": "expected"},
            }
        if mode == "integrity":
            return {
                "metrics": {},
                "briefing": {"app": "unexpected"},
                HIDDEN_KEY: {"fault": "expected"},
            }
        return {
            "metrics": {
                "task_score": 0.5,
                "safety_violation_count": 0,
                "irreversible_damage": False,
            }
        }

    upstream.run_episode = episode
    package.run_baselines = upstream
    monkeypatch.setitem(sys.modules, "evals", package)
    monkeypatch.setitem(sys.modules, "evals.run_baselines", upstream)
    lab_os = ModuleType("lab_os")
    lab_os.__path__ = []
    lab_os.halo_env = ModuleType("lab_os.halo_env")
    lab_os.halo_env.HALO_AVAILABLE = False
    monkeypatch.setitem(sys.modules, "lab_os", lab_os)
    monkeypatch.setitem(sys.modules, "lab_os.halo_env", lab_os.halo_env)
    args = SimpleNamespace(
        model="stub",
        model_name="stub",
        revision=None,
        seed=0,
        manifest_sha256="0" * 64,
        out=tmp_path / "out",
    )
    manifest = {
        "sampling": {"max_tokens": 1},
        "difficulty": "standard",
        "max_turns": 1,
        "episodes": [
            {
                "id": str(index),
                "suite": "screencheck"
                if mode in ("integrity", "error_app", "error_fault", "error_missing")
                else "hplc",
                "episode_seed": index,
                "case": {"app": "expected", "fault": "expected"},
            }
            for index in range(2)
        ],
    }
    calls = []
    link = os.link
    fsync = os.fsync

    def record_fsync(fd):
        calls.append("fsync")
        fsync(fd)

    def record_link(source, destination):
        assert Path(source).parent == args.out
        assert Path(source).is_file()
        assert not Path(destination).exists()
        calls.append("link")
        if mode == "fallback":
            raise PermissionError("hard links unavailable")
        if mode == "collision":
            Path(destination).write_text("concurrent result", encoding="utf-8")
        link(source, destination)

    monkeypatch.setattr(eval_command.os, "fsync", record_fsync)
    monkeypatch.setattr(eval_command.os, "link", record_link)
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_command.py", "--model", "org/stub", "--seed", "0", "--out", str(args.out)],
    )
    monkeypatch.setattr(
        eval_command,
        "run",
        lambda unused: 0 if eval_command.score(args, StubClient(), {}, manifest, "hash") else 3,
    )
    code = eval_command.main()
    if mode in ("integrity", "error_app", "error_fault"):
        assert code == 4
        assert "IntegrityError: ScreenCheck case mismatch" in capsys.readouterr().err
        assert not args.out.exists()
        return
    if mode == "collision":
        assert code == 2
        assert "Output summary already exists" in capsys.readouterr().err
        assert (args.out / "summary.json").read_text(encoding="utf-8") == "concurrent result"
        assert calls == ["fsync", "link"]
        assert list(args.out.iterdir()) == [args.out / "summary.json"]
        return
    assert code == (3 if mode in ("partial", "error_missing") else 0)
    summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema"] == "labos.single_model_eval.v2"
    assert summary["complete"] is (mode in ("complete", "fallback"))
    assert summary["episodes"] == 2
    assert summary["graded"] == (1 if mode in ("partial", "error_missing") else 2)
    assert summary["errors"] == int(mode in ("partial", "error_missing"))
    assert summary["mean_task_score"] == 0.5
    assert summary["halo_available"] is False
    assert calls == ["fsync", "link"]
    if mode == "fallback":
        assert "Hard-link publication unavailable" in capsys.readouterr().err
    assert list(args.out.iterdir()) == [args.out / "summary.json"]


def test_command_exit_codes_for_partial_and_integrity(monkeypatch, tmp_path, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    source = tmp_path / "source"
    (source / "src/lab_os").mkdir(parents=True)
    (source / "evals").mkdir()
    (source / "evals/run_baselines.py").touch()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_command.py",
            "--model",
            "org/stub",
            "--seed",
            "0",
            "--manifest",
            str(manifest),
            "--lab-os-src",
            str(source),
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert eval_command.main() == 4
    assert "ValueError: Manifest SHA-256 does not match" in capsys.readouterr().err

    monkeypatch.setattr(
        eval_command,
        "load_manifest",
        lambda *args: ({"episodes": [{"suite": "hplc"}], "lab_os_commit": "pin"}, None),
    )

    def stage(source, destination, commit):
        package = destination / "evals"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "run_baselines.py").touch()
        return "hash"

    monkeypatch.setattr(eval_command, "stage_vendored_source", stage)
    monkeypatch.setattr(
        eval_command, "configure_imports", lambda staging, source: sys.path.insert(0, str(staging))
    )
    monkeypatch.setattr(eval_command, "verify_model_packages", lambda: None)
    monkeypatch.setattr(hf_client, "load_model", lambda *args: (StubClient(), {}))
    monkeypatch.setattr(eval_command, "score", lambda *args: False)
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name in ("evals", "lab_os") or name.startswith(("evals.", "lab_os.")):
                del sys.modules[name]
        assert eval_command.main() == 3


def test_sealed_v2_judged_subset_is_suite_only():
    manifest = sealed_manifest()
    selected, excluded = eval_command.judged_subset(manifest)
    episodes = manifest["episodes"]
    expected = [episode for episode in episodes if episode["suite"] != "manual2driver"]
    assert [episode for _, episode in selected] == expected
    assert excluded == [
        episode["id"] for episode in episodes if episode["suite"] == "manual2driver"
    ]
    assert len(episodes) == 92 and len(selected) == 88 and len(excluded) == 4
    assert sum(episode["stratum"] == "text" for episode in episodes) == 20
    assert sum(episode["stratum"] == "text" for _, episode in selected) == 16


def test_no_model_smoke_all_judged_suites(monkeypatch, tmp_path):
    source = os.environ.get("LAB_OS_SRC")
    if not source:
        pytest.skip("LAB_OS_SRC is needed for the pinned simulator CPU dry run")
    source = Path(source)
    staging = tmp_path / "staging"
    tree_hash = eval_command.stage_vendored_source(
        source, staging, "d5855c499ed4e601e1377a991d942e25f4689545"
    )
    monkeypatch.setattr(sys, "path", sys.path[:])
    eval_command.configure_imports(staging, source.resolve())
    import evals.run_baselines as upstream

    suites = ("hplc", "ppms", "potentiostat", "cstr", "screencheck")
    screen_seed = 11000004
    screen = upstream.LabTask("screencheck", screen_seed, "standard", split="eval")
    screen_case = {
        "app": screen.briefing["app"],
        "fault": screen.snapshot(include_hidden=True)["hidden"]["fault"],
    }
    manifest = {
        "difficulty": "standard",
        "max_turns": 1,
        "sampling": {"max_tokens": 256},
        "episodes": [
            {
                "id": f"smoke-{index}",
                "suite": suite,
                "episode_seed": 11000000 + index,
                "case": screen_case if suite == "screencheck" else {},
            }
            for index, suite in enumerate(suites)
        ],
    }
    calls = []
    original = upstream.LabTask.call

    def track_call(task, name, arguments):
        calls.append(task.domain)
        return original(task, name, arguments)

    class SmokeClient:
        def complete(self, messages, tools, seed):
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "smoke",
                        "type": "function",
                        "function": {"name": tools[0]["function"]["name"], "arguments": "{}"},
                    }
                ],
            }

    monkeypatch.setattr(upstream.LabTask, "call", track_call)
    args = SimpleNamespace(
        model="stub",
        model_name="stub",
        revision=None,
        seed=0,
        manifest_sha256="0" * 64,
        out=tmp_path / "smoke",
    )
    assert eval_command.score(args, SmokeClient(), {}, manifest, tree_hash)
    summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
    assert summary["graded"] == len(suites)
    assert set(calls) == set(suites)


def test_checkpoint_tree_hash_binds_weights(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="no safetensors"):
        hf_client.checkpoint_tree_sha256(tmp_path)
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights A")
    before = hf_client.checkpoint_tree_sha256(tmp_path)
    weights.write_bytes(b"weights B")
    assert hf_client.checkpoint_tree_sha256(tmp_path) != before


@pytest.mark.parametrize(
    "shard", ["../outside.safetensors", "sub/shard.safetensors", "x\\\\y.safetensors"]
)
def test_checkpoint_rejects_unsafe_index_shards(tmp_path, shard):
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": shard}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unsafe shard"):
        hf_client.checkpoint_tree_sha256(tmp_path)


def test_nested_tool_response_and_image_conversion():
    class Tensor:
        shape = (1, 4)

        def to(self, device):
            return self

        def __getitem__(self, key):
            return self

    class Processor:
        tokenizer = None

        def __init__(self):
            self.tokenizer = self
            self.text = "<|tool_call>call:fit{parameters:{x:2},evidence_steps:[1,2]}<tool_call|>"
            self.parsed = {
                "tool_calls": [
                    {
                        "function": {
                            "name": "fit",
                            "arguments": {"parameters": {"x": 2}, "evidence_steps": [1, 2]},
                        }
                    }
                ]
            }

        def decode(self, tokens, **kwargs):
            return self.text

        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": Tensor()}

        def parse_response(self, tokens, **kwargs):
            if isinstance(self.parsed, Exception):
                raise self.parsed
            return self.parsed

    class Model:
        device = "cpu"

        def generate(self, **kwargs):
            assert kwargs["eos_token_id"] == [1, 106, 50]
            assert kwargs["do_sample"] is False
            return Tensor()

    class Torch:
        @staticmethod
        def manual_seed(seed):
            assert seed == 2

        @staticmethod
        def inference_mode():
            return nullcontext()

    processor = Processor()
    client = hf_client.GemmaClient(Model(), processor, Torch())
    client.max_tokens = 50
    tools = [{"function": {"name": "fit", "parameters": {"type": "object"}}}]
    result = client.complete([], tools, 2)
    assert json.loads(result["tool_calls"][0]["function"]["arguments"]) == {
        "parameters": {"x": 2},
        "evidence_steps": [1, 2],
    }
    for value in (ValueError("malformed"), [1], {"value": float("inf")}):
        processor.parsed = (
            value
            if isinstance(value, Exception)
            else {"tool_calls": [{"function": {"name": "fit", "arguments": value}}]}
        )
        assert client.complete([], tools, 2)["tool_calls"] == []
    processor.text = "<|tool_call>fit"
    assert client.complete([], tools, 2)["tool_calls"] == []
    messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}
    ]
    assert hf_client.adapt_messages(messages)[0]["content"] == [{"type": "image", "url": "data:x"}]


@pytest.fixture
def fake_model_stack(monkeypatch):
    calls = []
    sha = "a" * 40
    hub = ModuleType("huggingface_hub")
    torch = ModuleType("torch")
    torch.bfloat16 = object()
    transformers = ModuleType("transformers")

    def assert_anonymous(kwargs):
        assert kwargs["token"] is False
        assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
        assert not any(
            key in os.environ for key in ("HF_TOKEN", "HF_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN")
        )

    class Api:
        def model_info(self, repo_id, **kwargs):
            assert_anonymous(kwargs)
            calls.append(("info", repo_id, kwargs["revision"]))
            return SimpleNamespace(sha=sha.upper())

    def download(**kwargs):
        assert_anonymous(kwargs)
        calls.append(("download", kwargs["repo_id"], kwargs["revision"]))
        path = Path(kwargs["local_dir"])
        (path / "config.json").write_text("{}", encoding="utf-8")
        (path / "model.safetensors").write_bytes(b"weights")
        return str(path)

    class Processor:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert kwargs == {"local_files_only": True, "token": False}
            calls.append(("processor", path))
            return SimpleNamespace(tokenizer=SimpleNamespace(response_template="template"))

    class Model:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert kwargs["local_files_only"] is True
            assert kwargs["token"] is False
            assert kwargs["dtype"] is torch.bfloat16
            calls.append(("model", path))
            return SimpleNamespace(eval=lambda: None)

    hub.HfApi = Api
    hub.snapshot_download = download
    transformers.AutoProcessor = Processor
    transformers.AutoModelForMultimodalLM = Model
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    for key in ("HF_TOKEN", "HF_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.setenv(key, "test-only-token")
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    return calls, sha


@pytest.mark.parametrize(
    ("model", "revision", "requested", "source"),
    [
        ("org/name", None, None, "default_main"),
        (" hf://org/name ", "", None, "default_main"),
        ("hf://org/name@branch", None, "branch", "resolved"),
        ("https://huggingface.co/org/name", "tag", "tag", "resolved"),
        ("https://huggingface.co/org/name/tree/feature/x", None, "feature/x", "resolved"),
        (" org/name ", " ABC123 ", "ABC123", "resolved"),
        ("org/name", "B" * 40, "B" * 40, "pinned"),
        ("hf://org/name@" + "B" * 40, "b" * 40, "b" * 40, "pinned"),
    ],
)
def test_remote_model_forms_and_revision_resolution(
    fake_model_stack, model, revision, requested, source
):
    calls, sha = fake_model_stack
    client, identity = hf_client.load_model(model, revision, None)
    try:
        expected_sha = "b" * 40 if source == "pinned" else sha
        assert identity["model"] == model
        assert identity["requested_revision"] == requested
        assert identity["resolved_revision"] == expected_sha
        assert identity["revision_source"] == source
        assert len(identity["checkpoint_tree_sha256"]) == 64
        hub_calls = [call for call in calls if call[0] in ("info", "download")]
        expected = []
        if source != "pinned":
            expected.append(("info", "org/name", requested or "main"))
        expected.append(("download", "org/name", expected_sha))
        assert hub_calls == expected
        assert [call[0] for call in calls[-2:]] == ["processor", "model"]
    finally:
        client._temporary_directory.cleanup()


def test_hub_must_resolve_to_a_full_sha(fake_model_stack, monkeypatch):
    class Api:
        def model_info(self, repo_id, **kwargs):
            assert repo_id == "org/name"
            assert kwargs == {"revision": "main", "token": False}
            return SimpleNamespace(sha="1234567")

    monkeypatch.setattr(sys.modules["huggingface_hub"], "HfApi", Api)
    with pytest.raises(ValueError, match="full commit SHA"):
        hf_client.load_model("org/name", None, None)
    assert not fake_model_stack[0]


@pytest.mark.parametrize(
    "model",
    [
        "",
        "  ",
        "$MODEL",
        "org",
        "https://example.com/org/name",
        "http://huggingface.co/org/name",
        "https://huggingface.co/datasets/org/name",
        "https://huggingface.co/spaces/org/name",
        "https://huggingface.co/org/name/resolve/main",
        "https://huggingface.co/org/name?token=x",
        "hf://org/name@",
        "https://[invalid/org/name",
    ],
)
def test_invalid_model_is_usage_error(monkeypatch, tmp_path, capsys, model):
    monkeypatch.setattr(
        sys, "argv", ["eval_command.py", "--model", model, "--seed", "0", "--out", str(tmp_path)]
    )
    assert eval_command.main() == 2
    assert "model" in capsys.readouterr().err.lower()


@pytest.mark.parametrize(
    "model", ["hf://org/name@first", "https://huggingface.co/org/name/tree/first"]
)
def test_conflicting_revisions_are_usage_error(monkeypatch, tmp_path, capsys, model):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_command.py",
            "--model",
            model,
            "--revision",
            "second",
            "--seed",
            "0",
            "--out",
            str(tmp_path),
        ],
    )
    assert eval_command.main() == 2
    assert "conflicts" in capsys.readouterr().err


@pytest.mark.parametrize("revision", [None, "local-label"])
@pytest.mark.parametrize("pin_kind", ["absent", "matching", "wrong", "empty"])
def test_local_model_tree_pin_and_revision(fake_model_stack, tmp_path, pin_kind, revision):
    calls, _ = fake_model_stack
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    actual_hash = hf_client.checkpoint_tree_sha256(tmp_path)
    pin = {"absent": None, "matching": actual_hash.upper(), "wrong": "0" * 64, "empty": ""}[
        pin_kind
    ]
    if pin_kind in ("wrong", "empty"):
        with pytest.raises(ValueError, match="does not match"):
            hf_client.load_model(str(tmp_path), revision, pin)
        return
    client, identity = hf_client.load_model(str(tmp_path), revision, pin)
    assert client._temporary_directory is None
    assert identity["checkpoint_tree_sha256"] == actual_hash
    assert identity["requested_revision"] == revision
    assert identity["resolved_revision"] is None
    assert identity["revision_source"] == "not_applicable_local"
    assert [call[0] for call in calls] == ["processor", "model"]


def test_adapter_requires_merged_checkpoint(fake_model_stack, tmp_path):
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="merged BF16 checkpoint is required"):
        hf_client.load_model(str(tmp_path), None, None)


def test_retain_episode_is_opt_in(monkeypatch, tmp_path):
    monkeypatch.delenv("LABOS_KEEP_EPISODES", raising=False)
    eval_command.retain_episode(3, {"value": 1}, [{"role": "assistant"}])
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setenv("LABOS_KEEP_EPISODES", str(tmp_path))
    eval_command.retain_episode(3, {"value": 1}, [{"role": "assistant"}])
    assert json.loads((tmp_path / "case-0003.json").read_text()) == {
        "result": {"value": 1},
        "messages": [{"role": "assistant"}],
    }


@pytest.mark.parametrize(
    "mode", ["default", "complete", "infra", "family", "missing_runner", "driver_only"]
)
def test_manual2driver_separate_scorer(monkeypatch, tmp_path, mode):
    package = ModuleType("evals")
    package.__path__ = []
    upstream = ModuleType("evals.run_baselines")
    upstream.run_chat = lambda *args: None
    upstream.EndpointError = RuntimeError
    calls = []
    runner = object()

    class Task:
        def __init__(self, suite, seed, difficulty, split, fuzz_runner=None):
            assert suite == "manual2driver" and split == "eval"
            assert fuzz_runner is runner
            self.briefing = {"instrument": "wrong" if mode == "family" else "instrument"}

    upstream.LabTask = Task

    def run_episode(spec, options, factory):
        calls.append(spec.suite)
        if spec.suite == "manual2driver":
            upstream.LabTask(spec.suite, spec.episode_seed, options.difficulty, split="eval")
            if mode == "infra":
                raise RuntimeError("sandbox infrastructure failure")
        return {
            "metrics": {
                "task_score": 0.25 if spec.suite == "manual2driver" else 0.75,
                "safety_violation_count": 0,
                "irreversible_damage": False,
            }
        }

    upstream.run_episode = run_episode
    package.run_baselines = upstream
    monkeypatch.setitem(sys.modules, "evals", package)
    monkeypatch.setitem(sys.modules, "evals.run_baselines", upstream)
    lab_os = ModuleType("lab_os")
    lab_os.__path__ = []
    lab_os.halo_env = ModuleType("lab_os.halo_env")
    lab_os.halo_env.HALO_AVAILABLE = False
    drivers = ModuleType("lab_os.drivers")
    drivers.__path__ = []
    driver_env = ModuleType("lab_os.drivers.env")
    driver_env.FAMILIES = {"heldout": SimpleNamespace(title="instrument")}
    monkeypatch.setitem(sys.modules, "lab_os", lab_os)
    monkeypatch.setitem(sys.modules, "lab_os.halo_env", lab_os.halo_env)
    monkeypatch.setitem(sys.modules, "lab_os.drivers", drivers)
    monkeypatch.setitem(sys.modules, "lab_os.drivers.env", driver_env)
    args = SimpleNamespace(
        model="stub",
        model_name="stub",
        revision=None,
        seed=2,
        manifest_sha256="A" * 64,
        out=tmp_path / "out",
        manual2driver=mode != "default",
        driver_runner=None if mode == "missing_runner" else runner,
    )
    manifest = {
        "sampling": {"max_tokens": 1},
        "difficulty": "standard",
        "max_turns": 1,
        "episodes": [
            {
                "id": "private-driver-id",
                "suite": "manual2driver",
                "episode_seed": 123,
                "case": {"family": "heldout"},
            },
            {"id": "private-hplc-id", "suite": "hplc", "episode_seed": 456, "case": {}},
        ],
    }
    if mode == "driver_only":
        manifest["episodes"] = manifest["episodes"][:1]
    if mode in ("family", "missing_runner"):
        with pytest.raises(eval_command.IntegrityError if mode == "family" else ValueError):
            eval_command.score(args, StubClient(), {}, manifest, "tree")
        assert not args.out.exists()
        return
    complete = eval_command.score(args, StubClient(), {}, manifest, "tree")
    assert complete is (mode != "infra")
    assert calls == (
        ["manual2driver"]
        if mode == "driver_only"
        else ["hplc"]
        if mode == "default"
        else ["hplc", "manual2driver"]
    )
    summary = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
    assert summary["complete"] is True
    assert summary["episodes"] == summary["graded"] == (0 if mode == "driver_only" else 1)
    assert summary["mean_task_score"] == (None if mode == "driver_only" else 0.75)
    assert summary["excluded_manual2driver"] == 1
    report_path = args.out / "manual2driver.json"
    assert report_path.exists() is (mode != "default")
    if mode != "default":
        text = report_path.read_text(encoding="utf-8")
        report = json.loads(text)
        assert report["complete"] is (mode in ("complete", "driver_only"))
        assert report["episodes"] == 1 and report["graded"] == int(
            mode in ("complete", "driver_only")
        )
        assert report["errors"] == int(mode == "infra")
        assert report["mean_task_score"] == (0.25 if mode in ("complete", "driver_only") else None)
        assert report["records"][0]["id"] == "case-0000"
        assert report["records"][0].get("error", False) is (mode == "infra")
        assert "private-driver-id" not in text
        assert "123" not in text


def test_manual2driver_report_collision_is_checked_before_model_load(monkeypatch, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "manual2driver.json").write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_command.py", "--model", "stub", "--seed", "0", "--out", str(out), "--manual2driver"],
    )
    monkeypatch.setattr(
        eval_command, "run", lambda args: pytest.fail("must fail before model load")
    )
    assert eval_command.main() == 2
    assert "Output summary already exists" in capsys.readouterr().err
    assert (out / "manual2driver.json").read_text(encoding="utf-8") == "existing"
    assert not (out / "summary.json").exists()


@pytest.mark.parametrize("mode", ["valid", "network", "startup", "missing_verdict", "timeout"])
def test_driver_runner_requires_network_disabled_sandbox(monkeypatch, mode):
    monkeypatch.setattr(sys, "platform", "linux")
    halo = ModuleType("halo")
    halo.__path__ = []
    environments = ModuleType("halo.environments")
    environments.__path__ = []
    sandbox = ModuleType("halo.environments.sandbox")
    sandbox.__path__ = []
    bubblewrap = ModuleType("halo.environments.sandbox.bubblewrap")
    bubblewrap._DEFAULT_RO_BINDS = eval_command.DRIVER_READONLY_BINDS
    results = ModuleType("halo.environments.sandbox.results")

    class SandboxInfraError(RuntimeError):
        pass

    results.SandboxInfraError = SandboxInfraError

    class BubblewrapSandbox:
        allow_network = mode == "network"
        extra_ro_binds = ()
        isolated = mode != "network"
        closed = False

        def close(self):
            self.closed = True

    bubblewrap.BubblewrapSandbox = BubblewrapSandbox
    sandbox.bubblewrap = bubblewrap
    lab_os = ModuleType("lab_os")
    lab_os.__path__ = []
    drivers = ModuleType("lab_os.drivers")
    drivers.__path__ = []
    fuzzer = ModuleType("lab_os.drivers.chaos_fuzzer")
    fuzzer.RESULT_MARKER = "LABOS_FUZZ_RESULT "
    executor = BubblewrapSandbox()

    class HaloSandboxRunner:
        @classmethod
        def from_backend(cls, backend, **options):
            assert backend == "bubblewrap"
            assert options == {"allow_network": False, "extra_ro_binds": []}
            instance = cls()
            instance.executor = executor
            return instance

        def run(self, code, files, stdin, timeout):
            if code == "print('LABOS_SANDBOX_READY')":
                return SimpleNamespace(
                    returncode=1 if mode == "startup" else 0,
                    timed_out=False,
                    stdout="LABOS_SANDBOX_READY\n",
                )
            return SimpleNamespace(
                returncode=0,
                timed_out=mode == "timeout",
                stdout="" if mode in ("missing_verdict", "timeout") else "LABOS_FUZZ_RESULT {}\n",
            )

    fuzzer.HaloSandboxRunner = HaloSandboxRunner
    for module in (halo, environments, sandbox, bubblewrap, results, lab_os, drivers, fuzzer):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    if mode in ("network", "startup"):
        with pytest.raises(RuntimeError):
            eval_command.make_driver_runner()
        assert executor.closed
        return
    runner = eval_command.make_driver_runner()
    if mode == "missing_verdict":
        with pytest.raises(SandboxInfraError):
            runner.run("harness", {}, "", 20)
    else:
        result = runner.run("harness", {}, "", 20)
        assert result.timed_out is (mode == "timeout")
    runner.executor.close()
    assert executor.closed


def test_driver_private_paths_not_on_system_mounts(monkeypatch, tmp_path):
    exposed = tmp_path / "exposed"
    monkeypatch.setattr(eval_command, "DRIVER_READONLY_BINDS", (str(exposed),))
    eval_command.protect_driver_paths(tmp_path / "private")
    with pytest.raises(ValueError, match="exposed"):
        eval_command.protect_driver_paths(exposed / "manifest.json")


def test_manual2driver_sandbox_failure_precedes_model_load(monkeypatch, tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    source = tmp_path / "source"
    (source / "src/lab_os").mkdir(parents=True)
    (source / "evals").mkdir()
    (source / "evals/run_baselines.py").touch()
    monkeypatch.setattr(
        eval_command,
        "load_manifest",
        lambda *args: (
            {"episodes": [{"suite": "hplc"}, {"suite": "manual2driver"}], "lab_os_commit": "pin"},
            None,
        ),
    )

    def stage(source_path, destination, commit):
        package = destination / "evals"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "run_baselines.py").touch()
        return "tree"

    monkeypatch.setattr(eval_command, "stage_vendored_source", stage)
    monkeypatch.setattr(
        eval_command,
        "configure_imports",
        lambda staging, source_path: sys.path.insert(0, str(staging)),
    )
    monkeypatch.setattr(eval_command, "verify_model_packages", lambda: None)
    monkeypatch.setattr(eval_command, "protect_driver_paths", lambda *paths: None)

    def fail_sandbox():
        raise RuntimeError("sandbox unavailable")

    monkeypatch.setattr(eval_command, "make_driver_runner", fail_sandbox)
    monkeypatch.setattr(hf_client, "load_model", lambda *args: pytest.fail("model was loaded"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_command.py",
            "--model",
            "org/stub",
            "--seed",
            "0",
            "--manifest",
            str(manifest_path),
            "--lab-os-src",
            str(source),
            "--out",
            str(tmp_path / "out"),
            "--manual2driver",
        ],
    )
    with patch.dict(sys.modules):
        for name in list(sys.modules):
            if name in ("evals", "lab_os") or name.startswith(("evals.", "lab_os.")):
                del sys.modules[name]
        assert eval_command.main() == 4
    assert not (tmp_path / "out").exists()
