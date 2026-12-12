import json
import re
import sys
from pathlib import Path

import pytest
import yaml

import eval_command

ENV_MODEL = "example/merged-model"
ENV_REVISION = "a" * 40


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    manifest = Path("competition/submission.yaml")
    (tmp_path / manifest).parent.mkdir()
    (tmp_path / manifest).write_bytes((eval_command.ROOT / manifest).read_bytes())
    monkeypatch.setattr(eval_command, "ROOT", tmp_path)
    for name in ("VLLM_MODEL", "VLLM_REVISION", "LABOS_EVAL_OUT", "VLLM_TP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "argv", ["eval_command.py", "--seeds", "3", "--dry-run"])
    return tmp_path.resolve()


@pytest.fixture
def pinned_trained(checkout):
    manifest = yaml.safe_load((checkout / "competition/submission.yaml").read_bytes())
    return f"{manifest['finetune']['checkpoint']}@{manifest['extra']['merged_revision']}"


def dry_run(capsys):
    assert eval_command.main() == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["harness_seeds"] == [0, 1, 2]
    assert plan["processes_started"] == 0
    assert len(plan["launches"]) == 6
    return plan


@pytest.mark.parametrize("partial_override", [None, "VLLM_MODEL", "VLLM_REVISION"])
def test_judge_defaults(checkout, monkeypatch, capsys, partial_override, pinned_trained):
    if partial_override:
        monkeypatch.setenv(partial_override, {"VLLM_MODEL": ENV_MODEL, "VLLM_REVISION": ENV_REVISION}[partial_override])
    plan = dry_run(capsys)
    assert plan["trained"] == pinned_trained
    assert plan["tensor_parallel_size"] == 1
    for launch in plan["launches"]:
        out = Path(launch["env"]["LABOS_EVAL_OUT"])
        run_dir = out.parents[1]
        assert run_dir.parent == checkout / "eval-runs"
        assert re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z", run_dir.name)
        assert not run_dir.parent.exists()


def test_judge_environment_overrides(checkout, monkeypatch, capsys):
    out = checkout / "judge-output"
    monkeypatch.setenv("VLLM_MODEL", ENV_MODEL)
    monkeypatch.setenv("VLLM_REVISION", ENV_REVISION)
    monkeypatch.setenv("LABOS_EVAL_OUT", str(out))
    monkeypatch.setenv("VLLM_TP", "2")
    plan = dry_run(capsys)
    assert plan["trained"] == f"{ENV_MODEL}@{ENV_REVISION}"
    assert plan["tensor_parallel_size"] == 2
    for launch in plan["launches"]:
        expected = out / f"seed{launch['harness_seed']}" / launch["arm"]
        assert Path(launch["env"]["LABOS_EVAL_OUT"]) == expected
    assert not out.exists()


@pytest.mark.parametrize("conflict", ["revision", "output", "fixture"])
def test_invalid_judge_inputs(checkout, monkeypatch, capsys, conflict, pinned_trained):
    if conflict == "revision":
        monkeypatch.setenv("VLLM_MODEL", ENV_MODEL)
        monkeypatch.setenv("VLLM_REVISION", "a" * 39)
        message = "--trained needs a distinct merged Hub repo@full revision"
    elif conflict == "output":
        monkeypatch.setenv("LABOS_EVAL_OUT", str(checkout))
        message = "--out must be unused under an existing directory"
    else:
        sys.argv.extend(["--trained", pinned_trained, "--fixture", "fixture.json"])
        message = "not allowed with argument --trained"
    with pytest.raises(SystemExit) as error:
        eval_command.main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_judge_reuses_private_cache_for_sequential_arms(checkout, monkeypatch, pinned_trained):
    monkeypatch.setattr(sys, "argv", ["eval_command.py", "--seeds", "3", "--trained", pinned_trained])
    launches = []

    def run_arm(plan, deps_cache):
        cache = Path(deps_cache)
        assert cache.is_dir()
        launches.append((plan["harness_seed"], plan["arm"], cache))
        return {}

    monkeypatch.setattr(eval_command, "_run_arm", run_arm)
    monkeypatch.setattr(eval_command, "_pair_report", lambda seed, arms: {})
    monkeypatch.setattr(eval_command, "_aggregate", lambda pairs: {"status": "matched"})
    assert eval_command.main() == 0
    assert [(seed, arm) for seed, arm, _ in launches] == [
        (seed, arm) for seed in range(3) for arm in ("base", "tuned")
    ]
    assert len({cache for _, _, cache in launches}) == 1
    assert not launches[0][2].exists()


def test_judge_does_not_trust_inherited_dependency_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("LABOS_SCIPY_CACHE", "/untrusted")
    captured = []

    def run(*args, **kwargs):
        captured.append(kwargs["env"])
        return type("Result", (), {"returncode": 1})()

    monkeypatch.setattr(eval_command.subprocess, "run", run)
    plan = eval_command._plan("base", 0, eval_command.STOCK, tmp_path, 1)
    (tmp_path / "seed0").mkdir()
    eval_command._run_arm(plan)
    assert "LABOS_SCIPY_CACHE" not in captured[-1]
    (tmp_path / "seed0" / "base.log").unlink()
    eval_command._run_arm(plan, tmp_path / "private")
    assert captured[-1]["LABOS_SCIPY_CACHE"] == str(tmp_path / "private")
