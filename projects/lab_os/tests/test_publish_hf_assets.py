"""Tests for staging and optional HuggingFace Space/dataset publishing."""

from __future__ import annotations

import json

import pytest
import yaml
from evals import publish_hf_assets
from tests.test_replay_site import _seed_synthetic_run


def _parse_frontmatter(markdown: str) -> dict:
    _, header, _ = markdown.split("---", 2)
    return yaml.safe_load(header)


def test_cards_and_space_readme_carry_halo_metadata_and_license():
    space_md = publish_hf_assets.render_space_readme()
    meta = _parse_frontmatter(space_md)
    assert meta["sdk"] == "static"
    assert meta["app_file"] == "index.html"
    assert meta["license"] == "apache-2.0"
    assert "White Circle Halo Competition" in space_md
    assert "Team lead: @aktanazat" in space_md

    env_md = publish_hf_assets.render_env_dataset_card(4000)
    assert _parse_frontmatter(env_md)["license"] == "apache-2.0"
    assert "White Circle Halo Competition" in env_md
    assert "cstr" in env_md and "temp_controller" in env_md

    sc_md = publish_hf_assets.render_screencheck_dataset_card()
    assert _parse_frontmatter(sc_md)["license"] == "apache-2.0"
    assert "White Circle Halo Competition" in sc_md
    assert "silent_clamp" in sc_md


def test_stage_hf_assets_prepares_space_and_datasets_with_zero_network_calls(tmp_path):
    baselines = tmp_path / "baselines"
    _seed_synthetic_run(
        baselines / "muse_spark_1_3_contributor",
        "muse-spark-1.3-contributor",
        0.5,
        with_damage=True,
    )

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "lab_os_env_train.jsonl").write_text(
        '{"domain":"hplc"}\n{"domain":"ppms"}\n', encoding="utf-8"
    )
    sc_dir = data_dir / "screencheck"
    sc_dir.mkdir()
    for name in ("sft_train", "sft_eval", "smpo_train", "smpo_eval"):
        (sc_dir / f"{name}.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")

    stage_dir = tmp_path / "stage"
    plan = publish_hf_assets.stage_hf_assets(
        target="all",
        hf_user="aktanazat",
        stage_dir=stage_dir,
        baselines_dir=baselines,
        data_dir=data_dir,
        runs=("muse_spark_1_3_contributor",),
    )
    assert not plan["warnings"]
    assert (stage_dir / "space" / "index.html").is_file()
    assert (stage_dir / "space" / "README.md").is_file()
    assert (stage_dir / "space" / "data" / "manifest.json").is_file()
    for json_file in (stage_dir / "space" / "data").rglob("*.json"):
        raw = json_file.read_text(encoding="utf-8")
        assert '"ground_truth"' not in raw
        assert '"episode_seed"' not in raw
        assert '"true_params"' not in raw
        assert '"hidden"' not in raw
    assert (stage_dir / "env_dataset" / "lab_os_env_train.jsonl").is_file()
    assert plan["staged"]["env-dataset"]["rows"] == 2
    assert (stage_dir / "screencheck_dataset" / "sft_train.jsonl").is_file()
    assert plan["staged"]["screencheck-dataset"]["counts"]["smpo_eval"] == 1
    assert publish_hf_assets.publish_staged(plan, execute=False) == []


def test_publish_staged_execute_requires_token_and_uses_injected_api(tmp_path, monkeypatch):
    baselines = tmp_path / "baselines"
    _seed_synthetic_run(baselines / "heuristic", "heuristic", 0.9, with_damage=False)
    stage_dir = tmp_path / "stage"
    plan = publish_hf_assets.stage_hf_assets(
        target="space",
        stage_dir=stage_dir,
        baselines_dir=baselines,
        data_dir=tmp_path / "missing_data",
        runs=("heuristic",),
    )

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        publish_hf_assets.publish_staged(plan, execute=True)

    calls = []

    class FakeApi:
        def __init__(self, token):
            self.token = token

        def create_repo(self, **kwargs):
            calls.append(("create", self.token, kwargs))

        def upload_folder(self, **kwargs):
            calls.append(("upload", self.token, kwargs))

    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    res = publish_hf_assets.publish_staged(plan, execute=True, public=False, api_factory=FakeApi)
    assert len(res) == 1
    assert (
        calls[0][0] == "create"
        and calls[0][2]["space_sdk"] == "static"
        and calls[0][2]["private"] is True
    )
    assert calls[1][0] == "upload" and calls[1][2]["repo_id"] == "aktanazat/lab-os-twin-replay"


def test_publish_hf_assets_cli_dry_run_exits_zero(tmp_path, capsys):
    baselines = tmp_path / "baselines"
    _seed_synthetic_run(baselines / "heuristic", "heuristic", 0.9, with_damage=False)
    rc = publish_hf_assets.main(
        [
            "--target",
            "space",
            "--stage-dir",
            str(tmp_path / "stage"),
            "--baselines-dir",
            str(baselines),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["uploaded"] == []
    assert "space" in payload["plan"]["staged"]
