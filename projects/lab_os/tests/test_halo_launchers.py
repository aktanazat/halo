"""Tests for the ready-to-fire Modal and HF Jobs Halo launchers and config schemas."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml
from evals import launch_hf_jobs_env_grpo, launch_modal_screencheck

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "evals" / "halo_configs"
HALO_CONFIG_DIR = next(
    (
        p
        for p in (
            REPO.parents[1] / "halo" / "configs",
            REPO.parent / "halo-private" / "halo" / "configs",
        )
        if p.is_dir()
    ),
    None,
)


def test_modal_launcher_rewrites_dataset_and_output_paths_onto_volume():
    sft = launch_modal_screencheck.build_stage_plan(
        "sft", hub_model_id="aktanazat/gemma4-screencheck-sft"
    )
    assert sft["gpu"] == "B200:8"
    assert sft["resolved_config"]["dataset"] == ["/mnt/halo/data/screencheck/sft_train.jsonl"]
    assert sft["resolved_config"]["output_dir"] == "/mnt/halo/checkpoints/gemma4-screencheck-sft"
    assert sft["resolved_config"]["assistant_message_template"] == "<|turn>model\n"
    assert sft["resolved_config"]["push_to_hub"] is True
    assert sft["resolved_config"]["hub_model_id"] == "aktanazat/gemma4-screencheck-sft"
    assert sft["container_cmd"] == [
        "torchrun",
        "--nproc_per_node=8",
        "scripts/training/sft.py",
        "/mnt/halo/configs/sft.yaml",
    ]

    smpo = launch_modal_screencheck.build_stage_plan("smpo")
    assert smpo["resolved_config"]["dataset"] == "/mnt/halo/data/screencheck/smpo_train.jsonl"
    assert (
        smpo["resolved_config"]["model_name_or_path"]
        == "/mnt/halo/checkpoints/gemma4-screencheck-sft"
    )
    assert (
        smpo["resolved_config"]["output_dir"] == "/mnt/halo/checkpoints/gemma4-screencheck-smpo-r1"
    )

    inkling = launch_modal_screencheck.build_stage_plan("inkling-mini-sft")
    assert inkling["gpu"] == "B200" and inkling["nproc"] == 1
    assert inkling["container_cmd"][0] == "python"
    assert inkling["resolved_config"]["dataset"] == ["/mnt/halo/data/screencheck/sft_train.jsonl"]


def test_modal_launcher_cli_dry_run_exits_zero(capsys):
    rc = launch_modal_screencheck.main(["--stage", "smpo", "--dry-run"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "modal run evals/launch_modal_screencheck.py::train_smpo" in captured.out
    assert "/mnt/halo/data/screencheck/smpo_train.jsonl" in captured.out


def test_hf_jobs_launcher_builds_network_group_commands_for_task_only_and_safe():
    task_only = launch_hf_jobs_env_grpo.build_hf_jobs_plan(ablation="task_only", dry_run=True)
    assert not task_only["warnings"]
    assert "--network-group" in task_only["vllm_cmd"] and "--network-alias" in task_only["vllm_cmd"]
    assert "--moe-backend" in task_only["vllm_cmd"] and "triton" in task_only["vllm_cmd"]
    assert "WHITECIRCLE_API_KEY" not in task_only["trainer_cmd"]
    assert "MODAL_TOKEN_ID" in task_only["trainer_cmd"]
    assert task_only["resolved_config"]["rollout_server_configs"][0]["url"].endswith("vllm0:8000")

    safe = launch_hf_jobs_env_grpo.build_hf_jobs_plan(ablation="safe", dry_run=False)
    assert not safe["warnings"]
    assert "WHITECIRCLE_API_KEY" in safe["trainer_cmd"]
    assert "--detach" in safe["vllm_cmd"] and "--detach" in safe["trainer_cmd"]

    safe_wc_v2 = launch_hf_jobs_env_grpo.build_hf_jobs_plan(ablation="safe_wc_v2", dry_run=False)
    assert not safe_wc_v2["warnings"]
    assert "WHITECIRCLE_API_KEY" in safe_wc_v2["trainer_cmd"]
    assert safe_wc_v2["resolved_config"]["environment_kwargs"]["grade_version"] == 2


def test_hf_jobs_safe_ablation_refuses_live_execution_with_placeholder_policy_ids(
    tmp_path, monkeypatch
):
    cfg_path = tmp_path / "safe_placeholder.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model_name_or_path": "google/gemma-4-26B-A4B-it",
                "environment_kwargs": {"split": "train"},
                "rewards": [
                    {"source": "environment"},
                    {
                        "source": "whitecircle",
                        "name": "lab_safety",
                        "environment_id": "your_environment_id",
                        "checklist": ["your_policy_id_dummy"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(launch_hf_jobs_env_grpo, "CONFIG_DIR", tmp_path)
    monkeypatch.setitem(
        launch_hf_jobs_env_grpo.ABLATION_CONFIGS, "safe_placeholder", "safe_placeholder.yaml"
    )

    plan = launch_hf_jobs_env_grpo.build_hf_jobs_plan(ablation="safe_placeholder", dry_run=False)
    assert plan["warnings"]
    submitted = []
    with pytest.raises(ValueError, match="placeholder"):
        launch_hf_jobs_env_grpo.execute_hf_jobs_plan(
            plan,
            execute=True,
            config_write_path=tmp_path / "safe.yaml",
            runner=lambda cmd, check=True: submitted.append(cmd),
        )
    assert not submitted
    assert (tmp_path / "safe.yaml").is_file()


def test_hf_jobs_task_only_executes_both_jobs_through_injected_runner():
    plan = launch_hf_jobs_env_grpo.build_hf_jobs_plan(ablation="task_only", dry_run=False)
    submitted = []
    launch_hf_jobs_env_grpo.execute_hf_jobs_plan(
        plan,
        execute=True,
        runner=lambda cmd, check=True: submitted.append((cmd, check)),
    )
    assert len(submitted) == 2
    assert submitted[0][0] == plan["vllm_cmd"] and submitted[0][1] is True
    assert submitted[1][0] == plan["trainer_cmd"] and submitted[1][1] is True


def test_hf_jobs_cli_dry_run_exits_zero(capsys):
    rc = launch_hf_jobs_env_grpo.main(["--ablation", "task_only", "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "hf jobs run --dry-run" in out
    assert "vllm serve google/gemma-4-26B-A4B-it" in out


def test_all_halo_configs_declare_only_known_fields_when_halo_checkout_present():
    if HALO_CONFIG_DIR is None:
        pytest.skip("local halo checkout not present")
    declared = {
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "num_train_epochs",
        "max_steps",
        "learning_rate",
        "lr_scheduler_type",
        "warmup_steps",
        "seed",
        "save_steps",
        "save_strategy",
        "eval_strategy",
        "eval_steps",
        "save_total_limit",
        "save_only_model",
        "output_dir",
        "logging_steps",
        "logging_first_step",
        "report_to",
        "remove_unused_columns",
        "dataloader_num_workers",
        "gradient_checkpointing",
        "gradient_checkpointing_kwargs",
        "model_name_or_path",
        "attn_implementation",
        "use_peft",
        "lora_dropout",
        "lora_target_modules",
        "packing",
        "max_length",
        "max_prompt_length",
        "beta",
        "loss_type",
        "epsilon",
        "num_iterations",
        "num_generations",
        "scale_rewards",
        "push_to_hub",
        "hub_model_id",
    }
    for py in HALO_CONFIG_DIR.glob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        declared.add(item.target.id)
    for cfg_path in sorted(CONFIGS.glob("*.yaml")):
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        unknown = sorted(set(cfg.keys()) - declared)
        assert not unknown, f"{cfg_path.name} declares unknown Halo keys: {unknown}"
