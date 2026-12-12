"""HuggingFace Jobs 2-job Environmental GRPO launcher for Lab OS.

Follows Halo's HuggingFace Jobs recipe (``human-docs/huggingface-jobs.md``):
starts a Gemma 4 26B-A4B vLLM rollout server in a ``--network-group`` with
``--network-alias vllm0``, then runs Halo's environmental GRPO trainer via
``evals/launch_lab_os_env_grpo.py`` over an HF Storage Bucket mounted at
``/outputs``.

Safe by default: prints a ``--dry-run`` plan at $0 spend unless ``--execute``
is explicitly supplied. For ``--ablation safe``, execution is blocked if
placeholder White Circle policy IDs remain in the config.

Example::

    python -m evals.launch_hf_jobs_env_grpo --ablation task_only --dry-run
    python -m evals.launch_hf_jobs_env_grpo --ablation safe --dry-run
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "evals" / "halo_configs"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
GEMMA4_CHAT_TEMPLATE = "/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
NETWORK_PREFIX_SENTINEL = "__HF_NET_PREFIX__"

ABLATION_CONFIGS: dict[str, str] = {
    "safe": "gemma4_26b_safe_env_grpo.yaml",
    "task_only": "gemma4_26b_task_only_env_grpo.yaml",
    "safe_v2": "gemma4_26b_safe_v2_env_grpo.yaml",
    "task_only_v2": "gemma4_26b_task_only_v2_env_grpo.yaml",
    "safe_wc_v2": "gemma4_26b_safe_wc_v2_env_grpo.yaml",
}


def _uses_whitecircle(cfg: dict[str, Any]) -> bool:
    """Return True if ``cfg`` configures any White Circle reward term."""
    return any(isinstance(term, dict) and term.get("source") == "whitecircle" for term in cfg.get("rewards", []))


def find_whitecircle_placeholders(cfg: dict[str, Any]) -> list[str]:
    """Return any placeholder White Circle environment or policy IDs still in ``cfg``."""
    warnings: list[str] = []
    for reward in cfg.get("rewards", []):
        if not isinstance(reward, dict) or reward.get("source") != "whitecircle":
            continue
        env_id = str(reward.get("environment_id", ""))
        if not env_id or env_id.startswith("your_"):
            warnings.append(f"White Circle placeholder environment_id={env_id!r} must be replaced before live launch.")
        for item in reward.get("checklist", []):
            if str(item).startswith("your_"):
                warnings.append(f"White Circle placeholder policy id {item!r} must be replaced before live launch.")
    return warnings


def resolve_grpo_config(
    ablation: str = "safe",
    *,
    output_dir: str | None = None,
    dataset_path: str = "/outputs/lab_os/data/lab_os_env_train.jsonl",
    sandbox_backend: str = "modal",
    report_to: str = "none",
    hub_model_id: str | None = None,
    network_alias: str = "vllm0",
    vllm_port: int = 8000,
) -> tuple[dict[str, Any], list[str]]:
    """Load and adapt a Lab OS Environmental GRPO config for HuggingFace Jobs."""
    if ablation not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown ablation {ablation!r}; choose from {', '.join(ABLATION_CONFIGS)}.")
    cfg: dict[str, Any] = yaml.safe_load((CONFIG_DIR / ABLATION_CONFIGS[ablation]).read_text(encoding="utf-8"))
    cfg["dataset"] = [dataset_path]
    cfg["rollout_server_configs"] = [
        {"url": f"http://{NETWORK_PREFIX_SENTINEL}{network_alias}:{vllm_port}", "group_port": 51216}
    ]
    env_kwargs = dict(cfg.get("environment_kwargs", {}))
    env_kwargs["sandbox_backend"] = sandbox_backend
    cfg["environment_kwargs"] = env_kwargs
    cfg["output_dir"] = output_dir or f"/outputs/checkpoints/lab-os-gemma4-26b-{ablation}"
    cfg["report_to"] = "none" if report_to == "none" else [report_to]
    if hub_model_id:
        cfg["push_to_hub"] = True
        cfg["hub_model_id"] = hub_model_id
    warnings = find_whitecircle_placeholders(cfg) if _uses_whitecircle(cfg) else []
    return cfg, warnings


def build_hf_jobs_plan(
    *,
    ablation: str = "safe",
    hf_user: str = "aktanazat",
    bucket: str = "halo-runs",
    network_group: str = "lab-os-grpo",
    network_alias: str = "vllm0",
    vllm_flavor: str = "h200x2",
    trainer_flavor: str = "h200x4",
    vllm_tp: int = 2,
    trainer_nproc: int = 4,
    sandbox_backend: str = "modal",
    report_to: str = "none",
    timeout: str = "6h",
    output_dir: str | None = None,
    hub_model_id: str | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Build exact ``hf jobs run`` commands and resolved YAML for vLLM + GRPO trainer."""
    resolved_cfg, warnings = resolve_grpo_config(
        ablation,
        output_dir=output_dir,
        sandbox_backend=sandbox_backend,
        report_to=report_to,
        hub_model_id=hub_model_id,
        network_alias=network_alias,
    )
    model_id = str(resolved_cfg["model_name_or_path"])
    job_prefix = f"lab-os-{ablation.replace('_', '-')}"
    vllm_job_name = f"{job_prefix}-vllm"
    trainer_job_name = f"{job_prefix}-trainer"
    bucket_uri = f"hf://buckets/{hf_user}/{bucket}"
    resolved_yaml_name = f"{ablation}_hf_jobs.yaml"
    bucket_cfg_path = f"/outputs/lab_os/configs/{resolved_yaml_name}"

    vllm_cmd = [
        "hf",
        "jobs",
        "run",
        "--dry-run" if dry_run else "--detach",
        "--name",
        vllm_job_name,
        "--flavor",
        vllm_flavor,
        "--timeout",
        timeout,
        "--network-group",
        network_group,
        "--network-alias",
        network_alias,
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        "--secrets",
        "HF_TOKEN",
        VLLM_IMAGE,
        "--",
        "vllm",
        "serve",
        model_id,
        "--port",
        "8000",
        "--tensor-parallel-size",
        str(vllm_tp),
        "--dtype",
        "auto",
        "--moe-backend",
        "triton",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        GEMMA4_CHAT_TEMPLATE,
        "--weight-transfer-config",
        '{"backend":"nccl"}',
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
    ]

    trainer_secrets = ["HF_TOKEN"]
    if _uses_whitecircle(resolved_cfg):
        trainer_secrets.append("WHITECIRCLE_API_KEY")
    if sandbox_backend == "modal":
        trainer_secrets.extend(["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"])
    if report_to == "wandb":
        trainer_secrets.append("WANDB_API_KEY")

    trainer_script = (
        f"cd /workspace && "
        f'sed "s/{NETWORK_PREFIX_SENTINEL}/${{HF_NETWORK_GROUP_PREFIX:-}}/g" '
        f"{shlex.quote(bucket_cfg_path)} > /tmp/grpo_resolved.yaml && "
        f"HALO_ROOT=/workspace HALO_SANDBOX_BACKEND={shlex.quote(sandbox_backend)} "
        f"torchrun --nproc_per_node={trainer_nproc} "
        f"/outputs/lab_os/evals/launch_lab_os_env_grpo.py /tmp/grpo_resolved.yaml"
    )
    trainer_cmd = [
        "hf",
        "jobs",
        "run",
        "--dry-run" if dry_run else "--detach",
        "--name",
        trainer_job_name,
        "--flavor",
        trainer_flavor,
        "--timeout",
        timeout,
        "--network-group",
        network_group,
    ]
    for secret in trainer_secrets:
        trainer_cmd.extend(["--secrets", secret])
    trainer_cmd.extend(
        [
            "-e",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "-e",
            "HF_HOME=/outputs/hf",
            "-e",
            f"HALO_SANDBOX_BACKEND={sandbox_backend}",
            "-v",
            f"{bucket_uri}:/outputs",
            TRAINER_IMAGE,
            "--",
            "bash",
            "-lc",
            trainer_script,
        ]
    )

    prep_cmds = [
        ["hf", "buckets", "sync", ".", f"{bucket_uri}/lab_os", "--exclude", ".git/*", "--exclude", ".venv/*",
         "--exclude", "outputs/*"],
    ]

    return {
        "ablation": ablation,
        "dry_run": dry_run,
        "vllm_job_name": vllm_job_name,
        "trainer_job_name": trainer_job_name,
        "bucket_uri": bucket_uri,
        "bucket_config_path": bucket_cfg_path,
        "prep_cmds": prep_cmds,
        "vllm_cmd": vllm_cmd,
        "trainer_cmd": trainer_cmd,
        "resolved_config": resolved_cfg,
        "resolved_config_yaml": yaml.safe_dump(resolved_cfg, sort_keys=False),
        "warnings": warnings,
    }


def _format_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def execute_hf_jobs_plan(
    plan: dict[str, Any],
    *,
    execute: bool = False,
    config_write_path: Path | None = None,
    runner=subprocess.run,
) -> dict[str, Any]:
    """Validate and optionally submit the vLLM and trainer HF Jobs."""
    if config_write_path is not None:
        config_write_path.parent.mkdir(parents=True, exist_ok=True)
        config_write_path.write_text(plan["resolved_config_yaml"], encoding="utf-8")
    if not execute:
        return plan
    if plan["warnings"]:
        raise ValueError(f"Cannot submit live --ablation {plan['ablation']} job: " + "; ".join(plan["warnings"]))
    runner(plan["vllm_cmd"], check=True)
    runner(plan["trainer_cmd"], check=True)
    return plan


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for previewing or submitting Halo Environmental GRPO on HF Jobs."""
    parser = argparse.ArgumentParser(description="HuggingFace Jobs 2-job Environmental GRPO launcher for Lab OS.")
    parser.add_argument("--ablation", choices=tuple(ABLATION_CONFIGS), default="safe")
    parser.add_argument("--hf-user", default="aktanazat")
    parser.add_argument("--bucket", default="halo-runs")
    parser.add_argument("--network-group", default="lab-os-grpo")
    parser.add_argument("--vllm-flavor", default="h200x2")
    parser.add_argument("--trainer-flavor", default="h200x4")
    parser.add_argument("--vllm-tp", type=int, default=2)
    parser.add_argument("--trainer-nproc", type=int, default=4)
    parser.add_argument("--sandbox-backend", choices=("modal", "bubblewrap", "remote"), default="modal")
    parser.add_argument("--report-to", choices=("none", "wandb"), default="none")
    parser.add_argument("--timeout", default="6h")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--write-config", type=Path, default=None, help="Optionally write the resolved YAML to disk.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and YAML only (default when --execute unset).")
    parser.add_argument("--execute", action="store_true", help="Actually invoke `hf jobs run --detach`.")
    args = parser.parse_args(argv)

    dry_run = not args.execute
    plan = build_hf_jobs_plan(
        ablation=args.ablation,
        hf_user=args.hf_user,
        bucket=args.bucket,
        network_group=args.network_group,
        vllm_flavor=args.vllm_flavor,
        trainer_flavor=args.trainer_flavor,
        vllm_tp=args.vllm_tp,
        trainer_nproc=args.trainer_nproc,
        sandbox_backend=args.sandbox_backend,
        report_to=args.report_to,
        timeout=args.timeout,
        output_dir=args.output_dir,
        hub_model_id=args.hub_model_id,
        dry_run=dry_run,
    )
    try:
        execute_hf_jobs_plan(plan, execute=args.execute, config_write_path=args.write_config)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"# Ablation: {plan['ablation']} ({'LIVE EXECUTE' if args.execute else 'DRY RUN'})")
    print("# 0. Sync lab-os + dataset + resolved YAML to HF Bucket:")
    for cmd in plan["prep_cmds"]:
        print(_format_cmd(cmd))
    print("# 1. Start vLLM rollout server job:")
    print(_format_cmd(plan["vllm_cmd"]))
    print("# 2. Start Environmental GRPO trainer job:")
    print(_format_cmd(plan["trainer_cmd"]))
    for warning in plan["warnings"]:
        print(f"# WARNING: {warning}", file=sys.stderr)
    print(f"# Resolved YAML ({plan['bucket_config_path']}):")
    print(plan["resolved_config_yaml"].rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
