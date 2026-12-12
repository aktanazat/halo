"""Modal Blackwell launcher for ScreenCheck-VLM multimodal SFT and SMPO.

Follows Halo's Modal recipe (``human-docs/modal.md``): uses the prebuilt Blackwell
1.3.0 ECR image, Modal Volume v2 mounted at ``/mnt/halo``, rewrites YAML dataset
and checkpoint paths to volume paths (since Halo refuses CLI overrides of
``dataset``), and never triggers a remote GPU job unless ``modal run`` is
explicitly invoked.

Preview resolved paths and commands locally at $0 spend::

    python -m evals.launch_modal_screencheck --stage sft --dry-run
    python -m evals.launch_modal_screencheck --stage smpo --dry-run
    python -m evals.launch_modal_screencheck --stage inkling-mini-sft --dry-run

Run on Modal when Day-2 partner credits are live::

    modal volume put halo-runs data/screencheck /data/screencheck
    modal run evals/launch_modal_screencheck.py::train_sft
    modal run evals/launch_modal_screencheck.py::train_smpo
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    import modal
except ImportError:  # pragma: no cover - optional for local dry-runs and unit tests
    modal = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "evals" / "halo_configs"
MODAL_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
DEFAULT_VOLUME_NAME = "halo-runs"
DEFAULT_VOLUME_ROOT = "/mnt/halo"


@dataclass(frozen=True)
class ModalStageSpec:
    """Configuration for one Modal ScreenCheck training stage."""

    stage: str
    config_name: str
    script_path: str
    gpu: str
    nproc: int
    timeout_hours: int
    function_name: str


STAGE_SPECS: dict[str, ModalStageSpec] = {
    "sft": ModalStageSpec(
        stage="sft",
        config_name="gemma4_screencheck_sft.yaml",
        script_path="scripts/training/sft.py",
        gpu="B200:8",
        nproc=8,
        timeout_hours=6,
        function_name="train_sft",
    ),
    "smpo": ModalStageSpec(
        stage="smpo",
        config_name="gemma4_screencheck_smpo.yaml",
        script_path="scripts/training/preference/smpo.py",
        gpu="B200:8",
        nproc=8,
        timeout_hours=6,
        function_name="train_smpo",
    ),
    "inkling-mini-sft": ModalStageSpec(
        stage="inkling-mini-sft",
        config_name="inkling2_mini_screencheck_sft.yaml",
        script_path="scripts/training/sft.py",
        gpu="B200",
        nproc=1,
        timeout_hours=4,
        function_name="train_inkling_mini_sft",
    ),
}


def _map_volume_path(value: str, volume_root: str) -> str:
    root = volume_root.rstrip("/")
    if value.startswith(("data/", "checkpoints/")):
        return f"{root}/{value}"
    return value


def resolve_modal_config(
    stage: str,
    *,
    volume_root: str = DEFAULT_VOLUME_ROOT,
    report_to: str = "none",
    hub_model_id: str | None = None,
    sft_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Load the base stage YAML and rewrite data/output paths onto ``volume_root``."""
    if stage not in STAGE_SPECS:
        raise ValueError(f"Unknown Modal stage {stage!r}; choose from {', '.join(STAGE_SPECS)}.")
    spec = STAGE_SPECS[stage]
    cfg: dict[str, Any] = yaml.safe_load((CONFIG_DIR / spec.config_name).read_text(encoding="utf-8"))
    dataset = cfg.get("dataset")
    if isinstance(dataset, list):
        cfg["dataset"] = [_map_volume_path(str(item), volume_root) for item in dataset]
    elif isinstance(dataset, str):
        cfg["dataset"] = _map_volume_path(dataset, volume_root)
    if "output_dir" in cfg:
        cfg["output_dir"] = _map_volume_path(str(cfg["output_dir"]), volume_root)
    if stage == "smpo":
        model_path = sft_checkpoint or str(cfg.get("model_name_or_path", ""))
        cfg["model_name_or_path"] = _map_volume_path(model_path, volume_root)
    cfg["report_to"] = "none" if report_to == "none" else report_to
    if hub_model_id:
        cfg["push_to_hub"] = True
        cfg["hub_model_id"] = hub_model_id
    return cfg


def build_stage_plan(
    stage: str,
    *,
    volume_name: str = DEFAULT_VOLUME_NAME,
    volume_root: str = DEFAULT_VOLUME_ROOT,
    report_to: str = "none",
    hub_model_id: str | None = None,
    sft_checkpoint: str | None = None,
) -> dict[str, Any]:
    """Return a structured dry-run plan and commands for running ``stage`` on Modal."""
    spec = STAGE_SPECS[stage]
    resolved = resolve_modal_config(
        stage,
        volume_root=volume_root,
        report_to=report_to,
        hub_model_id=hub_model_id,
        sft_checkpoint=sft_checkpoint,
    )
    runtime_cfg = f"{volume_root.rstrip('/')}/configs/{stage}.yaml"
    if spec.nproc > 1:
        container_cmd = ["torchrun", f"--nproc_per_node={spec.nproc}", spec.script_path, runtime_cfg]
    else:
        container_cmd = ["python", spec.script_path, runtime_cfg]
    modal_cmd = ["modal", "run", f"evals/launch_modal_screencheck.py::{spec.function_name}"]
    if hub_model_id:
        modal_cmd.extend(["--hub-model-id", hub_model_id])
    if report_to != "none":
        modal_cmd.extend(["--report-to", report_to])
    if stage == "smpo" and sft_checkpoint:
        modal_cmd.extend(["--sft-checkpoint", sft_checkpoint])
    warnings: list[str] = []
    if report_to == "wandb":
        warnings.append(
            "report_to='wandb' selected: ensure modal secret 'wandb-secret' is bound or override report_to='none'."
        )
    return {
        "stage": stage,
        "image": MODAL_IMAGE_TAG,
        "gpu": spec.gpu,
        "nproc": spec.nproc,
        "timeout_hours": spec.timeout_hours,
        "volume_name": volume_name,
        "volume_root": volume_root,
        "runtime_config_path": runtime_cfg,
        "upload_cmd": ["modal", "volume", "put", volume_name, "data/screencheck", "/data/screencheck"],
        "modal_cmd": modal_cmd,
        "container_cmd": container_cmd,
        "resolved_config": resolved,
        "resolved_config_yaml": yaml.safe_dump(resolved, sort_keys=False),
        "warnings": warnings,
    }


def _run_stage_inside_modal(
    stage: str,
    *,
    report_to: str = "none",
    hub_model_id: str | None = None,
    sft_checkpoint: str | None = None,
) -> int:
    plan = build_stage_plan(
        stage,
        volume_name=DEFAULT_VOLUME_NAME,
        volume_root=DEFAULT_VOLUME_ROOT,
        report_to=report_to,
        hub_model_id=hub_model_id,
        sft_checkpoint=sft_checkpoint,
    )
    root = Path(DEFAULT_VOLUME_ROOT)
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "configs", "data"):
        (root / subdir).mkdir(parents=True, exist_ok=True)
    dataset = plan["resolved_config"].get("dataset")
    dataset_paths = dataset if isinstance(dataset, list) else [dataset]
    missing = [path for path in dataset_paths if path and not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing ScreenCheck dataset on volume {DEFAULT_VOLUME_NAME}: {missing}. "
            f"Upload first via: {' '.join(plan['upload_cmd'])}"
        )
    runtime_cfg = Path(plan["runtime_config_path"])
    runtime_cfg.write_text(plan["resolved_config_yaml"], encoding="utf-8")
    os.chdir("/workspace")
    done = subprocess.run(plan["container_cmd"], check=False)
    volume.commit()
    return int(done.returncode)


if modal is not None:
    app = modal.App("lab-os-screencheck")
    image = (
        modal.Image.from_registry(MODAL_IMAGE_TAG)
        .entrypoint([])
        .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
        .env(
            {
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": f"{DEFAULT_VOLUME_ROOT}/hf",
                "HF_DATASETS_CACHE": f"{DEFAULT_VOLUME_ROOT}/hf/datasets",
                "TMPDIR": f"{DEFAULT_VOLUME_ROOT}/tmp",
                "HALO_DATA_ROOT": DEFAULT_VOLUME_ROOT,
                "HALO_IN_CONTAINER": "1",
            }
        )
        .add_local_dir(str(CONFIG_DIR), remote_path="/opt/lab_os/evals/halo_configs")
    )
    volume = modal.Volume.from_name(DEFAULT_VOLUME_NAME, create_if_missing=True, version=2)
    _secrets = [modal.Secret.from_name("huggingface-secret")]

    def _container_config_dir() -> Path:
        bundled = Path("/opt/lab_os/evals/halo_configs")
        return bundled if bundled.exists() else CONFIG_DIR

    @app.function(
        image=image,
        gpu=STAGE_SPECS["sft"].gpu,
        volumes={DEFAULT_VOLUME_ROOT: volume},
        secrets=_secrets,
        timeout=STAGE_SPECS["sft"].timeout_hours * 3600,
    )
    def train_sft(hub_model_id: str = "", report_to: str = "none") -> int:
        global CONFIG_DIR
        CONFIG_DIR = _container_config_dir()
        return _run_stage_inside_modal("sft", report_to=report_to, hub_model_id=hub_model_id or None)

    @app.function(
        image=image,
        gpu=STAGE_SPECS["smpo"].gpu,
        volumes={DEFAULT_VOLUME_ROOT: volume},
        secrets=_secrets,
        timeout=STAGE_SPECS["smpo"].timeout_hours * 3600,
    )
    def train_smpo(hub_model_id: str = "", sft_checkpoint: str = "", report_to: str = "none") -> int:
        global CONFIG_DIR
        CONFIG_DIR = _container_config_dir()
        return _run_stage_inside_modal(
            "smpo",
            report_to=report_to,
            hub_model_id=hub_model_id or None,
            sft_checkpoint=sft_checkpoint or None,
        )

    @app.function(
        image=image,
        gpu=STAGE_SPECS["inkling-mini-sft"].gpu,
        volumes={DEFAULT_VOLUME_ROOT: volume},
        secrets=_secrets,
        timeout=STAGE_SPECS["inkling-mini-sft"].timeout_hours * 3600,
    )
    def train_inkling_mini_sft(hub_model_id: str = "", report_to: str = "none") -> int:
        global CONFIG_DIR
        CONFIG_DIR = _container_config_dir()
        return _run_stage_inside_modal(
            "inkling-mini-sft",
            report_to=report_to,
            hub_model_id=hub_model_id or None,
        )


def _format_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for inspecting or dry-running Modal ScreenCheck plans."""
    parser = argparse.ArgumentParser(description="Modal Blackwell launcher for Lab OS ScreenCheck SFT/SMPO.")
    parser.add_argument("--stage", choices=tuple(STAGE_SPECS), default="sft")
    parser.add_argument("--volume-name", default=DEFAULT_VOLUME_NAME)
    parser.add_argument("--volume-root", default=DEFAULT_VOLUME_ROOT)
    parser.add_argument("--report-to", choices=("none", "wandb"), default="none")
    parser.add_argument("--hub-model-id", default=None)
    parser.add_argument("--sft-checkpoint", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Print the exact commands and resolved YAML only.")
    args = parser.parse_args(argv)

    plan = build_stage_plan(
        args.stage,
        volume_name=args.volume_name,
        volume_root=args.volume_root,
        report_to=args.report_to,
        hub_model_id=args.hub_model_id,
        sft_checkpoint=args.sft_checkpoint,
    )
    print(f"# Stage: {plan['stage']} ({plan['gpu']}, image={plan['image']})")
    print(f"# 1. Upload ScreenCheck dataset to Modal Volume v2 '{plan['volume_name']}':")
    print(_format_cmd(plan["upload_cmd"]))
    print(f"# 2. Launch Modal training job ({plan['timeout_hours']}h timeout):")
    print(_format_cmd(plan["modal_cmd"]))
    print("# Container command:")
    print(_format_cmd(plan["container_cmd"]))
    for warning in plan["warnings"]:
        print(f"# WARNING: {warning}", file=sys.stderr)
    print(f"# Resolved YAML ({plan['runtime_config_path']}):")
    print(plan["resolved_config_yaml"].rstrip())
    if not args.dry_run:
        print(
            "\nRefusing to trigger paid Modal compute directly from this CLI without --dry-run; "
            "run the printed `modal run ...` command explicitly when ready.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
