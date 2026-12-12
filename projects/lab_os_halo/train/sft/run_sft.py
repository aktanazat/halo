"""Run one reviewed staged Halo bundle inside its approved GPU job."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

BASE = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
PILOT_DATA_SHA256 = "5b4518e4542c32995b425cccb5a90e27f6f59c585ccba4cf9cf18df4cc9b45c1"
TEXT_DATA_SHA256 = "ee731a56471e331b1882ec6f47ff6571bb0fe07dcb3be9bc24b2628a0995c0f9"
TEXT_ROWS = 474
PHASES = {"smoke": 20, "pilot": 55}
PLATFORMS = {
    "modal": {
        "shape": "B200:8",
        "mount": "/mnt/halo",
        "image": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        "smoke": 720,
        "pilot": 2400,
        "training_reserve": 120,
    },
    "hf": {
        "shape": "h200x8",
        "mount": "/outputs",
        "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        "smoke": 900,
        "pilot": 2700,
        "training_reserve": 180,
    },
    "nebius": {
        "shape": "gpu-b200, 8 GPUs",
        "mount": "/mnt/halo",
        "image": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        "smoke": 900,
        "pilot": 2700,
        "training_reserve": 120,
    },
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_object(path):
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")  # noqa: TRY004
    return value


def validate_text_audit(
    receipt,
    mask_sha256,
    check_sha256=None,
    *,
    data_sha256=TEXT_DATA_SHA256,
    rows=TEXT_ROWS,
):
    """Require the full pinned text corpus to pass with these exact mask bytes."""
    code = receipt.get("code_sha256")
    corpora = receipt.get("corpora")
    text = corpora.get("text") if isinstance(corpora, dict) else None
    if (
        receipt.get("schema") != "labos.sft.mask-audit.v1"
        or receipt.get("base_model") != f"{BASE}@{REVISION}"
        or not isinstance(code, dict)
        or code.get("masking.py") != mask_sha256
        or (check_sha256 is not None and code.get("check_cpu.py") != check_sha256)
        or not isinstance(text, dict)
        or text.get("sha256") != data_sha256
        or type(text.get("rows")) is not int
        or text["rows"] != rows
        or text.get("passed") is not True
        or type(text.get("nonassistant_supervised")) is not int
        or text["nonassistant_supervised"] != 0
        or type(text.get("assistant_targets")) is not int
        or text["assistant_targets"] <= 0
        or type(text.get("complete_targets")) is not int
        or text["complete_targets"] != text["assistant_targets"]
    ):
        raise ValueError(
            "A successful full-corpus text mask audit for these exact bytes is required"
        )
    return text


def train(
    root,
    *,
    provider=None,
    phase=None,
    image=None,
    world_size=8,
    workspace=Path("/workspace"),
    mount=None,
):
    plan = read_object(root / "plan.json")
    for key, expected in (("provider", provider), ("phase", phase), ("image", image)):
        if expected is not None and plan.get(key) != expected:
            raise ValueError(f"Bundle {key} does not match invocation")
    if type(world_size) is not int or not 1 <= world_size <= 8:
        raise ValueError("world_size must be an integer from 1 to 8")
    if plan["provider"] == "runpod":
        if (
            mount is None
            or root != Path(mount) / plan["run_id"]
            or plan.get("world_size") != world_size
        ):
            raise ValueError("Runpod bundle mount or world size does not match invocation")
        wall = plan["wall_seconds"]
        reserve = plan["training_reserve"]
        if type(wall) is not int or type(reserve) is not int or reserve < 1 or wall <= reserve:
            raise ValueError("Invalid Runpod training deadline")
    else:
        platform = PLATFORMS[plan["provider"]]
        if (
            plan["provider"] == "nebius"
            or root != Path(mount or platform["mount"]) / plan["run_id"]
        ):
            raise ValueError("Bundle is not admitted for this provider/mount")
        wall = platform[plan["phase"]]
        reserve = platform["training_reserve"]
        if plan["wall_seconds"] != wall:
            raise ValueError("Bundle timeout differs from the compiled phase timeout")
    course = plan.get("course")
    if course == "vision":
        expected_data = PILOT_DATA_SHA256
    elif course == "text":
        expected_data = (
            plan.get("data_sha256") if plan["provider"] == "runpod" else TEXT_DATA_SHA256
        )
    else:
        raise ValueError("Unsupported SFT course")
    if (
        not isinstance(expected_data, str)
        or len(expected_data) != 64
        or any(char not in "0123456789abcdef" for char in expected_data)
        or plan.get("data_sha256") != expected_data
    ):
        raise ValueError("Bundle does not bind the audited corpus")
    files = [
        ("train.jsonl", "data_sha256"),
        ("sft.yaml", "config_sha256"),
        ("run_sft.py", "run_sha256"),
    ]
    if course == "text":
        files.extend([("masking.py", "masking_sha256"), ("mask_audit.json", "mask_audit_sha256")])
    for name, key in files:
        if digest(root / name) != plan[key]:
            raise ValueError(f"Bundle digest mismatch: {name}")
    if course == "text":
        validate_text_audit(
            read_object(root / "mask_audit.json"),
            plan["masking_sha256"],
            data_sha256=expected_data,
            rows=plan.get("data_rows", TEXT_ROWS),
        )
    config = read_object(root / "sft.yaml")
    output = root / "checkpoints"
    if (
        config.get("dataset") != [str(root / "train.jsonl")]
        or config.get("output_dir") != str(output)
        or config.get("model_name_or_path") != BASE
        or config.get("model_revision") != REVISION
        or config.get("report_to") != "none"
        or config.get("push_to_hub") is not False
        or config.get("train_on_completions_only") is not True
        or config.get("expert_parallel_size") != world_size
        or config.get("max_steps") != plan["steps"]
    ):
        raise ValueError("Bundle YAML is not the resolved offline-reporting SFT recipe")
    if output.exists() or (root / "ready.json").exists():
        raise ValueError("Output already exists; never auto-retry a partial run")
    workspace = Path(workspace)
    script = workspace / "scripts/training/sft.py"
    if not script.is_file():
        raise FileNotFoundError("Pinned Halo image did not contain the SFT trainer")
    env = os.environ.copy()
    env.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        WANDB_MODE="disabled",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
    )
    trainer = [str(script), str(root / "sft.yaml")]
    if course == "text":
        trainer.insert(0, str(root / "masking.py"))
    subprocess.run(
        [
            "timeout",
            "--signal=TERM",
            "--kill-after=10s",
            str(wall - reserve),
            "torchrun",
            "--standalone",
            "--nnodes=1",
            f"--nproc_per_node={world_size}",
            "--max_restarts=0",
            *trainer,
        ],
        cwd=workspace,
        env=env,
        check=True,
    )
    if plan["steps"] == -1:
        completed = []
        for candidate in output.glob("checkpoint-*"):
            state_path = candidate / "trainer_state.json"
            if state_path.is_file():
                state = read_object(state_path)
                if (
                    isinstance(state.get("epoch"), (int, float))
                    and state["epoch"] >= plan["epochs"] - 1e-6
                ):
                    completed.append((state["global_step"], candidate))
        if not completed:
            raise ValueError("Trainer did not save a completed epoch checkpoint")
        _, checkpoint = max(completed)
    else:
        checkpoint = output / f"checkpoint-{plan['steps']}"
        state = read_object(checkpoint / "trainer_state.json")
        if state.get("global_step") != plan["steps"]:
            raise ValueError("Trainer did not finish the exact number of optimizer updates")
    weights = sorted(
        path for path in checkpoint.rglob("*.safetensors") if path.is_file() and path.stat().st_size
    )
    config_name = "adapter_config.json" if course == "text" else "config.json"
    if not weights or not (checkpoint / config_name).is_file():
        raise ValueError("Missing model/adapter config or weight shards at the designated step")
    ready = {
        **plan,
        "selected_checkpoint": str(checkpoint.relative_to(root)),
        "weight_files": [str(path.relative_to(checkpoint)) for path in weights],
    }
    with (root / "ready.json").open("x", encoding="utf-8") as file:
        json.dump(ready, file, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--provider", choices=("hf", "modal", "runpod"), default="hf")
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--image")
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--mount", type=Path)
    parser.add_argument(
        "--native-runpod",
        action="store_true",
        help="Run the bounded single-GPU native-tool LoRA recipe from ROOT JSON",
    )
    args = parser.parse_args()
    if args.native_runpod:
        if args.provider != "runpod" or args.world_size != 1:
            raise ValueError("Native RunPod LoRA requires provider=runpod and world-size=1")
        sys.path.insert(0, str(Path(__file__).parent / "runpod"))
        from native_train import train as train_native

        train_native(read_object(args.root))
    else:
        train(
            args.root,
            provider=args.provider,
            phase=args.phase,
            image=args.image,
            world_size=args.world_size,
            workspace=args.workspace,
            mount=args.mount,
        )


if __name__ == "__main__":
    main()
