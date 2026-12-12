"""Resolve one pinned Halo recipe and prepare an offline provider launch bundle."""

import argparse
import json
import math
import re
import shlex
import shutil
import subprocess
from decimal import Decimal, InvalidOperation
from pathlib import Path

from run_sft import (
    BASE,
    PHASES,
    PILOT_DATA_SHA256,
    PLATFORMS,
    REVISION,
    TEXT_DATA_SHA256,
    digest,
    read_object,
    validate_text_audit,
)

HERE = Path(__file__).resolve().parent
LAB_OS = "d5855c499ed4e601e1377a991d942e25f4689545"
VISION_RECIPE = "evals/halo_configs/gemma4_screencheck_sft.yaml"
TEXT_RECIPE = "gemma4-26b-a4b-labos-sft-lora.yaml"
SAFE_NAME = re.compile(r"[a-z][a-z0-9-]{0,47}\Z")
DIGEST_IMAGE = re.compile(r"public\.ecr\.aws/whitecircle/halo@sha256:[a-f0-9]{64}\Z")


def exact_source(root):
    def git(*argv):
        return subprocess.check_output(["git", "-C", str(root), *argv], text=True)

    if git("rev-parse", "HEAD").strip() != LAB_OS:
        raise ValueError(f"Lab OS must be at {LAB_OS}")
    if git("status", "--porcelain", "--", VISION_RECIPE).strip():
        raise ValueError("Upstream recipe has local edits")
    return root / VISION_RECIPE


def expected_charge(provider, seconds):
    if provider == "modal":
        # Modal CPU units are physical cores; include 60 s startup and 2 s scale-down.
        return Decimal(seconds + 62) * (
            8 * Decimal(".002081") + 16 * Decimal(".0000131") + 128 * Decimal(".00000222")
        )
    if provider == "hf":
        return Decimal(math.ceil(seconds / 60) + 1) * Decimal(40) / 60
    return Decimal(max(3600, seconds)) * 8 * Decimal("8.50") / 3600


def commands(plan, *, image, namespace, resource_group, storage):
    provider, run_id = plan["provider"], plan["run_id"]
    root = f"{PLATFORMS[provider]['mount']}/{run_id}"
    runtime = ["python", root + "/run_sft.py", root]
    if provider == "modal":
        if plan["phase"] != "smoke":
            return None
        return (
            f"LABOS_SFT_IMAGE={shlex.quote(image)} LABOS_SFT_VOLUME={shlex.quote(storage)} "
            f"modal run --env {shlex.quote(namespace)} modal_sft.py::train --run-id {run_id} --phase {plan['phase']}"
        )
    if provider == "hf":
        return shlex.join(
            [
                "hf",
                "jobs",
                "run",
                "--namespace",
                namespace,
                "--resource-group-id",
                resource_group,
                "--flavor",
                "h200x8",
                "--timeout",
                f"{plan['wall_seconds']}s",
                "--volume",
                f"hf://buckets/{storage}:/outputs",
                "--detach",
                image,
                *runtime,
            ]
        )
    return {
        "serverless_minimum_timeout": "1h",
        "stop_vm": 'nebius compute instance stop --id "$VM_ID"',
    }


def resolve_config(recipe, plan):
    import yaml

    config = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    if config.get("model_name_or_path") != BASE or config.get("expert_parallel_size") != 8:
        raise ValueError("Recipe model or parallelism differs from the reviewed eight-rank run")
    root = f"{PLATFORMS[plan['provider']]['mount']}/{plan['run_id']}"
    config.update(
        model_revision=REVISION,
        dataset=[root + "/train.jsonl"],
        output_dir=root + "/checkpoints",
        report_to="none",
        train_on_completions_only=True,
        save_strategy="steps",
        save_steps=plan["steps"],
        max_steps=plan["steps"],
        eval_strategy="no",
        warmup_steps=0 if plan["phase"] == "smoke" else 2,
        save_total_limit=1,
        push_to_hub=False,
        save_only_model=True,
        bf16=True,
    )
    return config


def prepare(args, plan):
    if any(
        value is None
        for value in (
            args.lab_os_src,
            args.data,
            args.image,
            args.storage,
            args.admission,
        )
    ):
        raise ValueError(
            "Preparation needs --lab-os-src, --data, --image, --storage and --admission"
        )
    if args.provider == "nebius":
        raise ValueError(
            "Nebius is operator-watched only; the minimum serverless timeout exceeds both ceilings"
        )
    if args.provider == "modal" and args.phase != "smoke":
        raise ValueError("Current Modal authorization does not cover this job; this pilot is not admitted")
    if not DIGEST_IMAGE.fullmatch(args.image):
        raise ValueError("Use the immutable official Halo ECR digest for your GPU family")
    if not args.namespace or (args.provider == "hf" and not args.resource_group):
        raise ValueError("Use a dedicated Modal environment or HF namespace plus resource group")
    receipt = read_object(args.admission)
    keys = ("provider", "phase", "run_id", "course", "wall_seconds")
    if any(receipt.get(key) != plan[key] for key in keys) or any(
        receipt.get(key) != value
        for key, value in (
            ("namespace", args.namespace),
            ("resource_group", args.resource_group),
            ("image", args.image),
            ("storage", args.storage),
            ("data_sha256", digest(args.data)),
        )
    ):
        raise ValueError("Admission receipt does not match this exact job and data")
    for key in (
        "owner_approval_reference",
        "provider_limit_reference",
        "data_review_reference",
    ):
        if not isinstance(receipt.get(key), str) or not receipt[key].strip():
            raise ValueError(f"Missing admission evidence: {key}")
    if args.phase == "pilot" and not receipt.get("matching_smoke_reference"):
        raise ValueError("Pilot requires passing smoke from identical recipe, shape, and image")
    if (
        receipt.get("bounded_side_resources") is not True
        or receipt.get("private_storage") is not True
    ):
        raise ValueError("All side resources must be cost-bounded and storage must be private")
    try:
        spend_limit, side_bound = (
            Decimal(str(receipt[key])) for key in ("provider_limit_usd", "side_bound_usd")
        )
    except (KeyError, InvalidOperation) as exc:
        raise ValueError("Missing or invalid monetary bounds") from exc
    max_allowed = Decimal(plan["ceiling_usd"])
    charge = expected_charge(args.provider, plan["wall_seconds"])
    if (
        not spend_limit.is_finite()
        or not side_bound.is_finite()
        or side_bound < 0
        or not charge <= spend_limit <= max_allowed - side_bound
    ):
        raise ValueError(
            "Compute limit plus side resource bound does not fit the requested ceiling"
        )
    vision_recipe = exact_source(args.lab_os_src)
    recipe = vision_recipe if args.course == "vision" else HERE / TEXT_RECIPE
    config = resolve_config(recipe, plan)
    if receipt.get("recipe_sha256") != digest(recipe):
        raise ValueError("Admission did not pin the selected recipe bytes")
    expected_data = PILOT_DATA_SHA256 if args.course == "vision" else TEXT_DATA_SHA256
    if receipt["data_sha256"] != expected_data:
        raise ValueError("Data bytes do not match the pinned audited corpus for this course")
    if args.course == "text":
        if args.mask_audit is None:
            raise ValueError("Text preparation requires --mask-audit")
        validate_text_audit(
            read_object(args.mask_audit),
            digest(HERE / "masking.py"),
            digest(HERE / "check_cpu.py"),
        )
    output = args.prepare
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.data, output / "train.jsonl")
    shutil.copyfile(HERE / "run_sft.py", output / "run_sft.py")
    (output / "sft.yaml").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    plan.update(
        image=args.image,
        data_sha256=digest(output / "train.jsonl"),
        config_sha256=digest(output / "sft.yaml"),
        recipe_sha256=digest(recipe),
        run_sha256=digest(output / "run_sft.py"),
    )
    if args.course == "text":
        shutil.copyfile(HERE / "masking.py", output / "masking.py")
        shutil.copyfile(args.mask_audit, output / "mask_audit.json")
        plan.update(
            masking_sha256=digest(output / "masking.py"),
            mask_audit_sha256=digest(output / "mask_audit.json"),
        )
        validate_text_audit(
            read_object(output / "mask_audit.json"),
            plan["masking_sha256"],
            digest(HERE / "check_cpu.py"),
        )
    if plan["data_sha256"] != receipt["data_sha256"]:
        raise ValueError("Source changed during staging")
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=PLATFORMS, required=True)
    parser.add_argument("--course", choices=("vision", "text"), default="vision")
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--run-id", default="friday-preview")
    parser.add_argument("--limit-usd", type=int, help="Optional stricter owner ceiling")
    parser.add_argument("--lab-os-src", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--image")
    parser.add_argument("--namespace", help="Modal environment or HF organization")
    parser.add_argument("--resource-group", help="HF Enterprise resource group ID")
    parser.add_argument("--storage", help="Private Modal volume or HF bucket owner/name")
    parser.add_argument(
        "--admission",
        type=Path,
        help="Owner-reviewed local receipt; never included in the bundle",
    )
    parser.add_argument(
        "--mask-audit", type=Path, help="Successful full-corpus text mask-audit receipt"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print offline; no paths, credentials or provider are opened",
    )
    mode.add_argument(
        "--prepare",
        type=Path,
        help="Write an offline staging bundle; never submits or uploads",
    )
    args = parser.parse_args()
    if not SAFE_NAME.fullmatch(args.run_id) or (args.prepare and args.run_id == "friday-preview"):
        parser.error("Use a unique lowercase run ID with letters, digits and hyphens")
    ceiling = PHASES[args.phase]
    if args.provider == "modal":
        ceiling = min(ceiling, 15)
    if args.limit_usd is not None:
        if not 0 < args.limit_usd <= ceiling:
            parser.error("Owner ceiling must be positive and may only tighten the phase limit")
        ceiling = args.limit_usd
    platform = PLATFORMS[args.provider]
    wall = platform[args.phase]
    charge = expected_charge(args.provider, wall)
    plan = {
        "provider": args.provider,
        "course": args.course,
        "phase": args.phase,
        "run_id": args.run_id,
        "lab_os_commit": LAB_OS,
        "model": BASE,
        "revision": REVISION,
        "shape": platform["shape"],
        "wall_seconds": wall,
        "ceiling_usd": ceiling,
        "report_to": "none",
        "steps": 1 if args.phase == "smoke" else (18 if args.course == "vision" else 8),
        "checkpoint": "checkpoints/",
        "reference_image_tag_not_pinned": platform["image"],
        "meter_estimate_not_all_in_usd": str(round(charge, 2)),
    }
    command = commands(
        plan,
        image=args.image or "public.ecr.aws/whitecircle/halo@sha256:<verified-digest>",
        namespace=args.namespace or "<approved-isolation-scope>",
        resource_group=args.resource_group or "<approved-group>",
        storage=args.storage or "<private-volume>",
    )
    if args.prepare:
        try:
            prepare(args, plan)
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
    if args.prepare:
        admission = "local bundle only; operator must verify provider limits"
    elif args.provider == "nebius":
        admission = "BLOCKED: operator-watched only; no admitted Nebius run"
    elif charge > ceiling:
        admission = "BLOCKED: reference compute exceeds the effective ceiling"
        command = None
    else:
        admission = "PREVIEW ONLY: no provider cap, storage, or entitlement checked"
    print(
        json.dumps(
            {**plan, "provider_command_not_run": command, "admission": admission},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
