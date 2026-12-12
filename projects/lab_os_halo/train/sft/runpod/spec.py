"""Generate a pinned, capped RunPod native-tool LoRA job spec and guest config."""

import argparse
import hashlib
import json
from pathlib import Path

from project import project


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--ref", required=True, help="Committed revision containing this recipe")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--length-report", type=Path, required=True)
    parser.add_argument("--native-audit", type=Path, required=True)
    parser.add_argument(
        "--probe-metrics", type=Path, help="Completed matching probe, required for a full run"
    )
    parser.add_argument(
        "--hourly-usd", type=float, help="Live H200 plus disk rate from the runner dry run"
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mode", choices=("bootstrap", "probe", "full"), required=True)
    parser.add_argument("--epochs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--max-probe-usd", type=float, default=5.0)
    parser.add_argument(
        "--attention-only",
        action="store_true",
        help="OOM retry; freeze dense and expert projections",
    )
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    data_sha, manifest_sha, lengths_sha = (
        digest(x) for x in (args.data, args.manifest, args.length_report)
    )
    report = json.loads(args.length_report.read_text(encoding="utf-8"))
    if (
        data_sha != "c9bf9ff6cc1ecfc649446f9292b8ce609ca889b573db40e415d2e04a105adc0f"
        or manifest_sha != "05f4d6b6e401c682b699d2d7846d3ad65fb1a19bd4f2b367488be620d5ff6b3a"
        or report["data_sha256"] != data_sha
        or report["manifest_sha256"] != manifest_sha
        or report["rows"] != 763
        or report["max_tokens"] > 36864
    ):
        raise ValueError("Inputs do not match the audited 763-row corpus or sequence limit")
    audit_sha = digest(args.native_audit)
    audit = json.loads(args.native_audit.read_text(encoding="utf-8"))
    if (
        audit["sha256"] != data_sha
        or audit["manifest_sha256"] != manifest_sha
        or audit["length_report_sha256"] != lengths_sha
        or audit["rows"] != 763
        or audit["assistant_targets"] != audit["complete_targets"]
    ):
        raise ValueError("Native mask audit receipt does not match the corpus")
    projection = None
    if args.mode == "full":
        if args.probe_metrics is None or args.hourly_usd is None:
            raise ValueError("A completed probe and live hourly rate are required for a full run")
        projection = project(
            json.loads(args.probe_metrics.read_text(encoding="utf-8")),
            report,
            args.hourly_usd,
            args.epochs,
            attention_only=args.attention_only,
        )
        if not projection["under_60_usd"]:
            raise ValueError("The requested full run exceeds the projection gate")
        print(json.dumps(projection, indent=2))
    config = {
        "mode": args.mode,
        "epochs": 1 if args.mode != "full" else args.epochs,
        "data": "runpod-input/train.jsonl",
        "manifest": "runpod-input/manifest.jsonl",
        "length_report": "runpod-input/lengths.json",
        "data_sha256": data_sha,
        "manifest_sha256": manifest_sha,
        "length_report_sha256": lengths_sha,
        "native_audit": "runpod-input/native-audit.json",
        "native_audit_sha256": audit_sha,
        "projection": projection,
        "attention_only": args.attention_only,
        "model_dir": "/workspace/model-snapshot",
        "output_dir": "runpod-output",
    }
    config_path = args.spec.with_suffix(".config.json")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    install = (
        "export RUNPOD_SETUP_START=$(date +%s); python -m pip install --break-system-packages 'torch==2.9.1' "
        "'torchvision==0.24.1' 'torchaudio==2.9.1' 'transformers==5.24.1' "
        "'peft==0.22.0' 'accelerate==1.12.0' 'pillow==12.0.0' && "
    )
    if args.mode == "bootstrap":
        install += "python train/sft/runpod/bootstrap_check.py runpod-input/config.json"
    else:
        install += (
            "python train/sft/run_sft.py runpod-input/config.json --provider runpod "
            "--world-size 1 --native-runpod"
        )
    spec = {
        "run_id": args.run_id,
        "repo": str(args.repo.resolve()),
        "ref": args.ref,
        "gpu": ["NVIDIA RTX A5000", "NVIDIA A40"] if args.mode == "bootstrap" else "NVIDIA H200",
        "gpu_count": 1,
        "cloud": "secure",
        "disk_gb": 50 if args.mode == "bootstrap" else 220,
        "timeout_seconds": 1200
        if args.mode == "bootstrap"
        else 1800
        if args.mode == "probe"
        else 45000,
        "boot_limit_seconds": 300,
        "prestart_allowance_seconds": 300,
        "boot_deadman": True,
        "max_cost_usd": 1.0
        if args.mode == "bootstrap"
        else args.max_probe_usd
        if args.mode == "probe"
        else 70.0,
        "capacity_wait_seconds": 0,
        "command": ["bash", "-lc", install],
        "data": [
            {"path": str(path.resolve()), "sha256": sha, "dest": dest}
            for path, sha, dest in (
                (args.data, data_sha, "runpod-input/train.jsonl"),
                (args.manifest, manifest_sha, "runpod-input/manifest.jsonl"),
                (args.length_report, lengths_sha, "runpod-input/lengths.json"),
                (args.native_audit, audit_sha, "runpod-input/native-audit.json"),
                (config_path, digest(config_path), "runpod-input/config.json"),
            )
        ],
        "outputs": ["runpod-output"],
        "small_results": ["runpod-output/metrics.json"],
    }
    args.spec.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(f"Spec: {args.spec}; config: {config_path}")


if __name__ == "__main__":
    main()
