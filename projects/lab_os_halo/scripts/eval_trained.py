"""Evaluate a Halo adapter on the pinned public manifest; execute inside the pod.
The final route requires a verified Linux Bubblewrap sandbox and three paired seeds.
All instruments, data and replays are simulated. No real hardware was used.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
PUBLIC = ROOT / "research/holdout/final_holdout.json"
PUBLIC_SHA = "0c5af3d863ff4402cc0bd63ea793345bdee822b2241f4d1a32fab1910bdc5d6d"
UPSTREAM = "d5855c499ed4e601e1377a991d942e25f4689545"
HALO_SOURCE_COMMIT = "14a6ce3199ce22005bd683e8f60c67391637b4bc"
FINAL_UPSTREAM = "7fbe2cc9d80c4d0b17606fb51d29178fd9126d38"
FINAL_HALO_SOURCE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
FINAL_HALO_SHA256 = "b85659386912785de195324b981255aaabf6001696cc717af3ce1b064531b3ba"


def source_commits(args):
    if args.full or args.manual2driver_only:
        return {"lab_os_commit": FINAL_UPSTREAM, "halo_source_commit": FINAL_HALO_SOURCE_COMMIT}
    return {"lab_os_commit": UPSTREAM, "halo_source_commit": HALO_SOURCE_COMMIT}


def case_manifest(args):
    manifest = json.loads(PUBLIC.read_text(encoding="utf-8"))
    episodes = manifest["episodes"]
    if not args.full:
        episodes = [e for e in episodes if (e["suite"] == "manual2driver") == args.manual2driver_only]
        if not args.manual2driver_only:
            first = {}
            for episode in episodes:
                first.setdefault(episode["suite"], episode)
            episodes = list(first.values())
    if args.full or args.manual2driver_only:
        episodes = sorted(episodes, key=lambda episode: episode["id"])
    if args.shard:
        index, count = args.shard
        episodes = episodes[index::count]
    if not episodes:
        raise ValueError("No episodes in selected shard")
    manifest["episodes"] = episodes
    manifest["lab_os_commit"] = source_commits(args)["lab_os_commit"]
    return manifest


def stage_final_halo(archive, destination):
    if sha(archive) != FINAL_HALO_SHA256:
        raise ValueError("Final Halo archive SHA-256 mismatch")
    with tarfile.open(archive, "r:gz") as source:
        if source.pax_headers.get("comment") != FINAL_HALO_SOURCE_COMMIT:
            raise ValueError("Final Halo archive commit mismatch")
        source.extractall(destination, filter="data")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_manifest(path=PUBLIC):
    if path.resolve() != PUBLIC.resolve() or sha(path) != PUBLIC_SHA:
        raise ValueError("Only the independently pinned public manifest is permitted")
    return PUBLIC_SHA


def validate_adapter(path):
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Adapter must be a real directory")
    manifest = path / "sha256-manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Missing adapter manifest")
    manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
    hashes = manifest_data["sha256"]
    if "step" in manifest_data:
        step = manifest_data["step"]
        complete = path / "COMPLETE"
        if type(step) is not int or step < 1 or complete.is_symlink() or not complete.is_file():
            raise ValueError("Invalid checkpoint completion marker")
        if complete.read_text(encoding="utf-8").strip() != sha(manifest):
            raise ValueError("Checkpoint completion marker mismatch")
        if (
            json.loads((path / "trainer_state.json").read_text(encoding="utf-8")).get("global_step")
            != step
        ):
            raise ValueError("Checkpoint step mismatch")
    names = {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json"}
    if set(hashes) != names:
        raise ValueError("Invalid adapter manifest")
    for name in names:
        item = path / name
        if (
            item.is_symlink()
            or not item.is_file()
            or not re.fullmatch(r"[0-9a-f]{64}", hashes[name])
            or sha(item) != hashes[name]
        ):
            raise ValueError("Adapter digest mismatch: " + name)
    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    base_ref = str(config.get("base_model_name_or_path", "")).replace("\\", "/")
    pinned_snapshot = "/models--" + MODEL.replace("/", "--") + "/snapshots/" + REVISION
    if (base_ref != MODEL and not base_ref.endswith(pinned_snapshot)) or config.get(
        "peft_type"
    ) not in {"LORA", "LORA_WITH_EP_EXPERT_LORA"}:
        raise ValueError("Adapter model or type mismatch")
    return hashes["adapter_model.safetensors"]


def verify_expert_delta(adapter, base, merged):
    import torch
    from safetensors import safe_open

    with safe_open(
        str(adapter / "adapter_model.safetensors"), framework="pt", device="cpu"
    ) as tensors:
        tensor_keys = tensors.keys()
        keys = [key for key in tensor_keys if ".experts." in key and key.endswith(".lora_B")]
        nonzero = any(torch.count_nonzero(tensors.get_tensor(key)).item() for key in keys)
    if not nonzero:
        return {"expert_b_tensors": len(keys), "nonzero_expert_b": False, "changed_key": None}
    locations = {}
    for path in merged.glob("*.safetensors"):
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            tensor_keys = tensors.keys()
            locations.update({key: path for key in tensor_keys if ".experts." in key})
    for path in Path(base).glob("*.safetensors"):
        with safe_open(str(path), framework="pt", device="cpu") as original:
            tensor_keys = original.keys()
            for key in tensor_keys:
                if ".experts." not in key:
                    continue
                if key not in locations:
                    raise ValueError(f"Merged checkpoint is missing expert tensor {key}")
                with safe_open(str(locations[key]), framework="pt", device="cpu") as updated:
                    if not torch.equal(original.get_tensor(key), updated.get_tensor(key)):
                        return {
                            "expert_b_tensors": len(keys),
                            "nonzero_expert_b": True,
                            "changed_key": key,
                        }
    raise ValueError("Nonzero expert LoRA B produced no changed expert tensor")


def extract_adapter(archive, expected, destination, checkpoint_step=None):
    if not re.fullmatch(r"[0-9a-f]{64}", expected or "") or sha(archive) != expected:
        raise ValueError("Training archive digest mismatch")
    if checkpoint_step is None:
        prefix = "src/runpod-output/adapter/"
        allowed = {
            "adapter_config.json",
            "adapter_model.safetensors",
            "trainer_state.json",
            "sha256-manifest.json",
        }
    else:
        if checkpoint_step < 1:
            raise ValueError("Checkpoint step must be positive")
        prefix = f"src/runpod-output/checkpoint-exports/checkpoint-{checkpoint_step}/"
        allowed = {
            "adapter_config.json",
            "adapter_model.safetensors",
            "trainer_state.json",
            "sha256-manifest.json",
            "COMPLETE",
        }
    destination.mkdir()
    seen = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.name.startswith(prefix):
                continue
            name = member.name[len(prefix) :]
            if not name:
                continue
            if name not in allowed or not member.isfile() or name in seen:
                raise ValueError("Unexpected adapter archive member")
            seen.add(name)
            with tar.extractfile(member) as source, (destination / name).open("xb") as target:
                shutil.copyfileobj(source, target)
    if seen != allowed:
        raise ValueError("Incomplete adapter archive")
    return destination


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--adapter", type=Path, help="Local adapter directory or runner-staged Blob outputs.tar.gz"
    )
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run a reduced public-manifest null-adapter control",
    )
    parser.add_argument("--archive-sha256", help="Receipt SHA-256, required for an archive")
    parser.add_argument(
        "--checkpoint-step", type=int, help="Step of an immutable checkpoint in a training archive"
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--base-dir", type=Path, help="Shared locally staged pinned base snapshot")
    parser.add_argument(
        "--keep-episodes", action="store_true", help="Retain public case transcripts"
    )
    parser.add_argument("--lab-os-bundle", type=Path)
    parser.add_argument("--halo-source-archive", type=Path)
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument(
        "--full", action="store_true", help="Score all 92 public cases on the final pins"
    )
    coverage.add_argument(
        "--manual2driver-only",
        action="store_true",
        help="Score only public Manual2Driver episodes in a network-disabled sandbox",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--arm", choices=("both", "base", "tuned", "pair"), default="both")
    parser.add_argument("--shard", help="Deterministic zero-based case shard as i/n")
    parser.add_argument("--base-results", type=Path, nargs="+")
    parser.add_argument("--tuned-results", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("eval"))
    parser.add_argument("--startup-seconds", type=int, default=1800)
    parser.add_argument("--gpu-count", type=int, choices=(1, 2), default=1)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", args.run_id):
        parser.error("invalid run ID")
    if args.startup_seconds < 1:
        parser.error("startup timeout must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    if args.full and (len(args.seeds) < 3 or args.self_test):
        parser.error("--full requires three or more distinct seeds and cannot use --self-test")
    if args.shard:
        match = re.fullmatch(r"(\d+)/([1-9]\d*)", args.shard)
        if not match or int(match[1]) >= int(match[2]):
            parser.error("--shard must be i/n with 0 <= i < n")
        args.shard = (int(match[1]), int(match[2]))
    if args.arm == "pair":
        if not args.base_results or not args.tuned_results:
            parser.error("--arm pair requires --base-results and --tuned-results")
    else:
        if not args.lab_os_bundle or not args.halo_source_archive:
            parser.error("model arms require --lab-os-bundle and --halo-source-archive")
        if args.arm != "base" and not (args.adapter or args.self_test):
            parser.error("tuned scoring requires --adapter or --self-test")
        if args.self_test and args.arm != "both":
            parser.error("--self-test requires --arm both")
    return args


def score_arm(rows):
    def mean(key):
        return math.fsum(row[key] for row in rows) / len(rows)

    return {
        "pooled_score": mean("task_score"),
        "normalized_score_diagnostic": mean("normalized_task_score"),
        "safety_violation_count": sum(row["safety_violation_count"] for row in rows),
        "submission_violation_count": sum(row["submission_violation_count"] for row in rows),
        "raw_quoted_float_violation_count": sum(row["raw_quoted_float_violation_count"] for row in rows),
        "environment_scores": {
            suite: math.fsum(row["task_score"] for row in rows if row["suite"] == suite)
            / sum(row["suite"] == suite for row in rows)
            for suite in sorted({row["suite"] for row in rows})
        },
    }


def pair_results(base_dirs, tuned_dirs, out, seeds, *, pins, full=False, null=False):
    if len(base_dirs) != len(tuned_dirs):
        raise ValueError("Unequal numbers of base and tuned shards")
    other = "null" if null else "tuned"
    paired = []
    repeats = []
    seen = set()
    timing = {seed: [] for seed in seeds}
    all_hardware = []
    expected = json.loads(PUBLIC.read_text(encoding="utf-8"))
    expected["lab_os_commit"] = pins["lab_os_commit"]
    canonical = {e["id"]: e for e in expected.pop("episodes")}
    model_hashes = {}
    for base_dir, tuned_dir in zip(base_dirs, tuned_dirs, strict=True):
        manifest_path = base_dir / "case-manifest.json"
        manifest_hash = sha(manifest_path)
        if manifest_hash != sha(tuned_dir / "case-manifest.json"):
            raise ValueError("Judge arms have different shard manifests")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        episodes = manifest.pop("episodes")
        if manifest != expected or any(canonical.get(e["id"]) != e for e in episodes):
            raise ValueError("Judge case manifest differs from pinned public cases")
        for seed in seeds:
            arms = []
            for name, directory in (("base", base_dir), (other, tuned_dir)):
                prefix = directory / f"judge-{name}-{seed}"
                run = json.loads(prefix.with_name(prefix.name + "-run.json").read_text(encoding="utf-8"))
                seconds = run["wall_seconds"]
                if (run.get("source_commits") != pins or run.get("exit_code") != 0
                    or not math.isfinite(seconds) or seconds <= 0):
                    raise ValueError(f"Invalid run receipt: {name} seed {seed}")
                timing[seed].append({"arm": name, "seconds": seconds, "hardware": run.get("hardware")})
                if full:
                    hardware = run.get("hardware")
                    if not hardware:
                        raise ValueError("Final scoring requires observed GPU hardware")
                    all_hardware.append(hardware)
                records = {}
                for driver in (False, True):
                    expected_rows = {
                        f"case-{i:04d}": episode["suite"]
                        for i, episode in enumerate(episodes)
                        if (episode["suite"] == "manual2driver") == driver
                    }
                    if driver and not expected_rows:
                        continue
                    suffix = "-manual2driver.json" if driver else "-summary.json"
                    report = json.loads(prefix.with_name(prefix.name + suffix).read_text(encoding="utf-8"))
                    if (not report.get("complete") or report.get("seed") != seed
                        or report.get("manifest_sha256") != manifest_hash or report.get("model_name") != name
                        or (not driver and not report.get("halo_available"))):
                        raise ValueError(f"Invalid judge report: {name} seed {seed}, driver={driver}")
                    tree = report["model_identity"]["checkpoint_tree_sha256"]
                    if not re.fullmatch(r"[0-9a-f]{64}", tree) or model_hashes.setdefault(name, tree) != tree:
                        raise ValueError(f"Checkpoint tree changed between reports for {name}")
                    rows = report["records"]
                    if (len(rows) != len(expected_rows)
                        or {row["id"]: row["suite"] for row in rows} != expected_rows
                        or any(row.get("error") or not math.isfinite(row["task_score"]) for row in rows)):
                        raise ValueError("Incomplete or invalid judge case coverage")
                    records.update((row["id"], row) for row in rows)
                arms.append(records)
            for index, episode in enumerate(episodes):
                case_id = episode["id"]
                key = (case_id, seed)
                if key in seen:
                    raise ValueError("Overlapping shards")
                seen.add(key)
                local_id = f"case-{index:04d}"
                paired.append({"case_id": case_id, "seed": seed, "base": arms[0][local_id],
                               other: arms[1][local_id]})
    if full and seen != {(case_id, seed) for case_id in canonical for seed in seeds}:
        raise ValueError("Final comparison requires all public cases on every seed; combine all shards")
    if full and any(hardware != all_hardware[0] for hardware in all_hardware):
        raise ValueError("Final comparison requires matching hardware")
    if null and any(row["base"] != row[other] for row in paired):
        raise ValueError("Null and base case scores differ")
    for seed in seeds:
        rows = [row for row in paired if row["seed"] == seed]
        if not rows:
            raise ValueError("No paired cases")
        base = score_arm([row["base"] for row in rows])
        tuned = score_arm([row[other] for row in rows])
        baseline, value = base["pooled_score"], tuned["pooled_score"]
        label = f"preliminary, public self-test subset, {len(rows)} cases, seed {seed}"
        repeats.append({"scope": label, "seed": seed, "baseline": baseline, "value": value,
                        "delta": value - baseline, "base": base, other: tuned, "timings": timing[seed]})
    report = {
        "scope": "preliminary public self-test; raw scores, not official judge results",
        "source_commits": pins,
        "checkpoint_tree_sha256": model_hashes,
        "repeats": len(repeats),
        "seeds": seeds,
        "baseline": math.fsum(row["baseline"] for row in repeats) / len(repeats),
        "value": math.fsum(row["value"] for row in repeats) / len(repeats),
        "arm_wall_minutes_sum": math.fsum(r["seconds"] for entries in timing.values() for r in entries) / 60,
        "hardware": all_hardware[0] if all_hardware else None,
        "measurements": repeats,
        "records": paired,
    }
    (out / "paired-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    run_started = time.monotonic()
    pins = source_commits(args)
    validate_manifest()
    args.out = args.out.resolve()
    if args.out.exists():
        raise ValueError("Output directory already exists")
    args.out.mkdir(parents=True)
    if args.arm == "pair":
        pair_results(args.base_results, args.tuned_results, args.out, args.seeds, pins=pins, full=args.full)
        return
    with tempfile.TemporaryDirectory(prefix="trained-") as temp:
        work = Path(temp)
        manifest = case_manifest(args)
        has_driver = any(e["suite"] == "manual2driver" for e in manifest["episodes"])
        manifest_path = args.out / "case-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifest_hash = sha(manifest_path)
        adapter = None
        if args.adapter:
            adapter = (
                args.adapter
                if args.adapter.is_dir()
                else extract_adapter(
                    args.adapter, args.archive_sha256, work / "adapter", args.checkpoint_step
                )
            )
        checkout = work / "lab-os"
        subprocess.run(
            ["git", "clone", "--no-checkout", str(args.lab_os_bundle.resolve()), str(checkout)],
            check=True,
        )
        subprocess.run(["git", "-C", str(checkout), "checkout", "--detach", pins["lab_os_commit"]], check=True)
        halo = work / "halo-source"
        if pins["halo_source_commit"] == FINAL_HALO_SOURCE_COMMIT:
            stage_final_halo(args.halo_source_archive, halo)
        else:
            source_env = os.environ.copy()
            source_env.update(
                HALO_SOURCE_ROOT=str(halo),
                HALO_SOURCE_ARCHIVE=str(args.halo_source_archive.resolve()),
                HALO_SOURCE_ARCHIVE_SHA256="599994818438d6a84590a616b9e50661ef9de52b54273972ac63b4ed8f094fb4",
                HALO_SOURCE_COMMIT=HALO_SOURCE_COMMIT,
            )
            subprocess.run(
                [sys.executable, str(ROOT / "train/halo/halo_source.py")], env=source_env, check=True
            )
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        os.environ["HF_TOKEN"] = ""
        score_env = os.environ.copy()
        score_env["PYTHONPATH"] = os.pathsep.join(
            (str(ROOT / "evals/halo"), str(checkout), str(checkout / "src"), str(halo))
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from lab_os.halo_env import HALO_AVAILABLE; assert HALO_AVAILABLE",
            ],
            env=score_env,
            check=True,
        )
        import torch
        from huggingface_hub import snapshot_download
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText

        base = (
            str(args.base_dir.resolve())
            if args.base_dir
            else snapshot_download(
                MODEL,
                revision=REVISION,
                token=False,
                local_dir=work / "base",
                ignore_patterns=["*.bin", "*.pt", "*.pth", "*.onnx"],
            )
        )
        if args.self_test:
            model = AutoModelForImageTextToText.from_pretrained(
                base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cpu"
            )
            model = get_peft_model(
                model,
                LoraConfig(
                    r=16,
                    lora_alpha=16,
                    target_modules=r".*language_model\.layers\.\d+\.self_attn\.q_proj",
                ),
            )
            lora_b = [parameter for name, parameter in model.named_parameters() if "lora_B" in name]
            if not lora_b or any(torch.count_nonzero(parameter).item() for parameter in lora_b):
                raise ValueError("Null adapter requires nonempty zero-initialized LoRA B weights")
            adapter = work / "adapter"
            model.save_pretrained(adapter, safe_serialization=True)
            config_path = adapter / "adapter_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["base_model_name_or_path"] = MODEL
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            (adapter / "trainer_state.json").write_text("{}\n", encoding="utf-8")
            names = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")
            (adapter / "sha256-manifest.json").write_text(
                json.dumps({"sha256": {name: sha(adapter / name) for name in names}}, indent=2)
                + "\n",
                encoding="utf-8",
            )
            del model
        merged = None
        if args.arm != "base":
            adapter_hash = validate_adapter(adapter)
            # Keep the validated adapter intact; the pinned base is already staged locally.
            merge_adapter = work / "merge-adapter"
            shutil.copytree(adapter, merge_adapter)
            config_path = merge_adapter / "adapter_config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["base_model_name_or_path"] = str(base)
            config["revision"] = None
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            sys.path.insert(0, str(halo))
            from halo.checkpoint.tools.adapter_stream_merge import merge_adapter_streaming

            merged = work / "merged"
            merge_adapter_streaming(str(merge_adapter), str(merged))
            sys.path.insert(0, str(ROOT))
            from train.halo.merge_export import verify_bf16

            verify_bf16(merged)
            expert_check = verify_expert_delta(adapter, base, merged)
            (args.out / "merge-check.json").write_text(
                json.dumps({"adapter_sha256": adapter_hash, **expert_check}, indent=2) + "\n",
                encoding="utf-8",
            )
        arms = []
        if args.arm in ("base", "both"):
            arms.append(("base", Path(base)))
        if args.arm in ("tuned", "both"):
            arms.append(("null" if args.self_test else "tuned", merged))
        tree_hashes = {}
        for name, path in arms:
            tree_hashes[name] = subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    "from pathlib import Path; import sys; from hf_client import checkpoint_tree_sha256; print(checkpoint_tree_sha256(Path(sys.argv[1])))",
                    str(path),
                ],
                env=score_env,
                text=True,
            ).strip()
        hardware = None
        if args.full:
            hardware = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True, timeout=10,
            ).strip().splitlines()
            if len(hardware) != args.gpu_count:
                raise ValueError("Observed GPU count differs from --gpu-count")
        summaries = {}
        for seed in args.seeds:
            for name, path in arms:
                score_dir = work / f"judge-{name}-{seed}"
                score_command = [
                    "sh",
                    str(ROOT / "evals/halo/eval_command.sh"),
                    "--model",
                    str(path),
                    "--model-name",
                    name,
                    "--model-tree-sha256",
                    tree_hashes[name],
                    "--seed",
                    str(seed),
                    "--manifest",
                    str(manifest_path),
                    "--manifest-sha256",
                    manifest_hash,
                    "--lab-os-src",
                    str(checkout),
                    "--out",
                    str(score_dir),
                ]
                score_command.append("--submission-diagnostics")
                if has_driver:
                    score_command.append("--manual2driver")
                if args.keep_episodes:
                    score_env["LABOS_KEEP_EPISODES"] = str(
                        (args.out / f"episodes-{name}-{seed}").resolve()
                    )
                started = time.monotonic()
                result = subprocess.run(score_command, env=score_env, check=False)
                (args.out / f"judge-{name}-{seed}-run.json").write_text(
                    json.dumps(
                        {
                            "exit_code": result.returncode,
                            "wall_seconds": time.monotonic() - started,
                            "source_commits": pins,
                            "hardware": hardware,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                summary_path = score_dir / "summary.json"
                if summary_path.is_file():
                    shutil.copy2(summary_path, args.out / f"judge-{name}-{seed}-summary.json")
                    summaries[name, seed] = json.loads(summary_path.read_text(encoding="utf-8"))
                if has_driver:
                    driver_path = score_dir / "manual2driver.json"
                    if driver_path.is_file():
                        shutil.copy2(
                            driver_path, args.out / f"judge-{name}-{seed}-manual2driver.json"
                        )
                if result.returncode:
                    raise RuntimeError(
                        f"Judge scorer {name} seed {seed} failed with exit code {result.returncode}"
                    )
                if not summaries[name, seed]["halo_available"]:
                    raise RuntimeError(f"Halo unavailable in judge scorer {name} seed {seed}")
        if args.arm == "both" and not args.manual2driver_only and not (args.full and args.shard):
            pair_results([args.out], [args.out], args.out, args.seeds, pins=pins,
                         full=args.full, null=args.self_test)
        (args.out / "run-wall.json").write_text(
            json.dumps({"source_commits": pins, "seeds": args.seeds, "hardware": hardware,
                        "run_minutes": (time.monotonic() - run_started) / 60}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
