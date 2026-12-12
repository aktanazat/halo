"""Bounded, native-tool Gemma LoRA text training for the RunPod lane."""

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from lengths import digest, linked_rows

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MAX_LENGTH = 36864


def split_rows(rows, lengths, seed=0):
    """Stratify validation by suite, retaining the eight longest for the probe."""
    by_seed = {x[1]["seed"]: x for x in rows}
    if len(by_seed) != len(rows) or set(by_seed) != {x["seed"] for x in lengths}:
        raise ValueError("Length report does not match unique corpus seeds")
    ranked = sorted(lengths, key=lambda x: (-x["tokens"], x["seed"]))
    if any(x["tokens"] > MAX_LENGTH for x in ranked):
        raise ValueError("A row exceeds the nontruncating sequence limit")
    reserved = {x["seed"] for x in ranked[:8]}
    rng = np.random.default_rng(seed)
    val_seeds = set()
    for suite in ("hplc", "ppms", "potentiostat"):
        items = sorted(
            x["seed"] for x in lengths if x["suite"] == suite and x["seed"] not in reserved
        )
        total = sum(x["suite"] == suite for x in lengths)
        count = round(total * 0.1)
        if count < 1 or count >= len(items):
            raise ValueError("Cannot reserve a nonempty suite validation split")
        val_seeds.update(int(x) for x in rng.choice(items, size=count, replace=False))
    train = [by_seed[x["seed"]] for x in ranked if x["seed"] not in val_seeds]
    val = [by_seed[x["seed"]] for x in ranked if x["seed"] in val_seeds]
    return train, val


def verified_snapshot(destination):
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
    if info.sha != REVISION:
        raise ValueError("Model metadata did not resolve to the pinned revision")
    local = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            local_dir=destination,
            ignore_patterns=["*.bin", "*.pt", "*.pth", "*.onnx"],
        )
    )
    checked = {}
    for entry in info.siblings:
        path = local / entry.rfilename
        if path.is_file() and entry.lfs is not None:
            expected = entry.lfs.sha256
            actual = digest(path)
            if actual != expected:
                raise ValueError(f"LFS SHA-256 mismatch for {entry.rfilename}")
            checked[entry.rfilename] = actual
    shards = {item.rfilename for item in info.siblings if item.rfilename.endswith(".safetensors")}
    if not shards or not shards.issubset(checked):
        raise ValueError("Not every safetensors shard was verified against an LFS SHA-256")
    return local, checked


def write_metrics(path, metrics):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def train(config):
    import torch
    from masking import corrected_labels
    from peft import LoraConfig, get_peft_model
    from pilot_tool_parse import parse_tool_call
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    metrics_path = root / "metrics.json"
    metrics = {
        "mode": config["mode"],
        "model": MODEL,
        "revision": REVISION,
        "dataset_sha256": config["data_sha256"],
        "manifest_sha256": config["manifest_sha256"],
        "max_seq_len": MAX_LENGTH,
        "lora_rank": 16,
        "lora_alpha": 32,
        "gradient_accumulation": 8,
        "attention_only": config["attention_only"],
        "epochs": [],
        "steps": [],
        "micro_steps": [],
        "generations": [],
    }
    try:
        if config["mode"] not in {"probe", "full"} or config["epochs"] not in (1, 2):
            raise ValueError("Invalid training mode or epoch count")
        if config["mode"] == "full" and (
            not config.get("projection")
            or not config["projection"].get("under_60_usd")
            or config["projection"].get("epochs") != config["epochs"]
        ):
            raise ValueError("Full training requires a matching under-cap probe projection")
        data, manifest, report = map(
            Path, (config["data"], config["manifest"], config["length_report"])
        )
        if (
            digest(data) != config["data_sha256"]
            or digest(manifest) != config["manifest_sha256"]
            or digest(report) != config["length_report_sha256"]
        ):
            raise ValueError("Input digest mismatch")
        profile = json.loads(report.read_text(encoding="utf-8"))
        audit_path = Path(config["native_audit"])
        if digest(audit_path) != config["native_audit_sha256"]:
            raise ValueError("Native mask audit receipt digest mismatch")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if (
            audit["sha256"] != config["data_sha256"]
            or audit["manifest_sha256"] != config["manifest_sha256"]
            or audit["length_report_sha256"] != config["length_report_sha256"]
            or audit["rows"] != 763
            or audit["masking_sha256"]
            != digest(Path(__file__).resolve().parent.parent / "masking.py")
            or audit["assistant_targets"] != audit["complete_targets"]
        ):
            raise ValueError("Native mask audit does not match the training inputs and mask")
        if (
            profile["data_sha256"] != config["data_sha256"]
            or profile["manifest_sha256"] != config["manifest_sha256"]
        ):
            raise ValueError("Length report provenance mismatch")
        rows = list(linked_rows(data, manifest))
        if len(rows) != 763:
            raise ValueError("Unexpected corpus row count")
        train_rows, val_rows = split_rows(rows, profile["records"])
        metrics["split"] = {
            "train_seeds": [m["seed"] for _, m in train_rows],
            "validation_seeds": [m["seed"] for _, m in val_rows],
        }
        counts = {x["seed"]: x["tokens"] for x in profile["records"]}
        snapshot, metrics["verified_lfs_sha256"] = verified_snapshot(config["model_dir"])
        processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        torch.manual_seed(0)
        torch.cuda.reset_peak_memory_stats()
        metrics["gpu"] = torch.cuda.get_device_name()
        model = AutoModelForMultimodalLM.from_pretrained(
            snapshot,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
        parameters = None
        if not config["attention_only"]:
            modules.extend(["gate_proj", "up_proj", "down_proj"])
            parameters = ["experts.gate_up_proj", "experts.down_proj"]
        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                bias="none",
                target_modules=modules,
                target_parameters=parameters,
                exclude_modules=r"(model\.(vision_tower|audio_tower)\..*|.*router.*)",
                task_type="CAUSAL_LM",
            ),
        )
        if any(
            p.requires_grad and ("router" in n or "vision_tower" in n)
            for n, p in model.named_parameters()
        ):
            raise ValueError("Unexpected trainable router or vision parameter")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5)
        metrics["setup_seconds"] = time.time() - float(os.environ["RUNPOD_SETUP_START"])
        write_metrics(metrics_path, metrics)

        def batch(row, meta):
            inputs = processor.apply_chat_template(
                row["prompt"],
                tools=row["tools"],
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=False,
            )
            ids = inputs["input_ids"][0].tolist()
            if len(ids) != counts[meta["seed"]] or len(ids) > MAX_LENGTH:
                raise ValueError("Native processor tokenization differs from the audited Halo row")
            labels = corrected_labels(
                processor.tokenizer, ids, ids, inputs["attention_mask"][0].tolist()
            )
            if not any(x != -100 for x in labels):
                raise ValueError("No assistant targets")
            inputs = {key: value.to("cuda") for key, value in inputs.items()}
            inputs["labels"] = torch.tensor([labels], device="cuda")
            return inputs

        rng = np.random.default_rng(0)
        for epoch in range(config["epochs"]):
            if config["mode"] == "probe":
                ordered = train_rows[:8]
                rest = [train_rows[i] for i in rng.permutation(len(train_rows) - 8) + 8]
                ordered.extend(rest[:24])
                if len(ordered) != 32:
                    raise ValueError("Insufficient probe rows")
            else:
                ordered = [train_rows[i] for i in rng.permutation(len(train_rows))]
            epoch_result = {"epoch": epoch + 1, "train": [], "validation": []}
            metrics["epochs"].append(epoch_result)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            started = time.monotonic()
            step_tokens = 0
            for index, (row, meta) in enumerate(ordered):
                micro_started = time.monotonic()
                metrics["current_micro_step"] = {
                    "index": index + 1,
                    "seed": meta["seed"],
                    "suite": meta["suite"],
                    "tokens": counts[meta["seed"]],
                }
                inputs = batch(row, meta)
                loss = model(**inputs).loss
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                remaining = len(ordered) - (index // 8) * 8
                (loss / min(8, remaining)).backward()
                step_tokens += counts[meta["seed"]]
                epoch_result["train"].append(
                    {"seed": meta["seed"], "suite": meta["suite"], "loss": loss.item()}
                )
                if index % 8 == 7 or index == len(ordered) - 1:
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                micro_seconds = time.monotonic() - micro_started
                metrics["micro_steps"].append(
                    {
                        **metrics["current_micro_step"],
                        "seconds": micro_seconds,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                        "steady_sample": config["mode"] == "probe" and index >= 12,
                    }
                )
                del metrics["current_micro_step"]
                if index % 8 == 7 or index == len(ordered) - 1:
                    elapsed = time.monotonic() - started
                    metrics["steps"].append(
                        {
                            "epoch": epoch + 1,
                            "step": len(metrics["steps"]) + 1,
                            "tokens": step_tokens,
                            "seconds": elapsed,
                            "tokens_per_second": step_tokens / elapsed,
                            "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                        }
                    )
                    started, step_tokens = time.monotonic(), 0
                write_metrics(metrics_path, metrics)
            if config["mode"] == "probe":
                break
            model.eval()
            with torch.inference_mode():
                for row, meta in val_rows:
                    loss = model(**batch(row, meta)).loss.item()
                    if not math.isfinite(loss):
                        raise ValueError("Nonfinite validation loss")
                    epoch_result["validation"].append(
                        {"seed": meta["seed"], "suite": meta["suite"], "loss": loss}
                    )
            model.save_pretrained(root / "adapter", safe_serialization=True)
            write_metrics(metrics_path, metrics)
        if config["mode"] == "full":
            model.eval()
            for row, meta in val_rows[:20]:
                first = next(
                    i for i, message in enumerate(row["prompt"]) if message["role"] == "assistant"
                )
                inputs = processor.apply_chat_template(
                    row["prompt"][:first],
                    tools=row["tools"],
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=True,
                )
                inputs = {key: value.to("cuda") for key, value in inputs.items()}
                with torch.inference_mode():
                    output = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=256,
                        eos_token_id=processor.tokenizer.convert_tokens_to_ids("<|tool_response>"),
                    )
                text = processor.tokenizer.decode(
                    output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False
                )
                record = {"seed": meta["seed"], "suite": meta["suite"], "output": text}
                try:
                    parse_tool_call(text)
                    record["parsed"] = True
                except ValueError:
                    record["parsed"] = False
                metrics["generations"].append(record)
            metrics["native_tool_parse_rate"] = sum(
                x["parsed"] for x in metrics["generations"]
            ) / len(metrics["generations"])
            metrics["parser"] = "pilot_tool_parse strict scalar Gemma 4, not vLLM"
            del optimizer
            model = model.merge_and_unload()
            model.config.use_cache = True
            model.save_pretrained(
                root / "merged-bf16", safe_serialization=True, max_shard_size="5GB"
            )
            processor.save_pretrained(root / "merged-bf16")
            artifacts = {}
            for name in ("adapter", "merged-bf16"):
                directory = root / name
                files = {
                    p.relative_to(directory).as_posix(): digest(p)
                    for p in sorted(directory.rglob("*"))
                    if p.is_file()
                }
                tree = "".join(
                    f"{file_hash}  {name_in_tree}\n"
                    for name_in_tree, file_hash in sorted(files.items())
                )
                artifacts[name] = {
                    "tree_sha256": hashlib.sha256(tree.encode("utf-8")).hexdigest(),
                    "files": files,
                }
            (root / "artifact-sha256.json").write_text(
                json.dumps(artifacts, indent=2) + "\n", encoding="utf-8"
            )
        metrics["completed"] = True
    except BaseException as exc:
        metrics["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        metrics.setdefault("setup_seconds", time.time() - float(os.environ["RUNPOD_SETUP_START"]))
        metrics["peak_gpu_bytes"] = (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        )
        write_metrics(metrics_path, metrics)
