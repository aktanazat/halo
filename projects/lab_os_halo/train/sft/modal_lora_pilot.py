"""One bounded native-tools LoRA pilot. Launch only after explicit approval.

One B200, execution timeout 1600 s plus 90 s startup, no retries.
This is a resource-rate bound, not an absolute invoice bound: storage, network,
startup behavior and future pricing are outside the function execution timer.
The margin is not a provider-enforced billing limit.
"""

import json
import math
import time
import uuid
from pathlib import Path

import modal

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
app = modal.App("screencheck-native-lora-pilot")
volume = modal.Volume.from_name("screencheck-lora-smoke", create_if_missing=True)
image = modal.Image.from_id("im-IvrrWPJ8uPMGI8CGAx4FBb")
if modal.is_local():
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    for name in ("pilot_native.py", "pilot_tool_parse.py", "masking.py"):
        image = image.add_local_file(here / name, "/root/" + name)
    image = image.add_local_file(
        repo / "evals/modal/screencheck_native_tools.py", "/root/wrapper.py"
    )
    image = image.add_local_file(
        repo.parent / "lab-os/src/lab_os/screencheck/env.py", "/root/env.py"
    )


@app.function(
    image=image,
    gpu="B200",
    cpu=(4, 8),
    memory=(32768, 65536),
    timeout=1600,
    startup_timeout=90,
    scaledown_window=2,
    retries=0,
    max_containers=1,
    volumes={"/checkpoints": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def pilot(run_id, data_sha, expected_rows, rank, alpha):
    import torch
    from masking import corrected_labels
    from peft import LoraConfig, get_peft_model
    from pilot_native import convert, load_rows, native_contract
    from pilot_tool_parse import parse_tool_call
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    root = Path("/checkpoints") / run_id
    metrics = {
        "run_id": run_id,
        "dataset_sha256": data_sha,
        "expected_rows": expected_rows,
        "model_revision": REVISION,
        "gpu": torch.cuda.get_device_name(),
        "rank": rank,
        "alpha": alpha,
        "report_to": "none",
        "epochs": [],
        "generations": [],
    }
    try:
        tools, mapping = native_contract("/root/env.py", "/root/wrapper.py")
        train, val = load_rows(
            root / "data.jsonl", root / "manifest.jsonl", data_sha, expected_rows
        )
        metrics["split"] = {
            "train_seeds": [x[0] for x in train],
            "validation_seeds": [x[0] for x in val],
        }
        processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        model = AutoModelForMultimodalLM.from_pretrained(
            MODEL,
            revision=REVISION,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            bias="none",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            target_parameters=["experts.gate_up_proj", "experts.down_proj"],
            exclude_modules=r"(model\.(vision_tower|audio_tower)\..*|.*router.*)",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, config)
        if any(
            p.requires_grad and ("router" in n or "vision_tower" in n)
            for n, p in model.named_parameters()
        ):
            raise ValueError("Unexpected trainable router or vision parameter")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5)

        def batch(row):
            messages = convert(row, tools)
            inputs = processor.apply_chat_template(
                messages,
                tools=tools,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=False,
            )
            ids = inputs["input_ids"][0].tolist()
            labels = corrected_labels(
                processor.tokenizer, ids, ids, inputs["attention_mask"][0].tolist()
            )
            if not any(x != -100 for x in labels):
                raise ValueError("No assistant targets")
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            inputs["labels"] = torch.tensor([labels], device="cuda")
            return inputs

        for epoch in range(2):
            epoch_metrics = {"epoch": epoch + 1, "train_losses": [], "validation_losses": []}
            metrics["epochs"].append(epoch_metrics)
            model.train()
            for seed, row in train:
                started = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                loss = model(**batch(row)).loss
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite train loss for seed {seed}")
                loss.backward()
                optimizer.step()
                torch.cuda.synchronize()
                epoch_metrics["train_losses"].append(
                    {"seed": seed, "loss": loss.item(), "seconds": time.monotonic() - started}
                )
            model.eval()
            with torch.inference_mode():
                for seed, row in val:
                    loss = model(**batch(row)).loss.item()
                    if not math.isfinite(loss):
                        raise ValueError(f"Nonfinite validation loss for seed {seed}")
                    epoch_metrics["validation_losses"].append({"seed": seed, "loss": loss})
            epoch_metrics["train_mean"] = sum(
                x["loss"] for x in epoch_metrics["train_losses"]
            ) / len(train)
            epoch_metrics["validation_mean"] = sum(
                x["loss"] for x in epoch_metrics["validation_losses"]
            ) / len(val)
            model.save_pretrained(root / f"adapter-epoch-{epoch + 1}", safe_serialization=True)
            (root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            volume.commit()
            print(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "train_loss": epoch_metrics["train_mean"],
                        "validation_loss": epoch_metrics["validation_mean"],
                    }
                ),
                flush=True,
            )
        del optimizer
        model = model.merge_and_unload()
        model.config.use_cache = True
        model.save_pretrained(root / "merged-bf16", safe_serialization=True, max_shard_size="5GB")
        processor.save_pretrained(root / "merged-bf16")
        volume.commit()
        model.eval()
        for seed, row in val[:8]:
            messages = convert(row, tools)[:2]
            inputs = processor.apply_chat_template(
                messages,
                tools=tools,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            )
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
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
            record = {"seed": seed, "output": text}
            try:
                calls = parse_tool_call(text)
                action, error = mapping(calls)
                if error:
                    raise ValueError(error)
                record["action"] = action
                record["parsed"] = True
            except ValueError as exc:
                record.update(parsed=False, error=str(exc))
            metrics["generations"].append(record)
        metrics["native_tool_parse_rate"] = sum(x["parsed"] for x in metrics["generations"]) / 8
        metrics["parser"] = "pilot_tool_parse strict scalar Gemma 4, not vLLM"
    except BaseException as exc:
        metrics["error"] = repr(exc)
        raise
    finally:
        metrics["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        (root / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        volume.commit()
    return metrics


@app.local_entrypoint()
def main(data: str, manifest: str, sha256: str, rows: int, rank: int = 16, alpha: int = 32):
    import hashlib

    if (
        rows < 80
        or rank <= 0
        or alpha <= 0
        or hashlib.sha256(Path(data).read_bytes()).hexdigest() != sha256
    ):
        raise ValueError("Invalid row count, rank, alpha, or dataset SHA256")
    run_id = "native-pilot-" + uuid.uuid4().hex
    with volume.batch_upload() as batch:
        batch.put_file(data, f"/{run_id}/data.jsonl")
        batch.put_file(manifest, f"/{run_id}/manifest.jsonl")
    print(f"app={app.app_id} run_id={run_id}", flush=True)
    print(json.dumps(pilot.remote(run_id, sha256, rows, rank, alpha), indent=2), flush=True)
