"""Exercise the H200 bootstrap and one tiny Gemma 4 LoRA GPU micro-step."""

import json
import os
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForMultimodalLM, AutoProcessor, Gemma4Config, Gemma4TextConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from masking import corrected_labels
from native_train import MODEL, REVISION, digest, linked_rows, split_rows
from pilot_tool_parse import parse_tool_call  # noqa: F401


def main():
    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    for path, expected in (
        (config["data"], config["data_sha256"]),
        (config["manifest"], config["manifest_sha256"]),
        (config["length_report"], config["length_report_sha256"]),
        (config["native_audit"], config["native_audit_sha256"]),
    ):
        if digest(Path(path)) != expected:
            raise ValueError(f"Input digest mismatch: {path}")
    rows = list(linked_rows(Path(config["data"]), Path(config["manifest"])))
    profile = json.loads(Path(config["length_report"]).read_text(encoding="utf-8"))
    train_rows, validation_rows = split_rows(rows, profile["records"])
    started = time.monotonic()
    device = os.environ.get("LABOS_BOOTSTRAP_DEVICE", "cuda")
    assets = os.environ.get("LABOS_PROCESSOR_ASSETS", MODEL)
    processor = AutoProcessor.from_pretrained(assets, revision=REVISION)
    row, meta = train_rows[0]
    inputs = processor.apply_chat_template(
        row["prompt"],
        tools=row["tools"],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=False,
    )
    ids = inputs["input_ids"][0].tolist()
    labels = corrected_labels(processor.tokenizer, ids, ids, inputs["attention_mask"][0].tolist())
    index = next(i for i, label in enumerate(labels) if label != -100)
    left = max(0, index - 16)
    ids = ids[left : left + 32]
    labels = labels[left : left + 32]
    text = Gemma4TextConfig(
        vocab_size=262144,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        hidden_size_per_layer_input=0,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=32,
    )
    model_config = Gemma4Config(text_config=text.to_dict(), vision_config=None, audio_config=None)
    model = AutoModelForMultimodalLM.from_config(
        model_config, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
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
        ),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5)
    inputs = torch.tensor([ids], device=device)
    loss = model(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        labels=torch.tensor([labels], device=device),
    ).loss
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite tiny-model loss")
    (loss / 8).backward()
    optimizer.step()
    if device == "cuda":
        torch.cuda.synchronize()
    output = {
        "completed": True,
        "stage": "probe start",
        "gpu": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "transformers": __import__("transformers").__version__,
        "torch": torch.__version__,
        "rows": len(rows),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        "sample_seed": meta["seed"],
        "sample_tokens": len(ids),
        "loss": loss.item(),
        "elapsed_seconds": time.monotonic() - started,
    }
    root = Path(config["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    (root / "metrics.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
