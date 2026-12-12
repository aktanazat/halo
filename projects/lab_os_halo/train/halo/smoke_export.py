"""Exercise two GPU Halo merges on a tiny dense adapter, not the Gemma checkpoint."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def tree_hash(directory: Path, deadline: float | None = None) -> tuple[str, dict[str, str]]:
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink in merged output: {path}")
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Deadline reached while hashing merged tree")
                    digest.update(chunk)
            files[path.relative_to(directory).as_posix()] = digest.hexdigest()
    if not files:
        raise ValueError("Empty merged tree")
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest(), files


def main() -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runpod-output/tiny-export"))
    parser.add_argument(
        "--halo-merge",
        type=Path,
        default=Path(os.environ["HALO_SOURCE_ROOT"])
        / "scripts/after_training/merge_peft_adapters.py",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    base, adapter = output / "base", output / "adapter"
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(base)
    model = LlamaForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj"]))
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.constant_(parameter, 0.125)
    model.save_pretrained(adapter)
    hashes = []
    trees = []
    for index in (1, 2):
        merged = output / f"merged-{index}"
        subprocess.run(
            [
                sys.executable,
                str(args.halo_merge),
                "--adapter_dir",
                str(adapter),
                "--output_dir",
                str(merged),
                "--device_map",
                "cuda",
                "--dtype",
                "bfloat16",
            ],
            check=True,
        )
        digest, files = tree_hash(merged)
        hashes.append(digest)
        trees.append(files)
    if hashes[0] != hashes[1] or trees[0] != trees[1]:
        raise ValueError(f"Repeated tiny GPU merges differ: {hashes}")
    inputs = torch.tensor([[1, 2, 3, 4]], device="cuda")
    model = model.to("cuda").eval()
    reloaded = LlamaForCausalLM.from_pretrained(output / "merged-1", dtype=torch.bfloat16)
    reloaded = reloaded.to("cuda").eval()
    with torch.no_grad():
        expected = model(inputs).logits.float()
        actual = reloaded(inputs).logits.float()
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
    result = {
        "kind": "tiny dense synthetic GPU merge; not Gemma expert LoRA",
        "merged_tree_sha256": hashes[0],
        "file_sha256": trees[0],
        "gpu": torch.cuda.get_device_name(0),
    }
    (output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
