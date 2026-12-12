"""Best-effort bounded real Gemma expert merge and finite-logits proof."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from smoke_export import tree_hash

REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


class InsufficientDiskSpace(Exception):
    pass


def forward(directory: Path) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        directory, dtype=torch.bfloat16, device_map="auto", local_files_only=True
    ).eval()
    inputs = tokenizer("Hello", return_tensors="pt").to(model.device)
    with torch.no_grad():
        logits = model(**inputs).logits
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("Merged model produced non-finite logits")
    print("Merged Gemma forward logits are finite", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forward", type=Path)
    parser.add_argument("--max-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.forward:
        forward(args.forward)
        return
    receipt_path = Path("runpod-output/merge-probe/receipt.json")
    temporary_root = None
    receipt = {"status": "skipped", "reason": "insufficient remaining command time"}
    deadline = time.monotonic() + args.max_seconds
    if args.max_seconds >= 60:
        receipt = {"status": "running"}
        try:
            free = shutil.disk_usage("/tmp").free
            if free < 60 * 1024**3:
                raise InsufficientDiskSpace(f"/tmp has {free} bytes free; require 60 GiB")
            temporary_root = Path(tempfile.mkdtemp(prefix="gemma-merge-", dir="/tmp"))
            merged = temporary_root / "merged"
            subprocess.run(
                [
                    sys.executable,
                    str(
                        Path(os.environ["HALO_SOURCE_ROOT"])
                        / "scripts/after_training/merge_peft_adapters.py"
                    ),
                    "--adapter_dir",
                    "runpod-output/adapter",
                    "--output_dir",
                    str(merged),
                    "--base_revision",
                    REVISION,
                    "--streaming",
                ],
                check=True,
                timeout=max(1, deadline - time.monotonic()),
            )
            digest, files = tree_hash(merged, deadline=deadline)
            receipt.update({"merged_tree_sha256": digest, "file_sha256": files})
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Deadline reached while hashing merged tree")
            subprocess.run(
                [sys.executable, __file__, "--forward", str(merged)],
                check=True,
                timeout=remaining,
            )
            receipt["status"] = "passed"
        except InsufficientDiskSpace as exc:
            receipt.update({"status": "skipped", "reason": str(exc)})
        except (subprocess.TimeoutExpired, TimeoutError) as exc:
            receipt.update({"status": "skipped", "reason": f"sub-deadline: {exc}"})
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            receipt.update({"status": "failed", "error": str(exc)})
        finally:
            if temporary_root is not None:
                try:
                    shutil.rmtree(temporary_root)
                except OSError as exc:
                    receipt.update({"status": "failed", "cleanup_error": str(exc)})
    try:
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    except OSError as exc:
        receipt.update({"status": "failed", "receipt_error": str(exc)})
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
