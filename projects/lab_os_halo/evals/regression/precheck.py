"""Offline MMLU-Pro paired pre-check, not the undisclosed judges' check."""

import argparse
import gc
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

LETTERS = "ABCDEFGHIJ"
N_ITEMS = 200
SEED = 20261130
N_BOOTSTRAP = 10000
MAX_DROP = 0.05


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path, expected_sha):
    content = path.read_bytes()
    actual_sha = hashlib.sha256(content).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"dataset sha256 mismatch: expected {expected_sha}, got {actual_sha}")
    rows = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != N_ITEMS:
        raise ValueError(f"expected exactly {N_ITEMS} MMLU-Pro test rows")
    for row in rows:
        options = row.get("options")
        answer = row.get("answer_index")
        if (
            not isinstance(row.get("question"), str)
            or not row["question"].strip()
            or not isinstance(options, list)
            or not 2 <= len(options) <= len(LETTERS)
            or any(not isinstance(option, str) or not option.strip() for option in options)
            or type(answer) is not int
            or not 0 <= answer < len(options)
        ):
            raise ValueError("invalid MMLU-Pro question, options, or answer_index")
    return rows, actual_sha


def checkpoint_hashes(path):
    if not path.is_dir() or (path / "adapter_config.json").exists():
        raise ValueError(f"expected a local merged checkpoint, not an adapter: {path}")
    weights = sorted(path.glob("*.safetensors"))
    config = path / "config.json"
    if not weights or not config.is_file():
        raise ValueError(f"checkpoint needs config.json and safetensors weights: {path}")
    # Include tokenizer and processor files as well as the model and its config.
    files = weights + [config]
    files += sorted(
        p
        for p in path.iterdir()
        if p.is_file()
        and p != config
        and p not in weights
        and p.name.startswith(
            ("tokenizer", "processor", "preprocessor", "chat_template", "vocab", "spiece", "merges")
        )
    )
    return {p.name: sha256_file(p) for p in files}


def prompt(row):
    choices = "\n".join(f"{LETTERS[i]}: {option}" for i, option in enumerate(row["options"]))
    return (
        "Answer the following multiple-choice question. "
        "Give only the letter of the correct choice.\n\n"
        f"{row['question']}\n\n{choices}"
    )


class TransformersScorer:
    def __init__(self, checkpoint):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("a CUDA device with bf16 support is required")
        self.torch = torch
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), local_files_only=True, token=False
        )
        self.model = AutoModelForMultimodalLM.from_pretrained(
            str(checkpoint),
            local_files_only=True,
            token=False,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        self.model.eval()
        self.letter_tokens = []
        for letter in LETTERS:
            tokens = self.processor.tokenizer.encode(letter, add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(f"choice letter {letter} is not a single token")
            self.letter_tokens.append(tokens[0])
        if len(set(self.letter_tokens)) != len(LETTERS):
            raise ValueError("choice letters do not have distinct token IDs")
        self.item_number = 0

    def __call__(self, row):
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt(row)}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
        )
        self.item_number += 1
        token_count = inputs["input_ids"].shape[-1]
        limit = self.model.config.text_config.max_position_embeddings
        if token_count > limit:
            print(
                json.dumps({"item": self.item_number, "tokens": token_count, "margin": None}),
                flush=True,
            )
            return "over_length"
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1]
            scores = logits[self.letter_tokens[: len(row["options"])]].float()
            if not self.torch.isfinite(scores).all():
                raise ValueError("non-finite choice logits")
            top = self.torch.topk(scores, 2).values
            margin = float((top[0] - top[1]).item())
            print(
                json.dumps({"item": self.item_number, "tokens": token_count, "margin": margin}),
                flush=True,
            )
            return "tie" if margin == 0 else int(scores.argmax().item())

    def close(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


def score_rows(rows, scorer):
    correct = []
    for row in rows:
        answer = scorer(row)
        if answer in ("tie", "over_length"):
            correct.append(answer)
            continue
        if type(answer) is not int or not 0 <= answer < len(row["options"]):
            raise ValueError("scorer returned an invalid option index")
        correct.append(answer == row["answer_index"])
    return correct


def summarize(base, tuned):
    if not base or len(base) != len(tuned):
        raise ValueError("paired scores must be nonempty and equally sized")
    if any(type(value) is not bool for value in base + tuned):
        raise ValueError("paired scores must be booleans")
    differences = np.asarray(tuned, dtype=np.int8) - np.asarray(base, dtype=np.int8)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(differences), size=(N_BOOTSTRAP, len(differences)))
    low, high = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975])
    delta = float(differences.mean())
    if not all(math.isfinite(value) for value in (low, high, delta)):
        raise ValueError("non-finite bootstrap result")
    return {
        "n": len(base),
        "base_accuracy": sum(base) / len(base),
        "tuned_accuracy": sum(tuned) / len(tuned),
        "tuned_minus_base": delta,
        "paired_bootstrap_95ci": [float(low), float(high)],
        "max_acceptable_drop": MAX_DROP,
        "status": "pass" if low > -MAX_DROP else "fail",
    }


def run(args):
    if not re.fullmatch(r"[0-9a-f]{64}", args.data_sha256):
        raise ValueError("--data-sha256 must be a lowercase SHA-256")
    if not re.fullmatch(r"[0-9a-f]{40}", args.dataset_revision):
        raise ValueError("--dataset-revision must be the 40-character dataset commit")
    rows, data_sha = load_rows(args.data, args.data_sha256)
    hashes = {"base": checkpoint_hashes(args.base), "tuned": checkpoint_hashes(args.tuned)}
    scores = {}
    for name in ("base", "tuned"):
        print(f"MODEL {name}", flush=True)
        scorer = TransformersScorer(getattr(args, name))
        try:
            scores[name] = score_rows(rows, scorer)
        finally:
            scorer.close()
    exclusions = {
        kind: {name: scores[name].count(kind) for name in ("base", "tuned")}
        for kind in ("tie", "over_length")
    }
    for kind, counts in exclusions.items():
        counts["either"] = sum(
            base == kind or tuned == kind
            for base, tuned in zip(scores["base"], scores["tuned"], strict=True)
        )
    invalid_counts = {
        name: sum(type(value) is not bool for value in scores[name]) for name in ("base", "tuned")
    }
    for name, values in scores.items():
        scores[name] = [value if type(value) is bool else False for value in values]
    result = summarize(scores["base"], scores["tuned"])
    if any(count * 50 > len(rows) for count in invalid_counts.values()):
        result["status"] = "fail"
    result.update(
        {
            "dataset": "TIGER-Lab/MMLU-Pro",
            "split": "test[:200]",
            "dataset_revision": args.dataset_revision,
            "data_sha256": data_sha,
            "checkpoint_sha256": hashes,
            "seed": SEED,
            "bootstrap_resamples": N_BOOTSTRAP,
            "scoring": "single-token choice-letter next-token logits, greedy argmax",
            "paired_exclusions": exclusions,
            "invalid_counts": invalid_counts,
            "max_invalid_rate": 0.02,
        }
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--tuned", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--data-sha256", required=True)
    parser.add_argument("--dataset-revision", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out == args.data.resolve() or any(
        out.is_relative_to(checkpoint.resolve()) for checkpoint in (args.base, args.tuned)
    ):
        parser.error("--out must not overwrite the dataset or be inside a checkpoint")
    # Overwrite any stale pass before doing work; errors can never leave it looking successful.
    args.out.write_text(
        json.dumps({"status": "error", "error": "run incomplete"}) + "\n", encoding="utf-8"
    )
    result = run(args)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
