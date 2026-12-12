"""Build a deterministic, source-indexed native-tool Run C mix offline.

CSTR episodes were excluded from the audited training datasets.
"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
from check_cpu import TEMPLATE_SHA256, rows
from masking import corrected_labels
from pilot_native import convert, native_contract
from run_sft import digest

TEXT_SHA = "c9bf9ff6cc1ecfc649446f9292b8ce609ca889b573db40e415d2e04a105adc0f"
SCREEN_SHA = "7f37a08135ab427f239c59b70c03c6d35335bf01cdea4009280afb813f214b97"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEXT = Path("D:/dev/scratch/labos-SFTTraces/data/train.jsonl")
DEFAULT_SCREEN = Path("D:/dev/scratch/labos-SFTTraces/screencheck_pilot_v2/sft_train.jsonl")


def normalize(row, source, screen_tools):
    """Keep per-row tools alongside the exact messages used by each old path."""
    if source == "text":
        return {"prompt": row["prompt"], "tools": row["tools"]}
    if source == "screencheck":
        return {"prompt": convert(row, screen_tools), "tools": screen_tools}
    raise ValueError(f"Unknown source: {source}")


def suite_for(row, source):
    if source == "screencheck":
        return "screencheck"
    content = row["prompt"][1]["content"]
    match = re.search(r'"domain"\s*:\s*"([^"]+)"', content)
    if not match or match.group(1) not in {"hplc", "ppms", "potentiostat"}:
        raise ValueError("Unrecognized or excluded text suite")
    return match.group(1)


def target_weight(row, tokenizer=None):
    if tokenizer is not None:
        ids = tokenizer.apply_chat_template(
            row["prompt"], tools=row["tools"], tokenize=True, add_generation_prompt=False
        )["input_ids"]
        value = sum(label != -100 for label in corrected_labels(tokenizer, ids, ids))
    else:
        value = 0
        for message in row["prompt"]:
            if message["role"] != "assistant":
                continue
            content = message.get("content") or ""
            value += len(
                content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            )
            value += sum(
                len(json.dumps(call["function"], ensure_ascii=False, sort_keys=True))
                for call in message.get("tool_calls", [])
            )
    if not value:
        raise ValueError("A row has no assistant target")
    return value


def load_tokenizer(assets):
    if not assets:
        return None
    from transformers import AutoTokenizer

    path = Path(assets)
    if digest(path / "chat_template.jinja") != TEMPLATE_SHA256:
        raise ValueError("Gemma template does not match the pinned revision")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if (
        tokenizer.chat_template.strip()
        != (path / "chat_template.jinja").read_text(encoding="utf-8").strip()
    ):
        raise ValueError("Loaded tokenizer does not use the pinned Gemma template")
    return tokenizer


def build(sources, screen_tools, seed=0, cap=None, tokenizer=None):
    """Return normalized rows and provenance, after optional HPLC-only downsampling."""
    if cap is not None and not 0 < cap <= 1:
        raise ValueError("cap must be in (0, 1]")
    entries = []
    for source, path, expected_sha, expected_rows in sources:
        if digest(path) != expected_sha:
            raise ValueError(f"Source digest mismatch: {path}")
        count = 0
        for index, original in enumerate(rows(path)):
            normalized = normalize(original, source, screen_tools)
            entries.append(
                {
                    "row": normalized,
                    "suite": suite_for(original, source),
                    "weight": target_weight(normalized, tokenizer),
                    "source": source,
                    "source_sha256": expected_sha,
                    "source_row_index": index,
                }
            )
            count += 1
        if count != expected_rows or digest(path) != expected_sha:
            raise ValueError(f"Source row count or digest changed: {path}")
    rng = np.random.default_rng(seed)
    if cap is not None:
        weights = Counter()
        for entry in entries:
            weights[entry["suite"]] += entry["weight"]
        total = sum(weights.values())
        if any(value / total > cap for suite, value in weights.items() if suite != "hplc"):
            raise ValueError("HPLC-only downsampling cannot satisfy cap")
        hplc = [i for i, entry in enumerate(entries) if entry["suite"] == "hplc"]
        removed = set()
        for i in rng.permutation(hplc):
            if weights["hplc"] / total <= cap:
                break
            removed.add(int(i))
            weights["hplc"] -= entries[i]["weight"]
            total -= entries[i]["weight"]
        if not total or any(value / total > cap for value in weights.values()):
            raise ValueError("HPLC-only downsampling did not satisfy every suite cap")
        entries = [entry for i, entry in enumerate(entries) if i not in removed]
    return [entries[int(i)] for i in rng.permutation(len(entries))]


def save(entries, output, seed, cap, tokenized):
    output.mkdir(parents=True, exist_ok=True)
    counts, weights = Counter(), Counter()
    with (
        (output / "train.jsonl").open("w", encoding="utf-8", newline="\n") as data,
        (output / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as manifest,
    ):
        for index, entry in enumerate(entries):
            line = json.dumps(entry["row"], ensure_ascii=False, separators=(",", ":")) + "\n"
            data.write(line)
            provenance = {
                key: entry[key] for key in ("source", "source_sha256", "source_row_index", "suite")
            }
            provenance.update(
                filter_decision="accepted",
                row_sha256=hashlib.sha256(line.encode("utf-8")).hexdigest(),
                split="train",
                seed=2 * entry["source_row_index"] + (entry["source"] == "screencheck"),
                output_row_index=index,
            )
            manifest.write(json.dumps(provenance, sort_keys=True) + "\n")
            counts[entry["suite"]] += 1
            weights[entry["suite"]] += entry["weight"]
    total = sum(weights.values())
    report = {
        "seed": seed,
        "index_base": 0,
        "rows": len(entries),
        "weight_measure": "assistant-target tokens"
        if tokenized
        else "assistant-target character-count proxy (not tokens)",
        "cap_suite_share": cap,
        "cap_basis": "assistant-target weight",
        "suites": {
            suite: {
                "rows": counts[suite],
                "assistant_target_weight": weight,
                "assistant_target_share": weight / total,
            }
            for suite, weight in sorted(weights.items())
        },
        "train_sha256": digest(output / "train.jsonl"),
        "manifest_sha256": digest(output / "manifest.jsonl"),
        "training_data_note": "CSTR episodes were excluded from the audited training datasets.",
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, default=DEFAULT_TEXT)
    parser.add_argument("--screencheck", type=Path, default=DEFAULT_SCREEN)
    parser.add_argument(
        "--env", type=Path, default=ROOT.parent / "lab-os/src/lab_os/screencheck/env.py"
    )
    parser.add_argument(
        "--wrapper", type=Path, default=ROOT / "evals/modal/screencheck_native_tools.py"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cap-suite-share", type=float)
    args = parser.parse_args()
    tools, _ = native_contract(args.env, args.wrapper)
    tokenizer = load_tokenizer(os.environ.get("PILOT_ASSETS"))
    sources = [
        ("text", args.text, TEXT_SHA, 763),
        ("screencheck", args.screencheck, SCREEN_SHA, 288),
    ]
    entries = build(sources, tools, args.seed, args.cap_suite_share, tokenizer)
    print(
        json.dumps(
            save(entries, args.output, args.seed, args.cap_suite_share, tokenizer is not None),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
