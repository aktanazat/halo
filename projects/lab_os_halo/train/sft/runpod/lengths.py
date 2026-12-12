"""Profile pinned native-tool text rows without truncating them."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def linked_rows(data, manifest):
    metadata = []
    for line in manifest.read_bytes().splitlines():
        item = json.loads(line)
        if item.get("filter_decision") == "accepted":
            metadata.append(item)
    lines = data.read_bytes().splitlines(keepends=True)
    if len(lines) != len(metadata):
        raise ValueError("Accepted manifest entries do not match the data row count")
    seen = set()
    for line, item in zip(lines, metadata, strict=True):
        seed, suite = item["seed"], item["suite"]
        if (
            hashlib.sha256(line).hexdigest() != item["row_sha256"]
            or item["split"] != "train"
            or suite not in {"hplc", "ppms", "potentiostat"}
            or seed in seen
        ):
            raise ValueError("Untrusted manifest, row linkage, seed or suite")
        seen.add(seed)
        yield json.loads(line), item


def profile(data, manifest, prepare, limit, data_sha256, manifest_sha256):
    if digest(data) != data_sha256 or digest(manifest) != manifest_sha256:
        raise ValueError("Corpus or manifest digest mismatch")
    records = []
    for row, meta in linked_rows(data, manifest):
        ids = prepare(row)["input_ids"]
        records.append({"seed": meta["seed"], "suite": meta["suite"], "tokens": len(ids)})
    counts = {}
    for suite in ("hplc", "ppms", "potentiostat"):
        lengths = [r["tokens"] for r in records if r["suite"] == suite]
        counts[suite] = {
            "rows": len(lengths),
            "over_limit": sum(n > limit for n in lengths),
        }
    if not records:
        raise ValueError("Empty corpus")
    return {
        "data_sha256": data_sha256,
        "manifest_sha256": manifest_sha256,
        "max_seq_len": limit,
        "rows": len(records),
        "total_tokens": sum(r["tokens"] for r in records),
        "min_tokens": min(r["tokens"] for r in records),
        "max_tokens": max(r["tokens"] for r in records),
        "per_suite": counts,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--data-sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--max-seq-len", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from halo.data.pipeline.text_rows import build_chat_row_processor
    from halo.data.turn_markers import resolve_eos_token_ids
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(args.assets, local_files_only=True)
    model = AutoConfig.from_pretrained(args.assets, local_files_only=True)
    generation = GenerationConfig.from_pretrained(args.assets, local_files_only=True)
    prepare = build_chat_row_processor(
        tokenizer,
        40960,
        "prompt",
        tools_field="tools",
        eos_token_ids=resolve_eos_token_ids(tokenizer, model, generation),
    )
    result = profile(
        args.data,
        args.manifest,
        prepare,
        args.max_seq_len,
        args.data_sha256,
        args.manifest_sha256,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
