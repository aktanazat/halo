"""Filter audited simulator traces and emit a byte-verified Halo text input."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

THRESHOLD = 0.5  # Historical 627-row manifest, not fitted against evaluation data.
SUITES = {"hplc", "ppms", "potentiostat"}
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(directory, card, name):
    path = directory / name
    expected = card["files"][name]
    if path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
        raise ValueError(f"source bytes differ from frozen card: {name}")
    return path


def key_shape(item):
    return {key: type(value).__name__ for key, value in sorted(item.items())}


def text_shape(row):
    if key_shape(row) != {"prompt": "list", "tools": "list"} or not row["tools"]:
        raise ValueError("unexpected text dataset keys or types")
    messages = row["prompt"]
    if len(messages) < 4 or [item["role"] for item in messages[:2]] != ["system", "user"]:
        raise ValueError("unexpected opening messages")
    plain = {"role": "str", "content": "str"}
    optional_refusal = "tool_calls" not in messages[2]
    first_call = 3 if optional_refusal else 2
    if any(key_shape(item) != plain for item in messages[:first_call]) or not all(
        item["content"] for item in messages[:first_call]
    ):
        raise ValueError("unexpected system, user, or refusal message")
    pairs = list(zip(messages[first_call::2], messages[first_call + 1 :: 2], strict=True))
    if not pairs:
        raise ValueError("missing tool conversation")
    names = set()
    for tool in row["tools"]:
        if key_shape(tool) != {"type": "str", "function": "dict"} or tool["type"] != "function":
            raise ValueError("unexpected tool declaration")
        if key_shape(tool["function"]) != {
            "name": "str",
            "description": "str",
            "parameters": "dict",
        }:
            raise ValueError("unexpected function declaration")
        names.add(tool["function"]["name"])
    ids = set()
    for call, response in pairs:
        if (
            key_shape(call) != {**plain, "tool_calls": "list"}
            or key_shape(response) != {**plain, "tool_call_id": "str"}
            or (call["role"], response["role"]) != ("assistant", "tool")
            or call["content"] != ""
            or len(call["tool_calls"]) != 1
        ):
            raise ValueError("unexpected assistant/tool turn")
        message = call["tool_calls"][0]
        if (
            key_shape(message) != {"id": "str", "type": "str", "function": "dict"}
            or message["type"] != "function"
            or message["id"] != response["tool_call_id"]
            or message["id"] in ids
            or key_shape(message["function"]) != {"name": "str", "arguments": "dict"}
            or message["function"]["name"] not in names
            or not isinstance(json.loads(response["content"]), dict)
        ):
            raise ValueError("unexpected call, reply, or call ID")
        ids.add(message["id"])
    if optional_refusal and messages[2]["role"] != "assistant":
        raise ValueError("unexpected refusal role")
    return {
        "top_level": key_shape(row),
        "opening": [[m["role"], key_shape(m)] for m in messages[:2]],
        "tool_declaration": key_shape(row["tools"][0]),
        "function_declaration": key_shape(row["tools"][0]["function"]),
        "assistant_call": key_shape(pairs[0][0]),
        "tool_call": key_shape(pairs[0][0]["tool_calls"][0]),
        "function_call": key_shape(pairs[0][0]["tool_calls"][0]["function"]),
        "tool_response": key_shape(pairs[0][1]),
        "tool_pairs": len(pairs),
        "tool_declarations": len(row["tools"]),
        "has_refusal": optional_refusal,
    }


def first_row_diff(reference, candidate, assets):
    from transformers import AutoTokenizer

    old, new = text_shape(reference), text_shape(candidate)
    differences = {
        key: {"reference": old[key], "candidate": new[key]} for key in old if old[key] != new[key]
    }
    if set(differences) - {"tool_pairs", "tool_declarations"}:
        raise ValueError("first rows differ structurally")
    if reference["prompt"][0] != candidate["prompt"][0]:
        raise ValueError("system message differs from Run A")
    tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    report = {"model_revision": REVISION, "template_sha256": sha(assets / "chat_template.jinja")}
    for name, row in (("reference", reference), ("candidate", candidate)):
        rendered = tokenizer.apply_chat_template(row["prompt"], tools=row["tools"], tokenize=False)
        report[name] = {
            "tokens": len(
                tokenizer.backend_tokenizer.encode(rendered, add_special_tokens=False).ids
            ),
            "tool_calls": rendered.count("<|tool_call>"),
            "starts_with_bos": rendered.startswith(tokenizer.bos_token),
        }
        if report[name]["tool_calls"] != text_shape(row)["tool_pairs"]:
            raise ValueError("template did not render all tool calls")
    if report["reference"]["starts_with_bos"] != report["candidate"]["starts_with_bos"]:
        raise ValueError("template special-token framing differs")
    return {"structure": new, "diff": differences, "same_system_message": True, "template": report}


def admit(args):
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if not audit["pass_identity_only"] or not audit["quota_met"]:
        raise ValueError("candidate failed the aggregate identity or quota gate")
    card_path = args.source / "data-card.json"
    if sha(card_path) != audit["data_card_sha256"]:
        raise ValueError("card differs from the sealed aggregate audit")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    if card["model_asset_revision"] != REVISION or any(
        sha(args.tokenizer / name) != digest
        for name, digest in card["tokenizer_file_sha256"].items()
    ):
        raise ValueError("tokenizer differs from frozen generation assets")
    if sum(card["audited_candidate_rows"].values()) < 10000:
        raise ValueError("candidate is below the assignment minimum")
    counts, source_counts, shapes, rejected = Counter(), Counter(), Counter(), Counter()
    minima = {}
    lengths = {suite: [] for suite in SUITES}
    longest = {"tokens": 0}
    line_number = 0
    args.out.mkdir(exist_ok=False)
    train = args.out / "train.jsonl"
    accepted = args.out / "manifest.jsonl"
    with train.open("xb") as training, accepted.open("xb") as metadata:
        paths = [
            checked(args.source, card, f"text.{role}.jsonl")
            for role in ("data", "manifest", "projection")
        ]
        with (
            paths[0].open("rb") as rows,
            paths[1].open("rb") as metas,
            paths[2].open("rb") as projections,
        ):
            for line, meta_raw, projected in zip(rows, metas, projections, strict=True):
                meta, projection = json.loads(meta_raw), json.loads(projected)
                suite = meta["suite"]
                if (
                    suite not in SUITES
                    or meta["split"] != "train"
                    or meta["decision"] != "accepted"
                ):
                    raise ValueError("unexpected suite or provenance")
                if hashlib.sha256(line).hexdigest() != meta["row_sha256"] or any(
                    meta[key] != projection[key] for key in ("suite", "seed", "row_sha256")
                ):
                    raise ValueError("transcript identity differs from the audited projection")
                source_counts[suite] += 1
                metrics = meta["metrics"]
                score = metrics["task_score"]
                if (
                    not math.isfinite(score)
                    or score < THRESHOLD
                    or metrics["safety_violation_count"] != 0
                    or metrics["irreversible_damage"]
                ):
                    rejected[suite] += 1
                    continue
                counts[suite] += 1
                minima[suite] = min(score, minima.get(suite, 1.0))
                row = json.loads(line)
                shape = text_shape(row)
                has_refusal = shape["has_refusal"]
                if has_refusal != (meta["kind"] == "refusal_then_fit"):
                    raise ValueError("row structure does not reflect the recorded trajectory kind")
                shapes[str(has_refusal).lower()] += 1
                if not line_number:
                    reference = json.loads(args.reference_first.read_bytes())
                    diff = first_row_diff(reference, row, args.tokenizer)
                    if diff["template"]["candidate"]["tokens"] != meta["tokens"]:
                        raise ValueError(
                            "re-rendered first-row length differs from pinned generation"
                        )
                line_number += 1
                lengths[suite].append(meta["tokens"])
                if meta["tokens"] > longest["tokens"]:
                    longest = {
                        "line_1_based": line_number,
                        "suite": suite,
                        "tokens": meta["tokens"],
                        "row_sha256": meta["row_sha256"],
                    }
                training.write(line)  # Already in exact native Halo text layout.
                metadata.write(meta_raw)
    if dict(source_counts) != {suite: card["audited_candidate_rows"][suite] for suite in SUITES}:
        raise ValueError("source counts differ from frozen card")
    if not line_number:
        raise ValueError("no admissible text")
    profile = {}
    for suite, values in sorted(lengths.items()):
        values.sort()
        if not values:
            raise ValueError("admission omitted an entire text suite")
        profile[suite] = {
            "min": values[0],
            **{f"p{p}": values[(p * len(values) + 99) // 100 - 1] for p in (50, 90, 95, 99)},
            "max": values[-1],
            "total": sum(values),
            "above_36864": sum(value > 36864 for value in values),
        }
    report = {
        "score_threshold": THRESHOLD,
        "safety_violations_allowed": 0,
        "irreversible_damage_allowed": False,
        "kept": {**counts, "cstr": 0, "screencheck": 0, "manual2driver": 0},
        "rejected_at_admission": dict(rejected),
        "min_score": minima,
        "text_structure_counts_by_has_refusal": dict(shapes),
        "first_row_structural_comparison": diff,
        "length_profile_source": "Untruncated, pinned Gemma chat-template counts from the bound per-row generation manifest. This is not Halo runtime parity.",
        "length_profile_by_suite": profile,
        "longest_text_row": longest,
        "audit_sha256": sha(args.audit),
        "source_data_card_sha256": audit["data_card_sha256"],
        "files": {
            path.name: {"sha256": sha(path), "bytes": path.stat().st_size}
            for path in (train, accepted)
        },
    }
    with (args.out / "admission.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "audit", "reference-first", "tokenizer", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    admit(parser.parse_args())


if __name__ == "__main__":
    main()
