"""Compare Halo's actual SFT row pipeline and collator with the native renderer."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "train" / "sft"))
from check_cpu import label_audit
from masking import corrected_labels

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MAX_LENGTH = 36864


def role_bound_positions(processor, row, ids, header, tool_open):
    """Derive structural positions by rendering actual message prefixes."""
    messages = row["prompt"]
    headers = []
    openers = []
    previous_role = None

    def prefix(end):
        rendered = processor.apply_chat_template(
            messages[:end],
            tools=row.get("tools"),
            tokenize=True,
            add_generation_prompt=False,
        )[0]
        if ids[: len(rendered)] != rendered:
            raise ValueError("Message-prefix render is not a prefix of the full conversation")
        return rendered

    for index, message in enumerate(messages):
        role = message["role"]
        if role == "assistant":
            if previous_role != "assistant":
                before = prefix(index)
                start = len(before)
                if ids[start : start + len(header)] != header:
                    raise ValueError("Missing model header at rendered assistant boundary")
                headers.append(start)
            if message.get("tool_calls"):
                through = prefix(index + 1)
                if not through or through[-1] != tool_open:
                    raise ValueError("Missing model-generated stop at tool-call boundary")
                openers.append(len(through) - 1)
        if role != "tool":
            previous_role = role
    return headers, openers


def mask_differences(ids, halo, native, header, headers, openers, call_count):
    """Allow only role-bound assistant headers and tool-call stop markers."""
    header_positions = {i + offset: offset for i in headers for offset in range(len(header))}
    counts = {"tool_response": 0, "header_turn": 0, "header_model": 0, "header_newline": 0}
    names = ("header_turn", "header_model", "header_newline")
    if len(header) != len(names):
        raise ValueError("Pinned assistant header has unexpected tokenization")
    native_only = 0
    unexpected = 0
    wrong_labels = 0
    for i, (token, h, n) in enumerate(zip(ids, halo, native, strict=True)):
        if h != -100 and h != token:
            wrong_labels += 1
        if (h != -100) == (n != -100):
            continue
        if h == -100:
            native_only += 1
        elif i in header_positions:
            counts[names[header_positions[i]]] += 1
        elif i in openers:
            counts["tool_response"] += 1
        else:
            unexpected += 1
    excess = counts["tool_response"] > call_count or any(
        counts[name] > len(headers) for name in names
    )
    return {
        "counts": counts,
        "native_only": native_only,
        "unexpected": unexpected,
        "wrong_labels": wrong_labels,
        "excess": excess,
        "model_turns": len(headers),
        "tool_calls": call_count,
    }


def compare(rows, assets, *, native_targets=True):
    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
    from halo.data.pipeline.text_rows import build_chat_row_processor
    from halo.data.turn_markers import resolve_eos_token_ids
    from transformers import AutoConfig, AutoProcessor, GenerationConfig

    kwargs = {"local_files_only": True}
    model_config = AutoConfig.from_pretrained(assets, **kwargs)
    generation_config = GenerationConfig.from_pretrained(assets, **kwargs)
    processor = AutoProcessor.from_pretrained(assets, **kwargs)
    tokenizer = processor.tokenizer
    eos = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    prepare = build_chat_row_processor(
        tokenizer, MAX_LENGTH, "prompt", tools_field="tools", eos_token_ids=eos
    )
    collator = DataCollatorForCompletionOnlyLM(
        tokenizer=tokenizer, response_prompt_template="<|turn>model\n", eos_token_ids=eos
    )
    result = {
        "rows": 0,
        "token_mismatch_rows": [],
        "mask_rows": [],
        "native_targets_audited": 0,
    }
    tool_open = tokenizer.convert_tokens_to_ids("<|tool_response>")
    if len(header := tokenizer.encode("<|turn>model\n", add_special_tokens=False)) != 3:
        raise ValueError("Pinned assistant header has unexpected tokenization")
    if tool_open not in generation_config.eos_token_id:
        raise ValueError("Pinned generation config does not stop at tool response")
    for index, row in enumerate(rows):
        native = processor.apply_chat_template(
            row["prompt"],
            tools=row.get("tools"),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=False,
        )
        ids = native["input_ids"][0].tolist()
        attention = native["attention_mask"][0].tolist()
        prepared = prepare(row)
        if prepared["input_ids"] != ids:
            result["token_mismatch_rows"].append(index)
            result["rows"] += 1
            continue
        halo = collator([prepared])["labels"][0].tolist()
        native_labels = corrected_labels(tokenizer, ids, ids, attention)
        if native_targets:
            _, count = label_audit(
                tokenizer, row["prompt"], ids, ids, native_labels, attention, native=True
            )
            result["native_targets_audited"] += count
        call_count = sum(len(message.get("tool_calls", [])) for message in row["prompt"])
        headers, openers = role_bound_positions(processor, row, ids, header, tool_open)
        diff = mask_differences(ids, halo, native_labels, header, headers, openers, call_count)
        diff["row"] = index
        result["mask_rows"].append(diff)
        result["rows"] += 1
    return result


def require_parity(result):
    """Reject missing targets or Halo-only labels outside bounded structural positions."""
    if result["token_mismatch_rows"] or any(
        row["native_only"] or row["unexpected"] or row["excess"] or row["wrong_labels"]
        for row in result["mask_rows"]
    ):
        raise ValueError("Halo token or unsafe loss-mask mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--assets",
        type=Path,
        required=True,
        help="Locally cached snapshot of the pinned model tokenizer and configs",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    raw = args.data.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()[: args.count]]
    if len(rows) != args.count:
        raise ValueError("Not enough rows for requested audit")
    result = compare(rows, args.assets)
    result.update(
        {
            "data_sha256": hashlib.sha256(raw).hexdigest(),
            "model": MODEL,
            "revision": REVISION,
            "selection": f"first {args.count} rows",
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    require_parity(result)


if __name__ == "__main__":
    main()
