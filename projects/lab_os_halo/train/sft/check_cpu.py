"""Exercise pinned Lab OS parsers and Halo collators with local Gemma assets only."""

import argparse
import hashlib
import importlib
import json
import os
import sys
from collections import Counter
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

BASE = "google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MARKER = "<|turn>model\n"
TEMPLATE_SHA256 = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
EXPECTED_ROWS = {"text": 474, "vision": 288}


def rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def encode_vision(source, target):
    with target.open("x", encoding="utf-8", newline="\n") as out:
        for row in rows(source):
            if type(row.get("messages")) is not list:
                raise ValueError("Expected original vision rows with a messages list")
            # Datasets can deserialize nested JSON-looking assistant text as a dict. Halo's VLM row
            # reader accepts a serialized conversation, preserving the original content values.
            payload = json.dumps(
                row["messages"],
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            out.write(
                json.dumps(
                    {**row, "messages": payload},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )


def vision_messages(row):
    value = row["messages"]
    return json.loads(value) if isinstance(value, str) else value


def wire_call(call):
    function = call["function"]
    return {
        **call,
        "function": {
            **function,
            "arguments": json.dumps(function["arguments"], allow_nan=False),
        },
    }


def check_parsers(paths):
    from evals.run_baselines import _json_action, run_chat
    from lab_os.halo_env import TASK_PROMPTS

    for path in paths:
        counts = Counter()
        actions = Counter()
        failures = []
        for index, row in enumerate(rows(path), 1):
            counts["rows"] += 1
            if "messages" in row:
                for message in vision_messages(row):
                    if message["role"] == "assistant":
                        counts["gui_targets"] += 1
                        content = message["content"]
                        expected = json.loads(content)
                        got = _json_action(content)
                        if (
                            got != expected
                            or type(got) is not dict
                            or type(got.get("action")) is not str
                        ):
                            failures.append((index, counts["gui_targets"]))
                        else:
                            actions[got["action"]] += 1
            elif "prompt" in row:
                calls = [
                    message["tool_calls"]
                    for message in row["prompt"]
                    if message["role"] == "assistant"
                ]
                counts["native_targets"] += len(calls)
                wire_turns = iter({"tool_calls": list(map(wire_call, turn))} for turn in calls)
                counts["native_calls"] += sum(map(len, calls))
                dispatched = []

                def collect(name, arguments, dispatched=dispatched):
                    dispatched.append((name, arguments))
                    return {"ok": True}

                suite = next(
                    s
                    for s, prompt in TASK_PROMPTS.items()
                    if row["prompt"][1]["content"].startswith(prompt)
                )
                names = {tool["function"]["name"] for tool in row["tools"]}
                task = SimpleNamespace(
                    domain=suite,
                    tool_names=names,
                    tools=[],
                    briefing={},
                    done=False,
                    call=collect,
                )
                run_chat(
                    task,
                    SimpleNamespace(complete=lambda *_, turns=wire_turns: next(turns)),
                    SimpleNamespace(record=lambda *_: None),
                    len(calls),
                    0,
                )
                expected = [
                    (call["function"]["name"], call["function"]["arguments"])
                    for turn in calls
                    for call in turn
                ]
                if json.dumps(dispatched, sort_keys=True) != json.dumps(expected, sort_keys=True):
                    failures.append((index, "native dispatch mismatch"))
                counts["native_dicts"] += sum(type(args) is dict for _, args in dispatched)
            elif "filter_decision" in row:
                counts["manifest_only"] += 1
            else:
                raise ValueError(f"Unexpected row schema in {path.name} row {index}")
        print(
            "PARSER",
            path.name,
            dict(counts),
            "action_types",
            dict(sorted(actions.items())),
            "failures",
            len(failures),
            failures[:10],
            flush=True,
        )
        if not counts["rows"] or failures:
            raise SystemExit(1)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def label_audit(
    tokenizer,
    messages,
    ids,
    before,
    after,
    attention,
    *,
    native=False,
    image_token_ids=(),
):
    """Independently classify the collated stream and demand complete assistant targets."""
    if not (len(ids) == len(before) == len(after) == len(attention)):
        raise ValueError("Collator or mask returned inconsistent lengths")
    marker = {
        name: tokenizer.encode(f"<|turn>{name}\n", add_special_tokens=False)
        for name in ("system", "user", "model", "developer")
    }
    turn_start, turn_close, tool_start, tool_end, call_start, call_end = (
        tokenizer.convert_tokens_to_ids(x)
        for x in (
            "<|turn>",
            "<turn|>",
            "<|tool_response>",
            "<tool_response|>",
            "<|tool_call>",
            "<tool_call|>",
        )
    )
    structural = (turn_start, turn_close, tool_start, tool_end, call_start, call_end)
    if any(x is None or x == tokenizer.unk_token_id for x in structural) or len(
        set(structural)
    ) != len(structural):
        raise ValueError("Missing or ambiguous Gemma structural tokens")
    image_ids = frozenset(image_token_ids)
    boi = getattr(tokenizer, "boi_token", None)
    eoi = getattr(tokenizer, "eoi_token", None)
    image_open = tokenizer.convert_tokens_to_ids(boi) if boi and image_ids else None
    image_close = tokenizer.convert_tokens_to_ids(eoi) if eoi and image_ids else None
    role, in_tool, in_image, header_end = "preamble", False, False, 0
    categories, model_starts = [], []
    for i, token in enumerate(ids):
        if not attention[i]:
            categories.append("padding")
            continue
        if token == turn_start and not in_tool and not in_image:
            found = [
                (name, span) for name, span in marker.items() if ids[i : i + len(span)] == span
            ]
            if len(found) != 1:
                raise ValueError(f"Unrecognized turn header at token {i}")
            role, span = found[0]
            header_end = i + len(span)
            if role == "model":
                model_starts.append(header_end)
        if token == tool_start:
            if in_tool:
                raise ValueError("Nested tool response")
            in_tool = True
        if image_open is not None and token == image_open:
            in_image = True
        if in_tool:
            category = "tool_reply"
        elif in_image or token in image_ids:
            category = "image"
        elif i < header_end:
            category = role + "_header"
        elif token == turn_close:
            category = role + "_closer"
        else:
            category = role
        categories.append(category)
        if token == tool_end:
            if not in_tool:
                raise ValueError("Unmatched tool response closer")
            in_tool = False
        if image_close is not None and token == image_close:
            in_image = False
        if token == turn_close and not in_tool and not in_image:
            role = "between"
    if in_tool or in_image:
        raise ValueError("Unclosed tool or image span")
    stats = {"before": {}, "after": {}}
    for category, token, old, new in zip(categories, ids, before, after, strict=True):
        if old not in (-100, token) or new not in (-100, token):
            raise ValueError("A supervised label differs from its input token")
        if new != -100 and old == -100:
            raise ValueError("Correction introduced supervision absent from Halo labels")
        for name, label in (("before", old), ("after", new)):
            count = stats[name].setdefault(category, {"total": 0, "supervised": 0})
            count["total"] += 1
            count["supervised"] += label != -100
        if new != -100 and category not in {"model", "model_closer"}:
            raise ValueError(f"Supervised non-assistant token in {category}")
        if category in {"model", "model_closer"} and new != token:
            raise ValueError(f"Missing assistant payload or closer in {category}")

    targets = [message for message in messages if message["role"] == "assistant"]
    if not targets or not model_starts:
        raise ValueError("Rendered conversation has no assistant targets or model turn")
    if native:
        if any(
            len(message.get("tool_calls", [])) != 1 or message.get("content") for message in targets
        ):
            raise ValueError("Unexpected native target shape")
        calls = []
        opened = None
        for i, token in enumerate(ids):
            if not attention[i]:
                continue
            if token == call_start:
                if opened is not None or categories[i] != "model":
                    raise ValueError("Invalid assistant tool call opening")
                opened = i
            if token == call_end:
                if opened is None or categories[i] != "model":
                    raise ValueError("Invalid assistant tool call closer")
                if not all(
                    categories[j] == "model" and after[j] == ids[j] for j in range(opened, i + 1)
                ):
                    raise ValueError("Incomplete assistant tool call")
                calls.append((opened, i))
                opened = None
        if opened is not None or len(calls) != len(targets):
            raise ValueError("Rendered tool call count differs from the corpus")
        for target, (start, end) in zip(targets, calls, strict=True):
            # Render each source call independently under the same pinned template.
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": "audit"}, target],
                tokenize=False,
                add_generation_prompt=False,
            )
            expected = tokenizer.encode(rendered, add_special_tokens=False)
            if expected.count(call_start) != 1 or expected.count(call_end) != 1:
                raise ValueError("Source target did not render exactly one tool call")
            first, last = expected.index(call_start), expected.index(call_end)
            if last < first or ids[start : end + 1] != expected[first : last + 1]:
                raise ValueError("Rendered tool call differs from its corpus target")
    else:
        if len(model_starts) != len(targets):
            raise ValueError("Rendered assistant turn count differs from the corpus")
        for index, (begin, target) in enumerate(zip(model_starts, targets, strict=True)):
            upper = model_starts[index + 1] if index + 1 < len(model_starts) else len(ids)
            closers = [i for i in range(begin, upper) if categories[i] == "model_closer"]
            if len(closers) != 1:
                raise ValueError("Assistant turn lacks exactly one supervised closer")
            end = closers[0]
            if not all(categories[i] == "model" and after[i] == ids[i] for i in range(begin, end)):
                raise ValueError("Incomplete assistant text")
            if (
                tokenizer.decode(ids[begin:end], skip_special_tokens=False).strip()
                != target["content"].strip()
            ):
                raise ValueError("Rendered assistant text differs from the corpus")
    return stats, len(targets)


def add_stats(result, stats, targets):
    result["assistant_targets"] += targets
    result["complete_targets"] += targets
    for phase, roles in stats.items():
        for role, counts in roles.items():
            total = result[phase].setdefault(role, {"total": 0, "supervised": 0})
            total["total"] += counts["total"]
            total["supervised"] += counts["supervised"]


def empty_result(path):
    return {
        "sha256": digest(path),
        "rows": 0,
        "assistant_targets": 0,
        "complete_targets": 0,
        "before": {},
        "after": {},
    }


def audit_text(
    path,
    tokenizer,
    model,
    generation,
    corrected_labels,
    expected_rows=EXPECTED_ROWS["text"],
):
    from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking
    from halo.data.pipeline.text_rows import build_chat_row_processor
    from halo.data.turn_markers import resolve_eos_token_ids

    result = empty_result(path)
    eos = resolve_eos_token_ids(tokenizer, model, generation)
    prepare = build_chat_row_processor(
        tokenizer, 40960, "prompt", tools_field="tools", eos_token_ids=eos
    )
    collator = DataCollatorForCompletionOnlyLMWithPacking(MARKER, tokenizer, eos_token_ids=eos)
    pending = []
    packed_boundaries = 0

    def audit_pack(items):
        nonlocal packed_boundaries
        lengths = [len(ids) for _, ids in items]
        batch = collator(
            [
                {
                    "input_ids": list(chain.from_iterable(ids for _, ids in items)),
                    "seq_lengths": lengths,
                }
            ]
        )
        ids, before, positions = (
            batch[key][0].tolist() for key in ("input_ids", "labels", "position_ids")
        )
        if len(ids) != sum(lengths):
            raise ValueError("Packed collator changed document lengths")
        expected_positions = [position for length in lengths for position in range(length)]
        if positions != expected_positions:
            raise ValueError("Packed document positions did not reset exactly at boundaries")
        after = corrected_labels(tokenizer, ids, before, position_ids=positions)
        packed_boundaries += len(items) - 1
        offset = 0
        for (messages, original), length in zip(items, lengths, strict=True):
            end = offset + length
            if ids[offset:end] != original or before[offset] != -100 or after[offset] != -100:
                raise ValueError("Packed boundary changed the input or was supervised")
            stats, targets = label_audit(
                tokenizer,
                messages,
                ids[offset:end],
                before[offset:end],
                after[offset:end],
                [1] * length,
                native=True,
            )
            add_stats(result, stats, targets)
            result["rows"] += 1
            offset = end

    for row in rows(path):
        encoded = prepare(row)["input_ids"]
        if len(encoded) <= 1 or len(encoded) > 40960:
            raise ValueError("Halo rejected or overlength-truncated a text row")
        if pending and len(pending[0][1]) + len(encoded) > 40960:
            audit_pack(pending)
            pending = []
        pending.append((row["prompt"], encoded))
        if len(pending) == 2:
            audit_pack(pending)
            pending = []
    if pending:
        audit_pack(pending)
    if result["rows"] != expected_rows or not packed_boundaries:
        raise ValueError("Text row count or packed-boundary coverage is incomplete")
    result["packed_boundaries"] = packed_boundaries
    return result


def audit_vision(path, processor, tokenizer, model, generation, corrected_labels):
    from halo.data.collators.vlm import VLMDataCollator
    from halo.data.pipeline.vlm_rows import build_vlm_row_processor

    result = empty_result(path)
    result["correction_scope"] = "analysis_only_not_vision_trainer"
    prepare = build_vlm_row_processor("messages")
    collator = VLMDataCollator(
        processor,
        tokenizer,
        16384,
        train_on_completions_only=True,
        response_prompt_template=MARKER,
        model_config=model,
        generation_config=generation,
    )
    if not collator.image_token_ids:
        raise ValueError("VLM collator did not identify image tokens")
    pending = []

    def audit_batch(batch_rows):
        batch = collator([prepare(row) for row in batch_rows])
        for i, row in enumerate(batch_rows):
            ids, before, attention = (
                batch[key][i].tolist() for key in ("input_ids", "labels", "attention_mask")
            )
            after = corrected_labels(
                tokenizer,
                ids,
                before,
                attention_mask=attention,
                image_token_ids=collator.image_token_ids,
            )
            stats, targets = label_audit(
                tokenizer,
                vision_messages(row),
                ids,
                before,
                after,
                attention,
                image_token_ids=collator.image_token_ids,
            )
            add_stats(result, stats, targets)
            result["rows"] += 1

    for row in rows(path):
        pending.append(row)
        if len(pending) == 2:
            audit_batch(pending)
            pending = []
    if pending:
        audit_batch(pending)
    if result["rows"] != EXPECTED_ROWS["vision"]:
        raise ValueError("Vision row count is incomplete")
    if not result["after"].get("image", {}).get("total"):
        raise ValueError("Vision audit did not observe image tokens")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parse", type=Path, nargs="*", default=[])
    parser.add_argument("--vision-mask", type=Path)
    parser.add_argument("--text-mask", type=Path)
    parser.add_argument("--expected-text-rows", type=int, default=EXPECTED_ROWS["text"])
    parser.add_argument("--halo", type=Path)
    parser.add_argument("--encode-vision", type=Path, nargs=2, metavar=("RAW", "WIRE"))
    parser.add_argument("--assets", type=Path)
    parser.add_argument(
        "--receipt",
        type=Path,
        help="Create a JSON receipt only after all requested audits pass",
    )
    args = parser.parse_args()
    if args.encode_vision:
        encode_vision(*args.encode_vision)
    if args.parse:
        check_parsers(args.parse)
    if not (args.vision_mask or args.text_mask):
        if args.receipt:
            parser.error("--receipt requires at least one corpus audit")
        return
    if not args.halo or not args.assets:
        parser.error("--halo and --assets are required for a mask audit")
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false"
    )
    sys.path.insert(0, str(args.halo))
    importlib.import_module("halo")
    from transformers import AutoConfig, AutoProcessor, GenerationConfig

    here = Path(__file__).resolve().parent
    code_paths = {
        "check_cpu.py": Path(__file__).resolve(),
        "masking.py": here / "masking.py",
    }
    code_hashes = {name: digest(path) for name, path in code_paths.items()}
    mask_source = code_paths["masking.py"].read_bytes()
    if hashlib.sha256(mask_source).hexdigest() != code_hashes["masking.py"]:
        raise ValueError("Mask code changed while loading")
    mask_namespace = {
        "__name__": "_labos_mask_audit",
        "__file__": str(code_paths["masking.py"]),
    }
    exec(compile(mask_source, str(code_paths["masking.py"]), "exec"), mask_namespace)  # noqa: S102
    corrected_labels = mask_namespace["corrected_labels"]
    template_path = args.assets / "chat_template.jinja"
    template_hash = digest(template_path)
    if template_hash != TEMPLATE_SHA256:
        raise ValueError("Gemma template does not match the pinned revision")
    asset_names = (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "processor_config.json",
        "preprocessor_config.json",
    )
    asset_hashes = {
        name: digest(args.assets / name) for name in asset_names if (args.assets / name).is_file()
    }
    if "tokenizer.json" not in asset_hashes and "tokenizer.model" not in asset_hashes:
        raise ValueError("No local tokenizer vocabulary found")
    template = template_path.read_text(encoding="utf-8")
    model = AutoConfig.from_pretrained(args.assets, local_files_only=True)
    generation = GenerationConfig.from_pretrained(args.assets, local_files_only=True)
    processor = AutoProcessor.from_pretrained(args.assets, local_files_only=True)
    tokenizer = processor.tokenizer
    for owner in (tokenizer, processor):
        if (
            not isinstance(owner.chat_template, str)
            or owner.chat_template.strip() != template.strip()
        ):
            raise ValueError("Loaded tokenizer or processor does not use the pinned Gemma template")
    tokenizer.padding_side = "right"
    receipt = {
        "schema": "labos.sft.mask-audit.v1",
        "base_model": BASE,
        "template_sha256": template_hash,
        "asset_sha256": asset_hashes,
        "code_sha256": code_hashes,
        "corpora": {},
    }
    paths = {"text": args.text_mask, "vision": args.vision_mask}
    if args.text_mask:
        receipt["corpora"]["text"] = audit_text(
            args.text_mask,
            tokenizer,
            model,
            generation,
            corrected_labels,
            args.expected_text_rows,
        )
    if args.vision_mask:
        receipt["corpora"]["vision"] = audit_vision(
            args.vision_mask, processor, tokenizer, model, generation, corrected_labels
        )
    for name, result in receipt["corpora"].items():
        if digest(paths[name]) != result["sha256"]:
            raise ValueError(f"{name} corpus changed during audit")
        result["nonassistant_supervised"] = sum(
            counts["supervised"]
            for role, counts in result["after"].items()
            if role not in {"model", "model_closer"}
        )
        if (
            result["nonassistant_supervised"]
            or result["assistant_targets"] != result["complete_targets"]
        ):
            raise ValueError(f"{name} corpus audit did not pass")
        result["passed"] = True
        print("MASK_AUDIT", name, json.dumps(result, sort_keys=True), flush=True)
    if any(digest(args.assets / name) != value for name, value in asset_hashes.items()):
        raise ValueError("Tokenizer or processor assets changed during audit")
    if any(digest(path) != code_hashes[name] for name, path in code_paths.items()):
        raise ValueError("Audit or masking code changed during audit")
    if digest(template_path) != template_hash:
        raise ValueError("Template changed during audit")
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8", newline="\n") as file:
            json.dump(receipt, file, indent=2, sort_keys=True)
            file.write("\n")


if __name__ == "__main__":
    main()
