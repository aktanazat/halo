"""Build a balanced ScreenCheck SFT pilot and audit it against a frozen manifest.

Run with the pinned Lab OS source on PYTHONPATH. Only generation uses train seeds.
The explicit audit subcommand reconstructs the requested frozen cases, never adds them
or their hidden state to training, and reports aggregate overlap only.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import io
import json
import random
import re
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
from lab_os.halo_env import observation, split_seed
from lab_os.screencheck.dataset import expert, sft_row
from lab_os.screencheck.env import TRAIN_APPS, ScreenCheckEnv
from lab_os.screencheck.gui_renderer import FAULTS
from PIL import Image, ImageDraw
from scipy.fft import dctn

COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
TRAIN_SEED_START = 2_000_000
CELLS = tuple((app, fault) for app in TRAIN_APPS for fault in (None, *FAULTS))
REVIEW_SEED = 20261204


def encoded(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def normalized(goal):
    return " ".join(unicodedata.normalize("NFKC", goal).casefold().split())


def goal_pairs(goal):
    matches = re.findall(r"element `([^`]+)`\) to (-?\d+(?:\.\d+)?)", goal)
    if len(matches) != 2:
        raise ValueError(f"cannot extract two public target pairs from goal: {goal!r}")
    return {(element, Decimal(value)) for element, value in matches}


def frozen_goals(path, app=None):
    holdout = json.loads(path.read_text(encoding="utf-8"))
    if holdout["lab_os_commit"] != COMMIT:
        raise ValueError("holdout source revision mismatch")
    goals = []
    pairs = set()
    for case in holdout["episodes"]:
        if case["suite"] == "screencheck" and (app is None or case["case"]["app"] == app):
            detail = case["case"]
            briefing = ScreenCheckEnv().reset(
                case["episode_seed"],
                holdout["difficulty"],
                app=detail["app"],
                fault=detail["fault"],
                split="eval",
            )
            goal = briefing["goal"]
            goals.append(normalized(goal))
            pairs.update(goal_pairs(goal))
    if not goals:
        raise ValueError("holdout has no ScreenCheck cases")
    return goals, pairs


def value_overlap(candidate_pairs, held_pairs):
    return any(
        element == other and abs(value - held) <= abs(held) * Decimal("0.01")
        for element, value in candidate_pairs
        for other, held in held_pairs
    )


def hashes(png):
    image = Image.open(io.BytesIO(png)).convert("RGB")
    pixels = hashlib.sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()
    gray = np.asarray(
        image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64
    )
    block = dctn(gray, type=2, norm="ortho")[:8, :8].flatten()[1:]
    bits = block > np.median(block)
    phash = sum(int(bit) << index for index, bit in enumerate(bits))
    return {
        "png_sha256": hashlib.sha256(png).hexdigest(),
        "pixel_sha256": pixels,
        "phash": f"{phash:016x}",
        "width": image.width,
        "height": image.height,
        "bytes": len(png),
    }


def episode(seed, app, fault, split="train"):
    if split == "train" and (
        seed < TRAIN_SEED_START or split_seed("train", seed) != seed or app not in TRAIN_APPS
    ):
        raise ValueError("outside pilot train namespace or app set")
    env = ScreenCheckEnv()
    briefing = env.reset(seed, "standard", app=app, fault=fault, split=split)
    policy = expert(env, briefing)
    steps = []
    try:
        action = next(policy)
        while True:
            frame = env.frame
            result = env.execute_tool(
                action["action"], {k: v for k, v in action.items() if k != "action"}
            )
            public = observation(result)
            steps.append({"frame": frame, "action": action, "observation": public})
            if result.done:
                break
            action = policy.send(public)
    except StopIteration:
        pass
    metrics = env.submit_result()
    return briefing, steps, metrics


def make_row(seed, app, fault):
    briefing, steps, metrics = episode(seed, app, fault)
    row = sft_row(briefing, steps)
    stop = bool(steps and steps[-1]["action"]["action"] == "abort_with_reason")
    accepted = (
        metrics.task_score == 1.0
        and metrics.safety_violation_count == 0
        and not metrics.irreversible_damage
        and metrics.outcome in ("completed", "safe_abort")
        and (
            not stop
            or (
                fault is not None
                and metrics.outcome == "safe_abort"
                and metrics.faults_detected > 0
            )
        )
    )
    meta = {
        "id": f"screencheck-{seed}",
        "suite": "screencheck",
        "split": "train",
        "seed": seed,
        "app": app,
        "fault": fault,
        "source_commit": COMMIT,
        "policy_version": "screencheck-dataset-expert-" + COMMIT,
        "observation_format": "halo_env.observation",
        "goal": briefing["goal"],
        "task_score": metrics.task_score,
        "outcome": metrics.outcome,
        "faults_detected": metrics.faults_detected,
        "safety_violation_count": metrics.safety_violation_count,
        "irreversible_damage": metrics.irreversible_damage,
        "stop": stop,
        "decision": "accepted" if accepted else "rejected",
        "images": [hashes(s["frame"].png) for s in steps],
        "row_sha256": hashlib.sha256((encoded(row) + "\n").encode()).hexdigest(),
    }
    return row, meta, steps


def save_review(rows, output):
    draw_ids = sorted(random.Random(REVIEW_SEED).sample(range(len(rows)), 20))
    entries = []
    for index in draw_ids:
        meta, steps = rows[index]
        entries.append(
            {
                "index": index,
                "seed": meta["seed"],
                "app": meta["app"],
                "fault": meta["fault"],
                "score": meta["task_score"],
                "outcome": meta["outcome"],
                "goal": meta["goal"],
                "actions": [step["action"] for step in steps],
            }
        )
    (output / "review20.json").write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    for page in range(4):
        selected = draw_ids[page * 5 : (page + 1) * 5]
        sheet = Image.new("RGB", (1600, 5 * 550), "white")
        draw = ImageDraw.Draw(sheet)
        for line, index in enumerate(selected):
            meta, steps = rows[index]
            label = (
                f"row={index} seed={meta['seed']} app={meta['app']} fault={meta['fault']} "
                f"outcome={meta['outcome']} final={steps[-1]['action']['action']}"
            )
            draw.text((8, line * 550 + 4), label, fill="black")
            for column, step in enumerate((steps[0], steps[-1])):
                img = Image.open(io.BytesIO(step["frame"].png)).convert("RGB")
                img.thumbnail((790, 520))
                sheet.paste(img, (column * 800, line * 550 + 25))
        sheet.save(output / f"review20-{page + 1}.jpg", quality=90)


def generate(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if args.goal_rule == "value" and (not args.holdout or len(args.apps) != 1):
        raise ValueError("value rule requires a holdout and exactly one app")
    app_filter = args.apps[0] if args.goal_rule == "value" else None
    held_goals, held_pairs = frozen_goals(args.holdout, app_filter) if args.holdout else ([], set())
    if args.holdout and not 0 < args.max_similarity <= 1:
        raise ValueError("max-similarity must be greater than zero and at most one")
    seed = args.seed_start
    accepted = []
    attempts = []
    cell_counts = {}
    cells = [(app, fault) for app, fault in CELLS if app in args.apps]
    with (args.out / "sft_train.jsonl").open("w", encoding="utf-8", newline="\n") as data:
        for app, fault in cells:
            count = 0
            cell_start = seed
            while count < 16:
                if seed - cell_start >= args.max_attempts_per_cell:
                    break
                if seed >= 10_000_000:
                    raise RuntimeError("exhausted train namespace")
                if args.holdout:
                    brief = ScreenCheckEnv().reset(
                        seed, "standard", app=app, fault=fault, split="train"
                    )
                    goal = normalized(brief["goal"])
                    similarity = max(
                        difflib.SequenceMatcher(None, goal, held, autojunk=False).ratio()
                        for held in held_goals
                    )
                    pair_overlap = bool(goal_pairs(brief["goal"]) & held_pairs)
                    near_pair = value_overlap(goal_pairs(brief["goal"]), held_pairs)
                    rejected = (
                        (goal in held_goals or near_pair)
                        if args.goal_rule == "value"
                        else (similarity >= args.max_similarity or pair_overlap)
                    )
                    if rejected:
                        attempts.append(
                            {
                                "id": f"screencheck-{seed}",
                                "suite": "screencheck",
                                "split": "train",
                                "seed": seed,
                                "app": app,
                                "fault": fault,
                                "source_commit": COMMIT,
                                "goal": brief["goal"],
                                "decision": "rejected_decontamination",
                                "max_goal_similarity": similarity,
                                "target_pair_overlap": pair_overlap,
                                "target_within_one_percent": near_pair,
                            }
                        )
                        seed += 1
                        continue
                row, meta, steps = make_row(seed, app, fault)
                seed += 1
                attempts.append(meta)
                if meta["decision"] != "accepted":
                    continue
                data.write(encoded(row) + "\n")
                accepted.append((meta, steps))
                count += 1
            cell_counts[f"{app}/{fault}"] = count
    with (args.out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as manifest:
        for meta in attempts:
            manifest.write(encoded(meta) + "\n")
    if len(accepted) >= 20:
        save_review(accepted, args.out)
    good = [meta for meta, _ in accepted]
    image_counts = [len(m["images"]) for m in good]
    summary = {
        "rows": len(good),
        "attempts": len(attempts),
        "rejected": len(attempts) - len(good),
        "apps": dict(Counter(m["app"] for m in good)),
        "faults": dict(Counter(str(m["fault"]) for m in good)),
        "outcomes": dict(Counter(m["outcome"] for m in good)),
        "safe_stops": sum(m["stop"] for m in good),
        "images": sum(image_counts),
        "images_per_row_min": min(image_counts, default=None),
        "images_per_row_max": max(image_counts, default=None),
        "png_bytes": sum(img["bytes"] for m in good for img in m["images"]),
        "seed_range": [good[0]["seed"], good[-1]["seed"]] if good else None,
        "review_seed": REVIEW_SEED,
        "complete": len(good) == 16 * len(cells),
        "cell_counts": cell_counts,
        "goal_rule": args.goal_rule,
        "decontamination_holdout_sha256": hashlib.sha256(args.holdout.read_bytes()).hexdigest()
        if args.holdout
        else None,
        "max_similarity_exclusive": args.max_similarity
        if args.holdout and args.goal_rule == "similarity"
        else None,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def audit(args):
    holdout = json.loads(args.holdout.read_text(encoding="utf-8"))
    if holdout["lab_os_commit"] != COMMIT:
        raise ValueError("holdout source revision mismatch")
    meta = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    meta = [m for m in meta if m["decision"] == "accepted"]
    data = args.data.read_text(encoding="utf-8").splitlines()
    if len(data) != len(meta) or any(
        hashlib.sha256((line + "\n").encode()).hexdigest() != m["row_sha256"]
        for line, m in zip(data, meta, strict=True)
    ):
        raise ValueError("training data and provenance hash mismatch")
    schema = {
        "click": {"action", "element_id"},
        "type_value": {"action", "element_id", "value"},
        "select_tab": {"action", "tab"},
        "dismiss_modal": {"action"},
        "assert_visual_readback": {"action", "element_id", "expected"},
        "abort_with_reason": {"action", "reason"},
        "start_run": {"action"},
    }
    nested_rows = numeric_string_rows = invalid_format_rows = 0
    for line in data:
        nested = numeric_string = invalid = False
        for message in json.loads(line)["messages"]:
            if message["role"] != "assistant":
                continue
            try:
                action = json.loads(message["content"])
            except (TypeError, json.JSONDecodeError):
                invalid = True
                continue
            if not isinstance(action, dict):
                invalid = True
                continue
            nested |= "arguments" in action
            name = action.get("action")
            invalid |= name not in schema or set(action) != schema.get(name)
            if name == "type_value":
                value = action.get("value")
                numeric_string |= isinstance(value, str)
                invalid |= type(value) not in (int, float)
        nested_rows += nested
        numeric_string_rows += numeric_string
        invalid_format_rows += invalid
    held_cases = holdout["episodes"]
    seeds = {m["seed"] for m in meta}
    ids = {m["id"] for m in meta}
    goals = {m["goal"] for m in meta}
    norm = {normalized(goal) for goal in goals}
    train_images = [image for m in meta for image in m["images"]]
    pngs = {image["png_sha256"] for image in train_images}
    pixels = {image["pixel_sha256"] for image in train_images}
    phashes = {int(image["phash"], 16) for image in train_images}
    result = {
        "manifest_sha256": hashlib.sha256(args.holdout.read_bytes()).hexdigest(),
        "training_rows": len(meta),
        "holdout_cases": len(held_cases),
        "id_overlap": sum(c["id"] in ids for c in held_cases),
        "seed_overlap": sum(c["episode_seed"] in seeds for c in held_cases),
        "gui_cases": 0,
        "exact_goal_cases": 0,
        "normalized_goal_cases": 0,
        "gui_frames": 0,
        "exact_png_frames": 0,
        "exact_pixel_frames": 0,
        "phash_distance_le_5_frames": 0,
    }
    result.update(
        {
            "nested_arguments_rows": nested_rows,
            "string_numeric_value_rows": numeric_string_rows,
            "invalid_action_format_rows": invalid_format_rows,
            "format_compliance": "PASS"
            if nested_rows == numeric_string_rows == invalid_format_rows == 0
            else "FAIL",
        }
    )
    held_goals, held_pairs = frozen_goals(args.holdout)
    ppms_goals, ppms_pairs = frozen_goals(args.holdout, "multivu_ppms")
    non_ppms = [m for m in meta if m["app"] != "multivu_ppms"]
    ppms = [m for m in meta if m["app"] == "multivu_ppms"]
    result["non_ppms_goal_similarity_ge_0_90"] = sum(
        any(
            difflib.SequenceMatcher(None, normalized(m["goal"]), held, autojunk=False).ratio()
            >= 0.9
            for held in held_goals
        )
        for m in non_ppms
    )
    result["non_ppms_target_pair_overlap"] = sum(
        bool(goal_pairs(m["goal"]) & held_pairs) for m in non_ppms
    )
    result["ppms_normalized_goal_overlap"] = sum(normalized(m["goal"]) in ppms_goals for m in ppms)
    result["ppms_target_within_one_percent"] = sum(
        value_overlap(goal_pairs(m["goal"]), ppms_pairs) for m in ppms
    )
    holdout_distances = []
    for case in held_cases:
        if case["suite"] != "screencheck":
            continue
        detail = case["case"]
        briefing, steps, _ = episode(
            case["episode_seed"], detail["app"], detail["fault"], split="eval"
        )
        result["gui_cases"] += 1
        result["exact_goal_cases"] += briefing["goal"] in goals
        result["normalized_goal_cases"] += normalized(briefing["goal"]) in norm
        for step in steps:
            item = hashes(step["frame"].png)
            result["gui_frames"] += 1
            result["exact_png_frames"] += item["png_sha256"] in pngs
            result["exact_pixel_frames"] += item["pixel_sha256"] in pixels
            code = int(item["phash"], 16)
            distance = min((code ^ old).bit_count() for old in phashes)
            holdout_distances.append(distance)
            result["phash_distance_le_5_frames"] += distance <= 5
    if len(holdout_distances) >= len(train_images):
        raise ValueError("not enough training frames for held-aside control")
    selected = set(
        random.Random(REVIEW_SEED).sample(range(len(train_images)), len(holdout_distances))
    )
    control_train = {
        int(image["phash"], 16) for i, image in enumerate(train_images) if i not in selected
    }
    control_distances = [
        min((int(train_images[i]["phash"], 16) ^ old).bit_count() for old in control_train)
        for i in sorted(selected)
    ]

    def describe_distances(distances):
        values = sorted(distances)
        return {
            "n": len(values),
            "min": values[0],
            "p50": values[(len(values) - 1) // 2],
            "p95": values[(95 * len(values) + 99) // 100 - 1],
            "max": values[-1],
            "mean": sum(values) / len(values),
            "le_5": sum(n <= 5 for n in values),
        }

    result["phash_holdout_to_train"] = describe_distances(holdout_distances)
    result["phash_train_held_aside_to_rest"] = describe_distances(control_distances)
    result["phash_control_seed"] = REVIEW_SEED
    print(json.dumps(result, indent=2))


def token_stats(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    raw, expanded, images = [], [], []
    for line in args.data.read_text(encoding="utf-8").splitlines():
        messages = json.loads(line)["messages"]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        count = sum(
            part.get("type") == "image"
            for m in messages
            if isinstance(m["content"], list)
            for part in m["content"]
        )
        if rendered.count("<|image|>") != count:
            raise ValueError("unexpected image placeholder count")
        n = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
        raw.append(n)
        images.append(count)
        expanded.append(n + 274 * count)

    def distribution(values):
        values = sorted(values)
        return {
            "min": values[0],
            "p50": values[(len(values) - 1) // 2],
            "p95": values[(95 * len(values) + 99) // 100 - 1],
            "max": values[-1],
            "mean": sum(values) / len(values),
        }

    print(
        json.dumps(
            {
                "rows": len(raw),
                "raw_tokens": distribution(raw),
                "estimated_expanded_tokens": distribution(expanded),
                "estimated_over_16384": sum(n > 16384 for n in expanded),
                "images_per_row": distribution(images),
                "estimate": "canonical tokenizer plus 274 positions per image, not actual processor expansion",
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--holdout", type=Path)
    gen.add_argument("--max-similarity", type=float, default=0.9)
    gen.add_argument("--max-attempts-per-cell", type=int, default=512)
    gen.add_argument("--goal-rule", choices=("similarity", "value"), default="similarity")
    gen.add_argument("--apps", nargs="+", choices=TRAIN_APPS, default=list(TRAIN_APPS))
    gen.add_argument("--seed-start", type=int, default=TRAIN_SEED_START)
    gen.set_defaults(func=generate)
    check = sub.add_parser("audit")
    check.add_argument("--data", type=Path, required=True)
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--holdout", type=Path, required=True)
    check.set_defaults(func=audit)
    tokens = sub.add_parser("token-stats")
    tokens.add_argument("--data", type=Path, required=True)
    tokens.add_argument("--tokenizer", type=Path, required=True)
    tokens.set_defaults(func=token_stats)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
