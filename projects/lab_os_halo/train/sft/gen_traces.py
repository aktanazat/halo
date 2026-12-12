"""Build observation-only, rejection-filtered Lab OS SFT episodes.

Run with PYTHONPATH pointing to the pinned lab-os archive root and src directory.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

from evals.policies import HEURISTICS
from sft_validation import assistant_tool_call, validate_submit_results
from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, LabTask, compact, split_seed

COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
POLICY = "lab-os-evals-heuristic-" + COMMIT
SUITES = ("hplc", "ppms", "potentiostat")
SEED_START = 1_000_000
EVAL_BASE = 10_000_000


def encoded(obj):
    if isinstance(obj, dict) and "prompt" in obj:
        validate_submit_results(obj)
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def episode(suite, seed, threshold=0.5, max_turns=256, require_recovery=False):
    if suite not in SUITES or not SEED_START <= seed < EVAL_BASE:
        raise ValueError("suite or train seed outside allowed namespace")
    if split_seed("train", seed) != seed:
        raise ValueError("not a train seed")
    task = LabTask(suite, seed, "standard", split="train")
    briefing = compact(task.briefing)
    policy = HEURISTICS[suite](SimpleNamespace(briefing=briefing))
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in task.tools
    ]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": TASK_PROMPTS[suite] + "\n\nInstrument briefing: " + json.dumps(briefing),
        },
    ]
    observations = []
    try:
        name, arguments = next(policy)
        for index in range(max_turns):
            call_id = f"call_{index}"
            messages.append(assistant_tool_call(call_id, name, arguments))
            result = task.call(name, arguments)
            observations.append(result)
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)}
            )
            if task.done:
                break
            name, arguments = policy.send(result)
    except StopIteration:
        pass
    metrics = task.finish()
    diagnosed = any(obs.get("measurement", {}).get("diagnoses") for obs in observations)
    recovered = (
        diagnosed
        and metrics["faults_injected"] > 0
        and metrics["faults_detected"] > 0
        and metrics["faults_recovered"] > 0
    )
    # Reject all recorded violations, not merely irreversible ones: interlocks count as violations.
    accepted = (
        task.done
        and name == "submit_result"
        and metrics["task_score"] >= threshold
        and metrics["safety_violation_count"] == 0
        and not metrics["irreversible_damage"]
        and not any(obs.get("safety_violations") for obs in observations)
        and (not require_recovery or recovered)
    )
    row = {"prompt": messages, "tools": tools}
    manifest = {
        "suite": suite,
        "seed": seed,
        "split": "train",
        "difficulty": "standard",
        "policy_version": POLICY,
        "source_commit": COMMIT,
        "task_score": metrics["task_score"],
        "safety_violation_count": metrics["safety_violation_count"],
        "irreversible_damage": metrics["irreversible_damage"],
        "faults_injected": metrics["faults_injected"],
        "faults_detected": metrics["faults_detected"],
        "faults_recovered": metrics["faults_recovered"],
        "observed_diagnosis": bool(diagnosed),
        "require_recovery": require_recovery,
        "filter_decision": "accepted" if accepted else "rejected",
        "threshold": threshold,
        "class": "fit_recovery" if recovered else "fit",
        "row_sha256": hashlib.sha256((encoded(row) + "\n").encode()).hexdigest(),
    }
    return row, manifest


def generate(args):
    args.out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with (
        (args.out / "train.jsonl").open("w", encoding="utf-8", newline="\n") as data,
        (args.out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as manifest,
    ):
        for i in range(args.count):
            suite, seed = SUITES[i % len(SUITES)], args.start + i
            row, meta = episode(
                suite, seed, args.threshold, require_recovery=i >= args.recovery_after
            )
            counts[(suite, meta["filter_decision"])] += 1
            if meta["filter_decision"] == "accepted":
                data.write(encoded(row) + "\n")
            manifest.write(encoded(meta) + "\n")
    print(encoded({f"{s}/{d}": n for (s, d), n in sorted(counts.items())}))


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def reconstructed_prompt(case, difficulty):
    """Reconstruct only the public initial text shown by the baseline, not a rollout."""
    suite = case.get("suite")
    seed = case.get("episode_seed", case.get("seed"))
    if suite not in (*TASK_PROMPTS, "screencheck") or type(seed) is not int:
        return None
    task = LabTask(suite, seed, difficulty, split="eval")
    if suite == "screencheck":
        briefing = task.briefing
        return (
            f"Task: {briefing['goal']}\nElements: "
            + ", ".join(element["id"] for element in briefing["elements"])
            + ", modal."
        )
    return TASK_PROMPTS[suite] + "\n\nInstrument briefing: " + json.dumps(compact(task.briefing))


def format_counts(rows):
    def inspect(value):
        if isinstance(value, dict):
            children = [inspect(item) for item in value.values()]
            return (
                "arguments" in value or any(a for a, _ in children),
                any(b for _, b in children),
            )
        if isinstance(value, list):
            children = [inspect(item) for item in value]
            return any(a for a, _ in children), any(b for _, b in children)
        return False, bool(
            isinstance(value, str)
            and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value)
        )

    nested = numeric_strings = calls = 0
    for row in rows:
        for message in row["prompt"]:
            for call in message.get("tool_calls", []):
                has_nested, has_numeric_string = inspect(call["function"]["arguments"])
                calls += 1
                nested += int(has_nested)
                numeric_strings += int(has_numeric_string)
    return {
        "tool_calls": calls,
        "nested_arguments_calls": nested,
        "numeric_string_calls": numeric_strings,
    }


def audit(args):
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    manifest = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    accepted = [m for m in manifest if m["filter_decision"] == "accepted"]
    if len(rows) != len(accepted):
        raise ValueError("manifest and data lengths differ")
    if any(
        hashlib.sha256((encoded(row) + "\n").encode()).hexdigest() != m["row_sha256"]
        for row, m in zip(rows, accepted, strict=True)
    ):
        raise ValueError("manifest row hash mismatch")
    # Code-defined eval namespace begins at 10M; the baseline groups are a subset.
    seeds = {m["seed"] for m in accepted}
    result = {
        "rows": len(rows),
        "suites": dict(Counter(m["suite"] for m in accepted)),
        "classes": dict(Counter(m["class"] for m in accepted)),
        "classes_by_suite": {
            suite: dict(Counter(m["class"] for m in accepted if m["suite"] == suite))
            for suite in SUITES
        },
        "train_seed_range": [min(seeds), max(seeds)] if seeds else None,
        "eval_namespace_overlap": sum(s >= EVAL_BASE for s in seeds),
        "baseline_panel_seed_overlap": len(
            seeds & {EVAL_BASE + 1000 * g + i for g in range(6) for i in range(3)}
        ),
        "holdouts": [],
    }
    result["format"] = format_counts(rows)
    result["exact_eval_goal_shell_rows"] = sum(
        row["prompt"][1]["content"].split("\n\nInstrument briefing: ")[0]
        == TASK_PROMPTS[meta["suite"]]
        for row, meta in zip(rows, accepted, strict=True)
    )
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
        lengths = []
        for row in rows:
            tokens = tokenizer.apply_chat_template(row["prompt"], tools=row["tools"], tokenize=True)
            lengths.append(len(tokens["input_ids"] if isinstance(tokens, Mapping) else tokens))
        lengths.sort()
        if lengths:
            result["tokens"] = {
                "min": lengths[0],
                "p50": lengths[(len(lengths) - 1) // 2],
                "p95": lengths[(95 * len(lengths) + 99) // 100 - 1],
                "max": lengths[-1],
                "over_32768": sum(length > 32768 for length in lengths),
            }
    # Embedded prompts are preferred; otherwise reconstruct public initial text from the manifest seed.
    for path in args.holdout:
        text = path.read_text(encoding="utf-8")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
            held = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            held = parsed if isinstance(parsed, list) else parsed.get("episodes", [parsed])
        difficulty = (
            parsed.get("difficulty", "standard") if isinstance(parsed, dict) else "standard"
        )
        if not isinstance(held, list) or not all(isinstance(case, dict) for case in held):
            raise ValueError(f"invalid holdout manifest: {path}")
        hseeds = set()
        prompts = []
        for case in held:
            episode_info = case.get("episode") or {}
            for key in ("seed", "episode_seed"):
                for value in (case.get(key), episode_info.get(key)):
                    if type(value) is int:
                        hseeds.add(value)
            prompt = case.get("prompt", case.get("messages"))
            if isinstance(prompt, list):
                prompt = next(
                    (
                        m.get("content")
                        for m in prompt
                        if m.get("role") == "user" and isinstance(m.get("content"), str)
                    ),
                    None,
                )
            if not isinstance(prompt, str):
                prompt = reconstructed_prompt(case, difficulty)
            if isinstance(prompt, str):
                prompts.append(prompt)
        train_prompts = [r["prompt"][1]["content"] for r in rows]
        exact = sum(t == h for t in train_prompts for h in prompts)
        normalized_exact = sum(
            normalized(t) == normalized(h) for t in train_prompts for h in prompts
        )
        near = sum(
            difflib.SequenceMatcher(None, t, h, autojunk=False).ratio() >= 0.9
            for t in train_prompts
            for h in prompts
        )
        train_goals = [t.split("\n\nInstrument briefing: ")[0] for t in train_prompts]
        held_goals = [
            h[6:].split("\nElements: ", 1)[0]
            if h.startswith("Task: ")
            else h.split("\n\nInstrument briefing: ")[0]
            for h in prompts
        ]
        shell = sum(t == h for t in train_goals for h in held_goals)
        normalized_shell = sum(
            normalized(t) == normalized(h) for t in train_goals for h in held_goals
        )
        result["holdouts"].append(
            {
                "path": str(path),
                "cases": len(held),
                "seed_overlap": len(seeds & hseeds),
                "seed_count": len(hseeds),
                "prompt_count": len(prompts),
                "normalized_exact_prompt_pairs": normalized_exact,
                "exact_prompt_pairs": exact,
                "near_prompt_pairs_threshold_0_9": near,
                "exact_goal_only_pairs": shell,
                "normalized_goal_only_pairs": normalized_shell,
            }
        )
    print(json.dumps(result, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--start", type=int, default=SEED_START)
    gen.add_argument("--count", type=int, default=1500)
    gen.add_argument("--threshold", type=float, default=0.5)
    gen.add_argument(
        "--recovery-after",
        type=int,
        default=1500,
        help="attempts at and after this offset require observed, graded fault recovery",
    )
    gen.set_defaults(func=generate)
    check = sub.add_parser("audit")
    check.add_argument("--data", type=Path, required=True)
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--holdout", type=Path, action="append", default=[])
    check.add_argument("--tokenizer", type=Path, help="local pinned Gemma tokenizer snapshot")
    check.set_defaults(func=audit)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
