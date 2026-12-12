"""Replay nearest training trajectories in frozen simulator cases; no model or training.

The ScreenCheck nearest neighbor uses the text part of the initial prompt, not image
similarity. CSTR and Manual2Driver have no corresponding training trajectories.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from evals.policies import HEURISTICS, random_policy
from gen_traces import COMMIT, reconstructed_prompt
from lab_os.halo_env import LabTask


def training_rows(text_path, vision_path, vision_manifest):
    rows = defaultdict(list)
    with text_path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            suite = next(
                tool["function"]["name"]
                for tool in row["tools"]
                if tool["function"]["name"] in ("read_status", "read_telemetry", "read_cell_status")
            )
            suite = {
                "read_status": "hplc",
                "read_telemetry": "ppms",
                "read_cell_status": "potentiostat",
            }[suite]
            actions = [
                (c["function"]["name"], c["function"]["arguments"])
                for message in row["prompt"]
                for c in message.get("tool_calls", [])
            ]
            rows[suite].append((row["prompt"][1]["content"], actions, None))
    metadata = [
        json.loads(line) for line in vision_manifest.read_text(encoding="utf-8").splitlines()
    ]
    metadata = [meta for meta in metadata if meta.get("decision") == "accepted"]
    with vision_path.open(encoding="utf-8") as source:
        for line, meta in zip(source, metadata, strict=True):
            if hashlib.sha256(line.encode("utf-8")).hexdigest() != meta["row_sha256"]:
                raise ValueError("vision data and manifest do not match")
            row = json.loads(line)
            user = next(m for m in row["messages"] if m["role"] == "user")
            prompt = next(part["text"] for part in user["content"] if part.get("type") == "text")
            actions = []
            for message in row["messages"]:
                if message["role"] == "assistant":
                    action = json.loads(message["content"])
                    actions.append(
                        (action["action"], {k: v for k, v in action.items() if k != "action"})
                    )
            rows["screencheck"].append((prompt, actions, meta["app"]))
    return rows


def _run_policy(suite, seed, difficulty, turns, kind, actions=None, random_seed=0):
    task = LabTask(suite, seed, difficulty, split="eval")
    history = []

    def call(name, arguments):
        history.append({"name": name, "arguments": arguments})
        try:
            return task.call(name, arguments)
        except KeyError as exc:
            raise KeyError(json.dumps({"cause": str(exc), "actions": history})) from exc

    if kind == "copy":
        for name, arguments in actions[:turns]:
            call(name, arguments)
            if task.done:
                break
    else:
        policy = (
            HEURISTICS[suite](task) if kind == "heuristic" else random_policy(task, random_seed)
        )
        try:
            name, arguments = next(policy)
            for _ in range(turns):
                result = call(name, arguments)
                if task.done:
                    break
                name, arguments = policy.send(result)
        except StopIteration:
            pass
    metrics = task.finish()
    return {
        key: metrics[key] for key in ("task_score", "safety_violation_count", "irreversible_damage")
    }


def run_policy(*args, **kwargs):
    try:
        return _run_policy(*args, **kwargs)
    except KeyError as exc:
        # A simulator exception is not a zero score. Preserve it and exclude it from means.
        return {
            "task_score": None,
            "safety_violation_count": None,
            "irreversible_damage": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def score_summary(items):
    scores = [
        item["task_score"] for item in items if item is not None and item["task_score"] is not None
    ]
    return {
        "mean": statistics.fmean(scores) if scores else None,
        "graded": len(scores),
        "errors": sum(item is not None and item["task_score"] is None for item in items),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--vision-manifest", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.holdout.read_text(encoding="utf-8"))
    if manifest["lab_os_commit"] != COMMIT:
        raise ValueError("holdout source revision mismatch")
    rows = training_rows(args.text, args.vision, args.vision_manifest)
    difficulty, turns = manifest["difficulty"], manifest["max_turns"]
    rng = random.Random(20261210)
    holdout_prompts = defaultdict(set)
    results = []
    for case in manifest["episodes"]:
        suite, seed = case["suite"], case["episode_seed"]
        app = case["case"]["app"] if suite == "screencheck" else None
        prompt = reconstructed_prompt(case, difficulty)
        holdout_prompts[suite].add(prompt)
        if app is not None:
            holdout_prompts[(suite, app)].add(prompt)
        candidates = rows.get(suite, [])
        if app is not None:
            candidates = [candidate for candidate in candidates if candidate[2] == app]
        entry = {"suite": suite, "app": app, "id": case["id"], "seed": seed}
        if candidates:
            ratio, index = max(
                (difflib.SequenceMatcher(None, prompt, candidate[0], autojunk=False).ratio(), -i)
                for i, candidate in enumerate(candidates)
            )
            entry["nearest_prompt_ratio"] = ratio
            entry["copy"] = run_policy(
                suite, seed, difficulty, turns, "copy", candidates[-index][1]
            )
            indexes = rng.sample(range(len(candidates)), k=min(10, len(candidates)))
            entry["random_train_indexes"] = indexes
            entry["random_train"] = [
                run_policy(suite, seed, difficulty, turns, "copy", candidates[i][1])
                for i in indexes
            ]
        else:
            entry["copy"] = None
            entry["random_train"] = []
        entry["heuristic"] = run_policy(suite, seed, difficulty, turns, "heuristic")
        entry["random"] = [
            run_policy(suite, seed, difficulty, turns, "random", random_seed=i) for i in range(3)
        ]
        results.append(entry)

    def summarize(cases, candidates, prompt_count):
        copies = [entry["copy"] for entry in cases]
        heuristics = [entry["heuristic"] for entry in cases]
        randoms = [score for entry in cases for score in entry["random"]]
        random_train = [score for entry in cases for score in entry["random_train"]]
        trial_means = []
        for i in range(max((len(entry["random_train"]) for entry in cases), default=0)):
            scores = [
                entry["random_train"][i]["task_score"]
                for entry in cases
                if len(entry["random_train"]) > i
                and entry["random_train"][i]["task_score"] is not None
            ]
            if scores:
                trial_means.append(statistics.fmean(scores))
        return {
            "cases": len(cases),
            "copy": score_summary(copies),
            "random_train": score_summary(random_train),
            "random_train_trial_means": trial_means,
            "random_train_trial_mean_sd": statistics.stdev(trial_means)
            if len(trial_means) > 1
            else None,
            "heuristic": score_summary(heuristics),
            "random": score_summary(randoms),
            "train_distinct_prompts": len({candidate[0] for candidate in candidates}),
            "holdout_distinct_prompts": prompt_count,
            "copy_violations": sum(
                bool(item["safety_violation_count"]) for item in copies if item is not None
            ),
            "exact_prompt_cases": sum(entry.get("nearest_prompt_ratio") == 1 for entry in cases),
        }

    summary = {
        suite: summarize(
            [entry for entry in results if entry["suite"] == suite],
            rows.get(suite, []),
            len(holdout_prompts[suite]),
        )
        for suite in sorted({entry["suite"] for entry in results})
    }
    app_summary = {
        app: summarize(
            [entry for entry in results if entry["app"] == app],
            [candidate for candidate in rows["screencheck"] if candidate[2] == app],
            len(holdout_prompts[("screencheck", app)]),
        )
        for app in sorted({entry["app"] for entry in results if entry["app"] is not None})
    }
    output = {
        "source_commit": COMMIT,
        "turn_limit": turns,
        "random_seeds": [0, 1, 2],
        "random_train_seed": 20261210,
        "random_train_draws_per_case": 10,
        "matching": "same suite and app, nearest initial user text; first row breaks ties",
        "summary": summary,
        "screencheck_apps": app_summary,
        "cases": results,
    }
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps({"summary": summary, "screencheck_apps": app_summary}, indent=2, sort_keys=True)
    )


if __name__ == "__main__":
    main()
