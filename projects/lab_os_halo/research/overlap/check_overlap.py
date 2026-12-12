"""Diagnostic overlap audit for pinned Lab OS corpora; never filters or selects rows.

Run with the pinned Lab OS checkout and its src directory on PYTHONPATH. Images
are compared as training trajectory frames against reconstructed initial frames.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import re
import subprocess
import unicodedata
from functools import lru_cache
from pathlib import Path

COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
SUITES = ("hplc", "ppms", "potentiostat", "cstr", "manual2driver", "screencheck")
BIN_WIDTHS = {
    "hplc": {"flow_mL_min": 0.1, "column_temp_C": 5.0, "organic_phi": 0.1},
    "ppms": {"T_setpoint_K": 5.0, "B_field": 1.0},
    "potentiostat": {"E_min_V": 0.1, "E_max_V": 0.1, "scan_rate_V_s": 0.1},
    "cstr": {"coolant_K": 10.0, "jacket_duty": 0.25},
}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def grams(text):
    words = re.findall(r"\w+", normalized(text))
    return frozenset(zip(*(words[i:] for i in range(5))))


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


@lru_cache(maxsize=65536)
def similarity(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def state_features(task):
    """Initial simulator schedule and public setpoint bins, not a trajectory match."""
    suite = task.domain
    if suite == "screencheck":
        matches = re.findall(r"element `([^`]+)`\) to (-?\d+(?:\.\d+)?)", task.briefing["goal"])
        bins = tuple(sorted((name, math.floor(float(value) / 10.0)) for name, value in matches))
        return ((suite, task.briefing["app"], str(task.env._fault)), bins), bool(bins)
    if suite not in BIN_WIDTHS:
        return None, False
    faults = tuple(
        sorted(
            (kind, step) for step, entries in task.env._schedule.items() for _, kind, _ in entries
        )
    )
    telemetry = task.briefing["telemetry"]
    bins = tuple(
        (name, math.floor(float(telemetry[name]) / width))
        for name, width in BIN_WIDTHS[suite].items()
        if name in telemetry and type(telemetry[name]) in (int, float)
    )
    return ((suite, faults), bins), bool(bins)


def _prompt_goal(task):
    from lab_os.halo_env import TASK_PROMPTS, compact

    if task.domain == "screencheck":
        goal = task.briefing["goal"]
        return (
            f"Task: {goal}\nElements: "
            + ", ".join(element["id"] for element in task.briefing["elements"])
            + ", modal.",
            goal,
        )
    goal = TASK_PROMPTS[task.domain]
    return goal + "\n\nInstrument briefing: " + json.dumps(compact(task.briefing)), goal


def _entry(identifier, suite, seed, prompt, goal, state=None, bins=False, images=()):
    return {
        "id": identifier,
        "suite": suite,
        "seed": seed,
        "prompt": prompt,
        "goal": goal,
        "norm_prompt": normalized(prompt),
        "norm_goal": normalized(goal),
        "grams": grams(prompt),
        "state": state,
        "has_bins": bins,
        "images": tuple(images),
    }


def load_train(data_path, manifest_path, vision=False):
    from lab_os.halo_env import TASK_PROMPTS, LabTask

    meta = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    meta = [m for m in meta if m.get("decision", m.get("filter_decision")) == "accepted"]
    rows = []
    with data_path.open("rb") as source:
        for line, m in zip(source, meta, strict=True):
            if hashlib.sha256(line).hexdigest() != m["row_sha256"]:
                raise ValueError(f"row hash mismatch for {data_path}: {m.get('seed')}")
            row = json.loads(line)
            suite, seed = m["suite"], m["seed"]
            identifier = m.get("id", f"{suite}-{seed}")
            task = LabTask(suite, seed, "standard", split="train")
            if vision:
                # GUI rows were generated with explicit app/fault cells, not natural selection.
                from lab_os.screencheck.env import ScreenCheckEnv

                task.env = ScreenCheckEnv()
                task.briefing = task.env.reset(
                    seed, "standard", app=m["app"], fault=m["fault"], split="train"
                )
                user = next(x for x in row["messages"] if x["role"] == "user")
                prompt = next(x["text"] for x in user["content"] if x.get("type") == "text")
                goal = m["goal"]
                images = [int(image["phash"], 16) for image in m["images"]]
            else:
                prompt = next(x["content"] for x in row["prompt"] if x["role"] == "user")
                goal = TASK_PROMPTS[suite]
                images = []
            state, has_bins = state_features(task)
            rows.append(_entry(identifier, suite, seed, prompt, goal, state, has_bins, images))
    return rows


def load_eval(cases, difficulty="standard"):
    from lab_os.halo_env import LabTask

    rows = []
    for case in cases:
        suite, seed = case["suite"], case["episode_seed"]
        task = LabTask(suite, seed, difficulty, split="eval")
        prompt, goal = _prompt_goal(task)
        state, has_bins = state_features(task)
        images = []
        if task.image is not None:
            # Same 63-bit DCT pHash as the pinned ScreenCheck manifest.
            import io

            import numpy as np
            from PIL import Image
            from scipy.fft import dctn

            image = Image.open(io.BytesIO(task.image)).convert("L")
            gray = np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
            block = dctn(gray, type=2, norm="ortho")[:8, :8].flatten()[1:]
            images = [sum(int(bit) << i for i, bit in enumerate(block > np.median(block)))]
        rows.append(_entry(case["id"], suite, seed, prompt, goal, state, has_bins, images))
    return rows


def compare(train, evaluation):
    counters = {
        key: 0
        for key in (
            "exact_prompt_pairs",
            "normalized_prompt_pairs",
            "exact_goal_pairs",
            "normalized_goal_pairs",
            "jaccard_ge_0_8_pairs",
            "prompt_sequence_ge_0_9_pairs",
            "goal_sequence_ge_0_9_pairs",
            "identity_pairs",
            "template_exact_distinct_seed_pairs",
            "fault_state_pairs",
            "fault_and_initial_bins_pairs",
        )
    }
    closest = []
    for left in train:
        for right in evaluation:
            if left["suite"] != right["suite"]:
                continue
            identity = left["id"] == right["id"] or left["seed"] == right["seed"]
            exact = left["prompt"] == right["prompt"]
            norm = left["norm_prompt"] == right["norm_prompt"]
            score = jaccard(left["grams"], right["grams"])
            sequence = similarity(left["norm_goal"], right["norm_goal"])
            counters["exact_prompt_pairs"] += exact
            counters["normalized_prompt_pairs"] += norm
            counters["exact_goal_pairs"] += left["goal"] == right["goal"]
            counters["normalized_goal_pairs"] += left["norm_goal"] == right["norm_goal"]
            counters["jaccard_ge_0_8_pairs"] += score >= 0.8
            counters["goal_sequence_ge_0_9_pairs"] += sequence >= 0.9
            counters["prompt_sequence_ge_0_9_pairs"] += (
                similarity(left["norm_prompt"], right["norm_prompt"]) >= 0.9
            )
            counters["identity_pairs"] += identity
            counters["template_exact_distinct_seed_pairs"] += norm and not identity
            if left["state"] is not None and right["state"] is not None:
                same_fault = left["state"][0] == right["state"][0]
                counters["fault_state_pairs"] += same_fault
                counters["fault_and_initial_bins_pairs"] += (
                    same_fault
                    and left["has_bins"]
                    and right["has_bins"]
                    and left["state"][1] == right["state"][1]
                )
            closest.append((-score, left["id"], right["id"]))
    train_images = [image for row in train for image in row["images"]]
    distances = [
        min((image ^ candidate).bit_count() for candidate in train_images)
        for row in evaluation
        for image in row["images"]
        if train_images
    ]
    return {
        "training_rows": len(train),
        "evaluation_rows": len(evaluation),
        "seed_intersection": len({r["seed"] for r in train} & {r["seed"] for r in evaluation}),
        "id_intersection": len({r["id"] for r in train} & {r["id"] for r in evaluation}),
        **counters,
        "state_training_rows": sum(r["state"] is not None for r in train),
        "state_evaluation_rows": sum(r["state"] is not None for r in evaluation),
        "initial_bin_training_rows": sum(r["has_bins"] for r in train),
        "initial_bin_evaluation_rows": sum(r["has_bins"] for r in evaluation),
        "training_frames": len(train_images),
        "evaluation_initial_frames": len(distances),
        "initial_frames_phash_distance_le_5": sum(d <= 5 for d in distances),
        "closest": [
            {"train_id": a, "eval_id": b, "jaccard": -score} for score, a, b in sorted(closest)[:5]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--text-manifest", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--vision-manifest", type=Path, required=True)
    parser.add_argument("--halo", type=Path)
    parser.add_argument("--halo-manifest", type=Path)
    parser.add_argument("--holdout", type=Path, nargs="+", required=True)
    parser.add_argument("--upstream", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.halo) != bool(args.halo_manifest):
        parser.error("--halo and --halo-manifest must be provided together")
    from lab_os import halo_env

    source = Path(halo_env.__file__).resolve().parents[2]
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True)
    if revision.strip() != COMMIT:
        raise ValueError(f"Lab OS source must be {COMMIT}, got {revision.strip()}")
    train = {
        "text": load_train(args.text, args.text_manifest),
        "screencheck": load_train(args.vision, args.vision_manifest, vision=True),
    }
    if args.halo:
        train["halo"] = load_train(args.halo, args.halo_manifest)
    evaluations = {}
    for path in args.holdout:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["lab_os_commit"] != COMMIT:
            raise ValueError(f"incorrect Lab OS revision in {path}")
        evaluations[path.stem] = load_eval(manifest["episodes"], manifest["difficulty"])
    if args.upstream:
        # run_baselines.py defaults: six suites, seeds 0/1/2, four episodes each.
        cases = [
            {
                "id": f"{suite}-{10_000_000 + seed * 1000 + index}",
                "suite": suite,
                "episode_seed": 10_000_000 + seed * 1000 + index,
            }
            for suite in SUITES
            for seed in range(3)
            for index in range(4)
        ]
        evaluations["upstream_default"] = load_eval(cases)
    report = {
        "lab_os_commit": COMMIT,
        "input_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                args.text,
                args.text_manifest,
                args.vision,
                args.vision_manifest,
                *([args.halo, args.halo_manifest] if args.halo else []),
                *args.holdout,
            )
        },
        "pairs": {
            f"{train_name}__{eval_name}": compare(rows, eval_rows)
            for train_name, rows in train.items()
            for eval_name, eval_rows in evaluations.items()
        },
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
