"""Run the existing overlap metrics on frozen SFT projections. Emit aggregate counts only."""

from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from gen_scale import COMMIT, RESERVED, SUITES, sha
from lab_os import halo_env
from lab_os.halo_env import TASK_PROMPTS, LabTask
from lab_os.screencheck.env import TRAIN_APPS, ScreenCheckEnv

from research.overlap import check_overlap as overlap
from research.overlap.check_overlap import _entry, load_eval, state_features


def load_projection(path, spec, vision):
    if sha(path) != spec["sha256"] or path.stat().st_size != spec["bytes"]:
        raise ValueError(f"projection bytes differ from frozen card: {path.name}")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            suite, seed = row["suite"], row["seed"]
            if not 5_000_000 <= seed < 10_000_000:
                raise ValueError("projection escaped the training namespace")
            if vision:
                if (
                    suite != "screencheck"
                    or row["app"] not in TRAIN_APPS
                    or row["fault"] == "hidden_modal"
                ):
                    raise ValueError("projection contains an audit-excluded GUI cell")
                env = ScreenCheckEnv()
                briefing = env.reset(
                    seed, "standard", app=row["app"], fault=row["fault"], split="train"
                )
                if briefing["goal"] != row["goal"]:
                    raise ValueError("projected goal differs from simulator")
                goal = row["goal"]
                images = [int(phash, 16) for phash in row["phashes"]]
                task = SimpleNamespace(domain=suite, env=env, briefing=briefing)
            else:
                if suite not in SUITES or any(
                    f["fault_type"] == RESERVED[suite] for f in row["faults"]
                ):
                    raise ValueError("projection contains an audit-excluded physics cell")
                task = LabTask(suite, seed, row["difficulty"], split="train", faults=row["faults"])
                goal, images = TASK_PROMPTS[suite], []
            state, bins = state_features(task)
            yield (
                row["row_sha256"],
                _entry(f"{suite}-{seed}", suite, seed, row["prompt"], goal, state, bins, images),
            )


@lru_cache(maxsize=32768)
def bounded_similarity(left, right):
    """Fast return values for the existing >= 0.90 predicate, not exact ratios."""
    if left == right:
        return 1.0
    matcher = difflib.SequenceMatcher(None, left, right, autojunk=False)
    if matcher.real_quick_ratio() < 0.90 or matcher.quick_ratio() < 0.90:
        return 0.0
    # Same disjoint longest-match recursion as get_matching_blocks. Once a
    # partial match count clears the threshold, remaining blocks cannot undo it.
    length = len(left) + len(right)
    matches = 0
    queue = [(0, len(left), 0, len(right))]
    while queue:
        alo, ahi, blo, bhi = queue.pop()
        a, b, size = matcher.find_longest_match(alo, ahi, blo, bhi)
        if size:
            matches += size
            if 2.0 * matches / length >= 0.90:
                return 1.0
            if alo < a and blo < b:
                queue.append((alo, a, blo, b))
            if a + size < ahi and b + size < bhi:
                queue.append((a + size, ahi, b + size, bhi))
    return 0.0


def compare_chunk(name, bank, training, evaluation):
    overlap.similarity = bounded_similarity
    summary = overlap.compare(training, evaluation)
    del summary["closest"]
    return name, bank, summary


NONADDITIVE = {
    "evaluation_rows",
    "state_evaluation_rows",
    "initial_bin_evaluation_rows",
}


def audit(directory, card_hash, holdouts, out):
    source = Path(halo_env.__file__).resolve().parents[2]
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != COMMIT:
        raise ValueError("simulator does not match the pinned commit")
    card_path = directory / "data-card.json"
    if sha(card_path) != card_hash:
        raise ValueError("data card differs from the frozen hash")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    if card["source_commit"] != COMMIT:
        raise ValueError("generation used a different simulator revision")
    rows, seeds, hashes, counts = {}, set(), set(), Counter()
    for bank in ("text", "vision"):
        name = f"{bank}.projection.jsonl"
        rows[bank] = []
        for digest, row in load_projection(directory / name, card["files"][name], bank == "vision"):
            if (
                not re.fullmatch(r"[a-f0-9]{64}", digest)
                or digest in hashes
                or row["seed"] in seeds
            ):
                raise ValueError("projection contains an invalid or duplicate identity")
            hashes.add(digest)
            seeds.add(row["seed"])
            counts[row["suite"]] += 1
            rows[bank].append(row)
    if dict(counts) != card["audited_candidate_rows"]:
        raise ValueError("projection counts differ from frozen card")
    result = {
        "data_card_sha256": card_hash,
        "simulator_commit": COMMIT,
        "generation_files": {
            name: info for name, info in card["files"].items() if not name.startswith("quarantine_")
        },
        "projection_scope": "exact first user text, simulator reset state, and training frame pHashes; no byte-level replay of uncollected Blob transcripts",
        "dataset_scope": "physics and ScreenCheck only; quarantined Manual2Driver excluded",
        "overlap": {},
    }
    jobs = []
    for path in holdouts:
        held = json.loads(path.read_text(encoding="utf-8"))
        if held["lab_os_commit"] != COMMIT:
            raise ValueError("holdout simulator pin differs")
        evaluation = load_eval(held["episodes"], held["difficulty"])
        result["overlap"][path.stem] = {"sha256": sha(path), "counts": {}}
        jobs.append((path.stem, "vision", rows["vision"], evaluation))
        # Only partition text: the frame metric needs the whole image bank to
        # find its true nearest neighbor. Counts for disjoint text chunks sum.
        for start in range(0, len(rows["text"]), 256):
            jobs.append((path.stem, "text", rows["text"][start : start + 256], evaluation))
    status = True
    with ProcessPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(compare_chunk, *job) for job in jobs]
        for task in tasks:
            name, bank, summary = task.result()
            status &= all(
                summary[key] == 0
                for key in ("seed_intersection", "id_intersection", "identity_pairs")
            )
            counts = result["overlap"][name]["counts"].setdefault(bank, {})
            for key, value in summary.items():
                if key in NONADDITIVE:
                    if counts.setdefault(key, value) != value:
                        raise ValueError("evaluation denominator changed across chunks")
                else:
                    counts[key] = counts.get(key, 0) + value
    result["pass_identity_only"] = status
    result["quota_met"] = all(
        cell["decisions"].get("accepted", 0) == cell["quota"]
        for cell in card["cells"]
        if cell["suite"] != "manual2driver"
    )
    with out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return status and result["quota_met"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--card-sha256", required=True)
    parser.add_argument("--holdout", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not audit(args.data_dir, args.card_sha256, args.holdout, args.out):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
