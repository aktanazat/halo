"""Freeze the pinned Lab OS holdout and audit its GUI reference trajectories on the Mac.

Run with the pinned Lab OS checkout and its src directory on PYTHONPATH.  See README.md.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import subprocess
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from lab_os import halo_env
from lab_os.drivers.env import EVAL_FAMILIES, TRAIN_FAMILIES
from lab_os.screencheck import dataset
from lab_os.screencheck.env import ScreenCheckEnv
from lab_os.screencheck.gui_renderer import APPS, FAULTS
from PIL import Image
from scipy.fft import dctn

COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
GRADE_VERSION = "upstream-v1"
DIFFICULTY = "standard"
PHYSICS = ("hplc", "ppms", "potentiostat", "cstr")
DIRECTORY = Path(__file__).resolve().parent


class SourceRevisionMismatch(RuntimeError):
    """The simulator import does not resolve to the pinned revision."""


def check_source():
    source = Path(halo_env.__file__).resolve().parents[2]
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != COMMIT:
        raise SourceRevisionMismatch(f"Lab OS checkout must be {COMMIT}, got {revision}")
    return source


def forbidden_seed(seed):
    """All documented train and development grids, as actual simulator seeds."""
    return (
        seed < 10_000_000
        or seed >= 20_000_000
        or 10_000_000 <= seed < 10_000_120
        or any(
            seed == 10_000_000 + group * 1000 + index for group in range(6) for index in range(4)
        )
    )


def check_disjoint(episodes):
    """Reject collisions with the documented training and development seed namespaces."""
    seen = set()
    for episode in episodes:
        seed = episode["episode_seed"]
        if type(seed) is not int or forbidden_seed(seed):
            raise ValueError(f"Forbidden episode seed: {seed}")
        if seed in seen:
            raise ValueError(f"Duplicate episode seed: {seed}")
        seen.add(seed)


def item(suite, seed, case):
    if forbidden_seed(seed):
        raise ValueError(f"Forbidden episode seed: {seed}")
    return {"id": f"{suite}-{seed}", "suite": suite, "episode_seed": seed, "case": case}


def normalized_goal(goal):
    """Normalize Unicode, case and whitespace without erasing meaningful punctuation."""
    return " ".join(unicodedata.normalize("NFKC", goal).casefold().split())


def replace_training_goals(episodes):
    train_goals = {
        normalized_goal(
            ScreenCheckEnv().reset(seed, DIFFICULTY, app=app, fault=fault, split="train")["goal"]
        )
        for seed, app, fault in dataset.plan("train", 600)
    }
    used = {episode["episode_seed"] for episode in episodes}
    for index, episode in enumerate(episodes):
        if episode["suite"] != "screencheck":
            continue
        env = ScreenCheckEnv()
        briefing = env.reset(episode["episode_seed"], DIFFICULTY, split="eval")
        if normalized_goal(briefing["goal"]) not in train_goals:
            continue
        for seed in range(episode["episode_seed"] + 1, 11_100_000):
            if seed in used or forbidden_seed(seed):
                continue
            candidate = ScreenCheckEnv()
            candidate_briefing = candidate.reset(seed, DIFFICULTY, split="eval")
            if {"app": candidate_briefing["app"], "fault": candidate._fault} == episode[
                "case"
            ] and normalized_goal(candidate_briefing["goal"]) not in train_goals:
                episodes[index] = item("screencheck", seed, episode["case"])
                used.add(seed)
                break
        else:
            raise RuntimeError(f"No fresh replacement for {episode['id']}")


def build_manifest():
    check_source()
    if not EVAL_FAMILIES or set(EVAL_FAMILIES) & set(TRAIN_FAMILIES):
        raise RuntimeError("Manual2Driver train/eval family sets overlap or eval is empty")
    episodes = []
    seed = 11_000_000
    for suite in (*PHYSICS, "manual2driver"):
        for _ in range(4):
            case = (
                {"family": EVAL_FAMILIES[0]}
                if suite == "manual2driver" and len(EVAL_FAMILIES) == 1
                else {}
            )
            episodes.append(item(suite, seed, case))
            seed += 1
    # ScreenCheckEnv.reset performs the same unforced app and fault selection as LabTask.
    # Inspect only the resulting app/fault, never force either in evaluation.
    cells = Counter()
    start = 11_001_000
    for seed in range(start, start + 99_000):
        if forbidden_seed(seed):
            continue
        env = ScreenCheckEnv()
        briefing = env.reset(seed, DIFFICULTY, split="eval")
        key = (briefing["app"], env._fault)
        if cells[key] < 3:
            episodes.append(item("screencheck", seed, {"app": key[0], "fault": key[1]}))
            cells[key] += 1
        if len(cells) == len(APPS) * (len(FAULTS) + 1) and all(
            count == 3 for count in cells.values()
        ):
            break
    else:
        raise RuntimeError("Could not fill all GUI app/fault cells")
    replace_training_goals(episodes)
    check_disjoint(episodes)
    return {
        "lab_os_commit": COMMIT,
        "grade_version": GRADE_VERSION,
        "difficulty": DIFFICULTY,
        "max_turns": 60,
        "sampling": {"temperature": 0, "top_p": None, "max_tokens": 4096},
        "episodes": episodes,
    }


def canonical_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def write_manifest(manifest):
    path = DIRECTORY / "final_holdout.json"
    data = canonical_bytes(manifest)
    path.write_bytes(data)
    (DIRECTORY / "final_holdout.sha256").write_text(
        f"{hashlib.sha256(data).hexdigest()}  final_holdout.json\n", encoding="ascii", newline="\n"
    )
    print(f"Wrote {path} and final_holdout.sha256 ({len(manifest['episodes'])} episodes)")


def image_bytes(uri):
    prefix = "data:image/png;base64,"
    if not isinstance(uri, str) or not uri.startswith(prefix):
        raise ValueError("Expected embedded PNG data URI")
    return base64.b64decode(uri[len(prefix) :], validate=True)


def hashes(png):
    with Image.open(io.BytesIO(png)) as image:
        rgb = image.convert("RGB")
        pixel = hashlib.sha256(
            f"{rgb.width}x{rgb.height}:RGB:".encode() + rgb.tobytes()
        ).hexdigest()
        gray = np.asarray(
            rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64
        )
    coeff = dctn(gray, type=2, norm="ortho")[:8, :8].ravel()[1:]
    bits = coeff > np.median(coeff)
    phash = sum(int(bit) << i for i, bit in enumerate(bits))
    return hashlib.sha256(png).hexdigest(), pixel, phash


def sft_images(row):
    for message in row["messages"]:
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "image":
                    yield image_bytes(part["image"])


def load_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(manifest_path, sft_path, smpo_path, out):
    check_source()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["lab_os_commit"] != COMMIT:
        raise ValueError("Manifest source revision mismatch")
    episodes = manifest["episodes"]
    if len({ep["id"] for ep in episodes}) != len(episodes):
        raise ValueError("Duplicate manifest IDs")
    check_disjoint(episodes)
    sft = load_rows(sft_path)
    smpo = load_rows(smpo_path)
    if len(sft) != 600 or len(smpo) != 2700:
        raise ValueError(
            f"Expected 600 SFT and 2700 SMPO training rows, got {len(sft)}, {len(smpo)}"
        )

    # GUI rows contain no seed or episode ID. Verify every row against the exact upstream
    # recipe before attributing the plan's IDs and seeds to the supplied serialized rows.
    plan = dataset.plan("train", 600)
    train_images = []
    train_goals = []
    smpo_index = 0
    for index, (seed, app, fault) in enumerate(plan):
        briefing, steps, _ = dataset.episode(seed, "train", app, fault, DIFFICULTY)
        if sft[index] != dataset.sft_row(briefing, steps):
            raise ValueError(f"SFT row {index} differs from pinned recipe")
        expected = dataset.smpo_rows(briefing, steps)
        if smpo[smpo_index : smpo_index + len(expected)] != expected:
            raise ValueError(f"SMPO rows at {smpo_index} differ from pinned recipe")
        train_goals.append((index, briefing["goal"]))
        for frame in sft_images(sft[index]):
            train_images.append(("sft", index, *hashes(frame)))
        for row_index in range(smpo_index, smpo_index + len(expected)):
            for uri in smpo[row_index]["images"]:
                train_images.append(("smpo", row_index, *hashes(image_bytes(uri))))
        smpo_index += len(expected)
    if smpo_index != len(smpo):
        raise ValueError("Unattributed SMPO rows")

    by_png, by_pixel = {}, {}
    for kind, index, png, pixel, phash in train_images:
        by_png.setdefault(png, []).append([kind, index])
        by_pixel.setdefault(pixel, []).append([kind, index])
    unique_hashes = {}
    for kind, index, _, _, phash in train_images:
        unique_hashes.setdefault(phash, [kind, index])
    distances = Counter()
    reference = []
    goal_results = []
    case_ids = []
    gui_episodes = [ep for ep in episodes if ep["suite"] == "screencheck"]
    for ep in gui_episodes:
        seed = ep["episode_seed"]
        briefing, steps, env = dataset.episode(seed, "eval", None, "auto", DIFFICULTY)
        if {"app": briefing["app"], "fault": env._fault} != ep["case"]:
            raise ValueError(f"Auto-selected GUI case mismatch: {ep['id']}")
        case_ids.append((briefing["app"], env._fault))
        goal = briefing["goal"]
        nearest_goal = max(train_goals, key=lambda x: SequenceMatcher(None, goal, x[1]).ratio())
        goal_results.append(
            {
                "episode_id": ep["id"],
                "exact_train_rows": [i for i, g in train_goals if g == goal],
                "normalized_train_rows": [
                    i for i, g in train_goals if normalized_goal(g) == normalized_goal(goal)
                ],
                "nearest_train_sft_row": nearest_goal[0],
                "nearest_ratio": SequenceMatcher(None, goal, nearest_goal[1]).ratio(),
            }
        )
        # Every reference action frame and final frame, not only the initial screenshot.
        for frame_index, frame in enumerate(
            [step["frame"].png for step in steps] + [env.frame.png]
        ):
            png, pixel, phash = hashes(frame)
            nearest_hash = min(unique_hashes, key=lambda h: (phash ^ h).bit_count())
            distance = (phash ^ nearest_hash).bit_count()
            distances[distance] += 1
            reference.append(
                {
                    "episode_id": ep["id"],
                    "frame_index": frame_index,
                    "png_sha256": png,
                    "pixel_sha256": pixel,
                    "exact_png_train_rows": by_png.get(png, []),
                    "exact_pixel_train_rows": by_pixel.get(pixel, []),
                    "nearest_phash_distance": distance,
                    "nearest_train_row": unique_hashes[nearest_hash],
                }
            )
    expected_cells = {(app, fault) for app in APPS for fault in (None, *FAULTS)}
    cells = Counter(case_ids)
    if set(cells) != expected_cells or any(count != 3 for count in cells.values()):
        raise ValueError("Holdout GUI is not 3 per app/fault cell")
    train_seeds = {seed for seed, _, _ in plan} | set(range(4000))
    train_ids = {row["id"] for row in halo_env.task_rows("train", 4000)}
    train_ids.update(f"screencheck-{seed}" for seed, _, _ in plan)
    report = {
        "manifest_sha256": file_sha256(manifest_path),
        "inputs": {
            "sft_path": str(sft_path),
            "sft_sha256": file_sha256(sft_path),
            "smpo_path": str(smpo_path),
            "smpo_sha256": file_sha256(smpo_path),
        },
        "verified_sft_rows": len(sft),
        "verified_smpo_rows": smpo_index,
        "train_frame_occurrences": len(train_images),
        "reference_frame_occurrences": len(reference),
        "exact_id_matches": [ep["id"] for ep in episodes if ep["id"] in train_ids],
        "exact_train_seed_matches": [
            ep["id"] for ep in episodes if ep["episode_seed"] in train_seeds
        ],
        "exact_png_reference_occurrences": sum(bool(r["exact_png_train_rows"]) for r in reference),
        "exact_pixel_reference_occurrences": sum(
            bool(r["exact_pixel_train_rows"]) for r in reference
        ),
        "phash_distance_histogram": dict(sorted(distances.items())),
        "phash_distance_at_most_5_occurrences": sum(v for k, v in distances.items() if k <= 5),
        "goal_matches": goal_results,
        "reference_frames": reference,
        "limitations": [
            "Recipe-regenerated or supplied data only; not proof of actual trainer input.",
            "GUI rows have no intrinsic IDs: attribution requires exact recipe reserialization.",
            "pHash and goal similarity are candidate detectors, not semantic duplication judgments.",
            "Reference trajectories do not cover all possible model actions or screens.",
            "Family and simulator templates can recur despite distinct seeds.",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(canonical_bytes(report))
    print(f"Wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build")
    audit_parser = commands.add_parser("audit")
    audit_parser.add_argument("--manifest", type=Path, default=DIRECTORY / "final_holdout.json")
    audit_parser.add_argument("--sft", type=Path, required=True)
    audit_parser.add_argument("--smpo", type=Path, required=True)
    audit_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        write_manifest(build_manifest())
    else:
        audit(args.manifest, args.sft, args.smpo, args.out)


if __name__ == "__main__":
    main()
