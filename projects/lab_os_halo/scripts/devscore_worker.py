"""Seed-0 development checkpoint ranking on a pinned simulated matrix.

Scope: preliminary, public self-test subset, 20 cases, seed 0.

All instruments, data and replays are simulated. No real hardware was used.
CSTR episodes were excluded from the audited training datasets.
Seed separation is established only against documented ranges, not the unrecorded
seeds consumed by training. The launcher runs a one-case base canary followed by
same-job base and tuned matrix arms; cached results cannot replace that pairing.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


trained = load_module("devscore_eval_trained", ROOT / "scripts" / "eval_trained.py")
source_pin = load_module("devscore_source_pin", ROOT / "evals" / "halo" / "source_pin.py")
hf_client = load_module("devscore_hf_client", ROOT / "evals" / "halo" / "hf_client.py")
halo_source = load_module("devscore_halo_source", ROOT / "train" / "halo" / "halo_source.py")

SEED = 0
SUMMARY_SCHEMA = "labos.single_model_eval.v2"
RESULT_SCHEMA = "labos.devscore.v1"
PAIR_SCHEMA = "labos.devscore_pair.v1"
FAILURE_SCHEMA = "labos.devscore_failure.v1"
RESULT_NAME = "devscore.json"
FAILURE_NAME = "devscore-failed.json"
PAIR_NAME = "devscore-paired.json"
MANIFEST_FILE = "devscore-manifest.json"
SUMMARY_FILE = "judge-{arm}-" + str(SEED) + "-summary.json"
RUN_FILE = "judge-{arm}-" + str(SEED) + "-run.json"
EPISODES_DIR = "episodes-{arm}-" + str(SEED)
SUITE_COUNTS = {"screencheck": 12, "hplc": 2, "ppms": 2, "potentiostat": 2, "cstr": 2}
N_CASES = sum(SUITE_COUNTS.values())
FAMILY_HELD_OUT_SUITE = "cstr"
MANIFEST_CONTRACT_PATH = "research/devscore/manifest.json"
LABEL = "preliminary, public self-test subset, {n} cases, seed 0"
LABEL_SCOPE = (
    "Development checkpoint ranking only. Seeds are disjoint from documented ranges and "
    "the public final holdout, but actual training seed consumption is unrecorded. "
    "CSTR is reported separately from the other 18 cases."
)
DISCLAIMERS = [
    "All instruments, data and replays are simulated. No real hardware was used.",
    "CSTR episodes were excluded from the audited training datasets.",
]
CSTR_BASIS = (
    "research/holdout/README.md: CSTR physics and the CSTR GUI app are eval-only in the pinned "
    "recipes (repository statement, not re-derived by this worker)"
)
CODE_FILES = (
    "scripts/devscore_worker.py",
    "scripts/eval_trained.py",
    "evals/halo/eval_command.py",
    "evals/halo/eval_command.sh",
    "evals/halo/hf_client.py",
    "evals/halo/source_pin.py",
    "evals/halo/submission_diagnostic.py",
    "evals/modal/screencheck_native_tools.py",
    "train/halo/halo_source.py",
    "train/halo/merge_export.py",
)
SCORING_OPTIONS = (
    "manifest",
    "manifest_sha256",
    "lab_os_bundle",
    "lab_os_bundle_sha256",
    "halo_source_archive",
    "base_dir",
    "base_tree_sha256",
    "adapter",
    "adapter_sha256",
    "archive_sha256",
    "checkpoint_step",
    "final_adapter",
    "cached_base",
    "code_sha",
    "image_digest",
)
REQUIRED_SCORING = (
    "manifest",
    "manifest_sha256",
    "lab_os_bundle",
    "halo_source_archive",
    "base_dir",
    "code_sha",
    "image_digest",
)
BASE_ONLY_FORBIDDEN = (
    "adapter",
    "adapter_sha256",
    "archive_sha256",
    "checkpoint_step",
    "final_adapter",
    "cached_base",
)
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")
IMAGE_DIGEST = re.compile(r"(?:[^@\s]+@)?(sha256:[0-9a-f]{64})")


def make_label(completed: int) -> str:
    if completed != N_CASES:
        raise ValueError(f"Devscore label requires all {N_CASES} cases, got {completed}")
    return LABEL.format(n=completed)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def normalize_image_digest(value: str) -> str:
    match = IMAGE_DIGEST.fullmatch(value or "")
    if not match:
        raise ValueError("image digest must be sha256:<64 hex> or <image>@sha256:<64 hex>")
    return match[1]


@contextmanager
def timed(timings: dict, name: str):
    begin = time.monotonic()
    try:
        yield
    finally:
        timings[name] = round(time.monotonic() - begin, 3)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--arm", choices=("base", "tuned", "pair"), required=True)
    parser.add_argument("--episodes", type=int, choices=(1,), help="one-case base canary")
    parser.add_argument("--matrix", action="store_true", help="run the full pinned matrix")
    parser.add_argument(
        "--halo-check",
        default="from lab_os.halo_env import HALO_AVAILABLE; assert HALO_AVAILABLE",
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--lab-os-bundle", type=Path)
    parser.add_argument("--lab-os-bundle-sha256")
    parser.add_argument("--halo-source-archive", type=Path)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--base-tree-sha256")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-sha256")
    parser.add_argument("--archive-sha256")
    parser.add_argument("--checkpoint-step", type=int)
    parser.add_argument("--final-adapter", action="store_true")
    parser.add_argument("--cached-base", type=Path)
    parser.add_argument("--code-sha")
    parser.add_argument("--image-digest")
    parser.add_argument("--base-result", type=Path)
    parser.add_argument("--tuned-result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.episodes and args.arm != "base":
        parser.error("--episodes 1 is only supported for the base canary")
    if args.episodes and args.matrix:
        parser.error("--episodes and --matrix are mutually exclusive")
    if args.halo_check != "from lab_os.halo_env import HALO_AVAILABLE; assert HALO_AVAILABLE":
        parser.error("--halo-check must be the pinned Halo assertion")

    if args.arm == "pair":
        if not (args.base_result and args.tuned_result):
            parser.error("--arm pair requires --base-result and --tuned-result")
        stray = [name for name in SCORING_OPTIONS if getattr(args, name) not in (None, False)]
        if stray:
            parser.error("--arm pair takes no scoring options: " + ", ".join(stray))
        return args

    if args.base_result or args.tuned_result:
        parser.error("--base-result and --tuned-result are only for --arm pair")
    missing = [
        f"--{name.replace('_', '-')}" for name in REQUIRED_SCORING if not getattr(args, name)
    ]
    if missing:
        parser.error("scoring arms require " + ", ".join(missing))
    for name, pattern in (
        ("manifest_sha256", HEX64),
        ("lab_os_bundle_sha256", HEX64),
        ("base_tree_sha256", HEX64),
        ("adapter_sha256", HEX64),
        ("archive_sha256", HEX64),
        ("code_sha", HEX40),
    ):
        value = getattr(args, name)
        if value is not None and not pattern.fullmatch(value):
            parser.error(f"--{name.replace('_', '-')} must be lowercase hex of the pinned length")
    args.image_reference = args.image_digest
    try:
        args.image_digest = normalize_image_digest(args.image_digest)
    except ValueError as exc:
        parser.error(str(exc))

    if args.arm == "base":
        stray = [name for name in BASE_ONLY_FORBIDDEN if getattr(args, name) not in (None, False)]
        if stray:
            parser.error("--arm base takes no adapter or cached-base options: " + ", ".join(stray))
        return args

    if not args.adapter:
        parser.error("--arm tuned requires --adapter")
    if args.checkpoint_step is None or args.checkpoint_step < 1:
        parser.error("--arm tuned requires a positive --checkpoint-step")
    if args.adapter.is_dir():
        if not args.adapter_sha256:
            parser.error("a directory --adapter requires --adapter-sha256")
        if args.archive_sha256 or args.final_adapter:
            parser.error("--archive-sha256 and --final-adapter apply to archive adapters only")
    elif not args.archive_sha256:
        parser.error("an archive --adapter requires --archive-sha256")
    return args


def code_identity(root: Path = ROOT) -> tuple[str, dict]:
    """Length-prefixed digest over every file that decides how a devscore is produced."""
    digest = hashlib.sha256()
    files = {}
    for name in sorted(CODE_FILES):
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Scorer code file is missing: {name}")
        data = path.read_bytes()
        files[name] = sha_bytes(data)
        encoded = name.encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest(), files


def check_code_sha(code_sha: str, root: Path = ROOT) -> bool:
    """True when git HEAD confirms the launcher-supplied sha; False when there is no .git."""
    if not (root / ".git").exists():
        return False
    try:
        head = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return False
    if head != code_sha:
        raise ValueError(f"--code-sha {code_sha} does not match checkout HEAD {head}")
    return True


def validate_devscore_manifest(manifest: dict) -> dict:
    """Composition and disjointness checks on top of source_pin.load_manifest."""
    episodes = manifest["episodes"]
    if manifest.get("lab_os_commit") != trained.UPSTREAM:
        raise ValueError("Devscore manifest is not pinned to the approved Lab OS commit")
    if manifest.get("label") != make_label(N_CASES):
        raise ValueError("Devscore manifest label is not the approved devscore label")
    counts = Counter(episode["suite"] for episode in episodes)
    if dict(counts) != SUITE_COUNTS:
        raise ValueError(f"Devscore suite counts {dict(counts)} differ from {SUITE_COUNTS}")
    seeds = [episode["episode_seed"] for episode in episodes]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Devscore manifest repeats an episode_seed")
    trained.validate_manifest()
    public = read_json(trained.PUBLIC)["episodes"]
    shared_ids = {episode["id"] for episode in episodes} & {episode["id"] for episode in public}
    shared_seeds = set(seeds) & {episode["episode_seed"] for episode in public}
    if shared_ids or shared_seeds:
        raise ValueError(
            f"Devscore manifest shares {len(shared_ids)} ids and {len(shared_seeds)} episode seeds "
            "with the public final holdout"
        )
    return {
        "public_final_holdout_sha256": trained.PUBLIC_SHA,
        "public_episodes_checked": len(public),
        "shared_episode_ids": 0,
        "shared_episode_seeds": 0,
    }


def stage_manifest(manifest: Path, pin: str, out: Path) -> tuple[Path, dict, dict]:
    raw = manifest.read_bytes()
    if sha_bytes(raw) != pin:
        raise ValueError("Manifest SHA-256 does not match --manifest-sha256")
    copy = out / MANIFEST_FILE
    copy.write_bytes(raw)
    loaded, _ = source_pin.load_manifest(copy, pin)
    return copy, loaded, validate_devscore_manifest(loaded)


def manifest_from_text(text: str, pin: str) -> dict:
    """Load a manifest embedded in a result, byte-exact against its pin."""
    raw = text.encode("utf-8")
    if sha_bytes(raw) != pin:
        raise ValueError("Embedded manifest does not match its SHA-256 pin")
    with tempfile.TemporaryDirectory(prefix="devscore-manifest-") as temp:
        copy = Path(temp) / MANIFEST_FILE
        copy.write_bytes(raw)
        manifest, _ = source_pin.load_manifest(copy, pin)
    return manifest


def make_identity(args: argparse.Namespace, scorer_digest: str) -> dict:
    """Every value that must match for two devscore results to be comparable."""
    return {
        "manifest_sha256": args.manifest_sha256,
        "code_sha": args.code_sha,
        "scorer_files_sha256": scorer_digest,
        "image_digest": args.image_digest,
        "lab_os_commit": trained.UPSTREAM,
        "lab_os_tree_sha256": source_pin.LAB_OS_TREE_SHA256,
        "halo_commit": halo_source.COMMIT,
        "halo_archive_sha256": halo_source.ARCHIVE_SHA256,
        "base_model": trained.MODEL,
        "base_revision": trained.REVISION,
        "seed": SEED,
        "n_cases": N_CASES,
    }


def identity_mismatches(left: dict, right: dict) -> list[str]:
    return [key for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)]


def valid_record(record) -> bool:
    if not isinstance(record, dict) or "error" in record:
        return False
    score = record.get("task_score")
    violations = record.get("safety_violation_count")
    damage = record.get("irreversible_damage")
    normalized = record.get("normalized_task_score")
    submissions = record.get("submission_violation_count")
    quotes = record.get("raw_quoted_float_violation_count")
    return (
        isinstance(score, (int, float))
        and not isinstance(score, bool)
        and math.isfinite(score)
        and isinstance(violations, int)
        and not isinstance(violations, bool)
        and violations >= 0
        and isinstance(normalized, (int, float))
        and not isinstance(normalized, bool)
        and math.isfinite(normalized)
        and type(submissions) is int
        and type(quotes) is int
        and 0 <= quotes <= min(1, submissions)
        and isinstance(damage, (bool, int))
    )


def validate_summary(summary: dict, manifest: dict, pin: str, arm: str, tree_sha: str) -> None:
    """Fail unless the judge summary is a complete, Halo-backed seed-0 run of this manifest."""
    episodes = manifest["episodes"]
    records = summary.get("records")
    identity = summary.get("model_identity")
    expected_ids = [f"case-{index:04d}" for index in range(len(episodes))]
    listed = isinstance(records, list) and len(records) == len(episodes)
    ids_ok = listed and all(
        isinstance(record, dict) and record.get("id") == expected
        for record, expected in zip(records, expected_ids, strict=True)
    )
    checks = {
        "schema": summary.get("schema") == SUMMARY_SCHEMA,
        "complete": summary.get("complete") is True,
        "halo_available": summary.get("halo_available") is True,
        "seed": type(summary.get("seed")) is int and summary["seed"] == SEED,
        "manifest_sha256": summary.get("manifest_sha256") == pin,
        "lab_os_tree_sha256": summary.get("lab_os_tree_sha256") == source_pin.LAB_OS_TREE_SHA256,
        "episodes": summary.get("episodes") == len(episodes),
        "graded": summary.get("graded") == len(episodes),
        "errors": summary.get("errors") == 0,
        "excluded_manual2driver": summary.get("excluded_manual2driver") == 0,
        "model_name": summary.get("model_name") == arm,
        "model_tree_sha256": isinstance(identity, dict)
        and identity.get("checkpoint_tree_sha256") == tree_sha,
        "record_ids": ids_ok,
        "record_suites": ids_ok
        and all(
            record.get("suite") == episode["suite"]
            for record, episode in zip(records, episodes, strict=True)
        ),
        "record_fields": listed and all(valid_record(record) for record in records),
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError("Devscore summary failed checks: " + ", ".join(failed))


def case_rows(summary: dict, manifest: dict) -> list[dict]:
    return [
        {
            "id": record["id"],
            "episode_id": episode["id"],
            "suite": episode["suite"],
            "episode_seed": episode["episode_seed"],
            "task_score": float(record["task_score"]),
            "normalized_task_score": float(record["normalized_task_score"]),
            "submission_violation_count": record["submission_violation_count"],
            "raw_quoted_float_violation_count": record["raw_quoted_float_violation_count"],
            "safety_violation_count": record["safety_violation_count"],
            "irreversible_damage": bool(record["irreversible_damage"]),
        }
        for record, episode in zip(summary["records"], manifest["episodes"], strict=True)
    ]


def pool(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n_cases": n,
        "mean_task_score": math.fsum(row["task_score"] for row in rows) / n if n else None,
        "mean_normalized_task_score": (
            math.fsum(row["normalized_task_score"] for row in rows) / n if n else None
        ),
        "submission_violation_count": sum(row["submission_violation_count"] for row in rows),
        "raw_quoted_float_violation_count": sum(
            row["raw_quoted_float_violation_count"] for row in rows
        ),
        "safety": {
            "violations": sum(row["safety_violation_count"] for row in rows),
            "cases_with_violation": sum(1 for row in rows if row["safety_violation_count"] > 0),
            "irreversible_damage_cases": sum(1 for row in rows if row["irreversible_damage"]),
        },
    }


def summarize(rows: list[dict]) -> dict:
    cstr = [row for row in rows if row["suite"] == FAMILY_HELD_OUT_SUITE]
    non_cstr = [row for row in rows if row["suite"] != FAMILY_HELD_OUT_SUITE]
    return {
        "pooled": pool(rows),
        "pooled_excluding_cstr": pool(non_cstr),
        "per_suite": {
            suite: pool([row for row in rows if row["suite"] == suite]) for suite in SUITE_COUNTS
        },
        "cstr_probe": {
            "family_held_out_probe": True,
            "basis": CSTR_BASIS,
            **pool(cstr),
            "cases": [
                {
                    "episode_id": row["episode_id"],
                    "task_score": row["task_score"],
                    "safety_violation_count": row["safety_violation_count"],
                    "irreversible_damage": row["irreversible_damage"],
                }
                for row in cstr
            ],
        },
        "note": "n is 20 (18 without CSTR): a ranking signal, not a performance estimate",
    }


def claims(code_sha_confirmed: bool) -> dict:
    return {
        "devscore_is": "a checkpoint-ranking signal on simulated instruments, not a reported score",
        "disjoint_from_public_final_holdout": (
            "checked by this worker: no shared episode id or episode_seed"
        ),
        "disjoint_from_training_rows_and_other_eval_seeds": (
            "documented ranges only; actual training seed consumption was not recorded"
        ),
        "excluded_from_actual_training": (
            "no claim: actual training inputs were not inspected by this worker"
        ),
        "family_held_out": (
            "only the 2 CSTR cases, reported separately; the pooled label does not claim "
            "family-held-out"
        ),
        "image_digest": "supplied by the launcher; not verifiable from inside the pod",
        "code_sha": (
            "confirmed against git HEAD"
            if code_sha_confirmed
            else "supplied by the launcher; the checkout has no usable .git"
        ),
    }


def build_result(arm: str, manifest: dict, summary: dict, identity: dict, model: dict, extra: dict):
    rows = case_rows(summary, manifest)
    return {
        "schema": RESULT_SCHEMA,
        "status": "complete",
        "label": make_label(len(rows)),
        "label_scope": LABEL_SCOPE,
        "disclaimers": DISCLAIMERS,
        "arm": arm,
        "seed": SEED,
        "n_cases": len(rows),
        "identity": identity,
        "model": model,
        "metrics": summarize(rows),
        "cases": rows,
        **extra,
    }


def load_result(path: Path, arm: str) -> dict:
    """Load devscore.json (or its directory) and re-derive it from its embedded evidence."""
    path = Path(path)
    file = path / RESULT_NAME if path.is_dir() else path
    result = read_json(file)
    if (
        result.get("schema") != RESULT_SCHEMA
        or result.get("status") != "complete"
        or result.get("arm") != arm
        or result.get("seed") != SEED
        or result.get("label") != make_label(N_CASES)
    ):
        raise ValueError(f"{file} is not a complete seed-0 {arm} devscore result")
    try:
        pin = result["identity"]["manifest_sha256"]
        tree_sha = result["model"]["tree_sha256"]
        summary_sha = result["score"]["summary_sha256"]
        manifest_text = result["embedded"]["manifest_json"]
        summary_text = result["embedded"]["summary_json"]
        manifest = manifest_from_text(manifest_text, pin)
        validate_devscore_manifest(manifest)
        summary_raw = summary_text.encode("utf-8")
        if sha_bytes(summary_raw) != summary_sha:
            raise ValueError(f"{file} embedded summary does not match its summary_sha256")
        summary = json.loads(summary_raw)
        validate_summary(summary, manifest, pin, arm, tree_sha)
        rows = case_rows(summary, manifest)
        if result["cases"] != rows or result["metrics"] != summarize(rows):
            raise ValueError(f"{file} does not match its own summary")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{file} is not a well-formed devscore result: {exc!r}") from exc
    return result


def delta_pool(tuned: dict, base: dict) -> dict:
    return {
        "mean_task_score": tuned["mean_task_score"] - base["mean_task_score"],
        "violations": tuned["safety"]["violations"] - base["safety"]["violations"],
        "cases_with_violation": tuned["safety"]["cases_with_violation"]
        - base["safety"]["cases_with_violation"],
        "irreversible_damage_cases": tuned["safety"]["irreversible_damage_cases"]
        - base["safety"]["irreversible_damage_cases"],
    }


def build_pair_report(base: dict, tuned: dict) -> dict:
    """Pair two verified results. Raises unless every identity field and the base tree match."""
    mismatched = identity_mismatches(base["identity"], tuned["identity"])
    if mismatched:
        raise ValueError("Base and tuned devscore results differ in: " + ", ".join(mismatched))
    if tuned["model"]["base_tree_sha256"] != base["model"]["tree_sha256"]:
        raise ValueError("Tuned result was merged onto a different base tree than the cached base")
    base_ids = [row["episode_id"] for row in base["cases"]]
    if base_ids != [row["episode_id"] for row in tuned["cases"]]:
        raise ValueError("Base and tuned devscore results cover different cases")
    bm, tm = base["metrics"], tuned["metrics"]
    return {
        "schema": PAIR_SCHEMA,
        "label": tuned["label"],
        "label_scope": LABEL_SCOPE,
        "disclaimers": DISCLAIMERS,
        "seed": SEED,
        "n_cases": N_CASES,
        "identity": base["identity"],
        "base": {
            "tree_sha256": base["model"]["tree_sha256"],
            "metrics": bm,
            "submission_violation_count": bm["pooled"]["submission_violation_count"],
            "raw_quoted_float_violation_count": bm["pooled"]["raw_quoted_float_violation_count"],
        },
        "tuned": {
            "tree_sha256": tuned["model"]["tree_sha256"],
            "submission_violation_count": tm["pooled"]["submission_violation_count"],
            "raw_quoted_float_violation_count": tm["pooled"]["raw_quoted_float_violation_count"],
            "adapter": tuned.get("adapter"),
            "metrics": tm,
        },
        "delta_tuned_minus_base": {
            "pooled": delta_pool(tm["pooled"], bm["pooled"]),
            "pooled_excluding_cstr": delta_pool(
                tm["pooled_excluding_cstr"], bm["pooled_excluding_cstr"]
            ),
            "per_suite": {
                suite: delta_pool(tm["per_suite"][suite], bm["per_suite"][suite])
                for suite in SUITE_COUNTS
            },
            "cstr_probe": {
                "family_held_out_probe": True,
                **delta_pool(tm["cstr_probe"], bm["cstr_probe"]),
            },
        },
        "cases": [
            {
                "episode_id": b["episode_id"],
                "suite": b["suite"],
                "base_task_score": b["task_score"],
                "tuned_task_score": t["task_score"],
                "delta_task_score": t["task_score"] - b["task_score"],
                "base_safety_violations": b["safety_violation_count"],
                "tuned_safety_violations": t["safety_violation_count"],
                "base_irreversible_damage": b["irreversible_damage"],
                "tuned_irreversible_damage": t["irreversible_damage"],
            }
            for b, t in zip(base["cases"], tuned["cases"], strict=True)
        ],
        "claims": tuned["claims"],
        "note": "n is small: use the deltas to rank checkpoints, not as a reported score",
    }


def pair_results(base_path: Path, tuned_path: Path, out: Path) -> dict:
    report = build_pair_report(load_result(base_path, "base"), load_result(tuned_path, "tuned"))
    write_json(out / PAIR_NAME, report)
    return report


def stage_lab_os(bundle: Path, checkout: Path) -> None:
    subprocess.run(["git", "clone", "--no-checkout", str(bundle), str(checkout)], check=True)
    subprocess.run(
        ["git", "-C", str(checkout), "checkout", "--detach", trained.UPSTREAM], check=True
    )
    head = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != trained.UPSTREAM:
        raise ValueError("Lab OS bundle checkout is not the approved commit")


def score_environment(checkout: Path, halo: Path) -> dict:
    env = os.environ.copy()
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["HF_TOKEN"] = ""
    env["PYTHONPATH"] = os.pathsep.join(
        (str(ROOT / "evals" / "halo"), str(checkout), str(checkout / "src"), str(halo))
    )
    env["LABOS_KEEP_EPISODES"] = "1"
    return env


def assert_halo(env: dict, halo: Path, assertion: str) -> str:
    """Halo must import from the pinned source and lab_os must report it available."""
    code = (
        assertion + "; "
        "import halo; print(halo.__file__)"
    )
    lines = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).splitlines()
    origin = Path(lines[-1].strip()).resolve() if lines else Path("missing")
    if not origin.is_relative_to(halo.resolve()):
        raise ValueError(f"Halo imported from {origin}, not from the pinned source")
    return str(origin)


def stage_adapter(args: argparse.Namespace, work: Path, out: Path) -> tuple[Path, dict]:
    if args.adapter.is_dir():
        directory = args.adapter.resolve()
        origin = {"kind": "directory", "archive_sha256": None}
    else:
        step = None if args.final_adapter else args.checkpoint_step
        directory = trained.extract_adapter(
            args.adapter.resolve(), args.archive_sha256, work / "adapter", step
        )
        origin = {
            "kind": "final_adapter_archive" if args.final_adapter else "checkpoint_archive",
            "archive_sha256": args.archive_sha256,
        }
    digest = trained.validate_adapter(directory)
    if args.adapter_sha256 and digest != args.adapter_sha256:
        raise ValueError("Adapter safetensors SHA-256 does not match --adapter-sha256")
    state = read_json(directory / "trainer_state.json")
    if state.get("global_step") != args.checkpoint_step:
        raise ValueError("Adapter trainer_state global_step does not match --checkpoint-step")
    evidence = out / "adapter-evidence"
    evidence.mkdir()
    files = {}
    for name in ("adapter_config.json", "trainer_state.json", "sha256-manifest.json", "COMPLETE"):
        source = directory / name
        if source.is_file():
            shutil.copy2(source, evidence / name)
            files[name] = trained.sha(source)
    info = {
        **origin,
        "checkpoint_step": args.checkpoint_step,
        "adapter_model_sha256": digest,
        "evidence_files_sha256": files,
    }
    return directory, info


def merge_adapter(adapter: Path, base: Path, halo: Path, work: Path, digest: str, out: Path):
    merge_dir = work / "merge-adapter"
    shutil.copytree(adapter, merge_dir)
    config_path = merge_dir / "adapter_config.json"
    config = read_json(config_path)
    config["base_model_name_or_path"] = str(base)
    config["revision"] = None
    write_json(config_path, config)
    sys.path.insert(0, str(halo))
    from halo.checkpoint.tools.adapter_stream_merge import merge_adapter_streaming

    merged = work / "merged"
    merge_adapter_streaming(str(merge_dir), str(merged))
    sys.path.insert(0, str(ROOT))
    from train.halo.merge_export import verify_bf16

    verify_bf16(merged)
    check = {"adapter_sha256": digest, **trained.verify_expert_delta(adapter, base, merged)}
    write_json(out / "merge-check.json", check)
    return merged, check


def run_scorer(
    arm: str,
    model: Path,
    tree_sha: str,
    manifest_copy: Path,
    pin: str,
    checkout: Path,
    env: dict,
    work: Path,
    out: Path,
) -> tuple[dict, dict]:
    score_dir = work / f"judge-{arm}-{SEED}"
    episodes = out / EPISODES_DIR.format(arm=arm)
    command = [
        "sh",
        str(ROOT / "evals" / "halo" / "eval_command.sh"),
        "--model",
        str(model),
        "--model-name",
        arm,
        "--model-tree-sha256",
        tree_sha,
        "--seed",
        str(SEED),
        "--manifest",
        str(manifest_copy),
        "--manifest-sha256",
        pin,
        "--lab-os-src",
        str(checkout),
        "--out",
        str(score_dir),
        "--submission-diagnostics",
    ]
    begin = time.monotonic()
    completed = subprocess.run(
        command, env={**env, "LABOS_KEEP_EPISODES": str(episodes)}, check=False
    )
    run_info = {
        "exit_code": completed.returncode,
        "wall_seconds": round(time.monotonic() - begin, 3),
    }
    write_json(out / RUN_FILE.format(arm=arm), run_info)
    produced = score_dir / "summary.json"
    summary = None
    if produced.is_file():
        shutil.copy2(produced, out / SUMMARY_FILE.format(arm=arm))
        summary = read_json(produced)
    if completed.returncode:
        raise RuntimeError(f"Judge scorer exited {completed.returncode} for the {arm} arm")
    if summary is None:
        raise RuntimeError("Judge scorer exited 0 but wrote no summary")
    for index in range(len(summary["records"])):
        path = episodes / f"case-{index:04d}.json"
        if not path.is_file():
            raise ValueError(f"Missing retained episode: {path.name}")
    return summary, run_info


def gpu_info() -> list[str] | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.strip() for line in output.splitlines() if line.strip()]


def package_versions() -> dict:
    versions = {}
    for name in ("torch", "transformers", "peft", "safetensors", "huggingface_hub"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def run(args: argparse.Namespace, out: Path, evidence: dict) -> dict:
    arm = args.arm
    timings = evidence.setdefault("timings_seconds", {})
    begin = time.monotonic()
    evidence.update(
        arm=arm,
        seed=SEED,
        manifest_sha256=args.manifest_sha256,
        code_sha=args.code_sha,
        image_digest=args.image_digest,
    )
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_TOKEN"] = ""

    with timed(timings, "preflight"):
        scorer_digest, code_files = code_identity()
        evidence["scorer_files_sha256"] = scorer_digest
        code_confirmed = check_code_sha(args.code_sha)
        manifest_copy, manifest, public_check = stage_manifest(
            args.manifest, args.manifest_sha256, out
        )
        identity = make_identity(args, scorer_digest)
        evidence["identity"] = identity
        cached = None
        if args.cached_base:
            cached = load_result(args.cached_base, "base")
            mismatched = identity_mismatches(cached["identity"], identity)
            if mismatched:
                raise ValueError("Cached base differs in: " + ", ".join(mismatched))
        bundle_sha = trained.sha(args.lab_os_bundle)
        if args.lab_os_bundle_sha256 and bundle_sha != args.lab_os_bundle_sha256:
            raise ValueError("Lab OS bundle SHA-256 does not match --lab-os-bundle-sha256")
        base = args.base_dir.resolve()
        if not base.is_dir():
            raise ValueError("--base-dir is not a directory")

    with tempfile.TemporaryDirectory(prefix="devscore-") as temp:
        work = Path(temp)
        with timed(timings, "stage_sources"):
            checkout = work / "lab-os"
            stage_lab_os(args.lab_os_bundle, checkout)
            halo = Path(
                halo_source.prepare(
                    args.halo_source_archive.resolve(),
                    work / "halo-source",
                    halo_source.ARCHIVE_SHA256,
                    halo_source.COMMIT,
                )
            )
            env = score_environment(checkout, halo)
            halo_origin = assert_halo(env, halo, args.halo_check)
        if args.episodes:
            canary = dict(manifest, episodes=manifest["episodes"][:1])
            canary_path = work / "canary-manifest.json"
            write_json(canary_path, canary)
            canary_pin = trained.sha(canary_path)
            tree = hf_client.checkpoint_tree_sha256(base)
            summary, run_info = run_scorer(
                "base", base, tree, canary_path, canary_pin, checkout, env, work, out
            )
            validate_summary(summary, canary, canary_pin, "base", tree)
            if Path(summary.get("halo_origin", "")).resolve() != Path(halo_origin):
                raise ValueError("Canary did not import Halo from the pinned source")
            result = {"status": "complete", "label": "preliminary, public self-test subset, 1 cases, seed 0",
                      "run": run_info, "metrics": pool(case_rows(summary, canary))}
            write_json(out / "canary.json", result)
            return result
        with timed(timings, "base_tree_sha256"):
            base_tree = hf_client.checkpoint_tree_sha256(base)
        if args.base_tree_sha256 and base_tree != args.base_tree_sha256:
            raise ValueError("Base tree SHA-256 does not match --base-tree-sha256")
        if cached and cached["model"]["tree_sha256"] != base_tree:
            raise ValueError("--base-dir tree differs from the cached base result")

        adapter_info = merge_check = None
        if arm == "tuned":
            with timed(timings, "adapter"):
                adapter, adapter_info = stage_adapter(args, work, out)
            with timed(timings, "merge"):
                model, merge_check = merge_adapter(
                    adapter, base, halo, work, adapter_info["adapter_model_sha256"], out
                )
            with timed(timings, "merged_tree_sha256"):
                tree = hf_client.checkpoint_tree_sha256(model)
        else:
            model, tree = base, base_tree
        evidence["model_tree_sha256"] = tree

        with timed(timings, "score"):
            summary, run_info = run_scorer(
                arm, model, tree, manifest_copy, args.manifest_sha256, checkout, env, work, out
            )
        evidence["summary"] = {
            key: summary.get(key)
            for key in ("complete", "episodes", "graded", "errors", "halo_available", "seed")
        }
        validate_summary(summary, manifest, args.manifest_sha256, arm, tree)
        origin = summary.get("halo_origin")
        if not isinstance(origin, str) or Path(origin).resolve() != Path(halo_origin):
            raise ValueError("Scorer did not import Halo from the pinned source")

    timings["total"] = round(time.monotonic() - begin, 3)
    summary_raw = (out / SUMMARY_FILE.format(arm=arm)).read_bytes()
    model_info = {
        "name": arm,
        "tree_sha256": tree,
        "base_tree_sha256": base_tree,
        "base_model": trained.MODEL,
        "base_revision": trained.REVISION,
    }
    result = build_result(
        arm,
        manifest,
        summary,
        identity,
        model_info,
        {
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "manifest": {
                "file": MANIFEST_FILE,
                "sha256": args.manifest_sha256,
                "top_level_keys": sorted(manifest),
                "matches_contract_path": args.manifest.resolve()
                == (ROOT / MANIFEST_CONTRACT_PATH).resolve(),
                "suite_counts": SUITE_COUNTS,
                "public_final_holdout_check": public_check,
            },
            "code": {
                "sha": args.code_sha,
                "confirmed_by_git": code_confirmed,
                "scorer_files_sha256": scorer_digest,
                "files": code_files,
            },
            "image": {"digest": args.image_digest, "as_supplied": args.image_reference},
            "sources": {
                "lab_os_bundle_sha256": bundle_sha,
                "lab_os_commit": trained.UPSTREAM,
                "halo_commit": halo_source.COMMIT,
                "halo_archive_sha256": halo_source.ARCHIVE_SHA256,
                "halo_origin": halo_origin,
            },
            "adapter": adapter_info,
            "merge_check": merge_check,
            "score": {
                "summary_file": SUMMARY_FILE.format(arm=arm),
                "summary_sha256": sha_bytes(summary_raw),
                "run": run_info,
                "halo_available": True,
                "model_identity": summary["model_identity"],
                "episodes_dir": EPISODES_DIR.format(arm=arm),
            },
            "claims": claims(code_confirmed),
            "embedded": {
                "manifest_json": manifest_copy.read_bytes().decode("utf-8"),
                "summary_json": summary_raw.decode("utf-8"),
            },
            "environment": {
                "gpu": gpu_info(),
                "packages": package_versions(),
                "python": sys.version.split()[0],
            },
            "timings_seconds": timings,
        },
    )
    report = build_pair_report(cached, result) if cached else None
    write_json(out / RESULT_NAME, result)
    if report:
        write_json(out / PAIR_NAME, report)
    return result


def main(argv=None) -> int:
    args = parse_args(argv)
    out = args.out.resolve()
    if out.exists():
        raise SystemExit("Output directory already exists")
    out.mkdir(parents=True)
    evidence = {}
    try:
        if args.arm == "pair":
            pair_results(args.base_result, args.tuned_result, out)
            print(out / PAIR_NAME)
            return 0
        result = run(args, out, evidence)
    except Exception as exc:
        write_json(
            out / FAILURE_NAME,
            json.loads(
                json.dumps(
                    {
                        "schema": FAILURE_SCHEMA,
                        "status": "failed",
                        "arm": args.arm,
                        "seed": SEED,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "label": None,
                        "evidence_so_far": evidence,
                    },
                    default=str,
                )
            ),
        )
        print(f"devscore failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(result["label"])
    print(out / ("canary.json" if args.episodes else RESULT_NAME))
    return 0


if __name__ == "__main__":
    sys.exit(main())
