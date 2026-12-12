#!/usr/bin/env python3
"""Pair the official six-suite stock and trained evaluator runs.

All instruments, data and replays are simulated. No real hardware was used.
Real public runs are for judges and sanctioned release evaluation only. Dry-run starts no evaluator;
--fixture uses synthetic TRAIN episode seeds only, never the public harness.
"""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import fmean

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
STOCK = "google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
PIN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}")
SUITES = ("hplc", "ppms", "potentiostat", "cstr", "manual2driver", "screencheck")
MANUAL2DRIVER = "manual2driver"
NON_DRIVER_SUITES = tuple(suite for suite in SUITES if suite != MANUAL2DRIVER)
ARMS = ("base", "tuned")
EPISODES = 4
FIXTURE_SEED_LIMIT = 10_000_000
ROOT = Path(__file__).resolve().parents[3]
LAUNCHER = ["timeout", "--kill-after=10s", "7190s", "bash",
            "projects/lab_os_halo/submission/eval_command.sh"]


def _positive_int(text):
    if not re.fullmatch(r"[1-9][0-9]*", text):
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(text)


def _digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _disposition(replay):
    metrics = replay["metrics"]
    if any(source.get("infrastructure_error") or source.get("harness_error")
           for source in (replay, metrics)):
        return "infrastructure_failure"
    if any(source.get("abort_reason") or source.get("grader_error")
           or source.get("driver_grading_error") or source.get("sandbox_timeout")
           or source.get("error") for source in (replay, metrics)):
        # A driver-grading error can come from a bad checker or from the sandbox.
        return "unresolved_failure"
    violations = metrics.get("submission_violation_count", 0)
    if type(violations) is not int or violations < 0:
        raise ValueError("invalid submission violation count")
    return "model_failure" if violations else "scored"


def _case_matrix(replays, seed, expected_suites=SUITES):
    cases = {}
    for suite_dir, filename, replay in replays:
        episode, metrics = replay["episode"], replay["metrics"]
        suite, index, key = episode["suite"], episode["index"], episode["episode_seed"]
        slot = (suite, index)
        score = metrics["task_score"]
        if (suite not in expected_suites or suite != suite_dir
                or type(episode["seed"]) is not int or episode["seed"] != seed
                or type(index) is not int or not 0 <= index < EPISODES
                or type(key) is not int or key < 0
                or filename != f"seed{seed}-ep{index}.json" or slot in cases
                or type(score) not in (int, float) or not 0 <= score <= 1):
            raise ValueError("invalid or duplicate case receipt")
        cases[slot] = (key, score, _disposition(replay))
    if len(cases) != len(expected_suites) * EPISODES:
        raise ValueError("incomplete case matrix")
    return cases


def _arm_report(cases, seed, jail_error=None):
    suites = {}
    identities = []
    for suite in SUITES:
        if suite == MANUAL2DRIVER and jail_error is not None:
            suites[suite] = {"episodes": 0, "disposition": "jail_unavailable",
                             "error": jail_error, "score": 0.0}
            continue
        rows = [cases[suite, index] for index in range(EPISODES)]
        flags = Counter(flag for _, _, flag in rows)
        usable = not (flags["infrastructure_failure"] or flags["unresolved_failure"])
        suites[suite] = {"episodes": EPISODES, "dispositions": dict(flags),
                         "score": fmean(score for _, score, _ in rows) if usable else None}
        identities.extend((suite, seed, index, row[0]) for index, row in enumerate(rows))
    counts = Counter(flag for _, _, flag in cases.values())
    status = ("infrastructure_failure" if counts["infrastructure_failure"] else
              "unresolved_failure" if counts["unresolved_failure"] else "matched_candidate")
    identities = sorted(identities)
    return {"status": status, "case_identity_sha256": _digest(identities),
            "suites": suites, "_case_identities": identities}


def _pair_report(seed, arms):
    base_ids, tuned_ids = (arms[arm].pop("_case_identities", None) for arm in ARMS)
    pair = {"harness_seed": seed, "arms": arms, "status": "incomplete", "suite_deltas": None}
    if any(arms[arm]["status"] != "matched_candidate" for arm in ARMS):
        return pair
    if base_ids != tuned_ids:
        pair["status"] = "case_identity_mismatch"
        return pair
    pair["status"] = "matched"
    pair["suite_deltas"] = {suite: arms["tuned"]["suites"][suite]["score"]
                            - arms["base"]["suites"][suite]["score"] for suite in SUITES}
    return pair


def _aggregate(pairs):
    matched = [pair for pair in pairs if pair["status"] == "matched"]
    if not pairs or len(matched) != len(pairs):
        return {"status": "incomplete", "matched_repeats": len(matched), "scores": None}
    by_suite = {suite: {arm: fmean(pair["arms"][arm]["suites"][suite]["score"]
                                    for pair in pairs) for arm in ARMS} for suite in SUITES}
    for scores in by_suite.values():
        scores["delta"] = scores["tuned"] - scores["base"]
    stock, tuned = (fmean(scores[arm] for scores in by_suite.values()) for arm in ARMS)
    return {"status": "matched", "matched_repeats": len(matched), "suite_scores": by_suite,
            "scores": {"baseline": stock, "value": tuned, "delta": tuned - stock}}


def _plan(arm, seed, pin, out, tp):
    model, revision = pin.split("@")
    return {"harness_seed": seed, "arm": arm, "argv": LAUNCHER,
            "env": {"VLLM_MODEL": model, "VLLM_REVISION": revision, "LABOS_EVAL_SEED": str(seed),
                    "LABOS_EVAL_OUT": str(out / f"seed{seed}" / arm), "VLLM_TP": str(tp)}}


def _run_arm(plan, deps_cache=None):
    env = plan["env"]
    path, arm, seed = Path(env["LABOS_EVAL_OUT"]), plan["arm"], plan["harness_seed"]
    log = path.with_suffix(".log")
    report = {"launch": plan, "process_exit_code": None, "evaluator_argv": None}
    start = time.monotonic_ns()
    try:
        with log.open("xb") as output:
            child_env = os.environ | env
            child_env.pop("LABOS_SCIPY_CACHE", None)
            if deps_cache is not None:
                child_env["LABOS_SCIPY_CACHE"] = str(deps_cache)
            child = subprocess.run(plan["argv"], cwd=ROOT, env=child_env,
                                   stdout=output, stderr=subprocess.STDOUT, check=False)
        report["process_exit_code"] = child.returncode
    except OSError:
        report["status"] = "infrastructure_failure"
        report["reason"] = "unable to launch or record evaluator subprocess"
        return report
    finally:
        report["elapsed_ns"] = time.monotonic_ns() - start
    try:
        jail_error = None
        jail_path = path / "jail_unavailable.txt"
        if jail_path.is_file():
            jail_error = jail_path.read_text(encoding="utf-8").rstrip("\n")
            if not jail_error:
                raise ValueError("empty Manual2Driver jail preflight diagnostic")
            report["manual2driver_jail_error"] = jail_error
            print(f"seed {seed} {arm}: Manual2Driver jail_unavailable: {jail_error}", file=sys.stderr)
        argv_path = path / "argv.json"
        if argv_path.is_file():
            argv = _load(argv_path)
            if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
                raise ValueError("invalid evaluator argv receipt")
            report["evaluator_argv"] = argv
        if child.returncode:
            report["status"] = "infrastructure_failure"
            report["reason"] = "evaluator route exited nonzero; see local arm log"
            return report
        if report["evaluator_argv"] is None:
            raise ValueError("missing evaluator argv receipt")
        summary = _load(path / arm / "summary.json")
        if not isinstance(summary, dict) or not summary or summary.get("halo_available", True) is not True:
            raise ValueError("invalid or unavailable Halo evaluator summary")
        replays = ((file.parent.name, file.name, _load(file))
                   for file in (path / arm / "replay").glob("*/*.json"))
        expected_suites = SUITES if jail_error is None else NON_DRIVER_SUITES
        report.update(_arm_report(_case_matrix(replays, seed, expected_suites), seed, jail_error))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        report.update(status="infrastructure_failure", reason="invalid or incomplete evaluator receipts")
    return report


def _fixture_pairs(fixture):
    seed_base = fixture["train_episode_seed_start"]
    repeats = fixture["repeats"]
    if (not repeats or type(seed_base) is not int or seed_base < 0
            or seed_base + len(repeats) * len(SUITES) * EPISODES > FIXTURE_SEED_LIMIT):
        raise ValueError("fixture requires TRAIN episode seeds below 10000000")
    pairs = []
    for seed, pair in enumerate(repeats):
        arms = {}
        for arm in ARMS:
            def fixture_rows():
                for number, suite in enumerate(SUITES):
                    for index, value in enumerate(pair[arm][suite]):
                        metrics = value if isinstance(value, dict) else {"task_score": value}
                        episode_seed = seed_base + (seed * len(SUITES) + number) * EPISODES + index
                        yield suite, f"seed{seed}-ep{index}.json", {
                            "episode": {"suite": suite, "seed": seed, "index": index,
                                        "episode_seed": episode_seed},
                            "metrics": metrics,
                        }
            arms[arm] = _arm_report(_case_matrix(fixture_rows(), seed), seed)
        pairs.append(_pair_report(seed, arms))
    return pairs


def _default_trained():
    model, revision = os.environ.get("VLLM_MODEL"), os.environ.get("VLLM_REVISION")
    if model and revision:
        return f"{model}@{revision}"

    import yaml

    manifest = yaml.safe_load((ROOT / "competition/submission.yaml").read_bytes())
    return f"{manifest['finetune']['checkpoint']}@{manifest['extra']['merged_revision']}"


def _default_out():
    stamp = datetime.now(timezone.utc)
    parent = ROOT / "eval-runs"
    while True:
        path = parent / stamp.strftime("%Y%m%dT%H%M%S.%fZ")
        if not path.exists() and not path.is_symlink():
            return path
        stamp += timedelta(microseconds=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=STOCK, help="stock Hub repo@full revision")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--trained", help="merged Hub repo@full revision (default: environment or manifest pin), "
                        "or a directory for dry-run only")
    inputs.add_argument("--fixture", type=Path, help="aggregate synthetic TRAIN cases without a model")
    parser.add_argument("--seeds", default=3, type=_positive_int, metavar="N",
                        help="number of public harness seeds from 0; default: 3 (0, 1, 2)")
    parser.add_argument("--tp", default=os.environ.get("VLLM_TP", "1"), type=_positive_int)
    parser.add_argument("--out", type=Path, default=os.environ.get("LABOS_EVAL_OUT") or None,
                        help="unused receipt directory (default: LABOS_EVAL_OUT or eval-runs/<UTC timestamp>)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without starting the evaluator")
    args = parser.parse_args()
    if args.base != STOCK:
        parser.error("--base must be the pinned stock Gemma revision")
    if args.fixture and args.dry_run:
        parser.error("--fixture already runs without a model; omit --dry-run")
    default_out = args.out is None
    if default_out:
        args.out = _default_out()
    if args.out.exists() or args.out.is_symlink() or (
        not args.out.parent.is_dir()
        and (not default_out or args.out.parent.exists() or args.out.parent.is_symlink())
    ):
        parser.error("--out must be unused under an existing directory")
    out = args.out.resolve()
    receipt = {"schema": "labos.matched-eval.v1", "disclosure": DISCLOSURE,
               "eligible_for_section_3": False}
    if args.fixture:
        try:
            fixture = _load(args.fixture)
            pairs = _fixture_pairs(fixture)
            aggregate = _aggregate(pairs)
            scores, expected = aggregate["scores"], fixture["expected"]
            if scores is None or scores.keys() != expected.keys():
                raise ValueError("fixture did not produce a complete score receipt")
            for key, value in expected.items():
                if not math.isclose(scores[key], value, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"unexpected fixture aggregate: {key}")
            receipt.update(mode="synthetic_train_fixture", isolation="not_exercised")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            parser.error(f"fixture rejected: {exc}")
    else:
        if args.trained is None:
            args.trained = _default_trained()
        local = Path(args.trained).is_dir()
        if not local and (not PIN.fullmatch(args.trained) or args.trained.split("@")[0] == STOCK.split("@")[0]):
            parser.error("--trained needs a distinct merged Hub repo@full revision or an existing local directory")
        if local and not args.dry_run:
            parser.error("local merge execution blocked: no verified six-suite TRAIN route")
        seeds = range(args.seeds)
        receipt.update(mode="dry_run" if args.dry_run else "public_harness",
                       image=IMAGE, stock=STOCK,
                       trained=str(Path(args.trained).resolve()) if local else args.trained,
                       isolation="per_case_evidence_required", episodes_per_suite=EPISODES,
                       workers=8, tensor_parallel_size=args.tp)
        if args.dry_run:
            receipt.update(harness_seeds=list(seeds), processes_started=0,
                           local_execution_allowed=False if local else None,
                           launches=[] if local else [_plan(arm, seed, pin, out, args.tp)
                               for seed in seeds for arm, pin in zip(ARMS, (STOCK, args.trained))])
            print(json.dumps(receipt, indent=2))
            return 0
        pins = dict(zip(ARMS, (STOCK, args.trained)))
        pairs = []
        out.mkdir(mode=0o700, parents=default_out)
        with tempfile.TemporaryDirectory(prefix="eval-deps-") as deps_cache:
            for seed in seeds:
                (out / f"seed{seed}").mkdir(mode=0o700)
                arms = {arm: _run_arm(_plan(arm, seed, pins[arm], out, args.tp), deps_cache) for arm in ARMS}
                pairs.append(_pair_report(seed, arms))
        aggregate = _aggregate(pairs)
    if args.fixture:
        out.mkdir(mode=0o700, parents=default_out)
    receipt.update(pairs=pairs, aggregate=aggregate)
    path = out / "receipt.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{aggregate['status']}: {path}")
    return 0 if aggregate["status"] == "matched" else 1


if __name__ == "__main__":
    raise SystemExit(main())
