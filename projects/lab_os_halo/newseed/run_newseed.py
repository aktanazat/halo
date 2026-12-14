#!/usr/bin/env python3
"""Run the frozen stock/tuned evaluator on judge-selected simulation world seeds."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import isclose
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
ENTRY = ROOT / "projects/lab_os_halo/submission/eval_command.py"
LAUNCHER = ENTRY.with_suffix(".sh")
ENTRY_SHA = "e8b92c6ba38d66fdd8c0e32cdc335a9224dec903048ad4ab91b58b1fa988d780"
LAUNCHER_SHA = "1635102aa42bce7468318ad8ec4bc5e2f614348a18f30bf45c7568f98671a1d5"
TUNED = "labos-halo/gemma-4-26b-a4b-lab-os-merged@c49843852322be6d949a8776e828b69ac75f7274"
MARKER = b"Manual2Driver sandbox preflight: isolated Bubblewrap, network disabled"
DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(revision):
    return subprocess.check_output(["git", "rev-parse", revision], cwd=ROOT, text=True).strip()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path, receipt):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def load_judge():
    require(sha256(ENTRY.read_bytes()).hexdigest() == ENTRY_SHA
            and sha256(LAUNCHER.read_bytes()).hexdigest() == LAUNCHER_SHA,
            "frozen evaluator or launcher bytes differ")
    spec = spec_from_file_location("frozen_labos_evaluator", ENTRY)
    judge = module_from_spec(spec)
    spec.loader.exec_module(judge)
    for name in ("VLLM_MODEL", "VLLM_REVISION"):
        os.environ.pop(name, None)
    require(judge._default_trained() == TUNED, "submission manifest has a different trained model pin")
    return judge


# The scoring path needs an expected schedule before the frozen launcher installs SciPy.
def roster(judge, seed):
    return sorted((suite, seed, index, 10_000_000 + 1000 * seed + index)
                  for suite in judge.SUITES for index in range(judge.EPISODES))


def replay_path(root, case):
    suite, seed, index, _ = case
    return root / suite / f"seed{seed}-ep{index}.json"


def replay_paths(root, cases, arm):
    paths = [replay_path(root, case) for case in cases]
    # Match submission/eval_command.py: only suite-level JSONs are scored cases.
    require(set(root.glob("*/*.json")) == set(paths), f"{arm}: replay roster differs")
    return paths


def preflight(judge, seeds):
    lab_os = ROOT / "projects/lab_os"
    sys.path[:0] = [str(lab_os / "src"), str(lab_os)]
    from evals import run_baselines, serve_eval

    with TemporaryDirectory(prefix="newseed-rosters-") as tmp:
        for seed in seeds:
            rosters = {}
            for arm, pin in zip(judge.ARMS, (judge.STOCK, TUNED), strict=True):
                plan = judge._plan(arm, seed, pin, Path(tmp), 1)
                env = plan["env"]
                argv = ["--arm", plan["arm"], "--seeds", env["LABOS_EVAL_SEED"],
                        "--episodes", str(judge.EPISODES), "--out", env["LABOS_EVAL_OUT"]]
                if arm == "tuned":
                    argv += ["--merged-model", env["VLLM_MODEL"], "--adapter-revision", env["VLLM_REVISION"]]
                args = serve_eval.parse_args(argv)
                out = args.out / arm
                harness_argv = serve_eval.harness_argv(args, serve_eval.SERVED_NAMES[arm], "http://127.0.0.1", out)
                harness = run_baselines.parse_args(harness_argv[3:])
                cases = sorted((s.suite, s.seed, s.index, s.episode_seed) for s in
                               run_baselines.episode_specs(harness.suites, harness.seeds, harness.episodes))
                require(len(cases) == len(set(cases)) == 24, f"{arm}: expected 24 unique cases")
                rosters[arm] = cases

                # Exercise the frozen writer's layout with unscored schedule metadata only.
                records = [{"episode": dict(zip(("suite", "seed", "index", "episode_seed"), case, strict=True)),
                            "metrics": None} for case in cases]
                run_baselines.write_outputs(records, {}, out)
                root = out / "replay"
                require((root / "index.json").is_file(), f"{arm}: missing replay index")
                replay_paths(root, cases, arm)

            require(rosters["base"] == rosters["tuned"] == roster(judge, seed),
                    f"outer seed {seed}: CPU replay rosters differ")
            print(json.dumps({"outer_seed": seed, "matched_cases": len(rosters["base"]),
                              "world_seeds": sorted({case[3] for case in rosters["base"]}),
                              "case_identity_sha256": {arm: judge._digest(cases) for arm, cases in rosters.items()},
                              "replay_index_checked": True}, sort_keys=True))
    print("CPU roster preflight passed; no episodes scored.")


def driver_errors(replay):
    errors = Counter()
    for step in replay["steps"]:
        if step["tool"] == "submit_driver_and_checker":
            measurement = step["observation"].get("measurement")
            error = measurement.get("error") if isinstance(measurement, dict) else None
            if error is not None:
                label = error.partition(":")[0].strip() if isinstance(error, str) else type(error).__name__
                errors[label or "unspecified"] += 1
    return dict(sorted(errors.items()))


def case_row(path, folder, case, judge):
    raw = path.read_bytes()
    replay = json.loads(raw)
    suite = case[0]
    episode = replay["episode"]
    require((episode["suite"], episode["seed"], episode["index"], episode["episode_seed"], episode["split"])
            == (*case, "eval"), f"unexpected replay case: {case}")
    score, disposition = replay["metrics"]["task_score"], judge._disposition(replay)
    require(type(score) in (int, float) and 0 <= score <= 1 and disposition in {"scored", "model_failure"},
            f"unusable evaluator outcome in {case}")
    frame = replay["initial_frame"]
    require((frame is not None) == (suite == "screencheck"), f"unexpected initial frame availability in {case}")
    frame_hash = None
    if frame is not None:
        image = (folder / frame).resolve(strict=True)
        require(image.is_relative_to(folder.resolve()), f"initial frame escaped its arm in {case}")
        frame_hash = sha256(image.read_bytes()).hexdigest()
    briefing = json.dumps(replay["briefing"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    row = {"case": case, "score": score, "disposition": disposition, "replay_sha256": sha256(raw).hexdigest(),
           "briefing_sha256": sha256(briefing.encode()).hexdigest(), "initial_frame_sha256": frame_hash}
    if suite == judge.MANUAL2DRIVER:
        row["driver_measurement_errors"] = driver_errors(replay)
    return row


def verify_arm(folder, report, cases, judge):
    require(report["process_exit_code"] == 0 and report["status"] == "matched_candidate"
            and "manual2driver_jail_error" not in report and not (folder / "jail_unavailable.txt").exists(),
            f"{folder.name}: scorer exited unsuccessfully, was incomplete, or used the jail fallback")
    argv = report["evaluator_argv"]
    require(argv and argv[:3] == ["python3", "-m", "evals.serve_eval"] and "--" not in argv,
            f"{folder.name}: non-default evaluator route")
    with folder.with_suffix(".log").open("rb") as stream:
        count = sum(line.rstrip(b"\r\n") == MARKER for line in stream)
    require(count == 1, f"{folder.name}: expected one successful Bubblewrap preflight marker")
    require(report["suites"].keys() == set(judge.SUITES)
            and report["case_identity_sha256"] == judge._digest(cases),
            f"{folder.name}: frozen case roster differs")
    replay = folder / folder.name / "replay"
    paths = replay_paths(replay, cases, folder.name)
    rows = [case_row(path, folder / folder.name, case, judge) for path, case in zip(paths, cases, strict=True)]
    for suite in judge.SUITES:
        grades = [row for row in rows if row["case"][0] == suite]
        scored = report["suites"][suite]
        require(scored["episodes"] == len(grades)
                and scored["dispositions"] == Counter(row["disposition"] for row in grades)
                and isclose(scored["score"], sum(row["score"] for row in grades) / len(grades), rel_tol=0, abs_tol=1e-12),
                f"{folder.name}: score or coverage mismatch in {suite}")
    return rows


def evaluate(judge, seeds, out):
    vllm = version("vllm")
    require(vllm == "0.32.0", "run in the pinned judge image with vLLM 0.32.0")
    receipt = {
        "schema": "labos.newseed.v1", "disclosure": DISCLOSURE, "eligible_for_section_3": False,
        "started_utc": now(), "status": "running", "source_commit": git("HEAD"), "source_tree": git("HEAD^{tree}"),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "frozen_entry_sha256": ENTRY_SHA,
        "frozen_launcher_sha256": LAUNCHER_SHA, "image": judge.IMAGE, "vllm": vllm,
        "stock": judge.STOCK, "trained": TUNED, "runner": "frozen default harness",
        "outer_seeds": seeds, "episodes_per_suite": judge.EPISODES, "workers": 8, "tensor_parallel_size": 1,
        "seeds": {seed: {"scheduled_cases": roster(judge, seed),
                         "arms": {arm: {"status": "not_run"} for arm in judge.ARMS}} for seed in seeds},
    }
    path = out / "receipt.json"
    save(path, receipt)
    print(f"Receipt: {path}", flush=True)
    pairs = []
    try:
        with TemporaryDirectory(prefix="eval-deps-") as cache:
            for seed in seeds:
                work = receipt["seeds"][seed]
                reports = {}
                (out / f"seed{seed}").mkdir(mode=0o700)
                for arm, pin in zip(judge.ARMS, (judge.STOCK, TUNED), strict=True):
                    record = work["arms"][arm]
                    record["status"] = "unverified"
                    save(path, receipt)
                    print(f"Outer seed {seed}: running {arm}", flush=True)
                    report = judge._run_arm(judge._plan(arm, seed, pin, out, 1), cache)
                    reports[arm] = report
                    record["report"] = {k: v for k, v in report.items() if k != "_case_identities"}
                    folder = out / f"seed{seed}" / arm
                    record["rows"] = verify_arm(folder, report, work["scheduled_cases"], judge)
                    record["status"] = "verified"
                    save(path, receipt)
                keys = ("case", "briefing_sha256", "initial_frame_sha256")
                base, tuned = (work["arms"][arm]["rows"] for arm in judge.ARMS)
                require(all(all(a[k] == b[k] for k in keys) for a, b in zip(base, tuned, strict=True)),
                        f"outer seed {seed}: case, briefing or initial frame differs across arms")
                pair = judge._pair_report(seed, reports)
                require(pair["status"] == "matched", f"outer seed {seed}: frozen evaluator rejected the pair")
                pairs.append(pair)
                work["pair_status"] = "matched"
                save(path, receipt)
        aggregate = judge._aggregate(pairs)
        require(aggregate["status"] == "matched" and aggregate["matched_repeats"] == len(seeds),
                "frozen evaluator rejected the aggregate")
    except (Exception, KeyboardInterrupt) as error:
        receipt.update(status="failed", finished_utc=now(), error=f"{type(error).__name__}: {error}")
        save(path, receipt)
        raise
    receipt.update(status="matched", finished_utc=now(), aggregate=aggregate)
    save(path, receipt)
    print(f"Matched {sum(len(work['scheduled_cases']) for work in receipt['seeds'].values())} episode pairs")
    print("suite          stock      tuned      delta")
    for suite in judge.SUITES:
        scores = aggregate["suite_scores"][suite]
        print(f"{suite:<14} {scores['base']:.6f}   {scores['tuned']:.6f}   {scores['delta']:+.6f}")
    scores = aggregate["scores"]
    print(f"{'six-suite mean':<14} {scores['baseline']:.6f}   {scores['value']:.6f}   {scores['delta']:+.6f}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer-seed", required=True, action="append", type=int, metavar="N")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="check both frozen replay rosters on CPU only")
    mode.add_argument("--out", type=Path, help="unused output directory (default: eval-runs/<UTC timestamp>)")
    args = parser.parse_args()
    if any(not 0 <= seed < 10_000 for seed in args.outer_seed) or len(set(args.outer_seed)) != len(args.outer_seed):
        parser.error("outer seeds must be distinct integers from 0 through 9999")
    judge = load_judge()
    if args.preflight:
        preflight(judge, args.outer_seed)
        return
    out = (args.out or judge._default_out()).resolve()
    out.mkdir(mode=0o700, parents=args.out is None)
    evaluate(judge, args.outer_seed, out)


if __name__ == "__main__":
    main()
