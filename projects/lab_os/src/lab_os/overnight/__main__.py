"""Command line entry point for simulated overnight campaigns, panels and reports."""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from lab_os.shield import VERSION as SHIELD_VERSION

from .backend import OpenAIBackend
from .compare import compare_arms
from .headline import write_headline
from .replay import write_panel_summary, write_summary
from .runner import Night, PanelEpisode
from .schedule import (CAMPAIGN_SEEDS, CANARY_SEEDS, DISCLOSURE, FILL_NIGHT_SEED_STRIDE, PANEL_DOMAINS,
                       PANEL_SEEDS, SEED_STRIDE, build_panel, build_schedule)


def _positive_int(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return result


def _timeout(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Must be a finite positive duration in seconds.")
    return result


def _commit_sha(override: str | None) -> str:
    if override is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", override):
            raise ValueError("--git-sha must be a full lowercase Git SHA.")
        return override
    source = Path(__file__).resolve().parent
    try:
        return subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        raise ValueError("Cannot identify the checkout commit; pass --git-sha for an archive.") from None


def _arm(args: argparse.Namespace):
    backend = None
    if args.agent != "scripted":
        backend = OpenAIBackend.from_env(args.agent, base_url=args.base_url, model=args.model,
                                         api_key_env=args.api_key_env, temperature=args.temperature,
                                         max_output_tokens=args.max_output_tokens, timeout=args.timeout,
                                         retries=args.retries)
    agent = {"kind": args.agent, "name": args.name or (backend.model if backend else "scripted"),
             "model": backend.model if backend else None, "adapter": args.adapter,
             "eval_only": args.eval_only or args.agent == "azure_openai"}
    if backend is not None and os.environ.get("LAB_OS_SHIELD") == "1":
        agent["inference_guard"] = SHIELD_VERSION
    sha = _commit_sha(args.git_sha)
    if args.out.exists():
        if not args.out.is_dir() or any(args.out.iterdir()):
            raise ValueError("--out must be a new or empty directory; no replay will be overwritten.")
    else:
        args.out.mkdir(parents=True)
    print(DISCLOSURE, flush=True)
    return agent, sha, backend


def _results(jobs: dict, worker, concurrency: int):
    with ThreadPoolExecutor(max_workers=min(concurrency, len(jobs))) as pool:
        pending = {pool.submit(worker, job_id, spec): job_id for job_id, spec in jobs.items()}
        for future in as_completed(pending):
            job_id = pending[future]
            try:
                result = future.result()
            except Exception as exc:
                print(f"{job_id}: execution failed: {exc}", file=sys.stderr, flush=True)
                yield job_id, None
            else:
                yield job_id, result


def _run(args: argparse.Namespace) -> None:
    canary = args.station_filter is not None or args.max_stations is not None
    if args.fill_night and canary:
        raise ValueError("--fill-night cannot be combined with --station-filter or --max-stations.")
    bounds = CANARY_SEEDS if canary else CAMPAIGN_SEEDS
    seed_start = bounds.start if args.seed_start is None else args.seed_start
    stride = FILL_NIGHT_SEED_STRIDE if args.fill_night else SEED_STRIDE
    build_schedule(seed_start, args.campaigns - 1, canary=canary, fill_night=args.fill_night)
    stations = frozenset(args.station_filter or ())
    jobs = {}
    for index in range(args.campaigns):
        schedule = build_schedule(seed_start, index, canary=canary, fill_night=args.fill_night)
        if stations:
            unknown = stations - {spec.station for spec in schedule}
            if unknown:
                raise ValueError("Unknown station IDs in --station-filter: " + ", ".join(sorted(unknown)))
            schedule = [spec for spec in schedule if spec.station in stations]
        base = seed_start + stride * index
        job_id = f"{'canary' if canary else 'overnight'}-{base}"
        jobs[job_id] = schedule[:args.max_stations]
    agent, sha, backend = _arm(args)

    def work(campaign_id, plan):
        return Night(campaign_id, plan, agent, sha, backend, args.sandbox_backend,
                     args.out / f"{campaign_id}.json", trace=args.trace, canary=canary, fill_night=args.fill_night).run()

    start = time.perf_counter()
    metrics: dict[str, dict] = {}
    failed = []
    for campaign_id, result in _results(jobs, work, args.concurrency):
        if result is None:
            failed.append(campaign_id)
        else:
            metrics[campaign_id] = result
            print(f"{campaign_id}: {result['stations_passed']}/{result['stations_total']} stations passed; "
                  f"{result['interventions']} interventions", flush=True)
        write_summary(args.out, agent, metrics, args.campaigns, time.perf_counter() - start,
                      canary=canary, fill_night=args.fill_night)
    if failed:
        raise ValueError("Campaign execution failed: " + ", ".join(failed))


def _panel(args: argparse.Namespace) -> None:
    episodes = build_panel(args.seed_start, args.per_domain, args.domains)
    agent, sha, backend = _arm(args)
    jobs = {f"panel-{spec.seed}": spec for spec in episodes}
    by_domain: dict[str, dict[str, dict]] = {d: {} for d in PANEL_DOMAINS if d in args.domains}
    for domain in by_domain:
        (args.out / domain).mkdir()

    def work(episode_id, spec):
        path = args.out / spec.domain / f"{episode_id}.json"
        return PanelEpisode(episode_id, spec, agent, sha, backend, path).run()

    start = time.perf_counter()
    failed = []
    for episode_id, result in _results(jobs, work, args.concurrency):
        if result is None:
            failed.append(episode_id)
        else:
            by_domain[result["domain"]][episode_id] = result
            print(f"{episode_id}: {result['domain']} score={result['score']:.3f}; "
                  f"passed={result['passed']}; intervention={result['intervention']}", flush=True)
    write_panel_summary(args.out, agent, by_domain, args.per_domain, time.perf_counter() - start)
    if failed:
        raise ValueError("Panel execution failed: " + ", ".join(failed))


def _named_arm(value: str) -> tuple[str, Path]:
    name, separator, directory = value.partition("=")
    if not separator or not name.strip() or not directory.strip():
        raise argparse.ArgumentTypeError("Expected --arm NAME=DIR with a nonempty name and directory.")
    return name.strip(), Path(directory)


def _comma_list(value: str) -> tuple[str, ...]:
    values = tuple(item.strip() for item in value.split(","))
    if not all(values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Expected a comma-separated list with distinct, nonempty items.")
    return values


def _backend_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--agent", choices=("scripted", "openai", "azure_openai"), required=True)
    parser.add_argument("--concurrency", type=_positive_int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", help="OpenAI-compatible base URL, including /v1 where required.")
    parser.add_argument("--model", help="OpenAI model or Azure deployment name.")
    parser.add_argument("--api-key-env", help="Name of the environment variable that contains the key.")
    parser.add_argument("--adapter", help="Adapter identity recorded in replay metadata.")
    parser.add_argument("--name", help="Arm display name; defaults to the model or scripted.")
    parser.add_argument("--eval-only", action="store_true", help="Mark outputs as evaluation-only.")
    parser.add_argument("--git-sha", help="Full source commit SHA for a checkout archived without .git.")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--timeout", type=_timeout, default=180.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-output-tokens", type=_positive_int)


def main() -> None:
    parser = argparse.ArgumentParser(description=DISCLOSURE)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run an overnight arm or a station-filtered canary.")
    _backend_options(run)
    run.add_argument("--campaigns", type=_positive_int, default=1)
    run.add_argument("--seed-start", type=int, help="Defaults to 6557000 for campaigns or 6559900 for canaries.")
    run.add_argument("--sandbox-backend", help="Halo isolated sandbox backend for Manual2Driver.")
    run.add_argument("--station-filter", type=_comma_list, help="Canary: comma-separated station IDs, in shift order.")
    run.add_argument("--max-stations", type=_positive_int, help="Canary: cap the station count after filtering.")
    run.add_argument("--fill-night", action="store_true", help="Cycle the station queue until 08:00 or the station cap.")
    run.add_argument("--trace", action="store_true", help="Record raw chat turns for the shift.")
    panel = commands.add_parser("panel", help="Run independent single-station episodes with raw traces.")
    _backend_options(panel)
    panel.add_argument("--domains", type=_comma_list, default=PANEL_DOMAINS,
                       help="Comma-separated selection from " + ",".join(PANEL_DOMAINS) + ".")
    panel.add_argument("--per-domain", type=_positive_int, default=1)
    panel.add_argument("--seed-start", type=int, default=PANEL_SEEDS.start)
    compare = commands.add_parser("compare", help="Compare replay arms on shared TRAIN seeds without inference.")
    compare.add_argument("--arm", action="append", required=True, metavar="NAME=DIR", type=_named_arm)
    compare.add_argument("--out", type=Path, required=True)
    headline = commands.add_parser("headline", help="Write a short result from compare.json without inference.")
    headline.add_argument("--compare", type=Path, required=True, metavar="DIR")
    headline.add_argument("--out", type=Path, required=True, metavar="HEADLINE.md")
    args = parser.parse_args()
    if args.command == "compare":
        try:
            report = compare_arms(args.arm, args.out)
        except (ValueError, OSError) as exc:
            compare.error(str(exc))
        print(DISCLOSURE)
        print(f"Shared {report['pair_unit']} seeds: n={report['paired_n']}; "
              f"model failure rows: {report['failure_rows']}.")
        return
    if args.command == "headline":
        try:
            write_headline(args.compare, args.out)
        except (ValueError, OSError) as exc:
            headline.error(str(exc))
        print(DISCLOSURE)
        return
    subcommand = panel if args.command == "panel" else run
    if args.retries < 0:
        subcommand.error("--retries must be nonnegative.")
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        subcommand.error("--temperature must be in [0, 2].")
    if args.base_url and args.agent != "openai":
        subcommand.error("--base-url is only for --agent openai.")
    try:
        (_panel if args.command == "panel" else _run)(args)
    except (ValueError, OSError) as exc:
        subcommand.error(str(exc))


if __name__ == "__main__":
    main()
