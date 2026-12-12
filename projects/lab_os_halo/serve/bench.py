"""Benchmark OpenAI-compatible native tool serving on allocated TRAIN panels."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean, median
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, LabTask, compact
from lab_os.screencheck.env import SYSTEM_PROMPT as SCREEN_SYSTEM_PROMPT

if not __package__:
    # Preserve direct script invocation from the repository root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.tool_guard import check_calls, guarded_chat

CORE5_SUITES = ("hplc", "ppms", "potentiostat", "screencheck", "cstr")
SUITES = (*CORE5_SUITES, "manual2driver")
SEED_START, SEED_END = 6555000, 6557000
MAX_TURNS = 60
DIFFICULTY = "standard"
GRADE_VERSION = 1
TEMPLATE_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
REQUEST_PARAMS = {
    "temperature": 0,
    "top_p": 1.0,
    "repetition_penalty": 1.0,
    "max_tokens": 4096,
    "seed": 0,
    "stop_token_ids": [1, 106, 50],
    "tool_choice": "auto",
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False, "preserve_thinking": False},
}
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "cached_prompt_tokens")
SCREEN_JSON_INSTRUCTION = (
    'Reply with exactly one JSON object per turn: {"action": <name>, ...arguments}.'
)
SCREEN_NATIVE_INSTRUCTION = (
    "Make exactly one function call per turn. Do not output a JSON action as text."
)


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(dump(value).encode("utf-8")).hexdigest()


def read_panel(path):
    panel = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(panel, list) or not panel:
        raise ValueError("panel must be a nonempty JSON array")
    seen = set()
    for row in panel:
        if not isinstance(row, dict) or row.keys() != {"suite", "seed"}:
            raise ValueError("each panel row must contain suite and seed")
        suite, seed = row["suite"], row["seed"]
        if suite not in SUITES or type(seed) is not int or not SEED_START <= seed < SEED_END:
            raise ValueError(f"not an allocated TRAIN case: {row}")
        if (suite, seed) in seen:
            raise ValueError(f"duplicate panel case: {row}")
        seen.add((suite, seed))
    return panel


def image_part(task):
    image = task.image
    if not image or not image.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("ScreenCheck did not return a PNG")
    return {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode("ascii")},
    }


def initial_messages(task, suite):
    if suite == "screencheck":
        if SCREEN_SYSTEM_PROMPT.count(SCREEN_JSON_INSTRUCTION) != 1:
            raise ValueError("ScreenCheck system prompt changed; check the native tool adaptation")
        system = SCREEN_SYSTEM_PROMPT.replace(SCREEN_JSON_INSTRUCTION, SCREEN_NATIVE_INSTRUCTION)
        text = "Public episode briefing (verbatim JSON values):\n" + dump(task.briefing)
        content = [{"type": "text", "text": text}, image_part(task)]
    else:
        system = SYSTEM_PROMPT
        content = (
            TASK_PROMPTS[suite]
            + "\n\nInstrument briefing: "
            + json.dumps(compact(task.briefing), allow_nan=False)
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def request_chat(url, body, step):
    data = dump(body).encode("utf-8")
    step["request_bytes"] = len(data)
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=300) as response:
            payload = response.read()
    except HTTPError as exc:
        with exc:
            detail = exc.read(512).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    finally:
        step["latency_s"] = time.perf_counter() - started
    return json.loads(payload)


def token_count(value):
    return value if type(value) is int and value >= 0 else None


def request_step(url, body, step, *, tool_guard):
    attempts = []
    initial = None

    def post(request_body):
        nonlocal initial
        attempt = dict.fromkeys((*USAGE_FIELDS, "latency_s", "request_bytes"))
        attempts.append(attempt)
        payload = request_chat(url, request_body, attempt)
        usage = payload.get("usage") or {}
        for key in USAGE_FIELDS[:2]:
            attempt[key] = token_count(usage.get(key))
        attempt["cached_prompt_tokens"] = token_count(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        )
        if len(attempts) == 1:
            initial = payload
        return payload

    def observations(payload):
        return [
            error
            for choice in payload["choices"]
            for error in check_calls(body["tools"], choice["message"])
        ]

    try:
        if tool_guard:
            payload, step["guard"] = guarded_chat(post, body)
        else:
            payload = post(body)
            step["guard"] = {"first": observations(payload), "retried": False, "second": None}
        return payload
    finally:
        step.update(attempts[0])
        step["model_requests"] = len(attempts)
        for key in attempts[0]:
            values = [attempt[key] for attempt in attempts]
            step[f"total_{key}"] = None if None in values else sum(values)
        if len(attempts) > 1 and step["guard"] is None:
            step["guard"] = {"first": observations(initial), "retried": True, "second": None}


def parse_action(message, names):
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("expected exactly one native tool call")
    call = calls[0]
    if not isinstance(call, dict) or call.get("type") != "function" or not call.get("id"):
        raise ValueError("malformed native tool call")
    function = call["function"]
    if function["name"] not in names:
        raise ValueError(f"unknown tool: {function['name']!r}")
    arguments = json.loads(function["arguments"])
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be a JSON object")
    return call, arguments


def clock_hours(task, suite):
    if suite == "hplc":
        # Negate the remaining time so the clock increases during the episode.
        return -task.snapshot()["telemetry"]["time_min_remaining"] / 60
    if suite == "cstr":
        return task.snapshot()["telemetry"]["elapsed_s"] / 3600
    return None


def run_episode(case, url, model, *, tool_guard=False, m2d_sandbox=None):
    started = time.perf_counter()
    suite, seed = case["suite"], case["seed"]
    episode = {
        **case,
        "task_score": None,
        "n_steps": 0,
        "simulated_lab_hours": None,
        "error": None,
        "termination": None,
        "tool_schema_sha256": None,
        "safety_violation_count": None,
        "irreversible_damage": None,
        "guard_invalid_ending": False,
    }
    steps = []
    try:
        runner = None
        if suite == "manual2driver":
            if m2d_sandbox != "bubblewrap":
                raise ValueError("manual2driver requires --m2d-sandbox bubblewrap")
            from lab_os.drivers.chaos_fuzzer import HaloSandboxRunner

            runner = HaloSandboxRunner.from_backend(
                m2d_sandbox, allow_network=False, extra_ro_binds=[]
            )
            if not runner.executor.isolated:
                raise ValueError("manual2driver requires an isolated sandbox")
        task = LabTask(
            suite,
            seed,
            difficulty=DIFFICULTY,
            split="train",
            grade_version=GRADE_VERSION,
            fuzz_runner=runner,
        )
        initial_clock = clock_hours(task, suite)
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
        episode["tool_schema_sha256"] = digest(tools)
        messages = initial_messages(task, suite)
        body = {**REQUEST_PARAMS, "model": model, "tools": tools, "messages": messages}
        for turn in range(1, MAX_TURNS + 1):
            step = {
                **case,
                "turn": turn,
                "ttft_s": None,
                "env_step_s": None,
                "finish_reason": None,
                "guard": None,
            }
            steps.append(step)
            payload = request_step(url, body, step, tool_guard=tool_guard)
            (choice,) = payload["choices"]
            step["finish_reason"] = choice.get("finish_reason")
            message = choice["message"]
            call, arguments = parse_action(message, task.tool_names)
            name = call["function"]["name"]
            before_env = time.perf_counter()
            try:
                observation = task.call(name, arguments)
            finally:
                step["env_step_s"] = time.perf_counter() - before_env
            episode["n_steps"] += 1
            if task.done:
                break
            if turn < MAX_TURNS:
                messages.append(
                    {"role": "assistant", "content": message.get("content"), "tool_calls": [call]}
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": name,
                        "tool_call_id": call["id"],
                        "content": dump(observation),
                    }
                )
                if suite == "screencheck":
                    messages.append({"role": "user", "content": [image_part(task)]})
        episode["termination"] = "environment_done" if task.done else "turn_limit"
        final = task.finish()
        episode.update(
            {
                key: final[key]
                for key in ("task_score", "safety_violation_count", "irreversible_damage")
            }
        )
        if initial_clock is not None:
            episode["simulated_lab_hours"] = clock_hours(task, suite) - initial_clock
    except Exception as exc:
        episode.update(error=f"{type(exc).__name__}: {exc}", task_score=None, termination="error")
    if steps and (guard := steps[-1]["guard"]) is not None:
        episode["guard_invalid_ending"] = bool(
            guard["second"] if guard["retried"] else guard["first"]
        )
    episode["wall_s"] = time.perf_counter() - started
    return episode, steps


def percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    index = (len(sorted_values) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return sorted_values[lower] + (index - lower) * (sorted_values[upper] - sorted_values[lower])


def summarize(panel, episodes, steps, wall_s, args):
    scored = [row["task_score"] for row in episodes if row["task_score"] is not None]
    scores = defaultdict(list)
    schema_hashes = defaultdict(set)
    env_times = defaultdict(list)
    guard_counts = {
        case["suite"]: {
            "first_violations_by_kind": {},
            "retries": 0,
            "retry_successes": 0,
            "retry_failures": 0,
        }
        for case in panel
    }
    for row in episodes:
        if row["task_score"] is not None:
            scores[row["suite"]].append(row["task_score"])
        if row["tool_schema_sha256"] is not None:
            schema_hashes[row["suite"]].add(row["tool_schema_sha256"])
    for step in steps:
        if step["env_step_s"] is not None:
            env_times[step["suite"]].append(step["env_step_s"])
        guard = step["guard"]
        if guard is not None:
            counts = guard_counts[step["suite"]]
            by_kind = counts["first_violations_by_kind"]
            for violation in guard["first"]:
                kind = violation["kind"]
                by_kind[kind] = by_kind.get(kind, 0) + 1
            if guard["retried"]:
                counts["retries"] += 1
                counts["retry_successes" if guard["second"] == [] else "retry_failures"] += 1
    by_suite = {suite: fmean(values) for suite, values in scores.items()}
    latencies = sorted(step["latency_s"] for step in steps if step["latency_s"] is not None)
    total_latencies = sorted(
        step["total_latency_s"] for step in steps if step["total_latency_s"] is not None
    )
    total_fields = tuple(f"total_{key}" for key in USAGE_FIELDS)

    def usage(fields):
        totals = {key: sum(step[key] for step in steps if step[key] is not None) for key in fields}
        coverage = {key: sum(step[key] is not None for step in steps) for key in fields}
        prompt, completion = fields[:2]
        output_rate = (
            totals[completion] / wall_s if steps and coverage[completion] == len(steps) else None
        )
        combined_rate = (
            (totals[prompt] + totals[completion]) / wall_s
            if output_rate is not None and coverage[prompt] == len(steps)
            else None
        )
        return totals, coverage, output_rate, combined_rate

    totals, coverage, output_rate, combined_rate = usage(USAGE_FIELDS)
    all_totals, all_coverage, all_output_rate, all_combined_rate = usage(total_fields)
    simulated = [
        row["simulated_lab_hours"] for row in episodes if row["simulated_lab_hours"] is not None
    ]
    sim_hours = sum(simulated) if len(simulated) == len(episodes) else None
    gpu_cost = args.gpu_usd_per_hour * wall_s / 3600 if args.gpu_usd_per_hour is not None else None
    n_steps = sum(row["n_steps"] for row in episodes)
    complete = len(scored) == len(episodes)
    return {
        "harness": "replicated loop, not matched harness",
        "split": "train",
        "difficulty": DIFFICULTY,
        "grade_version": GRADE_VERSION,
        "panel_sha256": digest(panel),
        "model": args.model,
        "base_url": args.base_url,
        "concurrency": args.concurrency,
        "max_turns": MAX_TURNS,
        "campaign_episodes_per_suite": args.campaign,
        "request_params": REQUEST_PARAMS,
        "expected_template_revision": TEMPLATE_REVISION,
        "tool_guard": args.tool_guard,
        "tool_guard_by_suite": guard_counts,
        "m2d_sandbox": args.m2d_sandbox,
        "tool_schema_sha256_by_suite": {
            suite: sorted(values) for suite, values in schema_hashes.items()
        },
        "wall_s": wall_s,
        "episodes": len(episodes),
        "episodes_scored": len(scored),
        "all_episodes_scored": complete,
        "model_calls": len(latencies),
        "env_steps": n_steps,
        "model_requests": sum(step["model_requests"] for step in steps),
        "token_usage_reported_calls": coverage,
        **totals,
        "total_token_usage_reported_steps": all_coverage,
        **all_totals,
        "output_tokens_per_s": output_rate,
        "total_tokens_per_s": combined_rate,
        "all_attempt_output_tokens_per_s": all_output_rate,
        "all_attempt_tokens_per_s": all_combined_rate,
        "p50_step_latency_s": percentile(latencies, 0.5),
        "p95_step_latency_s": percentile(latencies, 0.95),
        "p50_total_step_latency_s": percentile(total_latencies, 0.5),
        "p95_total_step_latency_s": percentile(total_latencies, 0.95),
        "env_step_timing_by_suite": {
            suite: {
                "count": len(values),
                "p50_s": median(values),
                "p95_s": percentile(sorted(values), 0.95),
            }
            for suite, values in env_times.items()
        },
        "episodes_per_hour": len(scored) * 3600 / wall_s,
        "mean_task_score": fmean(scored) if scored else None,
        "mean_task_score_by_suite": by_suite,
        "episodes_scored_by_suite": {suite: len(values) for suite, values in scores.items()},
        "core5_mean_task_score": fmean(by_suite[suite] for suite in CORE5_SUITES)
        if complete and all(suite in by_suite for suite in CORE5_SUITES)
        else None,
        "gpu_usd_per_hour": args.gpu_usd_per_hour,
        "gpu_cost_usd": gpu_cost,
        "usd_per_episode": gpu_cost / len(scored) if gpu_cost is not None and scored else None,
        "usd_per_1k_steps": gpu_cost * 1000 / n_steps if gpu_cost is not None and n_steps else None,
        "simulated_lab_hours": sim_hours,
        "episodes_with_simulated_clock": len(simulated),
        "usd_per_lab_hour": gpu_cost / sim_hours if gpu_cost is not None and sim_hours else None,
        "lab_hour_note": "Not available for a mixed Core-5 run: only HPLC and CSTR expose comparable elapsed time."
        if sim_hours is None
        else "Requires a supplied GPU rate and positive simulated elapsed time.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="OpenAI API root, including /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--panel", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--concurrency", type=int)
    mode.add_argument(
        "--campaign",
        type=int,
        metavar="K",
        help="run K cases from each Core-5 suite concurrently, in panel order",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--gpu-usd-per-hour", type=float)
    parser.add_argument(
        "--tool-guard",
        action="store_true",
        help="re-prompt once when a model tool call violates its schema",
    )
    parser.add_argument(
        "--m2d-sandbox", choices=("bubblewrap",), help="required for Manual2Driver cases"
    )
    args = parser.parse_args(argv)
    if args.campaign is not None:
        if args.campaign < 1:
            parser.error("campaign size must be positive")
        if args.limit is not None:
            parser.error("--campaign cannot be combined with --limit")
    elif args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        parser.error("concurrency and limit must be positive")
    rate = args.gpu_usd_per_hour
    if rate is not None and (not math.isfinite(rate) or rate < 0):
        parser.error("GPU rate must be finite and nonnegative")
    panel = read_panel(args.panel)
    if args.campaign is None:
        panel = panel[: args.limit]
    else:
        remaining = dict.fromkeys(CORE5_SUITES, args.campaign)
        selected = []
        for case in panel:
            suite = case["suite"]
            if remaining.get(suite, 0) > 0:
                selected.append(case)
                remaining[suite] -= 1
        short_suites = ", ".join(suite for suite, count in remaining.items() if count)
        if short_suites:
            parser.error(
                f"--campaign {args.campaign} requires more panel cases for: {short_suites}"
            )
        panel = selected
        args.concurrency = len(panel)
    if any(case["suite"] == "manual2driver" for case in panel) and args.m2d_sandbox is None:
        parser.error("manual2driver requires --m2d-sandbox bubblewrap")
    url = args.base_url.rstrip("/") + "/chat/completions"
    args.out.mkdir(parents=True, exist_ok=True)
    episodes, steps = [], []
    started = time.perf_counter()
    with (
        (args.out / "episodes.jsonl").open("x", encoding="utf-8") as episode_file,
        (args.out / "steps.jsonl").open("x", encoding="utf-8") as step_file,
        (args.out / "summary.json").open("x", encoding="utf-8") as summary_file,
        ThreadPoolExecutor(max_workers=args.concurrency) as pool,
    ):
        for episode, trace in pool.map(
            lambda case: run_episode(
                case,
                url,
                args.model,
                tool_guard=args.tool_guard,
                m2d_sandbox=args.m2d_sandbox,
            ),
            panel,
        ):
            episodes.append(episode)
            steps.extend(trace)
            episode_file.write(dump(episode) + "\n")
            step_file.writelines(dump(step) + "\n" for step in trace)
        summary = summarize(panel, episodes, steps, time.perf_counter() - started, args)
        summary_file.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["all_episodes_scored"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
