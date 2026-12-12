"""Pair recorded TRAIN replays without running an agent or an environment."""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from .backend import decode_json, json_text
from .replay import atomic_write, write_json
from .schedule import CAMPAIGN_SEEDS, CANARY_SEEDS, DISCLOSURE, PANEL_SEEDS


_REPLAY_NAME = re.compile(r"(overnight|canary|panel)-([0-9]+)\.json")
_IMAGE_URL = re.compile(r"data:image/[^\s,]+,[A-Za-z0-9+/=_%-]+", re.IGNORECASE)
_STATION_COUNTS = ("faults_injected", "faults_detected", "faults_recovered", "safety_violations", "tokens_in", "tokens_out")
_STATION_TIMES = ("instrument_s", "wall_s")
_MODES = ("default", "fill_night", "canary", "panel")


def _discover(root: Path) -> tuple[str, dict[int, Path]]:
    if not root.is_dir():
        raise ValueError(f"Not a replay directory: {root}")
    paths = {}
    family = None
    for pattern in ("overnight-*.json", "canary-*.json", "panel-*.json", "*/panel-*.json"):
        for path in sorted(root.glob(pattern)):
            match = _REPLAY_NAME.fullmatch(path.name)
            if match is None or not path.is_file():
                raise ValueError(f"Invalid replay filename: {path}")
            kind, seed_text = match.groups()
            seed = int(seed_text)
            bounds = {"overnight": CAMPAIGN_SEEDS, "canary": CANARY_SEEDS, "panel": PANEL_SEEDS}[kind]
            if seed not in bounds:
                raise ValueError(f"Replay seed is outside the {kind} TRAIN reservation: {path}")
            if family is not None and family != kind:
                raise ValueError(f"An arm must use a single replay kind: {root}")
            if seed in paths:
                raise ValueError(f"Duplicate replay seed {seed} in {root}")
            family = kind
            paths[seed] = path
    if family is None:
        raise ValueError(f"No overnight, canary or panel replays found in {root}")
    return family, paths


def _read_replay(path: Path, family: str, seed: int) -> tuple[dict, str, list[tuple[dict, dict]]]:
    replay = decode_json(path.read_bytes())
    panel = family == "panel"
    identity = "episode_id" if panel else "campaign_id"
    schema = "labos-panel/1" if panel else "labos-overnight/1"
    if (not isinstance(replay, dict) or replay.get("schema") != schema or replay.get("state") != "complete"
            or replay.get(identity) != f"{family}-{seed}" or replay.get("disclosure") != DISCLOSURE):
        raise ValueError(f"Expected a complete {schema} replay matching its filename and disclosure: {path}")
    mode = "panel" if panel else replay.get("run_kind", "default")
    modes = {"panel": ("panel",), "canary": ("canary",), "overnight": ("default", "fill_night")}
    if mode not in modes[family]:
        raise ValueError(f"Unexpected schedule mode {mode!r}: {path}")
    schedule = [replay["station"]] if panel else replay["schedule"]
    results = [replay["result"]] if panel else replay["stations"]
    bounds = {"overnight": CAMPAIGN_SEEDS, "canary": CANARY_SEEDS, "panel": PANEL_SEEDS}[family]
    station_ids = set()
    pairs = []
    for spec, result in zip(schedule, results, strict=True):
        if (spec["station"] in station_ids or spec["station"] != result["station"]
                or spec["seed"] != result["seed"] or spec["domain"] != result["domain"]
                or type(spec["seed"]) is not int or spec["seed"] not in bounds
                or (panel and spec["seed"] != seed)):
            raise ValueError(f"Inconsistent station identity or non-TRAIN station seed: {path}")
        if _bench(spec) != _bench(result):
            raise ValueError(f"Station bench does not match its schedule: {path}")
        station_ids.add(spec["station"])
        pairs.append((spec, result))
    if not pairs:
        raise ValueError(f"Replay has no completed visits: {path}")
    return replay, mode, pairs


def _bench(station: dict) -> str:
    # Legacy and panel station IDs are the canonical bench IDs.
    return station.get("bench", station["station"])


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass
class _Totals:
    counts: Counter = field(default_factory=Counter)
    reasons: Counter = field(default_factory=Counter)

    def add(self, station: dict) -> None:
        self.counts.update(stations_attempted=1, stations_passed=int(station["passed"]),
                           interventions=int(station["intervention"]))
        self.counts.update({key: station[key] for key in (*_STATION_COUNTS, *_STATION_TIMES)})
        if station["intervention"]:
            self.reasons[station.get("intervention_reason") or "Unspecified intervention"] += 1

    def report(self) -> dict:
        c = self.counts
        return {**{key: c[key] for key in ("stations_attempted", "stations_passed", "interventions", *_STATION_COUNTS)},
                "station_pass_rate": _rate(c["stations_passed"], c["stations_attempted"]),
                "fault_recovery_rate": _rate(c["faults_recovered"], c["faults_injected"]),
                "instrument_hours": round(c["instrument_s"] / 3600, 6), "station_wall_s": round(c["wall_s"], 6),
                "interventions_by_reason": dict(sorted(self.reasons.items()))}


def _repeated_rejection(events: list[dict]) -> bool:
    previous = {}
    for event in events:
        if event["kind"] != "observation":
            continue
        tool, reply = event["tool"], event["result"]
        if reply.get("ok") is False and (error := reply.get("error")):
            if previous.get(tool) == error:
                return True
            previous[tool] = error
        else:
            previous.pop(tool, None)
    return False


def _failure_tag(station: dict, events: list[dict]) -> str:
    reason = (station.get("intervention_reason") or "").lower()
    if station["safety_violations"] or station.get("irreversible_damage"):
        return "safety_violation"
    if "sandbox unavailable" in reason:
        return "isolation_unavailable"
    if "unparsable" in reason or any(e.get("consecutive", 0) >= 3 for e in events if e["kind"] == "model_error"):
        return "parse_failure"
    if "endpoint failed" in reason:
        return "transport_error"
    if _repeated_rejection(events):
        return "repeated_rejected_action"
    if "budget" in reason or "shift deadline" in reason or any(e.get("timing", {}).get("truncated") for e in events):
        return "budget_exhausted"
    if station["faults_recovered"] < station["faults_injected"]:
        return "unrecovered_fault"
    if "emergency stop" in reason:
        return "emergency_stop"
    if not station.get("submitted"):
        return "no_submission"
    if not station.get("valid_submission", station["submitted"]):
        return "invalid_submission"
    return "wrong_answer" if not station["passed"] else "intervention"


def _without_images(value):
    if isinstance(value, str):
        return _IMAGE_URL.sub("[image omitted]", value)
    if isinstance(value, dict):
        return {key: _without_images(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_images(item) for item in value]
    return value


def _operation_evidence(turns: list[dict], events: list[dict]) -> tuple[list[dict], list[dict]]:
    # One event is emitted per completed model turn, before its calls. This also
    # associates ScreenCheck text actions, which have no call IDs.
    answered = [turn for turn in turns if "assistant" in turn]
    recent = [index for index, turn in enumerate(answered) if turn["assistant"] is not None][-3:]
    last_turns = {index: {**answered[index], "executed_tool_calls": []} for index in recent}
    response_index = -1
    current, last_call = None, None
    calls = deque(maxlen=3)
    for event in events:
        kind = event["kind"]
        if kind == "model_response" and event.get("purpose") == "operate":
            response_index += 1
            current = last_turns.get(response_index)
            last_call = None
        elif kind == "tool_call":
            last_call = {key: event[key] for key in ("tool", "arguments", "tool_call_id") if key in event}
            calls.append(last_call)
            if current is not None:
                current["executed_tool_calls"].append(last_call)
        elif kind == "observation" and last_call is not None:
            result = event["result"]
            last_call["outcome"] = {key: result[key] for key in ("ok", "done", "error", "submission_error")
                                    if key in result}
            last_call = None
    return _without_images(list(last_turns.values())), _without_images(list(calls))


def _write_failures(stream: TextIO, name: str, path: Path, root: Path, seed: int, paired: bool,
                    replay: dict, pairs: list[tuple[dict, dict]]) -> int:
    failed = {result["station"]: (spec, result) for spec, result in pairs
              if not result["passed"] or result["intervention"]}
    if not failed:
        return 0
    events = defaultdict(list)
    for event in replay["events"]:
        if event["station"] in failed:
            events[event["station"]].append(event)
    turns = {conversation["station"]: conversation["turns"] for conversation in replay.get("transcript", ())
             if conversation["purpose"] == "operate" and conversation["station"] in failed}
    for station, (spec, result) in failed.items():
        station_events = events[station]
        last_turns, calls = _operation_evidence(turns.get(station, []), station_events)
        row = {"disclosure": DISCLOSURE, "arm": name, "agent": replay["agent"], "paired": paired,
               "replay": path.relative_to(root).as_posix(), "seed": seed,
               "git_sha": replay["git_sha"], "pair_unit": "episode" if "episode_id" in replay else "campaign",
               "bench": _bench(spec), "station": station, "station_seed": result["seed"],
               "fault": spec["faults"], "native_faults": spec.get("native_faults"),
               "faults_injected": result["faults_injected"], "faults_recovered": result["faults_recovered"],
               "passed": result["passed"], "intervention": result["intervention"],
               "intervention_reason": result.get("intervention_reason"), "failure_tag": _failure_tag(result, station_events),
               "trace_available": station in turns, "last_assistant_turns": last_turns, "last_tool_calls": calls}
        stream.write(json_text(row) + "\n")
    return len(failed)


def _no_m2d_success(replay: dict, kept: list[dict]) -> bool:
    notebook = {note["station"] for note in replay["notebook"]}
    return (bool(kept) and bool(replay["morning_report"])
            and (replay.get("run_kind") != "fill_night" or replay.get("stop_reason") == "shift_deadline")
            and all(s["passed"] and not s["intervention"] and not s["safety_violations"] and s["station"] in notebook
                    for s in kept))


def _arm_report(name: str, root: Path, family: str, paths: dict[int, Path], paired: set[int],
                panel_identity: dict[int, str], stream: TextIO) -> tuple[str, dict]:
    full, no_m2d = _Totals(), _Totals()
    benches: dict[str, _Totals] = defaultdict(_Totals)
    mode, agent = None, None
    git_shas = set()
    successes = successes_no_m2d = 0
    failure_rows = paired_failure_rows = 0
    shift = Counter()
    for seed, path in sorted(paths.items()):
        replay, run_mode, pairs = _read_replay(path, family, seed)
        if mode is not None and mode != run_mode:
            raise ValueError(f"An arm must use one schedule mode: {root}")
        if agent is not None and agent != replay["agent"]:
            raise ValueError(f"An arm must use one agent identity: {root}")
        mode, agent = run_mode, replay["agent"]
        in_pair = seed in paired
        if agent["kind"] != "scripted":
            count = _write_failures(stream, name, path, root, seed, in_pair, replay, pairs)
            failure_rows += count
            paired_failure_rows += count if in_pair else 0
        if not in_pair:
            continue
        git_shas.add(replay["git_sha"])
        kept = []
        for spec, result in pairs:
            bench = _bench(spec)
            if mode == "panel" and panel_identity.setdefault(seed, bench) != bench:
                raise ValueError(f"Panel seed {seed} refers to different benches across arms.")
            full.add(result)
            benches[bench].add(result)
            if result["domain"] != "manual2driver":
                no_m2d.add(result)
                kept.append(result)
        if mode != "panel":
            metrics = replay["metrics"]
            successes += metrics["success"]
            successes_no_m2d += _no_m2d_success(replay, kept)
            idle = metrics.get("idle_hours")
            if idle is None:
                idle = next(event["idle_s"] for event in reversed(replay["events"]) if event["kind"] == "shift_end") / 3600
            shift.update(sim_hours_covered=metrics.get("sim_hours_covered", replay["sim_hours_budget"] - idle),
                         idle_hours=idle, run_wall_clock_s=metrics["wall_clock_s"],
                         run_tokens_in=metrics["tokens_in"], run_tokens_out=metrics["tokens_out"])
    full_report, no_m2d_report = full.report(), no_m2d.report()
    if mode != "panel":
        for report, count in ((full_report, successes), (no_m2d_report, successes_no_m2d)):
            report.update(campaigns_successful=count, campaign_success_rate=_rate(count, len(paired)))
        full_report.update({key: round(value, 6) for key, value in shift.items()})
    return mode, {"name": name, "agent": agent, "git_shas": sorted(git_shas), "replays": len(paths),
                  "paired_n": len(paired), "unmatched_n": len(paths) - len(paired),
                  "full": full_report, "no_m2d": no_m2d_report,
                  "benches": {bench: totals.report() for bench, totals in sorted(benches.items())},
                  "failure_rows": failure_rows, "paired_failure_rows": paired_failure_rows}


def _cell(text: str) -> str:
    return " ".join(text.splitlines()).replace("|", "\\|").replace("\u2014", " - ")


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate:.1%}"


def _markdown(report: dict) -> str:
    lines = ["# Paired replay comparison", "", DISCLOSURE, "",
             f"Shared {report['pair_unit']} seeds: **n={report['paired_n']}**.",
             "Only shared seeds contribute to these tables. Different schedule modes are shown separately; "
             "equal campaign seeds do not imply equal station visit counts or cross-mode comparability.",
             "No-M2D excludes Manual2Driver visits, not campaigns. Station wall time excludes campaign-wide work.", ""]
    for group in report["groups"]:
        lines.extend((f"## {group['schedule_mode'].replace('_', '-')} schedule", "",
                      "| Arm | Subtotal | Paired n | Campaigns successful | Visits passed | Pass rate | "
                      "Instrument-h | Station wall s | Run wall s | Faults recovered/injected | Interventions | Safety violations |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"))
        for arm in group["arms"]:
            for key, label in (("full", "Full"), ("no_m2d", "No M2D")):
                s = arm[key]
                success = "n/a" if "campaigns_successful" not in s else f"{s['campaigns_successful']}/{arm['paired_n']}"
                wall = f"{s['run_wall_clock_s']:.3f}" if "run_wall_clock_s" in s else "n/a"
                lines.append(f"| {_cell(arm['name'])} | {label} | {arm['paired_n']} | {success} | "
                             f"{s['stations_passed']}/{s['stations_attempted']} | {_percent(s['station_pass_rate'])} | "
                             f"{s['instrument_hours']:.3f} | {s['station_wall_s']:.3f} | {wall} | "
                             f"{s['faults_recovered']}/{s['faults_injected']} | {s['interventions']} | {s['safety_violations']} |")
        lines.extend(("", "### Per-bench outcomes", "",
                      "| Arm | Bench | Visits passed | Pass rate | Faults recovered/injected | Recovery rate |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"))
        for arm in group["arms"]:
            for bench, s in arm["benches"].items():
                lines.append(f"| {_cell(arm['name'])} | {_cell(bench)} | {s['stations_passed']}/{s['stations_attempted']} | "
                             f"{_percent(s['station_pass_rate'])} | {s['faults_recovered']}/{s['faults_injected']} | "
                             f"{_percent(s['fault_recovery_rate'])} |")
        lines.extend(("", "### Interventions by reason", "",
                      "| Arm | Reason | Full | No M2D |", "| --- | --- | ---: | ---: |"))
        for arm in group["arms"]:
            for reason, count in arm["full"]["interventions_by_reason"].items():
                kept = arm["no_m2d"]["interventions_by_reason"].get(reason, 0)
                lines.append(f"| {_cell(arm['name'])} | {_cell(reason)} | {count} | {kept} |")
        lines.append("")
    lines.append(f"`failures.jsonl` contains {report['failure_rows']} model-only failures or interventions, "
                 f"including {report['paired_failure_rows']} on shared seeds. Evidence is not training data.")
    return "\n".join(lines) + "\n"


def compare_arms(arms: list[tuple[str, Path]], out: Path) -> dict:
    """Write paired metrics and model station evidence from completed replay directories."""
    if len(arms) < 2 or len({name for name, _ in arms}) != len(arms):
        raise ValueError("Provide at least two --arm NAME=DIR options with distinct names.")
    inputs = [(name, root, *_discover(root)) for name, root in arms]
    families = {family for _, _, family, _ in inputs}
    if len(families) != 1:
        raise ValueError("Compare overnight campaigns, canaries or panel episodes separately.")
    family, = families
    paired = set.intersection(*(set(paths) for _, _, _, paths in inputs))
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("--out must be a new or empty directory; no comparison will be overwritten.")
    out.mkdir(parents=True, exist_ok=True)
    panel_identity: dict[int, str] = {}
    groups = defaultdict(list)
    # Each input is read once; only counters and streamed failure evidence survive a replay.
    staging = out / ".failures.jsonl.tmp"
    try:
        with staging.open("x", encoding="utf-8", newline="\n") as stream:
            for name, root, _, paths in inputs:
                mode, arm = _arm_report(name, root, family, paths, paired, panel_identity, stream)
                groups[mode].append(arm)
        report = {"schema": "labos-overnight-compare/1", "disclosure": DISCLOSURE,
                  "pair_unit": "episode" if family == "panel" else "campaign",
                  "paired_n": len(paired), "paired_seeds": sorted(paired),
                  "groups": [{"schedule_mode": mode, "arms": groups[mode]} for mode in _MODES if mode in groups],
                  "failure_rows": sum(arm["failure_rows"] for group in groups.values() for arm in group),
                  "paired_failure_rows": sum(arm["paired_failure_rows"] for group in groups.values() for arm in group)}
        write_json(out / "compare.json", report)
        atomic_write(out / "COMPARE.md", _markdown(report))
        staging.replace(out / "failures.jsonl")
    finally:
        staging.unlink(missing_ok=True)
    return report
