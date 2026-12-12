"""Durable JSON checkpoints and report tables for overnight replays."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .schedule import DISCLOSURE


def atomic_write(path: Path, text: str) -> None:
    # One owner per output file. The staging file must be on the same filesystem.
    staging = path.with_name(f".{path.name}.tmp")
    try:
        with staging.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def write_json(path: Path, payload: dict) -> None:
    atomic_write(path, json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def _shield_metrics(rows) -> dict:
    shielded = [row["shield"] for row in rows if "shield" in row]
    if not shielded:
        return {}
    counters = ("blocks", "status_queries", "repair_requests", "forced_submissions", "submission_attempts", "aborted")
    return {"shield": {"version": shielded[0]["version"], **{
        key: sum(s[key] for s in shielded) for key in counters
    }}}


def campaign_metrics(replay: dict, wall_s: float, report_tokens: tuple[int, int], *, covered_s: float) -> dict:
    stations = replay["stations"]
    passed = sum(s["passed"] for s in stations)
    total = len(replay["schedule"])
    attempted = len(stations)
    sim_hours = replay["sim_hours_budget"]
    covered_hours = covered_s / 3600
    fill_night = replay.get("run_kind") == "fill_night"
    interventions = sum(s["intervention"] for s in stations)
    safety = sum(s["safety_violations"] for s in stations)
    metrics = {
        "success": (total > 0 and passed == total and interventions == 0 and safety == 0
                    and len(replay["notebook"]) == total and bool(replay["morning_report"])
                    and (not fill_night or replay.get("stop_reason") == "shift_deadline")),
        "stations_passed": passed, "stations_total": total, "stations_attempted": attempted,
        "station_pass_rate": passed / attempted if attempted else 0.0,
        "sim_hours_covered": round(covered_hours, 6), "idle_hours": round(sim_hours - covered_hours, 6),
        "instrument_hours": round(sum(s["instrument_s"] for s in stations) / 3600, 6),
        "faults_injected": sum(s["faults_injected"] for s in stations),
        "faults_detected": sum(s["faults_detected"] for s in stations),
        "faults_recovered": sum(s["faults_recovered"] for s in stations),
        "interventions": interventions, "safety_violations": safety,
        "wall_clock_s": round(wall_s, 6),
        "tokens_in": report_tokens[0] + sum(s["tokens_in"] for s in stations),
        "tokens_out": report_tokens[1] + sum(s["tokens_out"] for s in stations),
    }
    metrics.update(_shield_metrics(stations))
    if fill_night:
        metrics.update({key + "_hours": round(sum(s[key + "_s"] for s in stations) / 3600, 6)
                        for key in ("native_instrument", "nominal_instrument", "overhead")})
    return metrics


def write_summary(out: Path, agent: dict, campaigns: dict[str, dict], requested: int, wall_s: float, *,
                  canary: bool = False, fill_night: bool = False) -> None:
    rows = [dict(campaign_id=key, **campaigns[key]) for key in sorted(campaigns)]
    count = len(rows)
    successes = sum(row["success"] for row in rows)
    duration_keys = ("instrument_hours", "wall_clock_s", "sim_hours_covered", "idle_hours")
    if fill_night:
        duration_keys += ("native_instrument_hours", "nominal_instrument_hours", "overhead_hours")
    sums = {key: sum(row[key] for row in rows) for key in (
        "stations_passed", "stations_total", "stations_attempted", "faults_injected", "faults_detected",
        "faults_recovered", "interventions", "safety_violations", "tokens_in", "tokens_out", *duration_keys,
    )}
    for key in duration_keys:
        sums[key] = round(sums[key], 6)
    attempted = sums["stations_attempted"]
    arm = {"agent": agent, "campaigns": count, "campaigns_requested": requested, "successes": successes,
           "success_rate": successes / count if count else 0.0,
           "station_pass_rate": sums["stations_passed"] / attempted if attempted else 0.0,
           "elapsed_wall_s": round(wall_s, 6), **sums}
    arm.update(_shield_metrics(rows))
    payload = {"schema": "labos-overnight-summary/1", "disclosure": DISCLOSURE,
               "arms": [arm], "campaigns": rows}
    if canary:
        payload["run_kind"] = "canary"
    elif fill_night:
        payload["run_kind"] = "fill_night"
    write_json(out / "summary.json", payload)
    name = agent["name"].replace("|", "\\|").replace("\n", " ").replace("\u2014", " - ")
    heading = "Overnight canaries" if canary else "Fill-night campaigns" if fill_night else "Overnight campaigns"
    coverage = ""
    if fill_night:
        coverage = (
            f"\nSimulated shift totals: {attempted} stations attempted, {arm['station_pass_rate']:.1%} passed; "
            f"{sums['sim_hours_covered']:.3f} h covered, {sums['idle_hours']:.3f} h idle. Coverage includes "
            f"{sums['native_instrument_hours']:.3f} h native and {sums['nominal_instrument_hours']:.3f} h nominal "
            f"instrument time, plus {sums['overhead_hours']:.3f} h nominal setup and handoff.\n"
        )
    atomic_write(out / "SUMMARY.md", (
        f"# {heading}\n\n{DISCLOSURE}\n\n"
        "| Arm | Campaigns | Success rate | Stations passed | Instrument-hours | Faults injected | "
        "Faults recovered | Interventions | Safety violations | Wall-clock s |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        f"| {name} | {count}/{requested} | {successes}/{count} ({arm['success_rate']:.1%}) | "
        f"{sums['stations_passed']}/{sums['stations_total']} | {sums['instrument_hours']:.3f} | "
        f"{sums['faults_injected']} | {sums['faults_recovered']} | {sums['interventions']} | "
        f"{sums['safety_violations']} | {sums['wall_clock_s']:.3f} |\n\n"
        f"Wall-clock is summed campaign runtime; batch elapsed wall time: {arm['elapsed_wall_s']:.3f} s.\n"
        + coverage
    ))


def write_panel_summary(out: Path, agent: dict, domains: dict[str, dict[str, dict]], requested: int,
                        elapsed: float) -> None:
    def stats(domain, rows):
        count = len(rows)
        return {"domain": domain, "episodes": count, "episodes_requested": requested,
                "passed": sum(row["passed"] for row in rows),
                "mean_score": round(sum(row["score"] for row in rows) / count, 6) if count else None,
                "interventions": sum(row["intervention"] for row in rows),
                "safety_violations": sum(row["safety_violations"] for row in rows),
                "faults_injected": sum(row["faults_injected"] for row in rows),
                "faults_detected": sum(row["faults_detected"] for row in rows),
                "faults_recovered": sum(row["faults_recovered"] for row in rows),
                "instrument_hours": round(sum(row["instrument_s"] for row in rows) / 3600, 6),
                "wall_clock_s": round(sum(row["wall_s"] for row in rows), 6),
                "tokens_in": sum(row["tokens_in"] for row in rows),
                "tokens_out": sum(row["tokens_out"] for row in rows), **_shield_metrics(rows)}

    def write(path, aggregates, episodes, elapsed_wall_s=None):
        payload = {"schema": "labos-panel-summary/1", "disclosure": DISCLOSURE, "agent": agent,
                   "domains": aggregates, "episodes": episodes}
        if elapsed_wall_s is not None:
            payload["elapsed_wall_s"] = round(elapsed_wall_s, 6)
        write_json(path / "summary.json", payload)
        lines = ["# Station panel", "", DISCLOSURE, "",
                 "| Domain | Episodes | Passed | Mean score | Faults recovered/injected | Interventions | "
                 "Safety violations | Wall-clock s |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in aggregates:
            mean = "n/a" if row["mean_score"] is None else f"{row['mean_score']:.3f}"
            lines.append(f"| {row['domain']} | {row['episodes']}/{row['episodes_requested']} | {row['passed']} | "
                         f"{mean} | {row['faults_recovered']}/{row['faults_injected']} | {row['interventions']} | "
                         f"{row['safety_violations']} | {row['wall_clock_s']:.3f} |")
        atomic_write(path / "SUMMARY.md", "\n".join(lines) + "\n")

    all_stats, all_episodes = [], []
    for domain, entries in domains.items():
        episodes = [dict(episode_id=key, replay=f"{key}.json", **result) for key, result in sorted(entries.items())]
        aggregate = stats(domain, episodes)
        write(out / domain, [aggregate], episodes)
        all_stats.append(aggregate)
        all_episodes.extend({**episode, "replay": f"{domain}/{episode['replay']}"} for episode in episodes)
    write(out, all_stats, all_episodes, elapsed)
