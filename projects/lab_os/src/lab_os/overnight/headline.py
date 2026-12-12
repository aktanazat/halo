"""Render a short result from a recorded overnight comparison."""

from __future__ import annotations

import json
from pathlib import Path

from .replay import atomic_write
from .schedule import DISCLOSURE


_TITLES = {"default": "Default schedule", "fill_night": "Fill-night schedule",
           "canary": "Short diagnostic schedule", "panel": "Single-station panel"}


def _result(passed: int, attempted: int, rate: float | None) -> str:
    return f"{passed}/{attempted} ({rate:.1%})" if rate is not None else "n/a"


def write_headline(compare_dir: Path, out: Path) -> None:
    source = compare_dir / "compare.json"
    report = json.loads(source.read_bytes())
    if not isinstance(report, dict) or report.get("schema") != "labos-overnight-compare/1":
        raise ValueError(f"Expected labos-overnight-compare/1 in {source}.")

    seeds = ", ".join(map(str, report["paired_seeds"])) or "none"
    n = report["paired_n"]
    lines = ["# Overnight results", "", f"**Paired {report['pair_unit']} seeds: n={n}.** Seeds: {seeds}."]
    if not n:
        lines.extend(("", "No shared seeds, so there are no paired results to report."))
    for group in report["groups"]:
        lines.extend(("", f"## {_TITLES[group['schedule_mode']]}", "",
                      "| Arm | Campaigns successful | Station visits passed | Faults recovered / injected | "
                      "Interventions | Simulated instrument-hours |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"))
        for arm in group["arms"]:
            name = " ".join(arm["name"].split()).replace("|", r"\|").replace("—", "-")
            full = arm["full"]
            campaign = _result(full.get("campaigns_successful", 0), arm["paired_n"],
                               full.get("campaign_success_rate"))
            visits = _result(full["stations_passed"], full["stations_attempted"], full["station_pass_rate"])
            faults = f"{full['faults_recovered']}/{full['faults_injected']}" if n else "n/a"
            interventions = str(full["interventions"]) if n else "n/a"
            hours = f"{full['instrument_hours']:.3f}" if n else "n/a"
            lines.append(f"| {name} | {campaign} | {visits} | {faults} | {interventions} | {hours} |")

    lines.extend(("", DISCLOSURE, "",
                  "Only shared seeds count. Schedules are shown separately: the same seed does not mean "
                  "the same number of station visits. Panels do not run full campaigns.", "",
                  "- **Manual2Driver:** It runs only in an isolated sandbox. If isolation is unavailable, "
                  "the visit still counts and is recorded as an intervention. There is no host fallback.",
                  "- **CSTR:** The continuous stirred-tank reactor uses the TRAIN split, not held-out cases.",
                  "- **Instrument time:** For some operations without reported times, the harness uses "
                  "nominal durations. The fill-night schedule tracks setup, handoff "
                  "and idle time separately. These are not hardware measurements.", ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(out, "\n".join(lines))
