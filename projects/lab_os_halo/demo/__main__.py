"""Run the Lab OS console from the repository root."""

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .display import DISCLOSURE, STATIONS, Console, number, text

DEMO_DIR = Path(__file__).resolve().parents[1] / "site/web/public/demos"
PACING = 0.26


def recording(target):
    bundled = target in STATIONS
    stem = "comparison" if target == "screencheck" else target
    path = DEMO_DIR / f"{stem}.json" if bundled else Path(target)
    with path.open(encoding="utf-8") as stream:
        source = json.load(stream)
    case = source.get("case")
    arms = source.get("arms")
    if isinstance(arms, dict):
        station, arm = source["suite"], arms["tuned"]
    elif isinstance(arms, list) and (bundled or source.get("source", {}).get("path")
                                     == "projects/lab_os_halo/exhibit/transcripts.js"):
        station = "screencheck"
        arm = next((item for item in arms if str(item.get("name", "")).endswith("merged LoRA")), {})
    elif isinstance(case, list) and case:
        station, arm = case[0], source
    else:
        raise ValueError(f"Not a supported instrument recording: {path.name}")
    if station not in STATIONS or not arm.get("steps"):
        raise ValueError(f"Not a supported instrument recording: {path.name}")
    label = ("Historical stock recording" if arms is None else "Earlier tuned TRAIN recording") if bundled else "Recorded episode"
    initial = arm.get("initial", source.get("initial_panel", {}))
    return station, label, source.get("goal"), initial, arm


def replay(console, target):
    targets = STATIONS if target == "lab-night" else (target,)
    for item in targets:
        station, label, goal, initial, arm = recording(item)
        console.start(station, f"{label}  |  playback clock", initial, goal=goal)
        console.pause(0.8)
        for step in arm["steps"]:
            console.step(step["tool"], step.get("args", step.get("arguments", {})),
                         {**step, "measurement": step.get("measurement", step.get("measure"))},
                         panel=step.get("panel"), budget=step.get("budget"),
                         readback=(step.get("readback") or {}).get("pending"),
                         assistant=step.get("assistant"))
            console.pause(PACING)
        passed, score = arm.get("passed"), arm.get("score")
        if passed is not None:
            outcome = "recorded pass" if passed else "recorded fail"
        elif arm["steps"][-1].get("done") is True:
            outcome = "recorded terminal"
        else:
            outcome = "ending not recorded"
        console.finish(outcome, f"{score:.3f}" if number(score) else "not recorded",
                       safety=arm.get("safety_violations"), detail=arm.get("reason"))
        console.pause(1.2)
    console.scorecard()
    return 0


def endpoint(value):
    url = urlsplit(value)
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise argparse.ArgumentTypeError("use an HTTP(S) endpoint without credentials, query or fragment")
    base = value.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        return base
    return base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"{self.format_usage()}{text(message, 300)}\n{DISCLOSURE}\n")


def main():
    parser = Parser(description="Operate or replay six simulated Lab OS instruments.", epilog=DISCLOSURE)
    modes = parser.add_subparsers(dest="mode", required=True)
    playback = modes.add_parser("replay", epilog=DISCLOSURE, help="Play committed or local recorded JSON")
    playback.add_argument("trajectory", help="lab-night, a station name, or a recording JSON path")
    playback.add_argument("--fast", action="store_true", help="Skip terminal waits; preserve cast pacing")
    online = modes.add_parser("live", epilog=DISCLOSURE, help="Call an OpenAI-compatible native-tool endpoint")
    online.add_argument("--endpoint", type=endpoint, default="http://127.0.0.1:8000")
    online.add_argument("--instrument", choices=("all", *STATIONS), default="all")
    online.add_argument("--seed", type=int, required=True)
    online.add_argument("--model", default="labos", help="Served model name")
    for mode in (playback, online):
        mode.add_argument("--cast", type=Path, help="Write a new asciinema v2 cast (no overwrite)")
    args = parser.parse_args()
    try:
        with Console(args.mode, args.cast, fast=getattr(args, "fast", False)) as console:
            if args.mode == "replay":
                return replay(console, args.trajectory)
            from .live import live

            return live(console, args)
    except KeyboardInterrupt:
        print(f"Interrupted.\n{DISCLOSURE}", file=sys.stderr)
        return 130
    except (ImportError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"{text(exc, 260)}\n{DISCLOSURE}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
