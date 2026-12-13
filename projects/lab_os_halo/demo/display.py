"""Terminal views and asciinema v2 output for observed simulator events."""

import json
import math
import os
import re
import sys
import time
from collections import deque
from contextlib import ExitStack

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
STATIONS = {
    "ppms": "PPMS", "potentiostat": "Potentiostat", "cstr": "CSTR",
    "hplc": "HPLC", "screencheck": "ScreenCheck", "manual2driver": "Manual2Driver",
}
WIDTH, HEIGHT = 108, 30
INK = {"title": "1;36", "ok": "32", "warning": "33", "error": "31", "quiet": "2"}

# Recordings are sanitized so model text cannot inject terminal control sequences
# or dump large blobs.
REDACT = re.compile(
    r"data:image/[^\s\"']+|"
    r"(?<![\w-])[A-Za-z0-9+/_-]{80,}={0,2}",
    re.IGNORECASE,
)


def text(value, limit=WIDTH):
    value = " ".join(str(value).replace("\u2014", "-").split())
    value = REDACT.sub("[redacted]", value)
    value = "".join(char if " " <= char <= "~" else "?" for char in value)
    return value if len(value) <= limit else value[:limit - 3] + "..."


def preview(value, depth=0):
    if isinstance(value, dict):
        if depth >= 2:
            return f"<{len(value)} fields>"
        fields = {}
        for key, item in value.items():
            label = str(key)
            if label.lower() in {"source", "code", "image", "screenshot", "png", "image_url", "image_data", "base64"}:
                fields[label] = "<omitted>"
                continue
            if label == "command" and isinstance(item, str):
                # Recorded wire line endings can also be literal escape sequences.
                item = re.sub(r"(?:[\r\n]|\\[rn])+\Z", "", item)
            fields[label] = preview(item, depth + 1)
        return fields
    if isinstance(value, (tuple, list)):
        return [preview(item, depth + 1) for item in value] if len(value) <= 8 else f"<{len(value)} items>"
    return text(value, 76) if isinstance(value, str) else value


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def reading(value, unit=""):
    if number(value):
        return f"{value:.5g}{unit}"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return value if value is not None else "-"


# Each tuple names a public panel field, its display label, and its units.
FIELDS = {
    "ppms": (("T_setpoint_K", "Setpoint", " K"), ("T_sample", "Sample", " K"),
             ("T_chamber", "Chamber", " K"), ("B_field", "Field", " T"),
             ("switch_state", "Switch", ""), ("settled", "Settled", "")),
    "potentiostat": (("E_min_V", "Window low", " V"), ("E_max_V", "Window high", " V"),
                     ("ocp_V", "Open circuit", " V"), ("scan_rate_V_s", "Scan", " V/s"),
                     ("output_enabled", "Output", ""), ("compliance_tripped", "Compliance trip", "")),
    "cstr": (("T", "Reactor", " K"), ("C_A", "Concentration", " mol/L"),
             ("coolant_K", "Coolant", " K"), ("jacket_duty", "Jacket duty", ""),
             ("elapsed_s", "Simulator clock", " s")),
    "hplc": (("flow_mL_min", "Flow", " mL/min"), ("pressure_bar", "Pressure", " bar"),
             ("column_temp_C", "Column", " C"), ("organic_phi", "Organic fraction", ""),
             ("time_min_remaining", "Simulator time left", " min"), ("equilibrated", "Equilibrated", "")),
    "screencheck": (("app", "App", ""), ("step", "UI step", ""), ("pending_assertion", "Pending check", "")),
    "manual2driver": (("family", "Instrument family", ""), ("probes_used", "Probes used", ""),
                      ("probe_budget", "Probe limit", ""), ("virtual_time_s", "Simulator clock", " s")),
}
TRENDS = {
    "ppms": ("T_sample", "Sample temperature", " K"),
    "cstr": ("T", "Reactor temperature", " K"),
    "hplc": ("pressure_bar", "Column pressure", " bar"),
}


class Console:
    def __init__(self, mode, cast, *, fast=False):
        self.mode = mode
        self.cast_path = cast
        self.fast = fast
        self.fullscreen = sys.stdout.isatty() and "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        self.resources = ExitStack()
        self.cast = None
        self.results = []

    def __enter__(self):
        self.started = time.monotonic()
        self.playback = 0.0
        if self.cast_path:
            self.cast = self.resources.enter_context(self.cast_path.open("x", encoding="utf-8", newline="\n"))
            self.cast.write(json.dumps({"version": 2, "width": WIDTH, "height": HEIGHT,
                                       "title": f"Lab console | {self.mode} | {DISCLOSURE}",
                                       "idle_time_limit": 2.5}) + "\n")
        return self

    def __exit__(self, *error):
        return self.resources.__exit__(*error)

    def _show(self, heading, lines, *, plain=None):
        header = [(f"LAB CONSOLE  |  {self.mode.upper()}  |  {heading}", "title"),
                  (DISCLOSURE, "quiet"), ("=" * WIDTH, "quiet")]
        if self.fullscreen or self.cast:
            colored = "\x1b[2J\x1b[H" + "\r\n".join(
                f"\x1b[{INK[style]}m{text(line)}\x1b[0m" if style else text(line)
                for line, style in header + lines
            )
            if self.fullscreen:
                print(colored, end="\r\n", flush=True)
            if self.cast:
                timestamp = self.playback if self.mode == "replay" else time.monotonic() - self.started
                self.cast.write(json.dumps([round(timestamp, 6), "o", colored]) + "\n")
                self.cast.flush()
        if not self.fullscreen:
            entries = header + lines if plain is None else plain
            print("\n".join(text(line, 180) for line, _ in entries), flush=True)

    def pause(self, seconds):
        if self.mode == "replay":
            self.playback += seconds
            if not self.fast:
                time.sleep(seconds)

    def start(self, station, origin, panel, *, goal=None, budget=None, readback=None):
        self.station, self.origin, self.goal = station, origin, goal
        self.panel, self.budget, self.readback = panel, budget, readback
        self.history, self.recent = deque(maxlen=24), deque(maxlen=3)
        self.turn = 0
        self._sample(panel)
        self._station_view([("Awaiting recorded actions" if self.mode == "replay" else "Awaiting model", "quiet")])

    def _sample(self, panel):
        trend = TRENDS.get(self.station)
        if trend and number(point := panel.get(trend[0])):
            self.history.append(point)

    def _telemetry(self):
        state = []
        for key, label, unit in FIELDS[self.station]:
            if key in self.panel:
                state.append(f"{label}: {reading(self.panel[key], unit)}")
        lines = [("  |  ".join(state[i:i + 3]), None) for i in range(0, len(state), 3)]
        if not lines:
            lines = [("No panel values available", "quiet")]
        if self.history:
            _, name, unit = TRENDS[self.station]
            low, high = min(self.history), max(self.history)
            scale = "._-^*#"
            trace = "".join(scale[round((len(scale) - 1) * (x - low) / (high - low))] if high != low else "-"
                            for x in self.history)
            lines.append((f"{name} history [{trace}]  range {reading(low, unit)} to {reading(high, unit)}", "quiet"))
        status = [f"Budget left: {reading(self.budget)}"] if self.budget is not None else []
        if self.readback is not None:
            status.append(f"Readback pending: {', '.join(map(str, self.readback)) or 'none'}")
        for key, label in (("quenched", "QUENCH"), ("thermal_alarm", "THERMAL ALARM"),
                           ("compliance_tripped", "COMPLIANCE TRIP"), ("irreversible_damage", "DAMAGE")):
            if self.panel.get(key) is True:
                status.append(label)
        if status:
            lines.append(("  |  ".join(status), "warning"))
        return lines

    def _station_view(self, latest):
        details = [(self.origin, "quiet")]
        if self.goal:
            details.append((f"Goal: {self.goal}", None))
        panel = self._telemetry()
        recent = list(self.recent)
        self._show(STATIONS[self.station], details + [("PUBLIC PANEL", "title")] + panel
                   + [("ACTION LOG", "title")] + recent + latest,
                   plain=latest + panel if self.turn else None)

    def step(self, tool, args, response, *, panel=None, budget=None, readback=None, assistant=None, latency=None):
        self.turn += 1
        if panel:
            self.panel = panel
            self._sample(panel)
        if budget is not None:
            self.budget = budget
        if readback is not None:
            self.readback = readback
        ok = response.get("ok")
        is_submission = tool == "submit_driver_and_checker"
        if is_submission:
            args = {"source": "<omitted>"} if args else {}
        badge = "OK" if ok is True else "REJECTED" if ok is False else "OBSERVED"
        style = "error" if ok is False else "ok"
        pace = f"  [model round trip {latency:.2f}s]" if latency is not None else ""
        call = f"{self.turn:02d} [{badge}]{pace} {tool} {json.dumps(preview(args), ensure_ascii=False)}"
        latest = [(call, style)]
        if assistant:
            latest.append((f"Assistant: {assistant}", None))
        if not is_submission:
            for key in ("error", "message"):
                if response.get(key):
                    latest.append((f"Simulator: {response[key]}", "warning" if key == "error" else None))
        if warnings := response.get("warnings"):
            latest.append((f"Warning: {'; '.join(map(str, warnings))}", "warning"))
        if measurement := response.get("measurement"):
            if is_submission:
                measurement = {key: value for key, value in measurement.items()
                               if number(value) or type(value) is bool}
            latest.append((f"Measurement: {json.dumps(preview(measurement), ensure_ascii=False)}", None))
        if response.get("safety_violations"):
            latest.append((f"Safety events this call: {len(response['safety_violations'])}", "error"))
        self._station_view(latest)
        self.recent.append((call, "quiet"))

    def finish(self, outcome, score, *, safety=None, damage=None, detail=None):
        row = (f"{STATIONS[self.station]:15}  {outcome:21}  {self.turn:3d} calls  |  "
               f"score: {score}  |  safety events: {reading(safety)}  |  damage: {reading(damage)}")
        self.results.append(row)
        latest = [(row, "title")]
        if detail:
            latest.append((detail, "warning"))
        self._station_view(latest)

    def scorecard(self):
        subtitle = ("Independent recorded episodes; pacing is not original model latency."
                    if self.mode == "replay" else "Live model calls to simulated stations; no benchmark claim.")
        lines = [(subtitle, "quiet")] + [(row, None) for row in self.results]
        self._show("SCORECARD", lines)
        if self.cast:
            timestamp = self.playback if self.mode == "replay" else time.monotonic() - self.started
            self.cast.write(json.dumps([round(timestamp + 2.5, 6), "o", ""]) + "\n")
