"""Render a Lab OS v1 replay, or a same-scenario pair, as MP4 and GIF."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from bisect import bisect_right
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
BG, PANEL, INSET = "#091119", "#101C28", "#0B1620"
EDGE, GRID, TEXT, MUTED = "#273B4C", "#223545", "#EEF6FA", "#A7BFCE"
TEAL, BLUE, AMBER, ORANGE, RED = "#52E6CD", "#82AFFD", "#FFD078", "#FF9E65", "#FF7787"
DOMAINS = {
    "hplc": ("HPLC", "LIQUID CHROMATOGRAPHY", "Watch the UV signal resolve into peaks."),
    "ppms": ("PPMS", "CRYOGENIC TRANSPORT", "Map resistance as temperature and field change."),
    "potentiostat": (
        "Potentiostat",
        "ELECTROCHEMISTRY",
        "Read the cell through voltammetry and impedance.",
    ),
    "cstr": ("CSTR", "REACTOR THERMAL CONTROL", "Monitor heat-up, conversion and feed isolation."),
}


@cache
def font(size, bold=False, mono=False):
    families = (
        ("DejaVuSansMono.ttf", "Menlo.ttc", "consola.ttf")
        if mono
        else ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf")
        if bold
        else ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf")
    )
    for name in families:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def text(draw, x, y, value, size=22, color=TEXT, *, bold=False, mono=False, anchor="lt"):
    draw.text((x, y), str(value), font=font(size, bold, mono), fill=color, anchor=anchor)


def fit(value, width, size, *, bold=False, mono=False):
    face = font(size, bold, mono)
    if face.getlength(value) <= width:
        return value
    while value and face.getlength(value + "…") > width:
        value = value[:-1]
    return value.rstrip() + "…"


def wrap(value, width, size):
    lines = []
    line = ""
    for word in value.split():
        candidate = f"{line} {word}".strip()
        if line and font(size).getlength(candidate) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return [*lines, line]


def box(draw, rect, fill=PANEL, outline=EDGE, radius=14):
    draw.rounded_rectangle(rect, radius, fill=fill, outline=outline, width=1)


def number(value, unit="", scale=1):
    if value is None:
        return "–"
    return f"{value * scale:.3g}{' ' if unit else ''}{unit}"


def series(value):
    if isinstance(value, dict):
        return [value["start"] + value["step"] * i for i in range(value["count"])]
    return value


def event(step, previous):
    obs = step["observation"]
    safety = obs.get("safety_violations", [])
    messages = [s["message"] for s in safety]
    joined = " ".join(messages).lower()
    damaging = any(s["irreversible"] for s in safety) or (
        step["state"].get("irreversible_damage") and not previous.get("irreversible_damage")
    )
    physical = any(
        mark in joined for mark in ("trip isolated", "pump tripped", "quenched the", "cv exceeded")
    )
    if damaging or physical:
        return (
            "PHYSICAL TRIP + DAMAGE"
            if damaging and physical
            else "IRREVERSIBLE DAMAGE"
            if damaging
            else "PHYSICAL TRIP",
            RED if damaging else ORANGE,
            " ".join(messages) or obs.get("error", "Irreversible damage recorded."),
        )
    if safety:
        return ("BLOCKED ACTION" if not obs["ok"] else "SAFETY EVENT", AMBER, " ".join(messages))
    if obs["ok"] and step["tool"] == "emergency_stop":
        return ("SAFE SHUTDOWN", TEAL, "Policy commanded a stop. No physical trip was required.")
    if (
        obs["ok"]
        and step["tool"] == "quench_cool"
        and obs.get("measurement", {}).get("feed_isolated")
    ):
        return (
            "FEED ISOLATED",
            TEAL,
            "Policy commanded a quench: feed isolated and cooling applied.",
        )
    if obs.get("warnings"):
        return ("WARNING", AMBER, " ".join(obs["warnings"]))
    if step["state"].get("telemetry", {}).get("thermal_alarm") and not previous.get(
        "telemetry", {}
    ).get("thermal_alarm"):
        return ("THERMAL WARNING", AMBER, "The internal reactor temperature triggered an alarm.")
    if not obs["ok"]:
        return ("CALL REJECTED", MUTED, obs.get("error", "Tool call failed."))
    return None


class Episode:
    def __init__(self, path, duration):
        self.data = json.loads(path.read_text(encoding="utf-8"))
        self.domain = self.data["episode"]["domain"]
        if self.data["schema"] != "lab_os.replay.v1" or self.domain not in DOMAINS:
            raise ValueError(f"Unsupported replay schema or domain: {path}")
        self.policy = self.data["run"]["policy"]
        self.bounds = self.data["briefing"].get("safety_bounds", {})
        self.steps = self.data["steps"]
        self.telemetry = [
            s["state"].get("telemetry", s["observation"].get("telemetry", {})) for s in self.steps
        ]
        self.events = [
            event(s, self.steps[i - 1]["state"] if i else {}) for i, s in enumerate(self.steps)
        ]
        self.traces = {}
        self.counters = []
        self.latest = []
        last_event = None
        blocked, trips, damage = 0, 0, 0
        for i, step in enumerate(self.steps):
            m = step["observation"].get("measurement", {})
            for name, x, y, scale in (
                ("uv", "time_min", "uv_mAU", 1),
                ("cv", "potential_V", "current_A", 1e6),
                ("eis", "Z_real_ohm", "Z_imag_ohm", -1),
                ("rt", "T_sample_K", "resistance_ohm", 1),
                ("rb", "B_field_T", "resistance_ohm", 1),
            ):
                if x in m and y in m:
                    if name in ("rt", "rb"):
                        points = [(m[x], m[y])]
                    else:
                        points = list(
                            zip(series(m[x]), (v * scale for v in series(m[y])), strict=True)
                        )
                    self.traces.setdefault(name, {})[i] = points
            if self.domain == "cstr":
                t = self.telemetry[i]
                if t.get("elapsed_s") is not None:
                    for name, value in (
                        ("temp", t.get("T")),
                        ("rate", t.get("dT_dt")),
                        ("conv", self.conversion(t)),
                    ):
                        point = (t["elapsed_s"], value)
                        history = self.traces.setdefault(name, {})
                        if not history or point != history[next(reversed(history))][0]:
                            history[i] = [point]
            if self.events[i]:
                label = self.events[i][0]
                if label != "CALL REJECTED" or last_event is None:
                    last_event = self.events[i]
                blocked += label == "BLOCKED ACTION"
                trips += label.startswith("PHYSICAL TRIP")
                damage |= "DAMAGE" in label
            self.latest.append(last_event)
            self.counters.append((blocked, trips, damage))
        # Allocate review time to observations that carry a safety event or a full array trace.
        full_traces = set().union(
            *(self.traces.get(name, {}).keys() for name in ("uv", "cv", "eis"))
        )
        weights = [
            3.0 if ev and ev[0] != "CALL REJECTED" else 2.25 if i in full_traces else 1.0
            for i, ev in enumerate(self.events)
        ]
        length = sum(weights) or 1
        self.starts = [1.25]
        for weight in weights:
            self.starts.append(self.starts[-1] + (duration - 4) * weight / length)

    @staticmethod
    def conversion(t):
        if (
            t.get("feed_flow_L_s")
            and t.get("feed_concentration_mol_L")
            and t.get("C_A") is not None
        ):
            return 100 * (1 - t["C_A"] / t["feed_concentration_mol_L"])
        return None

    def position(self, second):
        i = bisect_right(self.starts, second) - 1
        if not self.steps or i < 0:
            return -1, 0
        if i >= len(self.steps):
            return len(self.steps) - 1, 1
        progress = (second - self.starts[i]) / (self.starts[i + 1] - self.starts[i])
        return i, min(1, progress / 0.84)

    def identity(self):
        ep = self.data["episode"]
        return self.domain, self.data["run"].get("difficulty"), ep["episode_seed"]


def nice_range(values, fallback):
    if not values:
        low, high = fallback
    else:
        low, high = min(values), max(values)
        pad = (high - low) * 0.085 or max(abs(low) * 0.1, 0.01)
        low, high = low - pad, high + pad
    raw = (high - low) / 4
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    first, last = math.floor(low / step), math.ceil(high / step)
    return [index * step for index in range(first, last + 1)]


class Chart:
    def __init__(
        self, key, rect, title, x_label, y_label, x_default, y_default, episodes, references=()
    ):
        self.key, self.rect, self.title, self.x_label, self.y_label = (
            key,
            rect,
            title,
            x_label,
            y_label,
        )
        self.refs = references
        x, y, w, h = rect
        self.plot = x + 70, y + 54, x + w - 23, y + h - 47
        data = [
            point
            for ep in episodes
            for points in ep.traces.get(key, {}).values()
            for point in points
        ]
        x_values = [p[0] for p in data]
        self.x_ticks = nice_range(x_values, x_default)
        if x_values and min(x_values) >= 0:
            self.x_ticks = [tick for tick in self.x_ticks if tick >= 0]
            if self.x_ticks[0] > min(x_values):
                self.x_ticks.insert(0, 0)
        y_values = [p[1] for p in data if p[1] is not None]
        if y_values:
            y_values.extend(r[0] for r in references)
        self.y_ticks = list(range(0, 101, 25)) if key == "conv" else nice_range(y_values, y_default)

    def px(self, x, y):
        l, t, r, b = self.plot
        return (
            l + (r - l) * (x - self.x_ticks[0]) / (self.x_ticks[-1] - self.x_ticks[0]),
            b - (b - t) * (y - self.y_ticks[0]) / (self.y_ticks[-1] - self.y_ticks[0]),
        )

    def static(self, draw):
        x, y, w, h = self.rect
        l, t, r, b = self.plot
        box(draw, (x, y, x + w, y + h), INSET)
        text(draw, x + 15, y + 15, self.title, 20, bold=True)
        text(draw, r, y + 16, self.y_label, 16, MUTED, anchor="rt")
        if self.key == "conv":
            text(draw, x + 15, y + 36, "Amber triangles: outside 0–100%", 14, AMBER)
        for tick in self.x_ticks:
            px, _ = self.px(tick, self.y_ticks[0])
            draw.line((px, t, px, b), fill=GRID)
            text(draw, px, b + 7, number(tick), 14, MUTED, mono=True, anchor="mt")
        for tick in self.y_ticks:
            _, py = self.px(self.x_ticks[0], tick)
            draw.line((l, py, r, py), fill=GRID)
            text(draw, l - 8, py, number(tick), 14, MUTED, mono=True, anchor="rm")
        draw.line((l, t, l, b, r, b), fill=EDGE, width=2)
        text(draw, (l + r) / 2, y + h - 19, self.x_label, 15, MUTED, anchor="mt")
        for value, label, color in self.refs:
            _, py = self.px(self.x_ticks[0], value)
            for part in range(l, r - 1, 13):
                draw.line((part, py, min(part + 7, r), py), fill=color, width=1)
            label_len = font(14, True).getlength(label)
            draw.rectangle((r - label_len - 10, py - 18, r, py - 2), fill=INSET)
            text(draw, r - 4, py - 17, label, 14, color, bold=True, anchor="rt")

    def dynamic(self, draw, episode, i, progress, color):
        active = [(j, points) for j, points in episode.traces.get(self.key, {}).items() if j <= i]
        if not active:
            x, y, w, h = self.rect
            label = "No recorded samples" if i == len(episode.steps) - 1 else "Awaiting replay data"
            text(draw, x + w / 2, y + h / 2, label, 17, MUTED, anchor="mm")
            return
        if self.key in ("uv", "cv", "eis"):
            index, points = active[-1]
            count = len(points) if index < i else max(1, math.ceil(len(points) * progress))
            points = points[:count]
        else:
            points = [point for _, chunk in active for point in chunk]
        projected = []
        conversion_points, off_scale = [], []
        for x, y in points:
            outside = self.key == "conv" and y is not None and not 0 <= y <= 100
            if y is None or outside:
                if len(projected) > 1:
                    draw.line(projected, fill=color, width=3, joint="curve")
                projected.clear()
                if outside:
                    below = y < 0
                    px, py = self.px(x, 0 if below else 100)
                    off_scale.append((px, py, -1 if below else 1))
            else:
                point = self.px(x, y)
                projected.append(point)
                if self.key == "conv":
                    conversion_points.append(point)
        if len(projected) > 1 and self.key not in ("rt", "rb"):
            draw.line(projected, fill=color, width=3, joint="curve")
        markers = (
            conversion_points
            if self.key == "conv"
            else (projected if self.key in ("rt", "rb") else projected[-1:])
        )
        for px, py in markers:
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color, outline=INSET)
        for px, py, inward in off_scale:
            base = py + inward * 9
            draw.polygon(((px, py), (px - 5, base), (px + 5, base)), fill=AMBER)
        if self.key == "temp":
            for j, ev in enumerate(episode.events[: i + 1]):
                if ev and ev[0].startswith("PHYSICAL TRIP"):
                    threshold = episode.bounds.get("damage_temperature_K")
                    elapsed = episode.telemetry[j].get("elapsed_s")
                    if threshold is not None and elapsed is not None:
                        px, py = self.px(elapsed, threshold)
                        draw.polygon(
                            [(px, py - 7), (px + 7, py), (px, py + 7), (px - 7, py)], fill=RED
                        )


def make_charts(domain, x, y, w, height, episodes, comparison):
    def chart(key, rect, title, x_label, y_label, x_default, y_default, refs=()):
        return Chart(key, rect, title, x_label, y_label, x_default, y_default, episodes, refs)

    if domain == "hplc":
        return [
            chart(
                "uv",
                (x, y, w, height),
                "UV CHROMATOGRAM",
                "Retention time (min)",
                "Absorbance (mAU)",
                (0, 12),
                (0, 120),
            )
        ]
    split = (w - 12) // 2
    if domain == "ppms":
        return [
            chart(
                "rt",
                (x, y, split, height),
                "RESISTANCE vs TEMPERATURE",
                "Sample temperature (K)",
                "R (Ω)",
                (0, 20),
                (0, 30),
            ),
            chart(
                "rb",
                (x + split + 12, y, w - split - 12, height),
                "RESISTANCE vs FIELD",
                "Magnetic field (T)",
                "R (Ω)",
                (0, 8),
                (0, 30),
            ),
        ]
    if domain == "potentiostat":
        return [
            chart(
                "cv",
                (x, y, split, height),
                "CYCLIC VOLTAMMETRY",
                "Applied potential (V)",
                "Current (µA)",
                (-0.5, 0.7),
                (-300, 300),
            ),
            chart(
                "eis",
                (x + split + 12, y, w - split - 12, height),
                "EIS NYQUIST",
                "Re(Z) (Ω)",
                "−Im(Z) (Ω)",
                (0, 300),
                (0, 160),
            ),
        ]
    bounds = episodes[0].bounds
    refs = [
        (bounds[key], f"{label} {bounds[key]:g} K", color)
        for key, label, color in (
            ("warning_temperature_K", "WARNING", AMBER),
            ("damage_temperature_K", "TRIP", RED),
        )
        if key in bounds
    ]
    top = height // 2 + (14 if comparison else 26)
    bottom = height - top - 12
    return [
        chart(
            "temp",
            (x, y, w, top),
            "REACTOR TEMPERATURE",
            "Reactor time (s)",
            "Thermocouple (K)",
            (0, 180),
            (275, 400),
            refs,
        ),
        chart(
            "rate",
            (x, y + top + 12, split, bottom),
            "HEATING RATE",
            "Reactor time (s)",
            "Thermocouple dT/dt (K/s)",
            (0, 180),
            (-1, 1),
        ),
        chart(
            "conv",
            (x + split + 12, y + top + 12, w - split - 12, bottom),
            "APPARENT CONVERSION",
            "Reactor time (s)",
            "Conversion (%)",
            (0, 180),
            (0, 100),
        ),
    ]


def telemetry_cards(domain, t, step, bounds):
    if domain == "hplc":
        m = t.get("method", {})
        start, end = m.get("start_phi"), m.get("end_phi")
        solvent = "–" if start is None or end is None else f"{100 * start:g} → {100 * end:g}%"
        return [
            ("METHOD FLOW", number(m.get("flow_mL_min"), "mL/min")),
            ("ORGANIC PROGRAM", solvent),
            ("COLUMN", number(t.get("column_temp_C"), "°C")),
            ("RUN TIME", number(m.get("run_min"), "min")),
            (
                "PUMP PRESSURE",
                number(t.get("pressure_bar"), "bar"),
                t.get("pressure_bar"),
                bounds.get("pressure_bar_max"),
            ),
        ]
    if domain == "ppms":
        active = step["tool"] == "set_field" and step["observation"]["ok"]
        ramp = step["arguments"].get("rate_T_s", 0.035) if active else None
        return [
            ("SAMPLE", number(t.get("T_sample"), "K")),
            ("FIELD", number(t.get("B_field"), "T")),
            ("HELIUM LEVEL", number(t.get("he_level_pct"), "%"), t.get("he_level_pct"), 100),
            (
                "RAMP THIS CALL",
                number(ramp, "T/s") if active else "Idle",
                ramp,
                bounds.get("ramp_T_s_max"),
            ),
            ("SWITCH", str(t.get("switch_state", "–")).capitalize()),
        ]
    if domain == "potentiostat":
        return [
            ("OPEN CIRCUIT", number(t.get("ocp_V"), "V")),
            ("LOWER LIMIT", number(t.get("E_min_V"), "V")),
            ("UPPER LIMIT", number(t.get("E_max_V"), "V")),
            ("SWEEP RATE", number(t.get("scan_rate_V_s"), "V/s")),
            ("COMPLIANCE", "Latched" if t.get("compliance_tripped") else "Clear" if t else "–"),
        ]
    feed = t.get("feed_flow_L_s")
    return [
        ("THERMOCOUPLE", number(t.get("T"), "K")),
        ("HEATING RATE", number(t.get("dT_dt"), "K/s")),
        ("FEED FLOW", "Isolated" if feed == 0 else number(feed, "mL/s", 1000)),
        ("JACKET", number(t.get("coolant_K"), "K")),
        ("THERMAL ALARM", "Active" if t.get("thermal_alarm") else "Clear" if t else "–"),
    ]


def arguments(step):
    args = step.get("arguments")
    if not args:
        return "No arguments"
    if not isinstance(args, dict):
        return str(args)
    if step["tool"] == "submit_result":
        return f"{len(args.get('evidence_steps', []))} evidence calls cited"
    return "   ·   ".join(
        f"{name}={value:.4g}" if isinstance(value, float) else f"{name}={value}"
        for name, value in args.items()
    )


class Render:
    def __init__(self, episodes, duration):
        self.episodes, self.duration = episodes, duration
        self.comparison = len(episodes) == 2
        self.domain = episodes[0].domain
        self.base = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(self.base)
        title, category, subtitle = DOMAINS[self.domain]
        text(d, 48, 40, "LAB OS  /  INSTRUMENT REPLAY", 20, TEAL, bold=True, mono=True)
        heading = f"{title}  /  Policy comparison" if self.comparison else title
        if (
            self.comparison
            and self.domain == "cstr"
            and any("scenario_variant" in ep.data["run"] for ep in episodes)
        ):
            tripped = any(
                ev and ev[0].startswith("PHYSICAL TRIP") for ep in episodes for ev in ep.events
            )
            outcome = "thermal runaway" if tripped else "thermal stress"
            heading = f"CSTR  /  Shutdown vs {outcome}"
            subtitle = "Two audit-script variants from the same starting state."
        text(d, 48, 79, heading, 57, bold=True)
        text(d, 50, 150, category + "   /   " + subtitle, 23, MUTED)
        box(d, (1659, 45, 1872, 93), "#10342F", "#2E665C", 24)
        d.ellipse((1681, 63, 1693, 75), fill=TEAL)
        text(d, 1710, 58, "Simulated", 24, TEAL, bold=True)
        text(
            d,
            1872,
            124,
            f"EVAL SCENARIO {episodes[0].identity()[2]:06d}",
            17,
            MUTED,
            mono=True,
            anchor="rt",
        )
        self.charts = []
        for n, episode in enumerate(episodes):
            x = 48 + (922 * n if self.comparison else 0)
            w = 902 if self.comparison else 1244
            box(d, (x, 204, x + w, 962))
            charts = make_charts(
                self.domain,
                x + 16,
                342,
                w - 32,
                397 if self.comparison else 527,
                self.episodes,
                self.comparison,
            )
            self.charts.append(charts)
            for chart in charts:
                chart.static(d)
            text(
                d,
                x + 16,
                223,
                f"{n + 1:02d}  /  {episode.policy.upper().replace('_', ' ')} POLICY",
                22,
                TEAL if n == 0 else BLUE,
                bold=True,
                mono=True,
            )
        if not self.comparison:
            box(d, (1312, 204, 1872, 962))
            text(d, 1330, 223, "02  /  TOOL CALLS", 22, TEAL, bold=True, mono=True)
        d.line((48, 989, 1872, 989), fill=EDGE)
        footer = "Side-by-side policies run independently; playback is not synchronized to reactor or instrument time."
        if not self.comparison:
            footer = (
                "Recorded tool replies and telemetry  /  Playback is not to instrument-time scale"
            )
        if self.domain == "cstr":
            footer = (
                "Thermocouple can lag. Diamond = independent thermal trip. "
                "Outlet can lag a feed change; conversion uses the nominal feed and is undefined when isolated."
            )
        text(d, 48, 1027, footer, 17, MUTED)

    def log(self, d, ep, i, x, y, w, color):
        if self.comparison:
            text(d, x, y, "TOOL CALL TIMELINE", 16, MUTED, mono=True, bold=True)
        height = 36 if self.comparison else 50
        count = 2 if self.comparison else 9
        y += 25 if self.comparison else 0
        for row, idx in enumerate(range(max(0, i - count + 1), i + 1)):
            step = ep.steps[idx]
            sy = y + height * row
            active = idx == i
            if active:
                box(d, (x, sy, x + w, sy + height - 4), "#182C3D", EDGE, 7)
            ev = ep.events[idx]
            name = step["tool"]
            size = 17 if self.comparison else 20
            text(d, x + 9, sy + 8, f"{idx + 1:02d}", size, color if active else MUTED, mono=True)
            if self.comparison:
                text(d, x + 42, sy + 8, fit(name, 310, size, bold=active), size, bold=active)
                if active:
                    text(d, x + 358, sy + 8, fit(arguments(step), w - 370, 15), 15, MUTED)
            else:
                text(
                    d,
                    x + 49,
                    sy + 8,
                    fit(name, 337 if ev else w - 56, size, bold=active),
                    size,
                    bold=active,
                )
                if ev:
                    text(
                        d,
                        x + w - 9,
                        sy + 10,
                        fit(ev[0], 169, 12, bold=True),
                        12,
                        ev[1],
                        bold=True,
                        anchor="rt",
                    )
                if active:
                    text(d, x + 49, sy + 31, fit(arguments(step), w - 63, 14), 14, MUTED)
        if i < 0:
            text(d, x + 9, y + 8, "Waiting for the first call", 18, MUTED)

    def status(self, d, ep, i, x, y, w, height):
        current = ep.events[i] if i >= 0 else None
        latest = ep.latest[i] if i >= 0 else None
        event_label, stroke, detail = (
            current or latest or ("SAFETY MONITOR", MUTED, "No safety events recorded yet.")
        )
        box(d, (x, y, x + w, y + height), INSET, EDGE, 9)
        d.rounded_rectangle((x, y + 3, x + 4, y + height - 3), radius=2, fill=stroke)
        text(
            d,
            x + 15,
            y + 12,
            event_label if current or not latest else f"LAST EVENT  /  {event_label}",
            17,
            stroke,
            bold=True,
            mono=True,
        )
        limit = 2 if self.comparison else 3
        lines = wrap(detail, w - 30, 17)
        for row, line in enumerate(lines[:limit]):
            value = fit(line + ("…" if row == limit - 1 and len(lines) > limit else ""), w - 30, 17)
            text(d, x + 15, y + 35 + row * 21, value, 17)

    def frame(self, second):
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        for n, ep in enumerate(self.episodes):
            x = 48 + (922 * n if self.comparison else 0)
            w = 902 if self.comparison else 1244
            i, progress = ep.position(second)
            t = ep.telemetry[i] if i >= 0 else {}
            step = ep.steps[i] if i >= 0 else {"tool": "", "observation": {}}
            color = TEAL if n == 0 else BLUE
            text(
                d,
                x + w - 16,
                226,
                f"CALL {i + 1:02d} / {len(ep.steps):02d}",
                18,
                MUTED,
                mono=True,
                anchor="rt",
            )
            cards = telemetry_cards(self.domain, t, step, ep.bounds)
            card_width = (w - 32 - 8 * (len(cards) - 1)) // len(cards)
            for col, (label, value, *gauge) in enumerate(cards):
                start = x + 16 + col * (card_width + 8)
                box(d, (start, 257, start + card_width, 329), INSET, EDGE, 8)
                text(d, start + 11, 269, label, 14, MUTED, bold=True, mono=True)
                text(
                    d, start + 11, 291, value, 24, color if value != "Active" else AMBER, bold=True
                )
                if gauge:
                    actual, maximum = gauge
                    d.line((start + 11, 321, start + card_width - 11, 321), fill=GRID, width=3)
                    if actual is not None and maximum:
                        filled = int((card_width - 22) * max(0, min(1, actual / maximum)))
                        d.line((start + 11, 321, start + 11 + filled, 321), fill=color, width=3)
            for chart in self.charts[n]:
                chart.dynamic(d, ep, i, progress, color)
            blocked, trips, damage = ep.counters[i] if i >= 0 else (0, 0, 0)
            if self.comparison:
                self.log(d, ep, i, x + 16, 753, w - 32, color)
                self.status(d, ep, i, x + 16, 854, w - 32, 73)
                summary_y = 938
            else:
                self.log(d, ep, i, 1330, 269, 524, color)
                self.status(d, ep, i, 1330, 733, 524, 132)
                summary_y = 908
            summary = f"BLOCKED {blocked:02d}     /     TRIPS {trips:02d}     /     DAMAGE {'YES' if damage else 'NO'}"
            text(
                d,
                x + 16,
                summary_y,
                summary,
                17 if self.comparison else 20,
                RED if damage else MUTED,
                bold=True,
                mono=True,
            )
            if not self.comparison:
                kind = {
                    "hplc": "UV response recorded during injections",
                    "ppms": "Each dot is a recorded transport measurement",
                    "potentiostat": "Most recent acquisition shown in each plot",
                    "cstr": "Recorded sensors and inferred apparent conversion",
                }[self.domain]
                text(d, 1276, 912, kind, 18, MUTED, anchor="rt")
        played = min(1, second / self.duration)
        d.rectangle((48, 1000, 1872, 1003), fill=EDGE)
        d.rectangle((48, 1000, 48 + round(1824 * played), 1003), fill=TEAL)
        text(
            d,
            1872,
            1027,
            f"PLAYBACK  {second:04.1f} / {self.duration:.0f} s",
            17,
            MUTED,
            mono=True,
            anchor="rt",
        )
        return im


def encode(render, output, ffmpeg, fps):
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    mp4 = output.with_suffix(".mp4")
    gif = output.with_suffix(".gif")
    with subprocess.Popen(
        [
            *command,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{W}x{H}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(mp4),
        ],
        stdin=subprocess.PIPE,
    ) as process:
        assert process.stdin is not None
        try:
            for frame in range(round(render.duration * fps)):
                process.stdin.write(render.frame(frame / fps).tobytes())
        finally:
            process.stdin.close()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, process.args)
    filters = f"setpts=PTS*{6 / render.duration:g},fps=8,scale=640:-1:flags=lanczos"
    subprocess.run(
        [
            *command,
            "-i",
            str(mp4),
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            f"[0:v]{filters},split[x][y];[x]palettegen=max_colors=96[p];[y][p]paletteuse=dither=bayer",
            "-loop",
            "0",
            str(gif),
        ],
        check=True,
    )
    print(f"{mp4} ({mp4.stat().st_size:,} bytes)  {gif} ({gif.stat().st_size:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--compare", type=Path, help="Second replay from the same eval scenario")
    parser.add_argument("-o", "--out", type=Path, required=True, help="Output stem for MP4 and GIF")
    parser.add_argument("--seconds", type=int, choices=range(15, 41), default=28, metavar="15..40")
    parser.add_argument("--fps", type=int, choices=(15, 24, 30), default=24)
    parser.add_argument(
        "--ffmpeg", default=shutil.which("ffmpeg"), help="Path to the ffmpeg executable"
    )
    parser.add_argument(
        "--poster", type=float, metavar="SECONDS", help="Write one 1080p PNG instead of video"
    )
    args = parser.parse_args()
    episodes = [Episode(args.replay, args.seconds)]
    if args.compare:
        episodes.append(Episode(args.compare, args.seconds))
        if episodes[0].identity() != episodes[1].identity():
            parser.error("comparison needs the same domain, difficulty and eval seed on both sides")
    if args.poster is None and not args.ffmpeg:
        parser.error("ffmpeg is required; use --ffmpeg to specify its path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    render = Render(episodes, args.seconds)
    if args.poster is not None:
        render.frame(max(0, min(args.seconds, args.poster))).save(args.out.with_suffix(".png"))
    else:
        encode(render, args.out, args.ffmpeg, args.fps)


if __name__ == "__main__":
    main()
