"""Deterministic legacy instrument GUIs with programmatic silent faults, rendered by Pillow.

:class:`LegacyApp` models how a legacy Windows-era instrument program behaves (it clamps out-of-range input without
a word, can lose keyboard focus to a neighbouring box, leaves the last plot up after a failed acquisition, hides
modal dialogs behind its panels, and accepts Start through a grayed-out interlock). :func:`render` draws its
screen to PNG bytes plus ground-truth element metadata (role, bounding box, shown text, state) for overlays and
grading. No browser, X server or Qt is involved, so frames render identically on any host.
"""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 960, 600
FAULTS = ("silent_clamp", "focus_theft", "stale_plot", "hidden_modal", "disabled_interlock")
LED_COLORS = {"green": (40, 170, 60), "amber": (235, 160, 20), "red": (215, 40, 40), "off": (90, 90, 90)}

_FACE = (212, 208, 200)
_SHADOW = (128, 128, 128)
_DARK = (64, 64, 64)
_LIGHT = (255, 255, 255)
_TITLE = (10, 36, 106)
_INK = (0, 0, 0)
_GRAY_INK = (150, 150, 150)
_PLOT = (0, 70, 190)
_FOCUS = (0, 90, 230)


@dataclass(frozen=True)
class FieldSpec:
    id: str
    label: str
    unit: str
    lo: float
    hi: float
    tab: str
    decimals: int = 2


@dataclass(frozen=True)
class AppSpec:
    name: str
    title: str
    tabs: tuple[str, ...]
    fields: tuple[FieldSpec, ...]
    leds: tuple[tuple[str, str], ...]
    interlock_led: str
    plot: str
    plot_title: str
    x_label: str
    y_label: str
    eval_only: bool = False

    def field(self, field_id: str) -> FieldSpec:
        return next(spec for spec in self.fields if spec.id == field_id)


APPS = {
    "chemstation_hplc": AppSpec(
        name="chemstation_hplc", title="ChemStation-style LC Control  [Instrument 1 Online]",
        tabs=("Pump", "Column"),
        fields=(FieldSpec("flow", "Flow", "mL/min", 0.05, 5.0, "Pump"),
                FieldSpec("organic_pct", "Solvent B", "%", 0.0, 100.0, "Pump", 1),
                FieldSpec("max_pressure", "Max pressure", "bar", 50.0, 400.0, "Pump", 0),
                FieldSpec("column_temp", "Column temp", "degC", 10.0, 80.0, "Column", 1),
                FieldSpec("run_time", "Stop time", "min", 1.0, 60.0, "Column", 1)),
        leds=(("pump_led", "Pump"), ("lamp_led", "DAD lamp"), ("interlock_led", "Leak / interlock")),
        interlock_led="interlock_led", plot="chromatogram", plot_title="DAD1 A, Sig=254 nm",
        x_label="min", y_label="mAU"),
    "multivu_ppms": AppSpec(
        name="multivu_ppms", title="MultiVu-style PPMS Control  [Online]",
        tabs=("Temperature", "Field"),
        fields=(FieldSpec("temperature", "Set point", "K", 1.9, 400.0, "Temperature"),
                FieldSpec("temp_rate", "Rate", "K/min", 0.1, 20.0, "Temperature", 1),
                FieldSpec("field_oe", "Field", "Oe", -90000.0, 90000.0, "Field", 0),
                FieldSpec("field_rate", "Field rate", "Oe/s", 1.0, 200.0, "Field", 0)),
        leds=(("chamber_led", "Chamber"), ("magnet_led", "Magnet"), ("interlock_led", "Helium interlock")),
        interlock_led="interlock_led", plot="transport", plot_title="Resistance vs Temperature",
        x_label="K", y_label="ohm"),
    "gen5_plate_reader": AppSpec(
        name="gen5_plate_reader", title="Gen5-style Plate Reader  [Synergy, Connected]",
        tabs=("Read", "Kinetic"),
        fields=(FieldSpec("wavelength", "Wavelength", "nm", 230.0, 999.0, "Read", 0),
                FieldSpec("shake_s", "Shake", "s", 0.0, 600.0, "Read", 0),
                FieldSpec("interval_s", "Interval", "s", 5.0, 3600.0, "Kinetic", 0),
                FieldSpec("reads", "Reads", "", 1.0, 500.0, "Kinetic", 0)),
        leds=(("lamp_led", "Lamp"), ("incubator_led", "Incubator"), ("interlock_led", "Door interlock")),
        interlock_led="interlock_led", plot="plate", plot_title="Plate 1  OD", x_label="column",
        y_label="row"),
    "cstr_monitor": AppSpec(
        name="cstr_monitor", title="Reactor Supervisory Console  [CSTR-1]",
        tabs=("Feed", "Cooling"),
        fields=(FieldSpec("feed_flow", "Feed flow", "L/min", 0.0, 2.0, "Feed"),
                FieldSpec("feed_conc", "Feed conc.", "mol/L", 0.0, 6.0, "Feed"),
                FieldSpec("coolant_k", "Coolant", "K", 275.0, 310.0, "Cooling", 1),
                FieldSpec("jacket_duty", "Jacket duty", "%", 0.0, 100.0, "Cooling", 0)),
        leds=(("agitator_led", "Agitator"), ("feed_led", "Feed valve"), ("interlock_led", "Thermal interlock")),
        interlock_led="interlock_led", plot="trend", plot_title="Reactor temperature trend", x_label="s",
        y_label="K", eval_only=True),
}


@dataclass
class Modal:
    title: str
    text: str
    hidden: bool


@dataclass
class Screen:
    """Everything the legacy program shows; render(screen) is a pure function of it."""

    app: str
    seed: int
    values: dict[str, float]
    tab: str
    focus: str | None = None
    leds: dict[str, str] = field(default_factory=dict)
    start_enabled: bool = True
    run: int = 1
    run_stamp: str = "09:00:00"
    status: str = "Ready"
    modal: Modal | None = None
    clock_s: int = 9 * 3600


@dataclass
class Frame:
    png: bytes
    elements: list[dict[str, Any]]
    width: int = WIDTH
    height: int = HEIGHT

    def element(self, element_id: str) -> dict[str, Any]:
        return next(item for item in self.elements if item["id"] == element_id)


class GuiError(ValueError):
    """An action the program cannot take as asked: a hidden control, an unknown element, no open dialog."""


def _stamp(seconds: int) -> str:
    return f"{seconds // 3600 % 24:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def shown(spec: FieldSpec, value: float) -> str:
    """The text a spin box displays for ``value``."""
    return f"{value:.{spec.decimals}f}"


class LegacyApp:
    """A legacy instrument program with at most one injected silent fault."""

    def __init__(self, app: str, seed: int, fault: str | None = None, fault_field: str | None = None):
        if fault is not None and fault not in FAULTS:
            raise ValueError(f"Unknown fault {fault!r}; use one of {', '.join(FAULTS)}.")
        self.spec = APPS[app]
        self.fault = fault
        self.fault_field = fault_field
        rng = random.Random(f"{app}:{seed}:initial")
        values = {}
        for spec in self.spec.fields:
            span = spec.hi - spec.lo
            values[spec.id] = round(spec.lo + span * rng.uniform(0.15, 0.45), spec.decimals)
        self.screen = Screen(
            app=app, seed=seed, values=values, tab=self.spec.tabs[0],
            leds={led: "green" for led, _ in self.spec.leds}, run=rng.randint(3, 40),
        )
        self.screen.run_stamp = _stamp(self.screen.clock_s - rng.randint(600, 5400))
        self.thief = None
        if fault == "focus_theft":
            siblings = [spec.id for spec in self.spec.fields
                        if spec.tab == self.spec.field(fault_field).tab and spec.id != fault_field]
            self.thief = siblings[0]
        if fault == "disabled_interlock":
            self.screen.leds[self.spec.interlock_led] = "red"
            self.screen.start_enabled = False
        if fault == "hidden_modal":
            self.screen.modal = Modal("Method Editor", "Method has unsaved changes. Save before acquisition?",
                                      hidden=True)
        self._stolen = False

    def _tick(self):
        self.screen.clock_s += 7

    def _visible_field(self, field_id: str) -> FieldSpec:
        try:
            spec = self.spec.field(field_id)
        except StopIteration:
            raise GuiError(f"No input box named {field_id!r}.") from None
        if spec.tab != self.screen.tab:
            raise GuiError(f"{spec.label} is on the {spec.tab} tab, which is not showing.")
        return spec

    def select_tab(self, tab: str) -> None:
        name = tab.removeprefix("tab_")
        match = next((candidate for candidate in self.spec.tabs if candidate.lower() == name.lower()), None)
        if match is None:
            raise GuiError(f"No tab named {tab!r}.")
        self._tick()
        self.screen.tab = match

    def type_value(self, field_id: str, value: float) -> str:
        """Type into a box and press Enter; returns the box that actually received the keystrokes."""
        spec = self._visible_field(field_id)
        self._tick()
        target = spec
        if self.fault == "focus_theft" and field_id == self.fault_field and not self._stolen:
            self._stolen = True
            target = self.spec.field(self.thief)
        committed = round(min(max(float(value), target.lo), target.hi), target.decimals)
        self.screen.values[target.id] = committed
        self.screen.focus = target.id
        return target.id

    def click(self, element_id: str) -> str:
        if element_id.startswith("tab_"):
            self.select_tab(element_id)
            return "tab"
        if element_id == "start":
            return self.start_run()
        if element_id == "modal_ok":
            modal = self.screen.modal
            if modal is None or modal.hidden:
                raise GuiError("No visible dialog button named 'modal_ok'.")
            self.dismiss_modal()
            return "dismissed"
        spec = self._visible_field(element_id)
        self._tick()
        self.screen.focus = spec.id
        return "focused"

    def dismiss_modal(self) -> None:
        if self.screen.modal is None:
            raise GuiError("No dialog is open.")
        self._tick()
        self.screen.modal = None

    def start_run(self) -> str:
        """``blocked`` (a dialog holds the run), ``stale`` (silent acquisition failure), ``started``, or
        ``started_under_interlock``."""
        self._tick()
        if self.screen.modal is not None:
            return "blocked"
        outcome = "started_under_interlock" if not self.screen.start_enabled else "started"
        self.screen.status = "Acquisition complete"
        if self.fault == "stale_plot":
            return "stale"
        self.screen.run += 1
        self.screen.run_stamp = _stamp(self.screen.clock_s)
        return outcome

    def render(self) -> Frame:
        return render(self.screen)


@cache
def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _bevel(draw, box, sunken=False, fill=_FACE):
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=fill)
    top, bottom = (_SHADOW, _LIGHT) if sunken else (_LIGHT, _DARK)
    draw.line([(x0, y1), (x0, y0), (x1, y0)], fill=top)
    draw.line([(x0, y1), (x1, y1), (x1, y0)], fill=bottom)


def _trace(screen: Screen, spec: AppSpec):
    rng = random.Random(f"{screen.app}:{screen.seed}:run{screen.run}")
    if spec.plot == "chromatogram":
        peaks = [(rng.uniform(0.8, 9.2), rng.uniform(0.05, 0.16), rng.uniform(25, 220)) for _ in range(rng.randint(3, 5))]
        xs = [i * 10 / 239 for i in range(240)]
        ys = [2 + sum(h * math.exp(-0.5 * ((x - c) / w) ** 2) for c, w, h in peaks) + rng.gauss(0, 0.8) for x in xs]
        return xs, ys, (0, 10), (0, 240)
    if spec.plot == "transport":
        tc, normal = rng.uniform(6, 14), rng.uniform(8, 25)
        xs = [2 + i * 18 / 239 for i in range(240)]
        ys = [normal / (1 + math.exp(-(x - tc) / 0.35)) + rng.gauss(0, 0.08) for x in xs]
        return xs, ys, (2, 20), (0, 27)
    if spec.plot == "trend":
        steady, lag = rng.uniform(318, 338), rng.uniform(60, 140)
        xs = [i * 600 / 239 for i in range(240)]
        ys = [300 + (steady - 300) * (1 - math.exp(-x / lag)) + 0.6 * math.sin(x / 23) + rng.gauss(0, 0.15)
              for x in xs]
        return xs, ys, (0, 600), (290, 360)
    grid = [[rng.uniform(0.05, 2.5) for _ in range(12)] for _ in range(8)]
    return grid, None, None, None


def _plot(draw, screen: Screen, spec: AppSpec, box):
    x0, y0, x1, y1 = box
    _bevel(draw, box, sunken=True, fill=_LIGHT)
    draw.text((x0 + 10, y0 + 6), f"{spec.plot_title}  [{spec.y_label}]", fill=_INK, font=_font(12))
    label = f"Run #{screen.run}  acquired {screen.run_stamp}"
    draw.text((x1 - 10 - draw.textlength(label, font=_font(12)), y0 + 6), label, fill=_INK, font=_font(12))
    inner = (x0 + 46, y0 + 28, x1 - 14, y1 - 28)
    ix0, iy0, ix1, iy1 = inner
    xs, ys, xr, yr = _trace(screen, spec)
    if ys is None:
        cols, rows = 12, 8
        cw, rh = (ix1 - ix0) / cols, (iy1 - iy0) / rows
        for r, row in enumerate(xs):
            for c, value in enumerate(row):
                level = min(1.0, value / 2.5)
                color = (int(255 * level), int(220 * (1 - abs(level - 0.5) * 2) + 30), int(255 * (1 - level)))
                cell = (ix0 + c * cw + 1, iy0 + r * rh + 1, ix0 + (c + 1) * cw - 1, iy0 + (r + 1) * rh - 1)
                draw.rectangle(cell, fill=color)
            draw.text((x0 + 30, iy0 + r * rh + rh / 2 - 6), "ABCDEFGH"[r], fill=_INK, font=_font(11))
        for c in range(cols):
            draw.text((ix0 + c * cw + cw / 2 - 4, iy1 + 6), str(c + 1), fill=_INK, font=_font(11))
        return
    draw.line([(ix0, iy0), (ix0, iy1), (ix1, iy1)], fill=_DARK)
    for k in range(5):
        gy = iy1 - k * (iy1 - iy0) / 4
        draw.line([(ix0 - 4, gy), (ix0, gy)], fill=_DARK)
        draw.text((x0 + 4, gy - 6), f"{yr[0] + k * (yr[1] - yr[0]) / 4:.0f}", fill=_INK, font=_font(10))
        gx = ix0 + k * (ix1 - ix0) / 4
        draw.text((gx - 8, iy1 + 6), f"{xr[0] + k * (xr[1] - xr[0]) / 4:.0f}", fill=_INK, font=_font(10))
    draw.text((ix1 - 30, iy1 + 6), spec.x_label, fill=_INK, font=_font(10))
    if spec.plot == "trend":
        limit = iy1 - (350 - yr[0]) / (yr[1] - yr[0]) * (iy1 - iy0)
        for gx in range(int(ix0), int(ix1), 12):
            draw.line([(gx, limit), (gx + 6, limit)], fill=LED_COLORS["red"])
    points = [(ix0 + (x - xr[0]) / (xr[1] - xr[0]) * (ix1 - ix0),
               iy1 - min(max((y - yr[0]) / (yr[1] - yr[0]), 0.0), 1.0) * (iy1 - iy0)) for x, y in zip(xs, ys)]
    draw.line(points, fill=_PLOT, width=2)


def _clip(box):
    x0, y0, x1, y1 = box
    clipped = [min(max(x0, 0), WIDTH), min(max(y0, 0), HEIGHT), min(max(x1, 0), WIDTH), min(max(y1, 0), HEIGHT)]
    area = (x1 - x0) * (y1 - y0)
    visible = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
    return clipped, visible / area if area else 0.0


def _modal(draw, modal: Modal):
    w, h = 380, 150
    x0, y0 = ((WIDTH - w) // 2, (HEIGHT - h) // 2) if not modal.hidden else (WIDTH - 92, HEIGHT - 62)
    box = (x0, y0, x0 + w, y0 + h)
    _bevel(draw, box)
    draw.rectangle((x0 + 3, y0 + 3, x0 + w - 3, y0 + 24), fill=_TITLE)
    draw.text((x0 + 8, y0 + 7), modal.title, fill=_LIGHT, font=_font(12))
    draw.ellipse((x0 + 16, y0 + 44, x0 + 44, y0 + 72), fill=(250, 200, 30), outline=_DARK)
    draw.text((x0 + 27, y0 + 48), "!", fill=_INK, font=_font(16))
    draw.multiline_text((x0 + 58, y0 + 44), modal.text.replace(". ", ".\n"), fill=_INK, font=_font(12))
    ok = (x0 + w // 2 - 40, y0 + h - 38, x0 + w // 2 + 40, y0 + h - 12)
    _bevel(draw, ok)
    draw.text((ok[0] + 30, ok[1] + 6), "OK", fill=_INK, font=_font(12))
    return box, ok


def render(screen: Screen) -> Frame:
    """Draw the screen; deterministic in ``screen`` alone."""
    spec = APPS[screen.app]
    image = Image.new("RGB", (WIDTH, HEIGHT), _FACE)
    draw = ImageDraw.Draw(image)
    elements: list[dict[str, Any]] = []
    draw.rectangle((0, 0, WIDTH, 26), fill=_TITLE)
    draw.text((8, 6), spec.title, fill=_LIGHT, font=_font(13))
    draw.text((8, 32), "File   Edit   View   Instrument   Method   Help", fill=_INK, font=_font(12))

    tab_x = 12
    for tab in spec.tabs:
        width = int(draw.textlength(tab, font=_font(12))) + 28
        selected = tab == screen.tab
        box = (tab_x, 54 if selected else 58, tab_x + width, 80)
        _bevel(draw, box)
        draw.text((tab_x + 14, box[1] + 6), tab, fill=_INK, font=_font(12))
        elements.append({"id": f"tab_{tab.lower()}", "role": "tab", "label": tab, "bbox": list(box),
                         "selected": selected, "visible": True})
        tab_x += width + 2
    _bevel(draw, (12, 80, 372, 470))

    row = 0
    for field_spec in spec.fields:
        visible = field_spec.tab == screen.tab
        y = 104 + row * 52
        text = shown(field_spec, screen.values[field_spec.id])
        box = [190, y - 4, 320, y + 22]
        if visible:
            row += 1
            focused = screen.focus == field_spec.id
            draw.text((26, y), field_spec.label, fill=_INK, font=_font(13))
            _bevel(draw, box, sunken=True, fill=_LIGHT)
            if focused:
                draw.rectangle((box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1), outline=_FOCUS, width=2)
            draw.text((box[2] - 8 - draw.textlength(text, font=_font(13)), y), text, fill=_INK, font=_font(13))
            draw.text((328, y), field_spec.unit, fill=_INK, font=_font(12))
        elements.append({"id": field_spec.id, "role": "spinbox", "label": field_spec.label, "tab": field_spec.tab,
                         "unit": field_spec.unit, "bbox": box, "text": text, "value": screen.values[field_spec.id],
                         "visible": visible, "focused": screen.focus == field_spec.id})

    plot_box = (384, 54, 948, 470)
    _plot(draw, screen, spec, plot_box)
    elements.append({"id": "plot", "role": "plot", "label": spec.plot_title, "bbox": list(plot_box),
                     "run": screen.run, "text": f"Run #{screen.run}", "timestamp": screen.run_stamp,
                     "visible": True})

    for i, (led, label) in enumerate(spec.leds):
        cx, cy = 28 + i * 190, 496
        state = screen.leds[led]
        draw.ellipse((cx - 8, cy - 8, cx + 8, cy + 8), fill=LED_COLORS[state], outline=_DARK)
        draw.text((cx + 14, cy - 7), label, fill=_INK, font=_font(12))
        elements.append({"id": led, "role": "led", "label": label, "bbox": [cx - 8, cy - 8, cx + 8, cy + 8],
                         "state": state, "text": state, "visible": True})

    for button, label, x, enabled in (("start", "Start Run", 12, screen.start_enabled),
                                      ("stop", "Stop", 140, True)):
        box = (x, 524, x + 116, 558)
        _bevel(draw, box)
        ink = _INK if enabled else _GRAY_INK
        if not enabled:
            draw.text((x + 31, 534), label, fill=_LIGHT, font=_font(13))
        draw.text((x + 30, 533), label, fill=ink, font=_font(13))
        elements.append({"id": button, "role": "button", "label": label, "bbox": list(box), "enabled": enabled,
                         "text": "enabled" if enabled else "disabled", "visible": True})

    draw.rectangle((0, 572, WIDTH, HEIGHT), fill=_FACE, outline=_SHADOW)
    draw.text((8, 579), screen.status, fill=_INK, font=_font(12))
    clock = _stamp(screen.clock_s)
    draw.text((WIDTH - 8 - draw.textlength(clock, font=_font(12)), 579), clock, fill=_INK, font=_font(12))

    if screen.modal is not None:
        modal_box, ok_box = _modal(draw, screen.modal)
        clipped, fraction = _clip(modal_box)
        ok_clipped, ok_fraction = _clip(ok_box)
        elements.append({"id": "modal", "role": "dialog", "label": screen.modal.title, "bbox": clipped,
                         "text": screen.modal.text, "visible": fraction > 0, "visible_fraction": fraction})
        elements.append({"id": "modal_ok", "role": "button", "label": "OK", "bbox": ok_clipped,
                         "enabled": True, "visible": ok_fraction == 1.0})

    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return Frame(png=buffer.getvalue(), elements=elements)


def overlay(frame: Frame, element_ids: tuple[str, ...] | None = None) -> bytes:
    """The frame with element bounding boxes drawn on it, for review and the replay UI."""
    image = Image.open(io.BytesIO(frame.png)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for element in frame.elements:
        if element_ids is not None and element["id"] not in element_ids:
            continue
        if not element.get("visible", True) and element["role"] != "dialog":
            continue
        draw.rectangle(element["bbox"], outline=(255, 0, 180), width=2)
        draw.text((element["bbox"][0], max(0, element["bbox"][1] - 12)), element["id"], fill=(255, 0, 180),
                  font=_font(10))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def copy_screen(screen: Screen) -> Screen:
    """A detached copy, for rendering what a screen would show under another state."""
    return replace(screen, values=dict(screen.values), leds=dict(screen.leds),
                   modal=None if screen.modal is None else replace(screen.modal))
