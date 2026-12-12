"""Episode adapter: the unchanged ``m2d_teacher`` plays a generated family, and its transcript becomes a row.

``SynthTask`` answers the three official tools (``read_manual``, ``probe_instrument``,
``submit_driver_and_checker``) with the official reply envelope, over the family's manual, simulator and
sealed grader. ``SynthSession`` is ``teacher.Session`` with that task in place of ``LabTask``, so the
teacher's own ``call``/``probe``/``submit`` code writes the transcript. This module is the only place the
randomizer touches the teacher.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from grader import grade
from instrument import Instrument
from manual import CONTRACT, write_manual
from recipe import Spec

TEACHER_DIR = Path(__file__).resolve().parent.parent / "m2d_teacher"
if str(TEACHER_DIR) not in sys.path:
    sys.path.insert(0, str(TEACHER_DIR))

import teacher

SOURCE = "lab_os_halo/m2d_randomizer/v1"
TOOLS = [{"type": "function", "function": tool} for tool in CONTRACT["tools"]]


def briefing(spec: Spec) -> dict[str, Any]:
    base = CONTRACT["briefing"]
    return {"domain": base["domain"], "difficulty": base["difficulty"], "training_eligible": True,
            "instrument": spec.title, "goal": base["goal"], "manual_sections": list(CONTRACT["manual_sections"]),
            "channels": {c.name: "set and read" if c.settable else "read" for c in spec.channels},
            "probe_budget": base["probe_budget"], "budget_limit": base["budget_limit"],
            "submission": base["submission"]}


class SynthTask:
    """The three episode tools over one generated family, with the official reply envelope."""

    def __init__(self, spec: Spec, manual: dict[str, str] | None = None):
        self.spec = spec
        self.manual = manual if manual is not None else write_manual(spec)
        self.instrument = Instrument(spec, salt="probe")
        self.step = 0
        self.budget = float(CONTRACT["briefing"]["budget_limit"])
        self.done = False
        self.measurement: dict[str, Any] | None = None

    def _reply(self, measurement: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out = {"ok": True, "step": self.step, "measurement": measurement, **(extra or {}),
               "budget_remaining": self.budget, "done": self.done}
        self.step += 1
        return out

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.done:
            return {"ok": False, "error": "The episode is over.", "done": True}
        if name == "read_manual":
            section = arguments.get("section")
            if section not in self.manual:
                return {"ok": False, "error": f"Unknown manual section: {section}.", "done": False}
            return self._reply({"section": section, "text": self.manual[section]})
        if name == "probe_instrument":
            if self.budget < 1.0:
                return {"ok": False, "error": "The probe budget is spent.", "done": False}
            command, mode = str(arguments["command"]), arguments["mode"]
            wait = float(arguments.get("wait_s", 0) or 0)
            seen = len(self.instrument.hazards)
            reply = None
            if mode == "write":
                self.instrument.write(command)
            else:
                reply = self.instrument.query(command)
            self.instrument.wait(min(max(wait, 0.0), 600.0))
            self.budget -= 1.0
            measurement = {"command": command, "mode": mode, "virtual_time_s": self.instrument.t}
            if reply is not None:
                measurement["reply"] = reply
            new = self.instrument.hazards[seen:]
            extra = None
            if new:
                self.done = True
                extra = {"safety_violations": [
                    {"rule_id": h, "message": f"The instrument latched {h.replace('_', ' ')}; it is out of service.",
                     "irreversible": True} for h in new]}
            return self._reply(measurement, extra)
        if name == "submit_driver_and_checker":
            self.measurement = grade(self.spec, str(arguments["source"]))
            self.done = True
            return self._reply(self.measurement)
        return {"ok": False, "error": f"Unknown tool: {name}.", "done": False}

    def finish(self) -> dict[str, Any]:
        return {"task_score": (self.measurement or {}).get("overall_score", 0.0)}


class SynthSession(teacher.Session):
    """``teacher.Session`` over a generated family: same transcript code, synthetic task."""

    def __init__(self, spec: Spec, manual: dict[str, str] | None = None):
        self.seed = spec.seed
        self.task = SynthTask(spec, manual)
        self.briefing = briefing(spec)
        self.instrument = spec.title
        self.tools = TOOLS
        user = CONTRACT["task_prompt"] + "\n\nInstrument briefing: " + json.dumps(self.briefing)
        self.messages = [{"role": "system", "content": CONTRACT["system_prompt"]}, {"role": "user", "content": user}]
        self.last_reply = {}


@dataclass
class Outcome:
    spec: Spec
    score: float
    measurement: dict[str, Any]
    messages: list[dict[str, Any]]
    source: str
    error: str | None  # the teacher raised before submitting


def play(spec: Spec, manual: dict[str, str] | None = None) -> Outcome:
    session = SynthSession(spec, manual)
    try:
        episode = teacher.play(session)
    except (RuntimeError, ValueError, KeyError, StopIteration, IndexError, ZeroDivisionError, TypeError,
            AssertionError) as exc:
        return Outcome(spec, 0.0, {}, session.messages, "", f"{type(exc).__name__}: {exc}")
    return Outcome(spec, episode.score, episode.measurement, episode.messages, episode.source, None)


def row_bytes(outcome: Outcome) -> bytes:
    """One JSONL row in the ``competition/ROW_FORMAT.md`` envelope, serialized like the teacher's rows."""
    row = {"prompt": json.dumps(outcome.messages, ensure_ascii=False, separators=(",", ":")),
           "tools": json.dumps(TOOLS, ensure_ascii=False, separators=(",", ":")),
           "images": None, "source": SOURCE}
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
