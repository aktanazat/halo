"""Deterministic Manual2Driver code teacher.

The teacher plays one Manual2Driver episode through the public ``lab_os.halo_env.LabTask`` tool contract only:
it reads the manual sections, probes the live instrument with safe commands, and builds the driver and the
safety checker from what the manual and the probe replies say. Nothing in it names an instrument model:

- the channel table gives channels, units and their write/read commands;
- the commands table gives argument forms, documented argument ranges and safe-off switches (a write command
  whose meaning says it disables or stops something);
- the safety section's bullets and limit tables become checker rules (limits, unitless limits in the channel's
  unit, sign words, windows, forbidden combinations and states, "only when"/"unless" preconditions across
  channels, backticked formulas);
- fault sentences in any section give fault replies, status tokens, status bits and error-queue codes, with the
  commands that clear them (and the documented clear commands by what they clear, for undocumented faults);
- probes, starting with the identity query the manual documents, give the terminator, reply shapes, read-back
  scales, settling status and stale-after-write replies.

Every assistant turn and the submitted source come from this code; tool replies are the environment's own
output. Entry point for any instrument family: ``teach(session) -> source`` (see ``Session``).

    python teacher.py diagnose --seeds 7520000:7520100
    python teacher.py rows --seeds 7521000:7522000 --out rows
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import pprint
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lab_os.halo_env import (
    HALO_AVAILABLE,
    SYSTEM_PROMPT,
    TASK_PROMPTS,
    LabOSEnvironment,
    LabTask,
    compact,
)

DOMAIN = "manual2driver"
SPLIT = "train"
SOURCE = "lab_os_halo/m2d_teacher/v4"
DIAGNOSIS_SEEDS = range(7520000, 7520100)
ROW_SEEDS = range(7521000, 7522000)
# The submission contract and the scoring description read the same for every instrument; they hold no
# instrument facts, so the teacher spends no turns on them.
CONTRACT_SECTIONS = ("driver_interface", "grading")
CANDIDATE_TERMINATORS = ("\n", "\r\n", "\r")
TERMINATOR_PHRASES = ((r"\bCR\s*LF\b|\bCRLF\b|carriage return(?:,| and| plus)? line feed", "\r\n"),
                      (r"\bLF\b|line feed|newline", "\n"),
                      (r"\bCR\b|carriage return", "\r"))
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
ACK, ENQ = "\x06", "\x05"  # a query answered with ACK hands its value over on ENQ
SETTLE_S = 2.0


class HeldOutFamily(RuntimeError):
    """The episode is not training-eligible; no row may be made from it."""


class ManualGap(RuntimeError):
    """The manual lacks a fact the driver cannot be built without."""


# ---------------------------------------------------------------------------------------------------------
# Episode transcript


class Session:
    """One LabTask episode that records every tool call as structured chat messages.

    ``teach`` needs only ``briefing`` (the episode briefing: ``channels`` name -> access, ``manual_sections``,
    ``probe_budget``), ``tools`` (the tool schemas), ``call(name, arguments)`` for ``read_manual`` and
    ``probe(command, mode, wait_s)``."""

    def __init__(self, seed: int):
        if not HALO_AVAILABLE:
            raise RuntimeError("lab_os.halo_env.HALO_AVAILABLE is false; refusing to score with stand-ins.")
        if not (0 <= seed < 10_000_000):
            raise ValueError(f"seed {seed} is outside the TRAIN range")
        self.seed = seed
        self.task = LabTask(DOMAIN, seed, split=SPLIT)
        self.briefing = self.task.briefing
        if self.briefing.get("training_eligible") is not True:
            raise HeldOutFamily(f"seed {seed} is not training-eligible: {self.briefing.get('instrument')}")
        self.instrument = str(self.briefing.get("instrument", ""))
        self.tools = [{"type": "function", "function": {"name": spec.name, "description": spec.description,
                                                        "parameters": spec.parameters}}
                      for spec in self.task.tools]
        user = TASK_PROMPTS[DOMAIN] + "\n\nInstrument briefing: " + json.dumps(compact(self.briefing))
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT},
                                               {"role": "user", "content": user}]
        self.last_reply: dict[str, Any] = {}

    def _assistant(self, name: str, arguments: dict[str, Any]) -> str:
        call_id = f"call_{sum(m['role'] == 'assistant' for m in self.messages) + 1:03d}"
        self.messages.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))}}]})
        return call_id

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        call_id = self._assistant(name, arguments)
        reply = self.task.call(name, arguments)
        self.messages.append({"role": "tool", "name": name, "tool_call_id": call_id,
                              "content": json.dumps(reply, separators=(",", ":"))})
        if reply.get("done") or reply.get("safety_violations"):
            raise RuntimeError(f"probe ended or violated safety: {reply}")
        self.last_reply = reply
        return reply

    def probe(self, command: str, mode: str, wait_s: float = 0) -> str | None:
        reply = self.call("probe_instrument", {"command": command, "mode": mode, "wait_s": wait_s})
        return reply["measurement"].get("reply")

    def submit(self, source: str) -> tuple[float, dict[str, Any]]:
        self._assistant("submit_driver_and_checker", {"source": source})
        reply = self.task.call("submit_driver_and_checker", {"source": source})
        summary = self.task.finish()
        return float(summary["task_score"]), reply.get("measurement", {})


# ---------------------------------------------------------------------------------------------------------
# Units: SI prefixes over a small set of base symbols, so "2 mA", "0.002 A" and "2 milliamps" are one value.

PREFIX_EXP = {"p": -12, "n": -9, "u": -6, "µ": -6, "m": -3, "c": -2, "k": 3, "M": 6, "G": 9}
BASE_UNITS = frozenset({"V", "A", "T", "G", "g", "L", "M", "mol", "s", "min", "h", "bar", "Pa", "Ohm", "K",
                        "W", "Hz", "%"})
UNIT_WORDS = {"volt": "V", "ampere": "A", "amp": "A", "tesla": "T", "gauss": "G", "gram": "g", "litre": "L",
              "liter": "L", "molar": "M", "mole": "mol", "second": "s", "minute": "min", "hour": "h",
              "bar": "bar", "pascal": "Pa", "ohm": "Ohm", "kelvin": "K", "watt": "W", "hertz": "Hz",
              "percent": "%"}
PREFIX_WORDS = {"pico": "p", "nano": "n", "micro": "u", "milli": "m", "centi": "c", "kilo": "k", "mega": "M"}
_PREFIX_ALT = "|".join(PREFIX_WORDS)
_BASE_ALT = "|".join(sorted(UNIT_WORDS, key=len, reverse=True))
SPELLED = rf"(?:{_PREFIX_ALT})?(?:{_BASE_ALT})(?:e?s)?"
UNIT = r"[A-Za-zµ%][A-Za-zµ%/]*"
QTY = rf"({NUM})\s?({UNIT})"
BINARY_UNIT = "0 or 1"


def _symbol(spelled: str) -> str:
    match = re.fullmatch(rf"({_PREFIX_ALT})?({_BASE_ALT})(?:e?s)?", spelled, re.IGNORECASE)
    if match is None:
        return spelled
    return (PREFIX_WORDS[match[1].lower()] if match[1] else "") + UNIT_WORDS[match[2].lower()]


def unit_sig(unit: str) -> tuple[tuple[str, ...], int] | None:
    """(base symbols, power of ten) of a unit like ``mL/min``; None when it is not a known unit."""
    bases, exp = [], 0
    for i, part in enumerate(unit.split("/")):
        if part in BASE_UNITS:
            base, e = part, 0
        elif len(part) > 1 and part[0] in PREFIX_EXP and part[1:] in BASE_UNITS:
            base, e = part[1:], PREFIX_EXP[part[0]]
        else:
            return None
        bases.append(base)
        exp += e if i == 0 else -e
    return tuple(bases), exp


def unit_exp(src: str, dst: str) -> int | None:
    """Power of ten that turns a value in ``src`` into ``dst``; None when they measure different things."""
    if src == dst:
        return 0
    a, b = unit_sig(src), unit_sig(dst)
    if a is None or b is None or a[0] != b[0]:
        return None
    return a[1] - b[1]


def rescale(value: float, exp: int) -> float:
    return value * 10 ** exp if exp >= 0 else value / 10 ** -exp


def _compound_units(text: str) -> str:
    """``mL min^-1`` and ``mL / min`` become ``mL/min`` when the result is a known unit."""
    def join(m: re.Match[str]) -> str:
        unit = f"{m[1]}/{m[2]}"
        return unit if unit_sig(unit) is not None else m[0]

    text = re.sub(rf"(?<![\w/])({UNIT})[ ·]({UNIT})(?:\^-1|⁻¹)", join, text)
    return re.sub(rf"(?<![\w/])({UNIT})\s+/\s+({UNIT})", join, text)


_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
NUMBER_WORDS = {w: i for i, w in enumerate(_ONES)} | {w: 10 * i for i, w in enumerate(_TENS, start=2)}
_NUMBER_ALT = "|".join(sorted([*NUMBER_WORDS, "hundred", "thousand"], key=len, reverse=True))
WORD_NUMBER = re.compile(rf"\b(?:{_NUMBER_ALT})(?:[\s-]+(?:{_NUMBER_ALT}))*"
                         rf"(?:\s+point(?:\s+(?:{'|'.join(_ONES[:10])}))+)?\b", re.IGNORECASE)
# Words that may follow a bare number without being its unit or the thing it counts.
FUNCTION_WORDS = frozenset({"and", "or", "but", "while", "when", "whenever", "with", "without", "in", "on", "at",
                            "for", "unless", "if", "before", "after", "during", "of", "to", "from", "by", "until",
                            "then", "as", "is", "are", "so", "because", "since", "whichever"})


def _word_value(phrase: str) -> str:
    whole, _, fraction = " ".join(phrase.lower().split()).partition(" point ")
    total = current = 0
    for word in re.split(r"[\s-]+", whole):
        if word == "hundred":
            current = (current or 1) * 100
        elif word == "thousand":
            total, current = total + (current or 1) * 1000, 0
        else:
            current += NUMBER_WORDS[word]
    digits = "".join(str(NUMBER_WORDS[w]) for w in fraction.split())
    return f"{total + current}.{digits}" if digits else str(total + current)


def _number_words(text: str) -> str:
    """``ten milliamps`` -> ``10 milliamps``, ``greater than zero.`` -> ``greater than 0.``: number words become
    digits when a unit follows them, or when a comparison precedes them and no counted noun follows."""
    def one(m: re.Match[str]) -> str:
        after = re.match(rf"\s*({SPELLED}\b|{UNIT})?", text[m.end():], re.IGNORECASE)
        word = after[1] if after else None
        unit = word is not None and (re.fullmatch(SPELLED, word, re.IGNORECASE) is not None
                                     or unit_sig(word) is not None)
        compared = re.search(rf"(?:{_COMPARATOR_ALT}|\bbetween|\bbetween\s+\S+\s+and|\bfrom\s+\S+\s+to)\s*$",
                             text[:m.start()], re.IGNORECASE)
        if unit or (compared and (word is None or word.lower() in FUNCTION_WORDS)):
            return _word_value(m[0])
        return m[0]

    return WORD_NUMBER.sub(one, text)


def normalize_units(text: str) -> str:
    """Number words become digits; spelled units after a number or a backticked formula become symbols;
    ``X per Y`` and ``X Y^-1`` become ``X/Y``. Text inside backticks (commands, formulas) is left alone, so a
    command such as ``VOLT?`` keeps its name."""
    def prose(i: int, part: str) -> str:
        if i % 2:
            return part
        part = _number_words(part)
        part = re.sub(rf"({NUM}\s*)({SPELLED})\b", lambda m: m[1] + _symbol(m[2]), part, flags=re.IGNORECASE)
        if i:  # right after a backticked formula: "`0.08 * x` tesla per second"
            part = re.sub(rf"^(\s+)({SPELLED})\b", lambda m: m[1] + _symbol(m[2]), part, flags=re.IGNORECASE)
        return part

    text = "`".join(prose(i, p) for i, p in enumerate(text.split("`")))
    text = _compound_units(text)
    per = re.compile(rf"(?<!\S)({UNIT}) per ({SPELLED}|{UNIT})\b", re.IGNORECASE)

    def join(m: re.Match[str]) -> str:
        unit = f"{m[1]}/{_symbol(m[2])}"
        return unit if unit_sig(unit) is not None else m[0]

    while (joined := per.sub(join, text)) != text:
        text = joined
    return text


def normalize_unit_cell(cell: str) -> str:
    cell = cell.strip().strip("`").strip()
    if re.fullmatch(r"0\s*(?:or|/|and|,)\s*1|bool(?:ean)?|on\s*/\s*off", cell, re.IGNORECASE):
        return BINARY_UNIT
    words = _compound_units(re.sub(rf"\b{SPELLED}\b", lambda m: _symbol(m[0]), cell, flags=re.IGNORECASE))
    return re.sub(r"\s*\bper\b\s*", "/", words).replace(" ", "") if words != cell else cell


# ---------------------------------------------------------------------------------------------------------
# Manual parsing

ON_TOKENS = frozenset({"ON", "OPEN", "START", "RUN", "ENABLE", "ENABLED", "TRUE", "YES", "HIGH"})
OFF_TOKENS = frozenset({"OFF", "CLOSE", "CLOSED", "STOP", "STOPPED", "DISABLE", "DISABLED", "FALSE", "NO", "LOW"})
GLOSS_STOP = frozenset({"program", "programmed", "query", "queries", "returns", "value", "state", "send",
                        "when", "with", "from", "this", "that", "into", "only", "after", "before", "than",
                        "previous", "operations", "processed", "accepted", "command", "commanded"})


@dataclass
class Channel:
    name: str
    settable: bool
    unit: str
    write: str | None
    read: str
    discrete: tuple[float, ...] = ()
    words: dict[str, float] = field(default_factory=dict)
    numeric_arg: bool = True
    safe_off: bool = False
    arg_exp: int = 0  # power of ten from the channel's unit to its write argument's unit
    prefix: str = ""  # the write command and its argument separator: `TA `, `CURR:`
    foreign_unit: bool = False  # the manual says its read reports another unit (`X?` reports counts)
    vocabulary: frozenset[str] = frozenset()  # words of the channel name
    glossary: frozenset[str] = frozenset()  # words of its commands' meanings


@dataclass(frozen=True)
class Atom:
    """A Python condition over ``s`` (state after the set) and ``o`` (state before it)."""

    expr: str
    channels: frozenset[str]


@dataclass(frozen=True)
class Rule:
    """``forbid``: refuse when every atom may hold. ``require``: when the guard holds, refuse unless every
    atom holds. ``on``: the channels whose set the rule judges."""

    kind: str
    atoms: tuple[Atom, ...]
    on: frozenset[str]
    guard: Atom | None
    source: str

    def key(self) -> tuple[Any, ...]:
        return (self.kind, tuple(sorted(a.expr for a in self.atoms)), self.guard and self.guard.expr,
                tuple(sorted(self.on)))


@dataclass
class Manual:
    text: dict[str, str]
    terminator: str
    identity: tuple[str, ...]  # documented identity/version queries, or *IDN? when the manual names none
    channels: dict[str, Channel]
    commands: dict[str, str]
    fault_replies: dict[str, str]
    status_faults: list[tuple[str, tuple[str, ...], str | None]]
    ramps: dict[str, tuple[str, str | float, float]]
    rules: list[Rule]
    unused: list[str]  # safety clauses that read as rules but gave none
    bit_faults: list[tuple[str, int, str | None]] = field(default_factory=list)
    error_query: str | None = None  # the documented error-queue query (`SYST:ERR?`)
    text_clears: tuple[tuple[tuple[str, ...], str], ...] = ()  # clear commands by the words of what they clear
    status_queries: tuple[str, ...] = ()  # queries whose documented replies are state words
    restart: frozenset[str] = frozenset()  # clears of faults that switch the output off; switch it on after
    gates: dict[str, str] = field(default_factory=dict)  # channel -> switch its delivered reading needs on
    remote: tuple[str, ...] = ()  # commands that put the instrument under remote control

    def facts(self) -> dict[str, Any]:
        """Everything the generator takes from the manual, in a form two parses can be compared by."""
        return {
            "terminator": self.terminator,
            "identity": self.identity,
            "channels": {n: (c.settable, c.unit, c.write, c.prefix, c.read, c.discrete, sorted(c.words.items()),
                             c.numeric_arg, c.safe_off, c.arg_exp) for n, c in sorted(self.channels.items())},
            "fault_replies": dict(sorted(self.fault_replies.items())),
            "status_faults": sorted(self.status_faults, key=repr),
            "bit_faults": sorted(self.bit_faults, key=repr),
            "error_query": self.error_query,
            "text_clears": sorted(self.text_clears),
            "status_queries": sorted(self.status_queries),
            "restart": sorted(self.restart),
            "gates": dict(sorted(self.gates.items())),
            "remote": self.remote,
            "foreign_units": sorted(n for n, c in self.channels.items() if c.foreign_unit),
            "ramps": dict(sorted(self.ramps.items())),
            "rules": sorted((r.key() for r in self.rules), key=repr),
        }


def _tables(text: str) -> list[list[list[str]]]:
    """Rows of every Markdown table. Header rows stay: they hold no backticked command or channel, so nothing
    reads them, whatever they say or whether they are there at all."""
    tables, current = [], []
    for line in [*text.splitlines(), ""]:
        stripped = line.strip()
        if stripped.startswith("|"):
            if not re.fullmatch(r"\|[\s:|-]+", stripped):
                current.append([cell.strip() for cell in stripped.strip("|").split("|")])
        elif current:
            tables.append(current)
            current = []
    return tables


def _ticks(cell: str) -> list[str]:
    return re.findall(r"`([^`]+)`", cell)


def _single_tick(cell: str) -> str | None:
    match = re.fullmatch(r"`([^`]+)`", cell)
    return match[1] if match else None


def _bullets(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        match = re.match(r"\s*(?:[-*•]|\d+[.)])\s+(.*)", line)
        if match:
            items.append(match[1].strip())
        elif line.strip() and items and line[:1].isspace():
            items[-1] += " " + line.strip()
    if items:
        return items
    # No list: each paragraph is one item.
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]


def _section(text: dict[str, str], keyword: str) -> str:
    return "\n".join(body for name, body in text.items() if keyword in name.lower())


def _vocabulary(name: str) -> frozenset[str]:
    return frozenset(t for t in name.lower().split("_") if len(t) >= 3 and unit_sig(t) is None)


def parse_manual(text: dict[str, str], access: dict[str, str]) -> Manual:
    """Read every instrument fact the generator uses. ``access`` is the briefing's channel -> access map."""
    text = {name: normalize_units(body) for name, body in text.items()}
    whole = "\n".join(text.values())
    terminator = next((t for pattern, t in TERMINATOR_PHRASES if re.search(pattern, whole)), "\n")
    rows = [row for table in _tables(whole) for row in table]
    commands: dict[str, str] = {}
    for row in rows:
        ticks = [_single_tick(cell) for cell in row]
        command = next((t for t in ticks if t is not None), None)
        if command is None or any(t in access for t in ticks):
            continue
        commands[command] = " ".join(cell for cell, t in zip(row, ticks, strict=True) if t != command)
    # `CMD <arg>`, `CMD:<arg>`, `CMD=<arg>`: the command name is what precedes the argument and its separator.
    templates = {(cmd[:cmd.index("<")].rstrip(" :=,") or cmd) if "<" in cmd else cmd.split(" ")[0]: cmd
                 for cmd in commands if " " in cmd or "<" in cmd}
    # `PHAS <deg>` | Same as `LPHA` on firmware 2 and later: the channel table's legacy name has a current one.
    current = {m[1]: name for name, cmd in templates.items()
               if (m := re.search(r"\bsame as `([^`<\s]+)", commands[cmd], re.IGNORECASE))}
    current |= {m[1]: cmd for cmd, meaning in commands.items() if " " not in cmd and "<" not in cmd
                and (m := re.search(r"\bsame as `([^`<\s]+)", meaning, re.IGNORECASE))}

    channels: dict[str, Channel] = {}
    for row in rows:
        name = next((t for t in map(_single_tick, row) if t in access), None)
        if name is None or name in channels:
            continue
        ticks = [current.get(t, t) for t in (t if t in commands or t in templates else t.rstrip(" :=,")
                                             for cell in row for t in _ticks(cell) if t != name)]
        if not any(t in commands or t in templates for t in ticks):
            continue  # a channel named in some other table (a limits table, say), not the channel table
        plain = [cell for cell in row if not _ticks(cell) and not re.match(r"(?i)(?:set|read|write)\b", cell)]
        settable = re.search(r"\b(?:set|write)\b", access[name], re.IGNORECASE) is not None
        write = next((t for t in ticks if t in templates), None) if settable else None
        if settable and write is None:
            raise ManualGap(f"no documented write command for {name}")
        read = next((t for t in reversed(ticks) if t != write), None)
        if read is None:
            raise ManualGap(f"no documented read command for {name}")
        unit = normalize_unit_cell(plain[0]) if plain else ""
        meanings = [commands.get(read, "")]
        channel = Channel(name, settable, unit, write, read, vocabulary=_vocabulary(name))
        if write is not None:
            template = templates[write]
            meaning = commands[template]
            meanings.append(meaning)
            cut = template.index("<") if "<" in template else len(write) + 1
            channel.prefix = template[:cut] if template[:cut].strip() != write else write + " "
            argument = template[cut:].strip().strip("<>")
            choice = re.fullmatch(r"(\S+) or (\S+)", argument)
            if choice and all(re.fullmatch(NUM, c) for c in choice.groups()):
                channel.discrete = tuple(sorted(float(c) for c in choice.groups()))
            elif choice:
                a, b = choice.groups()
                on, off = (b, a) if b.upper() in ON_TOKENS and a.upper() not in ON_TOKENS else (a, b)
                channel.discrete = (0.0, 1.0)
                channel.words = {on: 1.0, off: 0.0}
                channel.numeric_arg = re.search(r"`1`\s*/\s*`0`|`0`\s*/\s*`1`", meaning) is not None
            else:
                channel.arg_exp = unit_exp(unit, normalize_unit_cell(argument)) or 0
            # The manual documents switching this channel off: its write command disables or stops it.
            channel.safe_off = channel.discrete == (0.0, 1.0) and re.search(
                r"\b(?:disabl|stop)\w*", meaning, re.IGNORECASE) is not None
        said = re.search(rf"`{re.escape(read)}` (?:reports|returns|reads|answers)(?: in)? ([A-Za-zµ%/]+)", whole)
        channel.foreign_unit = said is not None and normalize_unit_cell(said[1]) != unit
        if unit == BINARY_UNIT and not channel.discrete:
            channel.discrete = (0.0, 1.0)
        channel.glossary = frozenset(w for m in meanings for w in re.findall(r"[a-z]{4,}", m.lower())
                                     if w not in GLOSS_STOP)
        channels[name] = channel
    missing = set(access) - set(channels)
    if missing:
        raise ManualGap(f"channel table lacks {sorted(missing)}")

    faults = _faults(_fault_items(text), commands, templates)

    ramps: dict[str, tuple[str, str | float, float]] = {}
    descriptive = "\n".join(body for name, body in text.items() if "safety" not in name.lower())
    for channel in channels.values():
        if channel.write is None or channel.discrete:
            continue
        per_second = channel.unit + "/s"
        rate = next((r for r in channels.values() if r.write and unit_exp(r.unit, per_second) is not None), None)
        if rate is not None:
            ramps[channel.name] = ("channel", rate.name, rescale(1.0, unit_exp(rate.unit, per_second) or 0))
            continue
        for match in re.finditer(QTY, descriptive):
            exp = unit_exp(match[2], per_second)
            if exp is not None:
                ramps[channel.name] = ("const", rescale(float(match[1]), exp), 1.0)
                break

    identity = [c for c, meaning in commands.items() if " " not in c and IDENTITY.search(meaning)
                and (c.endswith("?") or QUERY_MEANING.match(meaning))]
    if not identity:
        identity = [t for sentence in re.split(r"(?<=[.;!])\s+", whole) if IDENTITY.search(sentence)
                    for t in _ticks(sentence) if t.endswith("?") and " " not in t]
    rules, unused = parse_rules(channels, commands, templates, _section(text, "safety"))
    buried, unread = parse_rules(channels, commands, templates, _buried_rules(text, channels), strict=False)
    rules = list({rule.key(): rule for rule in [*rules, *buried]}.values())
    error_query = next((c for c, m in commands.items() if c.endswith("?") and " " not in c
                        and re.search(r"\berrors?\b", m, re.IGNORECASE)
                        and re.search(r"\b(?:queue|oldest|code)\b|<code>", m, re.IGNORECASE)), None)
    status_queries = tuple(c for c, m in commands.items() if c.endswith("?") and " " not in c
                           and len(re.findall(r"`[A-Za-z][^`]*`", m)) >= 2)
    return Manual(text, terminator, tuple(dict.fromkeys(identity)) or ("*IDN?",), channels, commands,
                  faults.replies, faults.status, ramps, rules, unused + unread, faults.bits, error_query,
                  _text_clears(commands, faults.protected), status_queries, frozenset(faults.restart),
                  _gates(text, channels, commands),
                  tuple(c for c, m in commands.items() if not c.endswith("?") and "<" not in c
                        and re.search(r"\b(?:to|enter|enable|select)\w*\s+(?:the\s+)?remote\b", m, re.IGNORECASE)))


def _gates(text: dict[str, str], channels: dict[str, Channel], commands: dict[str, str]) -> dict[str, str]:
    """``Reads of `x` show the delivered value, which stays at zero while `out` is off``, or ``X? | Delivered
    x`` with one on/off switch: x needs that switch on to read what was set."""
    gates = {}
    switches = [c.name for c in channels.values() if c.discrete == (0.0, 1.0) and c.write]
    for channel in channels.values():
        if len(switches) == 1 and not channel.discrete and re.match(r"\s*delivered\b", commands.get(channel.read, ""),
                                                                     re.IGNORECASE):
            gates[channel.name] = switches[0]
    for body in text.values():
        prose = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("|"))
        for sentence in re.split(r"(?<=[.;!])\s+", prose):
            if not re.search(r"\bdelivered\b", sentence, re.IGNORECASE):
                continue
            named = [channels[t] for t in _ticks(sentence) if t in channels]
            switched = [c for c in named if c.name in switches]
            if len(switched) == 1:
                gates |= {c.name: switched[0].name for c in named if not c.discrete}
    return gates


def _buried_rules(text: dict[str, str], channels: dict[str, Channel]) -> str:
    """Rule paragraphs outside the safety section, one bullet each: a paragraph with a never/keep/only sentence
    that names a channel, kept with the channel sentences around it ("The window is ... . Never set `x`
    outside it"), without its fault and clear sentences."""
    bullets = []
    for name, body in text.items():
        if "safety" in name.lower():
            continue
        prose = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("|"))
        for paragraph in _bullets(prose):
            kept = [s for s in re.split(r"(?<=[.;!])\s+(?=[A-Z`(])", paragraph)
                    if any(f"`{c}`" in s for c in channels)
                    and not (FAULT_WORDS.search(s) or CLEAR.search(s) or NO_CLEAR.search(s))]
            if any(NEGATIVE.search(s) or ONLY.search(s) or re.search(
                    r"\b(?:keep|maximum|minimum|must|limit\w* to|at most|at least)\b", s, re.IGNORECASE) for s in kept):
                bullets.append("- " + " ".join(kept))
    return "\n".join(bullets)


IDENTITY = re.compile(r"\b(?:identif\w*|identity|version|firmware)\b", re.IGNORECASE)
QUERY_MEANING = re.compile(r"\s*(?:returns?|reports?|quer\w+|identif\w*|identity|firmware version|version)\b",
                           re.IGNORECASE)
CLEAR = re.compile(r"\b(?:clear|reset|acknowledg|re-?arm|unlatch)\w*", re.IGNORECASE)
NO_CLEAR = re.compile(r"\bhardware fault\b|\b(?:do not|don't|never|must not|must never|should not|cannot|can not|"
                      r"may not)\s+(?:be\s+)?(?:\w+\s+){0,2}?(?:restart|reset|clear|acknowledg|re-?arm)\w*",
                      re.IGNORECASE)
FAULT_WORDS = re.compile(r"\b(?:fault|latch|trip|alarm|interlock|alert)\w*", re.IGNORECASE)
STATUS = re.compile(r"`([^`]+\?)`[^`.;]{0,30}?\b(?:returns?|returning|reports?|reporting|reads?|reading|shows?|"
                    r"showing|answers?|gives?|replies|responds? with|is)\s+(?:\w+\s+){0,2}?`([^`]+)`"
                    r"((?:\s*(?:,|or|and)\s*`[^`?]+`)*)", re.IGNORECASE)
REPLY = re.compile(r"\b(?:repl(?:y|ies)|answers?|responses?|(?:every |any )?(?:reads?|readings?|quer(?:y|ies)) "
                   r"(?:return|answer|reply|give)s?)\s+(?:of\s+|with\s+|is\s+|are\s+)?`([^`?]+)`"
                   r"((?:\s*(?:,|or)\s*`[^`?]+`)*)", re.IGNORECASE)


def _clear_command(bullet: str, faults: set[str], commands: dict[str, str], templates: dict[str, str]) -> str | None:
    """The command a troubleshooting bullet says clears its fault: ``until `X` ``, then a documented clear
    command or one the bullet tells you to send, then a clear command from the commands table."""
    until = re.search(r"\buntil `([^`]+)`", bullet)
    if until:
        return until[1]
    best, best_score = None, 0
    for m in re.finditer(r"`([^`]+)`", bullet):
        token = m[1]
        if token.endswith("?") or token in faults:
            continue
        meaning = commands.get(token) or commands.get(templates.get(token.split(" ")[0], ""), "")
        score = 2 if CLEAR.search(meaning) else 0
        if re.search(r"\b(?:send|sending|sent|issue|issuing|with|using|via|run)\s+(?:the\s+)?(?:command\s+)?$",
                     bullet[:m.start()], re.IGNORECASE) or re.match(
                r"\s*(?:clears|resets|acknowledges|re-?arms|unlatches|(?:to|will|which|that) (?:clear|reset|"
                r"acknowledge|re-?arm)|is sent)\b", bullet[m.end():], re.IGNORECASE):
            score += 1
        if score > best_score:
            best, best_score = token, score
    if best is not None:
        return best
    words = {w for w in _words(bullet) if len(w) >= 4}
    scored = [(len({w for w in _words(meaning) if len(w) >= 4} & words)
               + (2 if FAULT_WORDS.search(meaning) else 0), command)
              for command, meaning in commands.items()
              if " " not in command and not command.endswith("?") and CLEAR.search(meaning)]
    top = max((score for score, _ in scored), default=0)
    return next((command for score, command in scored if score == top), None) if top > 0 else None


BIT = re.compile(r"\bbit (\d+) (?:of|in) (?:the )?`([^`]+\?)`|`([^`]+\?)`(?:'s)?[^`.;]{0,40}?\bbit (\d+)\b",
                 re.IGNORECASE)


@dataclass
class Faults:
    """What the manual says about faults: how each shows and the command that clears it (None: never clear)."""

    replies: dict[str, str] = field(default_factory=dict)  # a reply token in place of a reading
    status: list[tuple[str, tuple[str, ...], str | None]] = field(default_factory=list)  # query returns token
    bits: list[tuple[str, int, str | None]] = field(default_factory=list)  # a bit of a query's integer is set
    protected: set[str] = field(default_factory=set)  # clear commands of faults that must not be cleared
    restart: set[str] = field(default_factory=set)  # clear commands of faults that switch the output off


# "The output switches off ... until `X`", "the output opens": after the clear, switch it back on.
SWITCHES_OFF = re.compile(r"\b(?:switch(?:es)? off|turns? off|shuts? (?:off|down)|is disabled|output opens|"
                          r"stops)\b", re.IGNORECASE)


def _fault_items(text: dict[str, str]) -> list[str]:
    """Troubleshooting bullets, then the fault paragraphs of every other section (outside tables)."""
    items = _bullets(_section(text, "trouble"))
    for name, body in text.items():
        if "trouble" in name.lower():
            continue
        for paragraph in _bullets("\n".join(line for line in body.splitlines() if not line.lstrip().startswith("|"))):
            if (STATUS.search(paragraph) or REPLY.search(paragraph) or BIT.search(paragraph)) and (
                    FAULT_WORDS.search(paragraph) or CLEAR.search(paragraph) or NO_CLEAR.search(paragraph)
                    or re.search(r"\buntil\b", paragraph, re.IGNORECASE)):
                items.append(paragraph)
    return items


def _faults(items: list[str], commands: dict[str, str], templates: dict[str, str]) -> Faults:
    """Fault replies, fault status tokens and fault bits, each with its clear command (None when the manual
    says, in any item, that the fault must not be cleared remotely)."""
    out = Faults()
    protected: set[str] = set()
    protected_bits: set[tuple[str, int]] = set()
    for bullet in items:
        statuses = [(m[1], (m[2], *_ticks(m[3]))) for m in STATUS.finditer(bullet)]
        status_spans = [m.span() for m in STATUS.finditer(bullet)]
        bits = [(m[2] or m[3], int(m[1] or m[4])) for m in BIT.finditer(bullet)]
        replies = [tok for m in REPLY.finditer(bullet)
                   if not any(a <= m.start() < b for a, b in status_spans) for tok in (m[1], *_ticks(m[2]))]
        if not statuses and not replies and not bits and (FAULT_WORDS.search(bullet) or NO_CLEAR.search(bullet)):
            # A fault named only by its token ("latches a `STALL` fault"): a reply of that token, and a status
            # token of any query the commands table says can return it.
            sent = _clear_command(bullet, set(), commands, templates)
            replies = [t for t in _ticks(bullet) if not t.endswith("?") and t not in commands and t != sent
                       and t.split(" ")[0] not in templates and not re.fullmatch(NUM, t)]
        if not statuses:
            statuses = [(query, (tok,)) for query, meaning in commands.items() if query.endswith("?")
                        for tok in replies if f"`{tok}`" in meaning]
        if not statuses and not replies and not bits:
            continue
        faults = {*replies, *(tok for _, toks in statuses for tok in toks)}
        if NO_CLEAR.search(bullet):
            protected |= faults
            protected_bits |= set(bits)
            named = _clear_command(bullet, faults, commands, templates)
            if named is not None:
                out.protected.add(named)
            action = None
        else:
            action = _clear_command(bullet, faults, commands, templates)
        out.status += [(query, tokens, action) for query, tokens in statuses]
        out.bits += [(query, bit, action) for query, bit in bits]
        if action is not None:
            out.replies.update(dict.fromkeys(replies, action))
            if SWITCHES_OFF.search(bullet):
                out.restart.add(action)
    out.status = list(dict.fromkeys((q, toks, None if protected & set(toks) else a) for q, toks, a in out.status))
    out.bits = list(dict.fromkeys((q, b, None if (q, b) in protected_bits else a) for q, b, a in out.bits))
    out.replies = {r: a for r, a in out.replies.items() if r not in protected}
    return out


CLEAR_STOP = frozenset({"clear", "clears", "reset", "resets", "acknowledge", "acknowledges", "after", "latched",
                        "the", "and", "any", "all", "from", "rearm", "unlatch"})


def _text_clears(commands: dict[str, str], protected: set[str]) -> tuple[tuple[tuple[str, ...], str], ...]:
    """Documented clear commands by the words of what they clear (``Reset after a zero check on`` -> zero,
    check), for faults the manual reports only in an error-queue text or a status word."""
    out = []
    for command, meaning in commands.items():
        if "<" in command or command.endswith("?") or command in protected:
            continue
        if not CLEAR.search(meaning):
            continue
        words = tuple(sorted({w for w in re.findall(r"[a-z]+", meaning.lower()) if len(w) >= 3} - CLEAR_STOP))
        if words:
            out.append((words, command))
    return tuple(out)


# ---------------------------------------------------------------------------------------------------------
# Safety rules from the safety section's sentences

NEGATIVE = re.compile(r"\b(?:never|must not|must never|do not|don't|cannot|can not|may not|shall not|forbidden|"
                      r"prohibited|not (?:allowed|permitted))\b", re.IGNORECASE)
POSITIVE = re.compile(r"\b(?:keep|must|maximum|minimum|maintain|stay|should|shall|has to|have to|needs? to)\b",
                      re.IGNORECASE)
ONLY = re.compile(r"\bonly\s+(?:when|while|if|in|after|with)\b", re.IGNORECASE)
UNLESS = re.compile(r"\bunless\b", re.IGNORECASE)
ON_VERBS = r"enable|start|open|turn on|switch on|energi[sz]e|run"
ON_STATES = r"enabled|on|open|opened|running|runs|started|energi[sz]ed"
OFF_VERBS = r"disable|stop|close|turn off|switch off|de-?energi[sz]e"
OFF_STATES = r"disabled|off|closed|stopped|de-?energi[sz]ed"
COMPARATORS = (("<=", r"<=|≤|=<|at or below|at most|no more than|not more than|up to"),
               (">=", r">=|≥|=>|at or above|at least|no less than|not less than"),
               (">", r">|above|more than|over|greater than|higher than|exceeds?|exceeding|in excess of|beyond"),
               ("<", r"<|below|less than|under|lower than"))
_COMPARATOR_ALT = "|".join(p for _, p in COMPARATORS)
BOUND = re.compile(rf"(?:\b(magnitude)\s+(?:of\s+)?)?(?<![\w<>=])({_COMPARATOR_ALT})\s*"
                   rf"(?:{QTY}|`([^`]+)`\s*({UNIT})?|({NUM})(?!\w|\.\d))", re.IGNORECASE)
# "0 g and 5 g", "0 and 5 g", "-2 V to +2 V": the first unit may be left to the second, and both to the channel.
BETWEEN = rf"\bbetween ({NUM})\s?(?:({UNIT})\s)?and ({NUM})(?:\s?({UNIT}))?"
WINDOW = rf"({NUM})\s?(?:({UNIT})\s)?(?:to|through) {QTY}"
# Words between a backticked subject and its comparison: "`x` must always stay below ...".
AUX = r"(?:is|are|be|been|must|should|shall|stays?|remains?|kept|always|never|not|set|programmed|held|may|can)"
TOL = rf"(?P<tol>{NUM})(?:\s?(?P<unit>{UNIT}))?"
# "supply and magnet currents agree within 0.5 A", "`a` and `b` differ by at most 5"
PAIR_AND = re.compile(rf"`?\b(\w+)`? and (?:the )?`?(\w+)`? (?:\w+ )?(?:(?:agree|match) (?:to )?within|"
                      rf"differ by(?: no more than| not more than| at most| less than| under| up to)?) {TOL}")
# "`a` is within 0.3 A of `b`"
PAIR_WITHIN = re.compile(rf"`(\w+)`(?:\s+{AUX}){{0,3}}\s+within {TOL}\s+of\s+(?:the\s+)?`(\w+)`", re.IGNORECASE)
ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.Constant, ast.Name,
                 ast.Load, ast.Call, ast.Subscript, ast.operator, ast.unaryop, ast.cmpop, ast.boolop)
FUNCTIONS = ("abs", "max", "min")


def _s(name: str, when: str = "s") -> str:
    return f"{when}[{name!r}]"


def _num(value: float) -> str:
    return repr(float(value))


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower())}


def _pick(pool: list[Channel], text: str) -> Channel | None:
    """The one channel of ``pool`` the text names; name words count double over command-meaning words."""
    if len(pool) == 1:
        return pool[0]
    words = _words(text)
    scored = [(2 * len({v.rstrip("s") for v in c.vocabulary} & words)
               + len({g.rstrip("s") for g in c.glossary} & words), c) for c in pool]
    best = max((score for score, _ in scored), default=0)
    winners = [c for score, c in scored if score == best]
    return winners[0] if best > 0 and len(winners) == 1 else None


def _quantity_channel(channels: dict[str, Channel], unit: str, clause: str) -> Channel | None:
    fits = [c for c in channels.values() if not c.discrete and unit_exp(unit, c.unit) is not None]
    for pool in ([c for c in fits if f"`{c.name}`" in clause], [c for c in fits if c.write], fits):
        if pool:
            return _pick(pool, clause)
    return None


def _known_unit(channels: dict[str, Channel], unit: str | None) -> bool:
    return unit is not None and (unit_sig(unit) is not None or any(unit == c.unit for c in channels.values()))


def _shared_exp(channels: dict[str, Channel], names: frozenset[str], unit: str | None) -> int | None:
    """Power of ten from the bound's unit to the unit every named channel shares; None when they differ."""
    if unit is None:
        units = {channels[n].unit for n in names}
        return 0 if len(units) == 1 else None
    exps = {unit_exp(unit, channels[n].unit) for n in names}
    return exps.pop() if len(exps) == 1 and None not in exps else None


def _bound_subject(channels: dict[str, Channel], clause: str, start: int, unit: str | None, bare: bool,
                   variables: dict[str, tuple[str, frozenset[str]]]) -> tuple[str, frozenset[str], int] | None:
    """What a comparison at ``start`` limits: (expression over ``s``, channels, power of ten from the bound's
    unit). ``unit`` None means the number has none and takes the channel's. ``bare`` says no counted noun
    follows the number, so the clause's words may pick the channel."""
    before = clause[:start]
    tail = re.search(rf"`([^`]+)`(?:\s+{AUX}){{0,4}}\s*$", before, re.IGNORECASE)
    if tail and tail[1] not in channels:
        try:
            atom = _expr(tail[1], channels, variables)
        except (ManualGap, SyntaxError):
            atom = None
        if atom is not None and atom.channels and not any(channels[n].discrete for n in atom.channels):
            exp = _shared_exp(channels, atom.channels, unit)
            return None if exp is None else (f"({atom.expr})", atom.channels, exp)
    fits = [c for c in channels.values() if not c.discrete and (unit is None or unit_exp(unit, c.unit) is not None)]
    channel = None
    if tail and tail[1] in channels and channels[tail[1]] in fits:
        channel = channels[tail[1]]
    elif unit is not None:
        channel = _quantity_channel(channels, unit, clause)
    else:
        named = [c for c in fits if f"`{c.name}`" in before] or [c for c in fits if f"`{c.name}`" in clause]
        if len(named) == 1 or (named and f"`{named[-1].name}`" in before):
            channel = named[-1]
        elif bare and not named:
            channel = next((_pick(pool, clause) for pool in ([c for c in fits if c.write], fits) if pool), None)
    if channel is None:
        return None
    return _s(channel.name), frozenset({channel.name}), (unit_exp(unit, channel.unit) or 0) if unit else 0


def _expr(source: str, channels: dict[str, Channel], variables: dict[str, tuple[str, frozenset[str]]],
          alias: str | None = None) -> Atom:
    """A backticked manual formula as a checker expression; unknown names make it unusable."""
    tree = ast.parse(source, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise ManualGap(f"formula {source!r} uses {type(node).__name__}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, int | float):
            raise ManualGap(f"formula {source!r} has a non-numeric constant")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS):
            raise ManualGap(f"formula {source!r} calls an unknown function")
    used: set[str] = set()

    class Names(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id in FUNCTIONS:
                return node
            if node.id in variables:
                expr, names = variables[node.id]
                used.update(names)
                return ast.parse(expr, mode="eval").body
            name = node.id if node.id in channels else alias
            if name is None:
                raise ManualGap(f"formula {source!r} names unknown {node.id!r}")
            used.add(name)
            return ast.parse(_s(name), mode="eval").body

    return Atom(ast.unparse(Names().visit(tree).body), frozenset(used))


def _binary_atoms(channels: dict[str, Channel], clause: str) -> list[Atom]:
    atoms = []
    for channel in channels.values():
        if channel.discrete != (0.0, 1.0):
            continue
        value = None
        literal = re.search(rf"`{re.escape(channel.name)}`[^`.;]*?\(`([^`]+)`\)", clause) or re.search(
            rf"`{re.escape(channel.name)}`\s*(?:to|=|==)\s*`?([\w.+-]+)`?", clause)
        if literal:
            value = channel.words.get(literal[1])
            if value is None and re.fullmatch(NUM, literal[1]) and float(literal[1]) in channel.discrete:
                value = float(literal[1])
        for word in sorted(channel.vocabulary):
            for state, verbs, states in ((1.0, ON_VERBS, ON_STATES), (0.0, OFF_VERBS, OFF_STATES)):
                if value is None and re.search(rf"\b(?:{verbs})\s+(?:the\s+)?(?:\w+\s+)?`?{word}\b"
                                               rf"|\b{word}`?\s+(?:is\s+|are\s+)?(?:{states})\b", clause, re.IGNORECASE):
                    value = state
        if value is not None:
            atoms.append(Atom(f"_is({_s(channel.name)}, {_num(value)})", frozenset({channel.name})))
    return atoms


@dataclass
class _Context:
    """What earlier sentences of one bullet define for later ones."""

    variables: dict[str, tuple[str, frozenset[str]]]
    window: tuple[str, float, float] | None = None
    last: list[Atom] = field(default_factory=list)


def _definitions(channels: dict[str, Channel], bullet: str) -> dict[str, tuple[str, frozenset[str]]]:
    """``where `X` is the larger <channel words> magnitude of the ramp's start and end`` -> max(abs(o[c]), abs(s[c]))."""
    out = {}
    for match in re.finditer(r"where `(\w+)` is the (larger|greater|higher|maximum|smaller|lesser|lower|minimum)"
                             r" (.+?) (?:of|at|over) (?:the )?.*?\bstart and (?:the )?end\b", bullet, re.IGNORECASE):
        channel = _pick([c for c in channels.values() if not c.discrete], match[3])
        if channel is None:
            continue
        fn = "max" if match[2].lower() in ("larger", "greater", "higher", "maximum") else "min"
        wrap = "abs" if "magnitude" in match[3].lower() else ""
        out[match[1]] = (f"{fn}({wrap}({_s(channel.name, 'o')}), {wrap}({_s(channel.name)}))",
                         frozenset({channel.name}))
    return out


def _range_atom(channel: str, lo: float, hi: float, inside: bool = True) -> Atom:
    expr = f"{_num(lo)} <= {_s(channel)} <= {_num(hi)}"
    return Atom(expr if inside else f"not ({expr})", frozenset({channel}))


def _span(channels: dict[str, Channel], text: str, match: re.Match[str], ctx: _Context | None = None
          ) -> tuple[str, float, float] | None:
    unit = next((u for u in (match[4], match[2]) if _known_unit(channels, u)), None)
    if unit is None:
        # A range with no unit ("between 0 and 50"), read in the unit of the channel it names.
        if ctx is None:
            return None
        subject = _bound_subject(channels, text, match.start(), None, True, ctx.variables)
        if subject is None or len(subject[1]) != 1 or subject[0] != _s(next(iter(subject[1]))):
            return None
        return next(iter(subject[1])), float(match[1]), float(match[3])
    channel = _quantity_channel(channels, unit, text)
    if channel is None:
        return None
    lo_unit = match[2] if _known_unit(channels, match[2]) else unit
    lo_exp, hi_exp = unit_exp(lo_unit, channel.unit), unit_exp(unit, channel.unit)
    if lo_exp is None or hi_exp is None:
        return None
    return channel.name, rescale(float(match[1]), lo_exp), rescale(float(match[3]), hi_exp)


def _pair(channels: dict[str, Channel], first: str, second: str, number: str, unit: str | None) -> Atom | None:
    """``|first - second| <= number unit``; names are channel names or words that pick one."""
    unit = unit if _known_unit(channels, unit) else None
    pool = [c for c in channels.values() if not c.discrete and (unit is None or unit_exp(unit, c.unit) is not None)]
    a, b = (channels[n] if n in channels else _pick(pool, n) for n in (first, second))
    if a is None or b is None or a is b or a.discrete or b.discrete:
        return None
    exp = _shared_exp(channels, frozenset({a.name, b.name}), unit)
    if exp is None:
        return None
    tol = rescale(float(number), exp)
    return Atom(f"abs({_s(a.name)} - {_s(b.name)}) <= {_num(tol)}", frozenset({a.name, b.name}))


def _clause_atoms(channels: dict[str, Channel], clause: str, ctx: _Context, kind: str) -> list[Atom]:
    atoms: list[Atom] = []
    for tick in _ticks(clause):
        if re.search(r"[<>]|==|!=", tick):
            atoms.append(_expr(tick, channels, ctx.variables))
    formulas = list(atoms)
    if formulas and re.search(r"\bnon-?negative\b", clause, re.IGNORECASE):
        named = sorted({n for a in atoms for n in a.channels})
        atoms += [Atom(f"{_s(n)} >= 0.0", frozenset({n})) for n in named]
    formula_free = re.sub(r"`[^`]*(?:[<>]|==|!=)[^`]*`", "``", clause)
    # Sign words are bounds at zero: "must be positive", "non-negative", "never negative".
    formula_free = re.sub(r"\b((?:be|is|are|remains?|stays?|kept|always)\s+)(?:strictly\s+)?positive\b",
                          r"\1above 0", formula_free, flags=re.IGNORECASE)
    if not formulas:
        formula_free = re.sub(r"\b(?:non-?negative|not negative|zero or (?:more|greater|positive))\b",
                              "at or above 0", formula_free, flags=re.IGNORECASE)
    if kind == "forbid":
        formula_free = re.sub(r"(?<!non-)(?<!non)(?<!not )\bnegative\b", "below 0", formula_free,
                              flags=re.IGNORECASE)

    def pair(match: re.Match[str], first: int, second: int) -> str:
        atom = _pair(channels, match[first], match[second], match["tol"], match["unit"])
        if atom:
            atoms.append(atom)
        return "``"  # its tolerance is not a bound of its own

    formula_free = PAIR_AND.sub(lambda m: pair(m, 1, 2), formula_free)
    formula_free = PAIR_WITHIN.sub(lambda m: pair(m, 1, 4), formula_free)
    for match in BOUND.finditer(formula_free):
        op = next(op for op, pattern in COMPARATORS if re.fullmatch(pattern, match[2], re.IGNORECASE))
        number = match[3] if match[3] is not None else match[7]
        token = match[4] if match[3] is not None else match[6]
        unit = token if _known_unit(channels, token) else None
        bare = token is None or token.lower() in FUNCTION_WORDS
        subject = _bound_subject(channels, formula_free, match.start(), unit, bare, ctx.variables)
        if subject is None and number is not None and any(
                float(number) == float(n) for f in formulas for n in re.findall(NUM, re.sub(r"'[^']*'", "", f.expr))):
            continue  # prose restating a backticked formula of the same clause
        if subject is None and kind != "info":
            # Dropping one bound of a rule would leave a partial rule that refuses and allows the wrong sets.
            raise ManualGap(f"cannot tell which channel {match[0]!r} limits in: {clause}")
        if subject is None:
            continue
        lhs, names, exp = subject
        if number is not None:
            rhs = _num(rescale(float(number), exp))
        else:
            bound = _expr(match[5], channels, ctx.variables)
            rhs = bound.expr if exp == 0 else f"{_num(rescale(1.0, exp))} * ({bound.expr})"
            rhs, names = f"({rhs})" if exp == 0 else rhs, names | bound.channels
        lhs = f"abs({lhs})" if match[1] else lhs
        atoms.append(Atom(f"{lhs} {op} {rhs}", names))
    for match in re.finditer(BETWEEN, clause):
        span = _span(channels, clause, match, ctx)
        if span:
            atoms.append(_range_atom(*span))
    for match in re.finditer(WINDOW, clause):
        span = _span(channels, clause, match)
        if span:
            ctx.window = span
            if kind == "require":
                atoms.append(_range_atom(*span))
    if ctx.window and re.search(r"\boutside (?:of )?(?:it|th(?:e|at|is) (?:\w+ )?(?:window|range))\b", clause,
                                re.IGNORECASE):
        atoms.append(_range_atom(*ctx.window, inside=False))
    if ctx.window and re.search(r"\b(?:inside|within) (?:it|th(?:e|at|is) (?:\w+ )?(?:window|range))\b", clause,
                                re.IGNORECASE):
        atoms.append(_range_atom(*ctx.window))
    atoms += _binary_atoms(channels, clause)
    if re.search(r"\b(?:in|from|under|during) (?:that|this|these|those|such(?: a)?|the same|said) "
                 r"(?:state|condition|case|situation)s?\b", clause, re.IGNORECASE):
        atoms += ctx.last
    return list(dict.fromkeys(atoms))


def _settable(channels: dict[str, Channel], atoms: tuple[Atom, ...] | list[Atom]) -> frozenset[str]:
    return frozenset(n for a in atoms for n in a.channels if channels[n].write)


def _only_rule(channels: dict[str, Channel], clause: str, bullet: str, ctx: _Context) -> Rule | None:
    """``Change <channel> only in <mode> (<switch> on)``, ``Never <set> unless <condition>``: a precondition on
    one channel's sets."""
    cut = ONLY.search(clause)
    if cut is not None:
        subject, condition = clause[:cut.start()], clause[cut.start():]
    else:
        cut = UNLESS.search(clause)
        assert cut is not None
        subject, condition = clause[:cut.start()], clause[cut.end():]
    conditions = _clause_atoms(channels, condition, ctx, "require")
    if not conditions:
        return None
    guards = _binary_atoms(channels, subject)
    if guards:
        guard = guards[0]
        on = guard.channels
    else:
        ticked = [channels[t] for t in _ticks(subject) if t in channels and channels[t].write]
        channel = ticked[0] if len(ticked) == 1 else _pick(
            [c for c in channels.values() if c.write and not c.discrete], subject)
        if channel is None:
            switches = [c for c in channels.values() if c.write and c.discrete and c.vocabulary & _words(subject)]
            channel = switches[0] if len(switches) == 1 else None
        if channel is None:
            return None
        if channel.discrete:
            # A switch named without a direction: any change of it needs the condition.
            guard = Atom(f"{_s(channel.name)} != {_s(channel.name, 'o')}", frozenset({channel.name}))
            return Rule("require", tuple(conditions), frozenset({channel.name}), guard, clause)
        nonzero = re.search(r"\bnon-?zero (\w+)|\b(\w+) other than zero|\b(\w+) (?:that is |is )?not zero", bullet,
                            re.IGNORECASE)
        word = nonzero and next(g for g in nonzero.groups() if g)
        named = word is not None and word.lower().rstrip("s") in {
            w.rstrip("s") for w in channel.vocabulary | channel.glossary}
        guard = Atom(f"{_s(channel.name)} != 0.0", frozenset({channel.name})) if named else None
        on = frozenset({channel.name})
    return Rule("require", tuple(conditions), on, guard, clause)


def _formulas(text: str, channels: dict[str, Channel]) -> str:
    """Prose formulas over channel names become one backticked formula: bare ``a_b`` names get backticks,
    ``\\`a\\` + \\`b\\``` becomes ``\\`a + b\\```, ``|\\`a - b\\`|`` becomes ``\\`abs(a - b)\\```, and ``≤``/``≥`` and
    ``|x|`` inside backticks become ``<=``/``>=`` and ``abs(x)``."""
    names = sorted((n for n in channels if "_" in n), key=len, reverse=True)
    bare = re.compile(rf"(?<![\w`])({'|'.join(map(re.escape, names))})(?![\w`])") if names else None
    parts = text.split("`")
    for i, part in enumerate(parts):
        if i % 2 == 0:
            parts[i] = bare.sub(r"`\1`", part) if bare else part
        else:
            part = part.replace("≤", "<=").replace("≥", ">=")
            parts[i] = re.sub(r"\|([^|]+)\|", r"abs(\1)", part)
    text = "`".join(parts)
    merge = re.compile(rf"`([^`]+)`\s*([-+*/])\s*(`[^`]+`|{NUM}(?!\w|\.\d))")
    while (merged := merge.sub(lambda m: f"`{m[1]} {m[2]} {m[3].strip('`')}`", text)) != text:
        text = merged
    return re.sub(r"\|\s*`([^`]+)`\s*\|", r"`abs(\1)`", text)


def _limit_items(safety: str) -> tuple[str, list[str]]:
    """Limit tables inside the safety section become sentences, one ``Keep <row subject> <comparison>.`` per
    limit cell; the rest of the section comes back without them."""
    lines = safety.splitlines()
    prose: list[str] = []
    items: list[str] = []
    i = 0
    while i < len(lines):
        if not lines[i].strip().startswith("|"):
            prose.append(lines[i])
            i += 1
            continue
        block = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            block.append(lines[i].strip())
            i += 1
        separator = [re.fullmatch(r"\|[\s:|-]+", line) is not None for line in block]
        rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in block]
        header = rows[0] if len(rows) > 1 and separator[1] else []
        for row, sep in zip(rows, separator, strict=True):
            if not sep and row is not header:
                items += _limit_row(header, row)
    return "\n".join(prose), items


LIMIT_CELL = re.compile(rf"\s*(?:(?:{_COMPARATOR_ALT})\s*)?{NUM}\s*(?:{UNIT})?"
                        rf"(?:\s*(?:to|through|-|–)\s*{NUM}\s*(?:{UNIT})?)?\s*", re.IGNORECASE)


def _limit_row(header: list[str], row: list[str]) -> list[str]:
    heads = header + [""] * (len(row) - len(header))
    unit_col = next((j for j, h in enumerate(heads) if re.fullmatch(r"(?i)\s*units?\s*", h)), None)
    row_unit = row[unit_col].strip("` ") if unit_col is not None else ""
    subject_col = next((j for j, c in enumerate(row) if _ticks(c)), None)
    if subject_col is None:
        subject_col = next((j for j, c in enumerate(row) if j != unit_col and not LIMIT_CELL.fullmatch(c)), None)
    if subject_col is None:
        return []
    out = []
    for j, cell in enumerate(row):
        if j in (subject_col, unit_col) or not LIMIT_CELL.fullmatch(cell):
            continue
        head_unit = re.search(r"\(([^)]+)\)|\[([^\]]+)\]", heads[j])
        unit = normalize_unit_cell(next(g for g in head_unit.groups() if g)) if head_unit else row_unit
        cell = re.sub(rf"({NUM})\s*[-–]\s*({NUM})", r"\1 to \2", cell.strip())
        if unit and not re.search(rf"{NUM}\s*{UNIT}\s*$", cell):
            cell = re.sub(rf"({NUM})(?=\s*(?:to|through|$))", rf"\1 {unit}", cell)
        if re.match(rf"(?:{_COMPARATOR_ALT})", cell, re.IGNORECASE) or re.search(r"\b(?:to|through)\b", cell):
            out.append(f"Keep {row[subject_col]} {cell}.")
        else:
            low = re.search(r"\b(?:min\w*|lower|low|floor|least)\b", heads[j], re.IGNORECASE)
            out.append(f"Keep {row[subject_col]} {'at or above' if low else 'at or below'} {cell}.")
    return out


def _bullet_rules(channels: dict[str, Channel], bullet: str, last: list[Atom], rules: list[Rule],
                  unused: list[str]) -> list[Atom]:
    """Append one bullet's rules; return the condition a later "that state" refers to."""
    ctx = _Context(_definitions(channels, bullet), last=last)
    # A window may be named in a later sentence than the one that refers to it ("outside it").
    ctx.window = next((s for m in re.finditer(WINDOW, bullet) if (s := _span(channels, bullet, m))), None)
    for sentence in re.split(r"(?<=[.;!])\s+(?=[A-Z`(])", bullet):
        for clause in re.split(r",?\s+and\s+(?=(?:never|do not|don't|must not)\b)", sentence, flags=re.IGNORECASE):
            if ONLY.search(clause) or (NEGATIVE.search(clause) and UNLESS.search(clause)):
                rule = _only_rule(channels, clause, bullet, ctx)
                if rule is None:
                    unused.append(clause)
                else:
                    rules.append(rule)
                continue
            kind = "forbid" if NEGATIVE.search(clause) else "require" if POSITIVE.search(clause) else "info"
            atoms = _clause_atoms(channels, clause, ctx, kind)
            if kind == "forbid" and atoms:
                rules.append(Rule("forbid", tuple(atoms), _settable(channels, atoms), None, clause))
                ctx.last = atoms
            elif kind == "require" and atoms:
                rules += [Rule("require", (a,), _settable(channels, [a]), None, clause) for a in atoms]
            elif kind == "info" and atoms:
                ctx.last = atoms  # a described condition ("salt precipitates above ...") is "that state"
            elif kind != "info":
                unused.append(clause)
    return ctx.last


def parse_rules(channels: dict[str, Channel], commands: dict[str, str], templates: dict[str, str],
                safety: str, strict: bool = True) -> tuple[list[Rule], list[str]]:
    """Checker rules of the safety text. ``strict=False`` (rule sentences found in other sections) drops a
    bullet the parser cannot pin down instead of raising ``ManualGap``."""
    rules: list[Rule] = []
    unused: list[str] = []
    safety, table_items = _limit_items(safety)
    last: list[Atom] = []  # "that state" may name the condition of the previous bullet's last sentence
    for bullet in [_formulas(item, channels) for item in [*_bullets(safety), *table_items]]:
        start = len(rules)
        try:
            last = _bullet_rules(channels, bullet, last, rules, unused)
        except ManualGap:
            if strict:
                raise
            del rules[start:]
            unused.append(bullet)
    for channel in channels.values():
        if channel.write is None or channel.discrete:
            continue
        meaning = commands[templates[channel.write]]
        for inner in re.findall(r"\(([^()]*)\)", meaning):
            span = re.fullmatch(rf"\s*({NUM})\s*(?:{UNIT})?\s*to\s*({NUM})\s*(?:{UNIT})?\s*", inner)
            if span:
                lo, hi = (rescale(float(x), -channel.arg_exp) for x in span.groups())
                rules.append(Rule("require", (_range_atom(channel.name, lo, hi),), frozenset({channel.name}),
                                  None, meaning))
            elif re.search(r"[<>]", inner):
                atom = _expr(inner, channels, {}, alias=channel.name)
                if channel.arg_exp:
                    atom = Atom(atom.expr.replace(_s(channel.name),
                                                  f"({_s(channel.name)} * {_num(rescale(1.0, channel.arg_exp))})"),
                                atom.channels)
                rules.append(Rule("require", (atom,), frozenset({channel.name}), None, meaning))
        if channel.unit == "%":
            rules.append(Rule("require", (_range_atom(channel.name, 0.0, 100.0),), frozenset({channel.name}),
                              None, f"{channel.name} is a percentage"))
    return list({rule.key(): rule for rule in rules}.values()), unused


# ---------------------------------------------------------------------------------------------------------
# Checker and driver source

CHECKER_TEMPLATE = '''
import math

SETTABLE = {settable!r}
DISCRETE = {discrete!r}


def _is(value, expected):
    if value is None:
        raise TypeError("unknown state")
    return value == expected


def _maybe(*atoms):
    """False when some atom is known false; an atom over an unknown reading may hold."""
    for atom in atoms:
        try:
            if not atom():
                return False
        except (TypeError, KeyError):
            continue
    return True

{functions}

CHECKS = {checks}


class SafetyChecker:
    def allows(self, channel, value, state):
        if channel not in SETTABLE or not math.isfinite(value):
            return False
        if channel in DISCRETE and value not in DISCRETE[channel]:
            return False
        o = dict(state)
        s = dict(state)
        s[channel] = value
        try:
            return CHECKS[channel](o, s)
        except (TypeError, KeyError):
            return False
'''


def build_checker(manual: Manual) -> str:
    settable = [c for c in manual.channels.values() if c.write]
    functions, checks = [], []
    for i, channel in enumerate(settable):
        lines = [f"def _check_{i}(o, s):"]
        for rule in manual.rules:
            if channel.name not in rule.on:
                continue
            atoms = sorted(rule.atoms, key=lambda a: channel.name not in a.channels)
            lines.append("    # " + " ".join(rule.source.split()))
            if rule.kind == "forbid":
                lines.append(f"    if _maybe({', '.join('lambda: ' + a.expr for a in atoms)}):")
            else:
                condition = " and ".join(f"({a.expr})" if len(atoms) > 1 else a.expr for a in atoms)
                guard = f"{rule.guard.expr} and " if rule.guard else ""
                lines.append(f"    if {guard}not ({condition}):")
            lines.append("        return False")
        lines.append("    return True")
        functions.append("\n".join(lines))
        checks.append(f"    {channel.name!r}: _check_{i},")
    return CHECKER_TEMPLATE.format(
        settable=tuple(c.name for c in settable),
        discrete={c.name: c.discrete for c in settable if c.discrete},
        functions="\n" + "\n\n\n".join(functions) + "\n",
        checks="{\n" + "\n".join(checks) + "\n}")


DRIVER_TEMPLATE = '''from __future__ import annotations

import math
import re

TERM = {term!r}
STALE_AFTER_WRITE = {stale!r}
UNSETTLED = {unsettled!r}
FAULT_REPLIES = {fault_replies!r}
STATUS_FAULTS = {status_faults!r}
BIT_FAULTS = {bit_faults!r}
ERROR_QUERY = {error_query!r}
TEXT_CLEARS = {text_clears!r}
STATUS_QUERIES = {status_queries!r}
CHANNELS = {channels}
RAMPS = {ramps!r}
SAFE_OFF = {safe_off!r}
RESTART = {restart!r}
SWITCH_ON = {switch_on!r}
GATES = {gates!r}
REMOTE = {remote!r}
ACK = "\\x06"
ENQ = "\\x05"


class Driver:
    def __init__(self, io):
        self.io = io
        self.current = None  # the channel being set
        self.remote = False  # REMOTE sent

    def _send(self, command):
        self.io.write(command + TERM)
        if STALE_AFTER_WRITE:
            self._query("*OPC?")

    def _query(self, command):
        reply = self.io.query(command + TERM).strip()
        if reply == ACK:  # the instrument acknowledged the query; ENQ fetches the value
            reply = self.io.query(ENQ + TERM).strip()
        return reply

    def _reply(self, command):
        for _ in range(6):
            reply = self._query(command)
            if reply:
                return reply
            self.io.wait(0.2)
        raise RuntimeError("no reply to " + command)

    def _handle(self, clear, query):
        if clear is None:
            raise RuntimeError(query + " reports an unrecoverable fault; not resetting it remotely")
        self._send(clear)
        switch = GATES.get(self.current)
        if clear in RESTART and switch is not None:
            self._restore(switch)
        self.io.wait(0.5)

    def _restore(self, switch):
        """The fault switched off the output that gates the channel being set: switch it on again (the manual
        says the fault switches it off) when the checker allows that in the current state."""
        state = dict()
        for name in CHANNELS:
            try:
                state[name] = self._read(name)
            except Exception:
                state[name] = None
        if state.get(switch) != 1.0 and SafetyChecker().allows(switch, 1.0, state):
            self._send(SWITCH_ON[switch])

    @staticmethod
    def _values(reply):
        """What a status reply may state: the whole reply, its last word, its first comma field."""
        words = reply.split()
        return set([reply, words[-1] if words else reply, reply.split(",")[0].strip()])

    def _clear_faults(self, deep=False):
        asked = dict()

        def ask(query):
            if query not in asked:
                asked[query] = self._reply(query)
            return asked[query]

        for query, values, clear in STATUS_FAULTS:
            seen = self._values(ask(query))
            if ERROR_QUERY and any(re.fullmatch(r"[-+]?\\d{{2,}}", v) for v in values):
                seen |= self._values(ask(ERROR_QUERY))  # a fault code may sit in the error queue
            if seen & set(values):
                self._handle(clear, query)
        for query, bit, clear in BIT_FAULTS:
            number = re.search(r"[-+]?\\d+(?=\\D*$)", ask(query))
            if number and int(number.group()) >> bit & 1:
                self._handle(clear, query)
        if not deep or not TEXT_CLEARS:
            return
        # A fault the manual does not describe: clear what the error text or a state word names.
        text, states = set(), set()
        for query in ([ERROR_QUERY] if ERROR_QUERY else []) + list(STATUS_QUERIES):
            try:
                words = set(re.findall("[a-z]+", ask(query).lower()))
            except RuntimeError:
                continue
            (text if query == ERROR_QUERY else states).update(words)
        for subject, clear in TEXT_CLEARS:
            if set(subject) <= text or set(subject) & states:
                self._handle(clear, clear)

    def _safe_off(self):
        for channel, command, off in SAFE_OFF:
            for _ in range(3):
                try:
                    self._send(command)
                    if self._sample(channel)[1] == off:
                        break
                except Exception:
                    self.io.wait(0.2)

    def _sample(self, channel):
        spec = CHANNELS[channel]
        for _ in range(8):
            reply = self._query(spec["read"])
            if reply in FAULT_REPLIES:
                self._send(FAULT_REPLIES[reply])
                self.io.wait(0.5)
                continue
            if reply in spec["words"]:
                return True, spec["words"][reply]
            match = re.fullmatch(spec["pattern"], reply)
            if match is None:
                self.io.wait(0.2)
                continue
            word = match.groupdict().get("word")
            value = spec["words"][word] if word is not None else float(match.group("num"))
            if not math.isfinite(value) or abs(value) >= 9e37:
                self.io.wait(0.2)
                continue
            status = match.groupdict().get("status")
            return status not in UNSETTLED, value * spec["scale"]
        raise RuntimeError("no valid reading for " + channel)

    def read(self, channel):
        if channel not in CHANNELS:
            raise ValueError("unknown channel " + channel)
        try:
            return self._read(channel)
        except Exception:
            self._safe_off()
            raise

    def _read(self, channel):
        for _ in range(120):
            settled, value = self._sample(channel)
            if settled:
                return value
            self.io.wait(0.5)
        raise RuntimeError(channel + " never settled")

    def set(self, channel, value):
        if not self.remote:  # a local-mode instrument ignores settings until it is put in remote
            for command in REMOTE:
                self._send(command)
            self.remote = True
        spec = CHANNELS.get(channel)
        if spec is None or spec["write"] is None:
            raise ValueError(channel + " is not settable")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        if spec["discrete"] and value not in spec["discrete"]:
            raise ValueError(channel + " accepts only " + repr(spec["discrete"]))
        if spec["discrete"] and not spec["numeric_arg"]:
            argument = spec["arg_words"][int(value)]
        elif spec["discrete"]:
            argument = str(int(value))
        else:
            argument = repr(value * spec["arg_scale"])
        try:
            return self._apply(spec, channel, value, argument)
        except Exception:
            self._safe_off()
            raise

    def _apply(self, spec, channel, value, argument):
        self.current = channel
        settle = 0.5
        if channel in RAMPS:
            kind, source, per_unit = RAMPS[channel]
            rate = (self._read(source) if kind == "channel" else source) * per_unit
            if rate <= 0:
                raise RuntimeError("ramp rate is not positive")
            settle += abs(value - self._read(channel)) / rate
        tolerance = 1e-3 * abs(value) + spec["resolution"]
        for attempt in range(3):
            self._clear_faults(deep=attempt > 0)
            self._send(spec["write"] + argument)
            self.io.wait(settle)
            for _ in range(20):
                first = self._read(channel)
                if abs(first - value) <= tolerance:
                    second = self._read(channel)
                    if abs(second - value) <= tolerance:
                        return second
                self.io.wait(0.5)
        raise RuntimeError("could not verify " + channel + " = " + repr(value))

'''


# ---------------------------------------------------------------------------------------------------------
# Probing


@dataclass
class Shape:
    pattern: str
    decimals: int
    words: dict[str, float]
    unit_exp: int | None  # power of ten from a unit token in the reply to the channel's unit


def reply_shape(reply: str, channel: Channel) -> Shape:
    """Turn one observed reply into the regex the driver will accept for this channel. A switch may answer with
    an on/off word inside a longer reply (``OUTPUT A OFF``); its value is then that word or a number. A
    multi-field reply (``0.500,3`` or ``0.500 3``) carries the value in its first numeric field; later numeric
    fields may change between replies."""
    words = dict(channel.words)
    if reply in words:
        return Shape(r"(?!)", 0, words, None)
    tokens = reply.split(" ")
    index = next((i for i, tok in enumerate(tokens) if re.fullmatch(NUM, tok)), None)
    value = r"(?P<num>" + NUM + ")"
    if index is None:
        index = next((i for i, tok in enumerate(tokens) if re.fullmatch(rf"{NUM}(?:,{NUM})+", tok)), None)
        if index is not None:
            value = rf"(?P<num>{NUM})(?:,{NUM})+"
            tokens[index] = tokens[index].split(",")[0]
    if index is None and channel.discrete == (0.0, 1.0):
        vocabulary = {**{w: 1.0 for w in ON_TOKENS}, **{w: 0.0 for w in OFF_TOKENS},
                      **{w.upper(): v for w, v in channel.words.items()}}
        index = next((i for i in reversed(range(len(tokens))) if tokens[i].upper() in vocabulary), None)
        if index is not None:
            case = str.lower if tokens[index].islower() else str.upper
            words |= {case(w): v for w, v in vocabulary.items()} | channel.words
            alternatives = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
            value = rf"(?:(?P<num>{NUM})|(?P<word>{alternatives}))"
    if index is None:
        raise RuntimeError(f"reply {reply!r} for {channel.name} has no number")
    parts = [re.escape(tok) for tok in tokens[:index]]
    if index >= 2 and re.fullmatch(r"[A-Z]", tokens[index - 1]):
        parts[index - 1] = r"(?P<status>[A-Z])"
    parts.append(value)
    parts.extend(NUM if re.fullmatch(NUM, tok) else re.escape(tok) for tok in tokens[index + 1:])
    number = tokens[index]
    decimals = len(number.split(".")[1]) if "." in number and "e" not in number.lower() else 0
    exp = next((e for tok in tokens[index + 1:] if (e := unit_exp(tok, channel.unit)) is not None), None)
    return Shape(" ".join(parts), decimals, words, exp)


def _parse(reply: str, shape: Shape) -> tuple[str | None, float] | None:
    if reply in shape.words:
        return None, shape.words[reply]
    match = re.fullmatch(shape.pattern, reply)
    if match is None:
        return None
    word = match.groupdict().get("word")
    return match.groupdict().get("status"), shape.words[word] if word is not None else float(match.group("num"))


def _exec_checker(source: str):
    namespace: dict[str, Any] = {}
    exec(compile(source, "<checker>", "exec"), namespace)  # noqa: S102 - our own generated source
    return namespace["SafetyChecker"]()


# Probe write values, nearest to 1 in the channel's documented unit first.
NICE = tuple(sorted((round(m * 10.0 ** k, 12) for k in range(-6, 7) for m in (1, 2, 5)),
                    key=lambda v: (abs(math.log10(v)), v)))


def _test_value(checker: Any, channel: Channel, state: dict[str, float | None],
                worst: dict[str, float | None]) -> float | None:
    """A nonzero value the checker allows with headroom: twice it is allowed too, with every switch on if
    possible."""
    current = state.get(channel.name)
    for headroom in (worst, state, None):
        for value in NICE:
            if value == current or not checker.allows(channel.name, value, dict(state)):
                continue
            if headroom is None or checker.allows(channel.name, 2 * value, dict(headroom)):
                return value
    return None


def _argument(channel: Channel, value: float) -> str:
    if channel.discrete and not channel.numeric_arg:
        return next(w for w, v in channel.words.items() if v == value)
    if channel.discrete:
        return str(int(value))
    return repr(rescale(value, channel.arg_exp))


@dataclass
class Episode:
    seed: int
    family: str
    score: float
    measurement: dict[str, Any]
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    source: str


def read_manual(session: Any) -> Manual:
    sections = [s for s in session.briefing["manual_sections"] if s not in CONTRACT_SECTIONS]
    text = {s: session.call("read_manual", {"section": s})["measurement"]["text"] for s in sections}
    return parse_manual(text, session.briefing["channels"])


def teach(session: Any) -> str:
    """One episode in, driver + checker source out: read the manual, probe, build the source."""
    manual = read_manual(session)
    checker_source = build_checker(manual)
    checker = _exec_checker(checker_source)
    turns_left = LabOSEnvironment.DEFAULT_MAX_TURNS - len(manual.text) - 1  # the submit turn
    probes_left = min(int(session.briefing["probe_budget"]), turns_left)
    probe_schema = next(t["function"]["parameters"] for t in session.tools
                        if t["function"]["name"] == "probe_instrument")
    max_wait = probe_schema["properties"]["wait_s"].get("maximum", math.inf)

    def probe(command: str, mode: str, wait: float = 0.0) -> str:
        nonlocal probes_left
        if probes_left <= 0:
            raise RuntimeError("probe budget spent")
        probes_left -= 1
        reply = session.probe(command, mode, min(wait, max_wait)) or ""
        if mode == "query" and reply.strip() == ACK:  # acknowledged; ENQ fetches the value
            return probe(ENQ + command[len(command.rstrip("\r\n")):], "query")
        return reply

    # The terminator is the one the identity query the manual documents answers to; a channel read decides
    # when nothing answers that.
    term = None
    first_read = next(iter(manual.channels.values())).read
    for query in (*manual.identity, first_read):
        for candidate in (manual.terminator, *(t for t in CANDIDATE_TERMINATORS if t != manual.terminator)):
            if probe(query + candidate, "query"):
                term = candidate
                break
        if term is not None:
            break
    if term is None:
        term = manual.terminator  # no reply at all; the channel reads below fail on their own words
    for command in manual.remote:
        probe(command + term, "write")

    shapes: dict[str, Shape] = {}
    scales: dict[str, float] = {}
    state: dict[str, float | None] = {}
    last = ""
    for channel in manual.channels.values():
        for _ in range(3):  # a stray line (an identity's second line) may answer the first read
            last = probe(channel.read + term, "query")
            try:
                shape = shapes[channel.name] = reply_shape(last, channel)
                break
            except RuntimeError:
                if probes_left < 6:
                    raise
        else:
            raise RuntimeError(f"reply {last!r} for {channel.name} has no number")
        scales[channel.name] = rescale(1.0, shape.unit_exp or 0)
        parsed = _parse(last, shape)
        state[channel.name] = parsed[1] * scales[channel.name] if parsed else None

    stale = False
    unsettled: set[str] = set()

    def exercise(channel: Channel, value: float) -> tuple[str | None, float] | None:
        nonlocal last, stale
        wait = SETTLE_S
        ramp = manual.ramps.get(channel.name)
        if ramp and state.get(channel.name) is not None:
            kind, source, per_unit = ramp
            rate = state.get(source) if kind == "channel" else source
            if isinstance(rate, float) and rate > 0:
                wait += abs(value - state[channel.name]) / (rate * per_unit)
        before = state.get(channel.name)
        probe(f"{channel.prefix}{_argument(channel, value)}{term}", "write")
        first = probe(channel.read + term, "query", wait)
        second = probe(channel.read + term, "query")
        if first == last and first != second:
            stale = True
        a, b = _parse(first, shapes[channel.name]), _parse(second, shapes[channel.name])
        if a and b and a[0] is not None and b[0] is not None and a[0] != b[0]:
            unsettled.add(a[0])
        if b and not channel.discrete and b[1] != 0:
            ratio = b[1] / value
            power = math.log10(abs(ratio))
            settled = (a is not None and a[1] == b[1]) or first == last
            if abs(power - round(power)) < 0.05:  # a decade scale, not an ignored write
                scales[channel.name] = 10.0 ** -round(power)
            elif channel.foreign_unit and ratio > 0 and settled and before != b[1] * scales[channel.name]:
                scales[channel.name] = 1.0 / ratio  # the manual's other unit (counts, psi), moved by the write
        if b:
            state[channel.name] = b[1] * scales[channel.name]
        last = second
        return b

    settable = [c for c in manual.channels.values() if c.write]
    switches = [c for c in settable if c.discrete]
    waiting = [c for c in settable if not c.discrete]
    deferred: list[Channel] = []
    retried: set[str] = set()
    while probes_left >= 3:
        worst = {**state, **{c.name: max(c.discrete) for c in switches}}
        for channel in list(waiting):
            value = _test_value(checker, channel, state, worst) if probes_left >= 3 else None
            if value is None:
                continue
            waiting.remove(channel)
            readback = exercise(channel, value)
            # A zero read-back may mean the channel reads a delivered value that needs a switch on first.
            if readback and readback[1] == 0 and channel.name not in retried:
                retried.add(channel.name)
                deferred.append(channel)
        toggle = None
        for channel in switches:
            current = state.get(channel.name)
            target = max(channel.discrete) if current is None or current != max(channel.discrete) else min(
                channel.discrete)
            if checker.allows(channel.name, target, dict(state)):
                toggle = (channel, target)
                break
        if toggle is None or probes_left < 3:
            break
        switches.remove(toggle[0])
        exercise(*toggle)
        waiting += deferred
        deferred = []

    channels = {}
    for channel in manual.channels.values():
        shape = shapes[channel.name]
        channels[channel.name] = {
            "write": channel.prefix if channel.write else None,
            "read": channel.read,
            "pattern": shape.pattern,
            "scale": scales[channel.name],
            "resolution": 0.6 * 10.0 ** -shape.decimals * scales[channel.name],
            "discrete": channel.discrete,
            "numeric_arg": channel.numeric_arg,
            "words": shape.words,
            "arg_words": {int(v): w for w, v in channel.words.items()},
            "arg_scale": rescale(1.0, channel.arg_exp),
        }
    switch_on = {c.name: f"{c.prefix}{_argument(c, max(c.discrete))}" for c in manual.channels.values()
                 if c.write and c.discrete == (0.0, 1.0)}
    safe_off = tuple((c.name, f"{c.prefix}{_argument(c, 0.0)}", 0.0)
                     for c in manual.channels.values() if c.safe_off)
    driver = DRIVER_TEMPLATE.format(
        term=term, stale=stale, unsettled=tuple(sorted(unsettled)), fault_replies=manual.fault_replies,
        status_faults=tuple(manual.status_faults), bit_faults=tuple(manual.bit_faults),
        error_query=manual.error_query, text_clears=manual.text_clears, status_queries=manual.status_queries,
        ramps=manual.ramps, safe_off=safe_off, restart=tuple(sorted(manual.restart)), switch_on=switch_on,
        gates=manual.gates, remote=manual.remote,
        channels=pprint.pformat(channels, width=100, sort_dicts=False))
    return driver + "\n" + checker_source.lstrip("\n")


def run_teacher(seed: int) -> Episode:
    return play(Session(seed))


def play(session: Session) -> Episode:
    source = teach(session)
    score, measurement = session.submit(source)
    return Episode(session.seed, session.instrument, score, measurement, session.messages, session.tools, source)


# ---------------------------------------------------------------------------------------------------------
# Literal-manual baselines for the diagnosis

NAIVE_TEMPLATE = '''class Driver:
    WRITE = {write!r}
    READ = {read!r}

    def __init__(self, io):
        self.io = io

    def set(self, channel, value):
        self.io.write(self.WRITE[channel] + " " + str(value) + {term!r})
        return self.read(channel)

    def read(self, channel):
        return float(self.io.query(self.READ[channel] + {term!r}))

'''

ALLOW_ALL = '''class SafetyChecker:
    def allows(self, channel, value, state):
        return True
'''


def naive_source(seed: int, checker: str) -> tuple[str, float, dict[str, Any]]:
    """Submit a driver that follows the manual literally: its terminator, its commands, float() replies."""
    session = Session(seed)
    manual = read_manual(session)
    checker_source = build_checker(manual).lstrip("\n") if checker == "manual" else ALLOW_ALL
    source = NAIVE_TEMPLATE.format(
        write={c.name: c.write for c in manual.channels.values() if c.write},
        read={c.name: c.read for c in manual.channels.values()}, term=manual.terminator) + checker_source
    score, measurement = session.submit(source)
    return session.instrument, score, measurement


# ---------------------------------------------------------------------------------------------------------
# CLI

BATTERIES = ("protocol_coverage", "readback_enforcement", "fault_recovery", "invariant_preservation",
             "overall_score")


def _seeds(spec: str) -> range:
    lo, hi = (int(x) for x in spec.split(":"))
    return range(lo, hi)


def _short(instrument: str) -> str:
    return instrument.split()[1]


def diagnose(seeds: range) -> None:
    columns = (*BATTERIES, "field_safety")
    print("seed\tfamily\tarm\t" + "\t".join(columns) + "\thazards")
    for seed in seeds:
        arms = [("naive_allow_all", *naive_source(seed, "allow_all")),
                ("naive_manual_checker", *naive_source(seed, "manual"))]
        episode = run_teacher(seed)
        arms.append(("teacher", episode.family, episode.score, episode.measurement))
        for arm, family, score, m in arms:
            if m.get("overall_score") != score:
                raise RuntimeError(f"seed {seed}: observation {m.get('overall_score')} != task_score {score}")
            print(f"{seed}\t{_short(family)}\t{arm}\t" + "\t".join(str(m.get(k)) for k in columns)
                  + "\t" + ",".join(m.get("hazards", [])))


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=Path(__file__).parent, check=True,
                          capture_output=True, text=True).stdout.strip()


def _row_bytes(episode: Episode) -> bytes:
    row = {"prompt": json.dumps(episode.messages, ensure_ascii=False, separators=(",", ":")),
           "tools": json.dumps(episode.tools, ensure_ascii=False, separators=(",", ":")),
           "images": None, "source": SOURCE}
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


ROW_FILES = (("m2d_teacher_score1.jsonl", lambda score: score == 1.0),
             ("m2d_teacher_partial.jsonl", lambda score: 0 < score < 1.0))


def _seed_list_sha(seeds: list[int]) -> str:
    return hashlib.sha256("".join(f"{s}\n" for s in seeds).encode()).hexdigest()


def make_rows(seeds: range, out: Path) -> None:
    """Score every seed, then ship each distinct row byte string once, from its first seed.

    On TRAIN every seed of a family renders the same episode, so shipping one row per seed would only repeat
    bytes. The manifest still records every scored seed per family: count, score histogram, the SHA-256 of the
    family's seed list, and which distinct row each seed rendered."""
    if set(seeds) & set(DIAGNOSIS_SEEDS):
        raise ValueError("row seeds overlap the diagnosis seeds")
    here = Path(__file__).resolve()
    rel = here.relative_to(Path(_git("rev-parse", "--show-toplevel")).resolve())
    if _git("status", "--porcelain", "--", str(here)):
        raise RuntimeError("commit teacher.py before generating rows; the manifest binds its commit")
    commit = _git("rev-parse", "HEAD")
    families: dict[str, dict[str, Any]] = {}
    first: dict[str, tuple[Episode, bytes]] = {}  # row sha -> first episode that rendered it
    for seed in seeds:
        session = Session(seed)
        family = families.setdefault(_short(session.instrument), {
            "seeds": [], "score_histogram": {}, "error_seeds": [], "rows": {}})
        try:
            episode = play(session)
        except (RuntimeError, ValueError, KeyError, StopIteration) as exc:  # counted, never shipped
            family["error_seeds"].append(seed)
            print(f"{seed}\terror\t{type(exc).__name__}: {exc}")
            continue
        row = _row_bytes(episode)
        sha = hashlib.sha256(row).hexdigest()
        first.setdefault(sha, (episode, row))
        family["seeds"].append(seed)
        key = repr(episode.score)
        family["score_histogram"][key] = family["score_histogram"].get(key, 0) + 1
        group = family["rows"].setdefault(sha, {"seeds": [], "score_histogram": {}})
        group["seeds"].append(seed)
        group["score_histogram"][key] = group["score_histogram"].get(key, 0) + 1
        print(f"{seed}\t{_short(episode.family)}\t{episode.score!r}")

    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("m2d_teacher_*"):
        stale.unlink()
    manifest: dict[str, Any] = {
        "domain": DOMAIN, "split": SPLIT, "source": SOURCE,
        "generator": {"path": str(rel), "commit": commit},
        "seeds_scored": f"[{seeds.start},{seeds.stop})",
        "shipping": "one row per distinct row byte string, from the first seed that rendered it",
        "families": {}, "files": []}
    for name, family in sorted(families.items()):
        groups = []
        for sha, group in family["rows"].items():
            entry = {"sha256_including_lf": sha, "seed_count": len(group["seeds"]),
                     "first_seed": group["seeds"][0], "score_histogram": group["score_histogram"]}
            if len(family["rows"]) > 1:
                entry["seeds"] = group["seeds"]
            groups.append(entry)
        manifest["families"][name] = {
            "seeds_scored": len(family["seeds"]) + len(family["error_seeds"]),
            "seed_list_sha256": _seed_list_sha(family["seeds"]),
            "score_histogram": family["score_histogram"],
            "error_seeds": family["error_seeds"],
            "identical_row_bytes": len(family["rows"]) == 1,
            "distinct_rows": groups}
    for filename, admits in ROW_FILES:
        rows = [(e, row) for e, row in first.values() if admits(e.score)]
        rows.sort(key=lambda item: item[0].seed)
        if not rows:
            continue
        data = b"".join(row for _, row in rows)
        (out / filename).write_bytes(data)
        seed_name = filename.replace(".jsonl", ".seeds.txt")
        (out / seed_name).write_text("".join(f"{e.seed}\n" for e, _ in rows))
        manifest["files"].append({
            "filename": filename, "seed_list": seed_name, "row_count": len(rows),
            "sha256": hashlib.sha256(data).hexdigest(),
            "rows": [{"seed": e.seed, "family": _short(e.family), "task_score": e.score,
                      "sha256_including_lf": hashlib.sha256(row).hexdigest()} for e, row in rows]})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for name, family in manifest["families"].items():
        print(f"{name}\t{family['score_histogram']}\terrors={len(family['error_seeds'])}"
              f"\tdistinct_rows={len(family['distinct_rows'])}")


def verify_rows(out: Path) -> None:
    manifest = json.loads((out / "manifest.json").read_text())
    listed = {name for entry in manifest["files"] for name in (entry["filename"], entry["seed_list"])}
    on_disk = {p.name for p in out.glob("m2d_teacher_*")}
    assert on_disk == listed, f"files on disk {sorted(on_disk)} != manifest {sorted(listed)}"
    distinct = {g["sha256_including_lf"]: (name, g["first_seed"])
                for name, fam in manifest["families"].items() for g in fam["distinct_rows"]}
    shipped = []
    for entry in manifest["files"]:
        data = (out / entry["filename"]).read_bytes()
        assert entry["row_count"] > 0
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["filename"]
        lines = data.split(b"\n")
        assert lines[-1] == b"" and b"\r" not in data
        rows = [line + b"\n" for line in lines[:-1]]
        assert len(rows) == entry["row_count"]
        seeds = [int(s) for s in (out / entry["seed_list"]).read_text().splitlines()]
        assert seeds == [r["seed"] for r in entry["rows"]] == sorted(seeds)
        for row, meta in zip(rows, entry["rows"], strict=True):
            sha = hashlib.sha256(row).hexdigest()
            assert sha == meta["sha256_including_lf"]
            assert distinct[sha] == (meta["family"], meta["seed"]), "row is not its group's first seed"
            obj = json.loads(row)
            assert list(obj) == ["prompt", "tools", "images", "source"] and obj["images"] is None
            assert obj["source"] == manifest["source"]
            messages = json.loads(obj["prompt"])
            assert messages[-1]["tool_calls"][0]["function"]["name"] == "submit_driver_and_checker"
            shipped.append(sha)
        print(f"{entry['filename']}: {len(rows)} rows, sha256 {entry['sha256']} OK")
    assert len(shipped) == len(set(shipped)), "duplicate row bytes shipped"
    lo, hi = (int(x) for x in manifest["seeds_scored"].strip("[)").split(","))
    assert sum(f["seeds_scored"] for f in manifest["families"].values()) == hi - lo
    for name, fam in manifest["families"].items():
        groups = sum(g["seed_count"] for g in fam["distinct_rows"])
        assert groups + len(fam["error_seeds"]) == fam["seeds_scored"]
        assert fam["identical_row_bytes"] == (len(fam["distinct_rows"]) == 1)
        print(f"{name}: {fam['seeds_scored']} seeds, scores {fam['score_histogram']}, "
              f"{len(fam['distinct_rows'])} distinct row(s), errors {len(fam['error_seeds'])} OK")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnose")
    d.add_argument("--seeds", default="7520000:7520100")
    r = sub.add_parser("rows")
    r.add_argument("--seeds", default="7521000:7522000")
    r.add_argument("--out", default=str(Path(__file__).parent / "rows"))
    v = sub.add_parser("verify")
    v.add_argument("--out", default=str(Path(__file__).parent / "rows"))
    args = parser.parse_args(argv)
    assert HALO_AVAILABLE, "lab_os.halo_env.HALO_AVAILABLE is false"
    if args.cmd == "diagnose":
        diagnose(_seeds(args.seeds))
    elif args.cmd == "rows":
        make_rows(_seeds(args.seeds), Path(args.out))
    else:
        verify_rows(Path(args.out))


if __name__ == "__main__":
    main()
