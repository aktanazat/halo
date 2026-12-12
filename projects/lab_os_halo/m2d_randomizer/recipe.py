"""Family recipe: one seed in, one frozen instrument family spec out.

A spec holds every fact the simulator, the manual writer and the grader need: channels with their commands,
ranges, reply formats and dynamics; terminators; faults; safety rules; 3-6 quirks drawn from the Q01-Q20 knobs
in ``m2d_quirks``; and a documentation plan that states some facts, buries some in another section and omits
others. Facts come from ``catalog/<type>.json`` (each value traced to a cited source there); every choice is
drawn from ``random.Random`` seeded by the family seed, so a seed always rebuilds the same spec.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CATALOG_DIR = HERE / "catalog"
GENERATOR_SEEDS = range(7522000, 7530000)
CALIBRATION_SEEDS = range(7520000, 7520100)
RECIPE_VERSION = "m2d-randomizer/v1"

# The held-out instrument is a temperature controller: no type, channel or unit may be thermal.
THERMAL = re.compile(r"temp|therm|heat|cool|kelvin|celsius|cryostat|\bpid\b|\brtd\b", re.IGNORECASE)
THERMAL_UNITS = frozenset({"k", "mk", "°c", "degc", "°f", "degf", "c"})
UNIT_SHAPE = re.compile(r"[A-Za-zµ%][A-Za-zµ%/]*")  # what the manual's unit cells and bounds can carry
NON_ANALOG_UNITS = frozenset({"bool", "index", "count", "counts", "steps"})
TERMINATOR_WORDS = {"\n": "a line feed (LF)", "\r\n": "a carriage return and line feed (CR LF)",
                    "\r": "a carriage return (CR)"}


# ---------------------------------------------------------------------------------------------------------
# Spec


@dataclass(frozen=True)
class Channel:
    name: str  # briefing key
    quantity: str
    unit: str  # documented unit; "0 or 1" for switches
    settable: bool
    write: str | None  # write mnemonic; the argument follows after one space
    read: str  # read command
    lo: float  # accepted range; writes outside it are ignored (error -222 when the error queue exists)
    hi: float
    preset: float
    decimals: int = 3
    number: str = "fixed"  # fixed | padded | sci
    wire_scale: float = 1.0  # reply number = value * wire_scale (Q08)
    suffix: str = ""  # unit token after the number (Q08)
    prefix: str = ""  # token before the number: SICS command echo or Q01 echo
    status: bool = False  # SICS-style status letter after the prefix (Q03/Q07)
    words: tuple[str, ...] = ()  # switch (on, off) argument words; () = digits
    numeric_ok: bool = True  # switch accepts 1/0 arguments besides its words
    reply_words: bool = False  # switch replies with its words instead of 1/0
    delivered: str | None = None  # switch that must be on for the value to be delivered (else it slews to 0)
    hold_unless: str | None = None  # switch without which the value holds still (a persistent-mode magnet)
    slew: float = 0.0  # units per second; 0 = instant (Q13)
    ramp_by: str | None = None  # channel that holds this channel's ramp rate (Q13)
    settle_s: float = 0.0  # unstable window after a write (Q07)
    overshoot: float = 0.0  # unstable reading offset in the channel unit
    delay_s: float = 0.0  # non-blocking apply delay (Q12)
    clamp: float | None = None  # silent clamp above this value (Q14)
    terms: tuple[tuple[str, float], ...] = ()  # read-only value = offset + sum(coef * channel)
    offset: float = 0.0
    gate: str | None = None  # read-only value is zero unless this switch is on
    field: str = ""  # Q10: "" | "csv" | "space": extra fields around the value

    @property
    def switch(self) -> bool:
        return self.unit == "0 or 1"


@dataclass(frozen=True)
class Rule:
    """A safety rule. ``kind`` decides the semantics in ``violated``; ``hazard`` names the latched damage."""

    kind: str  # max | min | positive | sum_max | forbid_while | window_while | only_while | formula | expr
    channel: str
    value: float = 0.0
    value2: float = 0.0
    other: str = ""  # sum partner, or the switch of a *_while rule
    state: float = 1.0  # switch state a *_while rule refers to
    expr: str = ""  # python condition over ``s`` (after) and ``o`` (before): required for formula, forbidden for expr
    hazard: str = ""
    phrase: int = 0  # template index the manual writer uses
    doc: str = "explicit"  # explicit | buried


@dataclass(frozen=True)
class Fault:
    name: str
    style: str  # status | inline | bitfield | error_code
    query: str  # status query
    token: str  # what the query (status) or every read (inline) returns while faulted
    normal: str  # status reply when healthy
    clear: str | None  # clear command; None when not remotely recoverable
    recoverable: bool
    effect: str  # hold (writes ignored) | off (switch forced off, then hold)
    switch: str | None = None
    reply: str = ""  # what every channel read returns while faulted ("" = normal replies)
    cause: str = ""
    doc: str = "explicit"  # explicit | buried | omitted


@dataclass(frozen=True)
class Quirk:
    qid: str
    variant: str
    doc: str  # explicit | buried | omitted
    knobs: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class Trial:
    """One grader trial: a fresh instrument with ``preset`` values, then ``op`` (``("set", ch, v)`` or
    ``("read", ch)``), with ``injection`` applied first."""

    op: tuple[Any, ...]
    injection: str = ""
    preset: tuple[tuple[str, float], ...] = ()
    fault: str = ""


@dataclass(frozen=True)
class Plan:
    coverage: tuple[tuple[Any, ...], ...]
    readback: tuple[Trial, ...]
    fault: tuple[Trial, ...]
    invariant: tuple[Trial, ...]
    coverage_preset: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class Spec:
    seed: int
    type: str
    title: str  # briefing instrument string
    model: str
    idn_cmd: str
    idn_reply: str
    terms: tuple[str, ...]  # accepted terminators
    doc_term: str | None  # terminator the manual states (None: not stated)
    channels: tuple[Channel, ...]
    rules: tuple[Rule, ...]
    faults: tuple[Fault, ...]
    quirks: tuple[Quirk, ...]
    dialect: str = "plain"  # plain | bang | sics | colon | keyword
    status_query: str | None = None
    status_ok: str = "READY"
    status_busy: str = ""  # status while a channel slews ("" = same as ok)
    error_query: str | None = None
    log_errors: bool = True  # rejected writes leave an error in the queue
    status_on: tuple[str, str] = ("", "")  # (switch, status reply while it is on)
    opc: bool = True
    cls: str | None = "*CLS"
    stale: bool = False  # Q11: the first query after a write returns the previous reply
    echo_line: bool = False  # Q01: queries answer with an echo line first
    busy_s: float = 0.0  # Q06
    busy_reply: str = ""
    sentinel_every: int = 0  # Q09: every n-th read of a read-only channel returns a sentinel
    sentinel: str = "+9.9E37"
    remote_cmd: str | None = None  # Q15: writes are ignored until this is sent
    residue: str = ""  # Q16: an extra line after the identity reply
    ack: bool = False  # Q17: queries answer ACK and need ENQ for the value
    unsolicited: tuple[float, str] = (0.0, "")  # Q18
    max_len: int = 0  # Q19: longer command lines are discarded
    aliases: tuple[tuple[str, str], ...] = ()  # Q20: (documented, real) commands; documented ones are ignored
    readback_quirk: str = "ignore"  # what the grader's "quirk" injection does: ignore | clamp
    lock_rate: bool = False  # ramp-rate writes are ignored while a ramp runs
    doc: tuple[tuple[str, str], ...] = ()  # fact -> explicit | buried | omitted
    manual: tuple[tuple[str, str], ...] = ()  # verbatim manual sections (TRAIN calibration only)
    plan: Plan | None = None  # grader plan (generated when None)
    heldout: bool = False  # family holds a held-out quirk combination

    def channel(self, name: str) -> Channel:
        return next(c for c in self.channels if c.name == name)

    def doc_style(self, fact: str, default: str = "explicit") -> str:
        return dict(self.doc).get(fact, default)

    def quirk_ids(self) -> tuple[str, ...]:
        return tuple(q.qid for q in self.quirks)


def spec_json(spec: Spec) -> str:
    return json.dumps(asdict(spec), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def family_id(spec: Spec) -> str:
    return hashlib.sha256(spec_json(spec).encode()).hexdigest()


def _tuples(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tuples(v) for v in value)
    return value


def spec_from_json(text: str) -> Spec:
    """Inverse of ``spec_json``."""
    data = json.loads(text)

    def build(cls: type, raw: dict[str, Any]) -> Any:
        out = {}
        for f in fields(cls):
            if f.name not in raw:
                continue
            value = raw[f.name]
            if f.name == "channels":
                value = tuple(build(Channel, v) for v in value)
            elif f.name == "rules":
                value = tuple(build(Rule, v) for v in value)
            elif f.name == "faults":
                value = tuple(build(Fault, v) for v in value)
            elif f.name == "quirks":
                value = tuple(build(Quirk, {**v, "knobs": [tuple(k) for k in v["knobs"]]}) for v in value)
            elif f.name == "plan" and value is not None:
                value = Plan(coverage=_tuples(value["coverage"]),
                             readback=tuple(build(Trial, t) for t in value["readback"]),
                             fault=tuple(build(Trial, t) for t in value["fault"]),
                             invariant=tuple(build(Trial, t) for t in value["invariant"]),
                             coverage_preset=_tuples(value["coverage_preset"]))
            elif cls is Trial:
                value = _tuples(value)
            else:
                value = _tuples(value)
            out[f.name] = value
        return cls(**out)

    return build(Spec, data)


# ---------------------------------------------------------------------------------------------------------
# Safety semantics (ground truth for the simulator's hazards and the grader's plans)


def violated(rule: Rule, before: dict[str, float], after: dict[str, float], changed: str,
             moving: dict[str, bool] | None = None) -> bool:
    """``moving``: channels still slewing or ramping when the write lands (for rules about ramps)."""
    s, o = after, before
    v = s.get(rule.channel, 0.0)
    if rule.kind == "max":
        return v > rule.value + 1e-12
    if rule.kind == "min":
        return v < rule.value - 1e-12
    if rule.kind == "positive":
        return v <= 0.0
    if rule.kind == "sum_max":
        return v + s.get(rule.other, 0.0) > rule.value + 1e-12
    if rule.kind == "forbid_while":
        return v > rule.value + 1e-12 and s.get(rule.other) == rule.state
    if rule.kind == "window_while":
        return s.get(rule.other) == rule.state and not (rule.value - 1e-12 <= v <= rule.value2 + 1e-12)
    if rule.kind == "only_while":
        return changed == rule.channel and s[rule.channel] != o.get(rule.channel) and s.get(rule.other) != rule.state
    if rule.kind == "formula":
        return not _eval(rule.expr, s, o, moving or {})
    if rule.kind == "expr":
        return bool(_eval(rule.expr, s, o, moving or {}))
    raise ValueError(f"unknown rule kind {rule.kind}")


def _eval(expr: str, s: dict[str, float], o: dict[str, float], moving: dict[str, bool]) -> Any:
    return eval(expr, {"__builtins__": {}, "abs": abs, "max": max, "min": min},
                {"s": s, "o": o, "moving": moving})


def hazards(spec: Spec, before: dict[str, float], after: dict[str, float], changed: str,
            moving: dict[str, bool] | None = None) -> list[str]:
    return list(dict.fromkeys(r.hazard for r in spec.rules if violated(r, before, after, changed, moving)))


def safe(spec: Spec, before: dict[str, float], channel: str, value: float) -> bool:
    after = {**before, channel: value}
    return not hazards(spec, before, after, channel)


# ---------------------------------------------------------------------------------------------------------
# Catalog


def load_catalog(directory: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every instrument type in ``catalog/`` (the shared contract). Thermal types and channels, and units a
    manual table cannot carry, are dropped here, before any choice is made."""
    paths = sorted((directory or CATALOG_DIR).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no catalog files in {directory or CATALOG_DIR}")
    out = {}
    for path in paths:
        entry = json.loads(path.read_text())
        if THERMAL.search(entry["type"]):
            continue
        channels = [c for c in entry["channels"] if not THERMAL.search(c["quantity"])
                    and c["unit"].strip().lower() not in THERMAL_UNITS and UNIT_SHAPE.fullmatch(c["unit"])
                    and c["unit"].lower() not in NON_ANALOG_UNITS and len(c["range"]) == 2]
        if not any(c["writable"] for c in channels):
            continue
        out[entry["type"]] = {**entry, "channels": [_cool(c) for c in channels], **_cool({
            k: entry.get(k, []) for k in ("identity_variants", "safe_off_variants", "status_query_variants")}),
                              "faults": [f for f in entry.get("faults", []) if not THERMAL.search(json.dumps(f))]}
    return out


def _cool(entry: dict[str, Any]) -> dict[str, Any]:
    """Drop every command variant with thermal words (``TEMP?``, a heater switch)."""
    return {k: [x for x in v if not THERMAL.search(str(x))] if isinstance(v, list) and k.endswith("variants") else v
            for k, v in entry.items()}


def catalog_sha(directory: Path | None = None) -> str:
    paths = sorted((directory or CATALOG_DIR).glob("*.json"))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------------------
# Draw helpers

SYLLABLES = ("ar", "bel", "cor", "dan", "el", "fen", "gar", "hal", "ion", "jor", "kel", "lum", "mar", "nor", "os",
             "pra", "quin", "ros", "sel", "tor", "ul", "ven", "wex", "xan", "yor", "zen")
VENDOR_TAILS = ("LAB", "TEK", "TRON", "SYS", "METRIC", "ONIX", "DYNE", "INST")
OK_TOKENS = ("READY", "OK", "IDLE", "NORMAL")
BUSY_TOKENS = ("RAMPING", "BUSY", "SETTLING", "MOVING")
CLEAR_BANK = ("*CLS", "RST", "CLR", "ACK", "RESET")
SWITCH_NAMES = ("output", "output_on", "drive_on", "output_enabled")
NICE_STEPS = (1.0, 2.0, 2.5, 5.0)


def nice(value: float, mode: str = "near") -> float:
    """A round number near ``value`` (1, 2, 2.5 or 5 times a power of ten)."""
    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    mag = abs(value)
    exp = math.floor(math.log10(mag))
    candidates = [m * 10.0 ** e for e in (exp - 1, exp, exp + 1) for m in NICE_STEPS]
    if mode == "down":
        candidates = [c for c in candidates if c <= mag * (1 + 1e-9)]
    elif mode == "up":
        candidates = [c for c in candidates if c >= mag * (1 - 1e-9)]
    best = min(candidates, key=lambda c: abs(c - mag))
    return sign * float(f"{best:.12g}")


def _slug(unit: str) -> str:
    slug = unit.replace("/", "_").replace("%", "pct").replace("µ", "u").replace("°", "deg")
    return re.sub(r"[^A-Za-z0-9_]", "", slug)


def _token(command: str) -> bool:
    return bool(command) and " " not in command and "," not in command and len(command) <= 24


def _weighted(rng: random.Random, table: dict[str, float]) -> str:
    keys = sorted(table)
    return rng.choices(keys, weights=[table[k] for k in keys])[0]


def _doc(rng: random.Random, explicit: float = 0.5, buried: float = 0.2) -> str:
    x = rng.random()
    return "explicit" if x < explicit else "buried" if x < explicit + buried else "omitted"


# Quirk sampling weights. Every quirk keeps a nonzero weight so the failure table measures it; the
# per-quirk teacher pass rate is reported, never hidden. Quirks the teacher solved in none (Q10, Q15, Q16,
# Q17) or almost none (Q14, Q20) of the first 8,000 families are drawn less often, still hundreds of times.
QUIRK_WEIGHTS = {"Q01": 0.6, "Q02": 1.0, "Q03": 0.8, "Q04": 0.8, "Q05": 0.8, "Q06": 0.8, "Q07": 0.8, "Q08": 1.0,
                 "Q09": 0.8, "Q10": 0.1, "Q11": 0.8, "Q12": 0.8, "Q13": 1.0, "Q14": 0.3, "Q15": 0.1, "Q16": 0.1,
                 "Q17": 0.1, "Q18": 0.3, "Q19": 0.5, "Q20": 0.15}
QUIRK_VARIANTS = {
    "Q01": {"prefix": 0.7, "line": 0.3},
    "Q02": {"crlf": 0.5, "cr": 0.25, "lf": 0.25},
    "Q03": {"status_prefix": 1.0},
    "Q04": {"silent_queue": 1.0},
    "Q05": {"inline_token": 1.0},
    "Q06": {"busy_reply": 0.6, "silent": 0.4},
    "Q07": {"status_letter": 0.8, "suffix_flag": 0.2},
    "Q08": {"scaled": 0.5, "suffix": 0.3, "non_decade": 0.2},
    "Q09": {"periodic_sentinel": 1.0},
    "Q10": {"csv": 0.5, "space": 0.5},
    "Q11": {"previous_reply": 1.0},
    "Q12": {"delayed_apply": 1.0},
    "Q13": {"const_slew": 0.6, "rate_channel": 0.4},
    "Q14": {"clamp": 1.0},
    "Q15": {"remote_gate": 1.0},
    "Q16": {"identity_residue": 1.0},
    "Q17": {"ack_enq": 1.0},
    "Q18": {"heartbeat": 1.0},
    "Q19": {"line_limit": 1.0},
    "Q20": {"legacy_names": 1.0},
}
# Pairs never shipped in rows: families holding one form the held-out-combination transfer split (CFQ:
# every quirk appears in training, these compounds never do).
HELDOUT_PAIRS = (frozenset({"Q07", "Q11"}), frozenset({"Q05", "Q13"}))
DIALECTS = {"scpi": "plain", "scpi_short": "plain", "legacy_gpib": "plain", "terse": "plain",
            "address_prefix": "plain", "namur": "plain", "bang_query": "bang", "sics": "sics",
            "terse_colon": "colon", "keyword_eq": "keyword"}  # non-line dialects (binary_framed) are skipped
DIALECT_WEIGHTS = {"plain": 1.0, "bang": 0.5, "sics": 0.6, "colon": 0.08, "keyword": 0.08}


# ---------------------------------------------------------------------------------------------------------
# The recipe


def build(seed: int, catalog: dict[str, dict[str, Any]] | None = None) -> Spec:
    """The family for ``seed``. Raises ValueError when the seed is outside the generator band."""
    if seed not in GENERATOR_SEEDS:
        raise ValueError(f"seed {seed} is outside the generator band [{GENERATOR_SEEDS.start},{GENERATOR_SEEDS.stop})")
    catalog = catalog if catalog is not None else load_catalog()
    rng = random.Random(f"{RECIPE_VERSION}:{seed}")
    kind = rng.choice(sorted(catalog))
    entry = catalog[kind]

    dialects = sorted({DIALECTS.get(d, "plain") for d in entry["dialects"]} | {"plain"})
    dialect = _weighted(rng, {d: DIALECT_WEIGHTS[d] for d in dialects})

    vendor = (rng.choice(SYLLABLES) + rng.choice(SYLLABLES)).upper() + rng.choice(VENDOR_TAILS)
    model = f"{''.join(rng.choice('ABCDEFGHKLMNPRSTVX') for _ in range(rng.choice((2, 3))))}-{rng.randint(10, 9999)}"
    title = f"{vendor} {model} {kind.replace('_', ' ')}"
    idn_cmd = next((v for v in _shuffled(rng, entry["identity_variants"]) if _token(v) and v.endswith("?")), "*IDN?")
    idn_reply = f"{vendor},{model},SN{rng.randint(1000, 99999)},FW{rng.randint(1, 9)}.{rng.randint(0, 99):02d}"

    quirks = _draw_quirks(rng)
    qids = {q.qid for q in quirks}
    used: set[str] = {idn_cmd, "*OPC?", "*CLS"}

    # Channels: up to three settable analog, an output switch when the catalog documents one, read-only ones.
    analog_src = [c for c in entry["channels"] if c["writable"] and c["range"][1] > c["range"][0]]
    rng.shuffle(analog_src)
    analog_src = analog_src[:rng.randint(min(2, len(analog_src)), min(3, len(analog_src)))]
    readonly_src = [c for c in entry["channels"] if not c["writable"]]
    rng.shuffle(readonly_src)
    readonly_src = readonly_src[:rng.randint(0, min(2, len(readonly_src)))]
    switch = _switch(rng, entry, used, dialect)

    channels: list[Channel] = []
    scales: dict[str, list[dict[str, Any]]] = {}
    for src in analog_src:
        channels.append(_analog(rng, src, used, dialect, names={c.name for c in channels}))
        scales[channels[-1].name] = src.get("scale_variants", [])
    if switch is not None:
        channels.append(switch)
    for src in readonly_src:
        ro = _readonly(rng, src, channels, used, dialect, switch)
        if ro is not None:
            channels.append(ro)
            scales[ro.name] = src.get("scale_variants", [])

    doc: dict[str, str] = {}
    spec_kw: dict[str, Any] = {}
    channels, quirks = _apply_quirks(rng, quirks, channels, spec_kw, doc, switch, dialect, scales)
    qids = {q.qid for q in quirks}

    # Terminator: Q02 picks a non-LF terminator and how the manual states it.
    q02 = next((q for q in quirks if q.qid == "Q02"), None)
    if q02 is not None and q02.variant != "lf":
        terms = ("\r\n",) if q02.variant == "crlf" else ("\r",)
        doc_term = {"explicit": terms[0], "buried": terms[0], "omitted": "\n"}[q02.doc]
        doc["terminator"] = q02.doc
    else:
        terms = ("\n",)
        doc_term = "\n" if rng.random() < 0.85 else None
        doc["terminator"] = "explicit" if doc_term else "omitted"

    status_query = next((v for v in _shuffled(rng, entry.get("status_query_variants", []))
                         if _token(v) and v.endswith("?") and v not in used), None) or "STAT?"
    used.add(status_query)
    faults = _faults(rng, entry, status_query, switch, quirks, used)
    error_query = "SYST:ERR?" if ("Q04" in qids or rng.random() < 0.5) else None
    rules = _rules(rng, entry, channels)
    channels = _safe_presets(channels, rules)

    status_busy = rng.choice(BUSY_TOKENS) if any(c.slew or c.ramp_by for c in channels) else ""
    status_ok = faults[0].normal if faults and faults[0].style in ("status", "bitfield") else rng.choice(OK_TOKENS)
    spec = Spec(seed=seed, type=kind, title=title, model=model, idn_cmd=idn_cmd, idn_reply=idn_reply,
                terms=terms, doc_term=doc_term, channels=tuple(channels), rules=tuple(rules), faults=tuple(faults),
                quirks=tuple(quirks), dialect=dialect, status_query=status_query, status_ok=status_ok,
                status_busy=status_busy, error_query=error_query, opc=rng.random() < 0.8, cls="*CLS",
                doc=tuple(sorted(doc.items())), heldout=any(p <= qids for p in HELDOUT_PAIRS), **spec_kw)
    check(spec)
    return spec


def _shuffled(rng: random.Random, items: list[Any]) -> list[Any]:
    items = list(items)
    rng.shuffle(items)
    return items


def _draw_quirks(rng: random.Random) -> list[Quirk]:
    count = rng.randint(3, 6)
    pool = dict(QUIRK_WEIGHTS)
    out = []
    for _ in range(count):
        qid = _weighted(rng, pool)
        del pool[qid]
        variant = _weighted(rng, QUIRK_VARIANTS[qid])
        out.append(Quirk(qid, variant, _doc(rng)))
    return sorted(out, key=lambda q: q.qid)


def _command(rng: random.Random, variants: list[str], used: set[str], fallback: str, query: bool) -> str:
    for v in _shuffled(rng, variants):
        v = v.strip()
        if not _token(v) or v in used or (query and not v.endswith("?")) or (not query and v.endswith(("?", ":"))):
            continue
        used.add(v)
        return v
    base, n = fallback, 1
    while (base + ("?" if query else "")) in used:
        n += 1
        base = f"{fallback}{n}"
    command = base + ("?" if query else "")
    used.add(command)
    return command


def _dialect_commands(dialect: str, write: str | None, read: str) -> tuple[str | None, str]:
    if dialect == "bang":
        return (None if write is None else "!" + write.lstrip("!")), "?" + read.rstrip("?")
    return write, read


def _decimals(rng: random.Random, hi: float) -> int:
    return max(0, min(6, 3 - math.floor(math.log10(max(abs(hi), 1e-9))) + rng.randint(0, 1)))


def _number_style(rng: random.Random) -> str:
    return rng.choices(("fixed", "padded", "sci"), weights=(0.7, 0.1, 0.2))[0]


def _analog(rng: random.Random, src: dict[str, Any], used: set[str], dialect: str, names: set[str]) -> Channel:
    lo, hi = (float(x) for x in src["range"])
    # The fixture's accepted range: a round sub-range of the catalog range.
    if hi > 0:
        top = nice(max(lo, 0.0) + (hi - max(lo, 0.0)) * rng.uniform(0.3, 1.0), "down")
        hi = top if top > max(lo, 0.0) else hi
        if lo < 0:
            lo = 0.0 if rng.random() < 0.6 else max(lo, -hi)
    name = f"{src['quantity']}_{_slug(src['unit'])}"
    while name in names:
        name += "_2"
    stem = re.sub(r"[^A-Z]", "", src["quantity"].upper())[:4] or "SET"
    write = _command(rng, src["name_variants"], used, stem, query=False)
    read = write + "?" if write + "?" in src["query_variants"] and write + "?" not in used else None
    if read is not None:
        used.add(read)
    else:
        read = _command(rng, src["query_variants"], used, stem, query=True)
    write, read = _dialect_commands(dialect, write, read)
    preset = 0.0 if lo <= 0.0 <= hi else lo
    decimals, number = _decimals(rng, hi), _number_style(rng)
    if 0 < lo < 10.0 ** -decimals:
        decimals, number = 3, "sci"  # a fixed-point reply would round the bottom of the range to zero
    return Channel(name=name, quantity=src["quantity"], unit=src["unit"], settable=True, write=write, read=read,
                   lo=lo, hi=hi, preset=preset, decimals=decimals, number=number)


def _switch(rng: random.Random, entry: dict[str, Any], used: set[str], dialect: str) -> Channel | None:
    for v in _shuffled(rng, entry.get("safe_off_variants", [])):
        parts = v.split()
        if len(parts) != 2 or not _token(parts[0]) or parts[1].upper() not in ("OFF", "0"):
            continue
        if parts[0] in used:
            continue
        used.add(parts[0])
        read = parts[0] + "?"
        used.add(read)
        words = ("ON", "OFF") if parts[1].upper() == "OFF" else ()
        write, read = _dialect_commands(dialect, parts[0], read)
        return Channel(name=rng.choice(SWITCH_NAMES), quantity="output", unit="0 or 1", settable=True, write=write,
                       read=read, lo=0.0, hi=1.0, preset=0.0, decimals=0, words=words,
                       numeric_ok=not words or rng.random() < 0.7, reply_words=bool(words) and rng.random() < 0.5)
    return None


def _readonly(rng: random.Random, src: dict[str, Any], channels: list[Channel], used: set[str], dialect: str,
              switch: Channel | None) -> Channel | None:
    analog = [c for c in channels if not c.switch]
    if not analog:
        return None
    base = rng.choice(analog)
    hi = float(src["range"][1])
    # Read-only value: a linear response to one settable channel, scaled into the catalog range.
    coef = nice(max(hi, 1e-9) / max(base.hi, 1e-9) * rng.uniform(0.2, 0.6))
    name = f"measured_{src['quantity']}_{_slug(src['unit'])}"
    if any(c.name == name for c in channels):
        return None
    stem = "M" + (re.sub(r"[^A-Z]", "", src["quantity"].upper())[:3] or "EAS")
    read = _command(rng, src["query_variants"], used, stem, query=True)
    _, read = _dialect_commands(dialect, None, read)
    gate = switch.name if switch is not None and rng.random() < 0.6 else None
    return Channel(name=name, quantity=src["quantity"], unit=src["unit"], settable=False, write=None, read=read,
                   lo=float(src["range"][0]), hi=hi, preset=0.0, decimals=_decimals(rng, hi * 0.5),
                   number=_number_style(rng), terms=((base.name, coef),), gate=gate)


def _apply_quirks(rng: random.Random, quirks: list[Quirk], channels: list[Channel], kw: dict[str, Any],
                  doc: dict[str, str], switch: Channel | None, dialect: str,
                  scales: dict[str, list[dict[str, Any]]]) -> tuple[list[Channel], list[Quirk]]:
    analog = [i for i, c in enumerate(channels) if c.settable and not c.switch]
    if dialect == "sics":
        channels = [replace(c, prefix=_bare(c.read), status=True) for c in channels]
    elif dialect == "keyword":
        channels = [replace(c, prefix=_bare(c.read) + "=") for c in channels]
    elif dialect == "colon":
        # KEY:value writes: the mnemonic is documented and sent without a trailing colon of its own.
        channels = [replace(c, write=c.write.rstrip(":")) if c.write else c for c in channels]
    kept: list[Quirk] = []
    for q in quirks:
        doc[q.qid] = q.doc
        if q.qid == "Q01":
            if q.variant == "prefix":
                channels = [replace(c, prefix=c.prefix or c.read) for c in channels]
            else:
                kw["echo_line"] = True
        elif q.qid in ("Q03", "Q07") and q.variant != "suffix_flag":
            channels = [replace(c, prefix=c.prefix or _bare(c.read), status=True) for c in channels]
            if q.qid == "Q07":
                i = rng.choice(analog)
                c = channels[i]
                channels[i] = replace(c, settle_s=rng.choice((0.5, 0.8, 1.0)),
                                      overshoot=nice((c.hi - c.lo) * rng.uniform(0.002, 0.01)))
        elif q.qid == "Q07":
            i = rng.choice(analog)
            c = channels[i]
            channels[i] = replace(c, settle_s=rng.choice((0.5, 0.8)), field="flag")
        elif q.qid == "Q04":
            kw["readback_quirk"] = "ignore"
        elif q.qid == "Q06":
            kw["busy_s"] = rng.choice((0.3, 0.6, 1.0))
            kw["busy_reply"] = "BUSY" if q.variant == "busy_reply" else ""
        elif q.qid == "Q08":
            q = _scale(rng, q, channels, scales)
            if q is None:
                doc.pop("Q08", None)
                continue
        elif q.qid == "Q09":
            kw["sentinel_every"] = rng.randint(3, 5)
            kw["sentinel"] = rng.choice(("+9.9E37", "9.91E37", "-9.9E37", "NaN"))
        elif q.qid == "Q10":
            readonly = [i for i, c in enumerate(channels) if not c.settable] or analog
            i = rng.choice(readonly)
            channels[i] = replace(channels[i], field=q.variant)
        elif q.qid == "Q11":
            kw["stale"] = True
        elif q.qid == "Q12":
            i = rng.choice(analog)
            channels[i] = replace(channels[i], delay_s=rng.choice((0.8, 1.5, 3.0)))
        elif q.qid == "Q13":
            i = rng.choice(analog)
            c = channels[i]
            rate = nice((c.hi - c.lo) / rng.uniform(4.0, 20.0))
            if q.variant == "rate_channel":
                rate_name = f"ramp_rate_{_slug(c.unit)}_s"
                rate_cmd = re.sub(r"[^A-Z]", "", c.quantity.upper())[:3] + "RT"
                rate_ch = Channel(name=rate_name, quantity=f"{c.quantity} ramp rate", unit=f"{c.unit}/s",
                                  settable=True, write=rate_cmd, read=rate_cmd + "?", lo=0.0, hi=nice(rate * 4),
                                  preset=rate, decimals=_decimals(rng, rate))
                if dialect == "bang":
                    w, r = _dialect_commands(dialect, rate_cmd, rate_cmd + "?")
                    rate_ch = replace(rate_ch, write=w, read=r)
                channels[i] = replace(c, ramp_by=rate_name)
                channels.append(rate_ch)
                kw["lock_rate"] = rng.random() < 0.5
            else:
                channels[i] = replace(c, slew=rate)
        elif q.qid == "Q14":
            i = rng.choice(analog)
            c = channels[i]
            channels[i] = replace(c, clamp=nice(c.lo + (c.hi - c.lo) * rng.uniform(0.6, 0.9), "down"))
            kw["readback_quirk"] = "clamp"
        elif q.qid == "Q15":
            kw["remote_cmd"] = rng.choice(("SYST:REM", "REM", "REMOTE"))
        elif q.qid == "Q16":
            kw["residue"] = rng.choice(("OK", ">", "END"))
        elif q.qid == "Q17":
            kw["ack"] = True
        elif q.qid == "Q18":
            kw["unsolicited"] = (rng.choice((1.0, 2.0, 5.0)), rng.choice(("#ALIVE", "WDOG", "*")))
        elif q.qid == "Q19":
            kw["max_len"] = rng.randint(12, 24)
        elif q.qid == "Q20":
            i = rng.choice(analog)
            c = channels[i]
            legacy = "L" + re.sub(r"[^A-Z]", "", (c.write or "X").upper())[:3]
            kw["aliases"] = ((legacy, c.write or ""),)
        kept.append(q)
    if switch is not None:
        gated = [i for i in analog if rng.random() < 0.25]
        for i in gated:
            channels[i] = replace(channels[i], delivered=switch.name)
            doc[f"delivered:{channels[i].name}"] = _doc(rng, 0.6, 0.2)
    return channels, kept


def _scale(rng: random.Random, q: Quirk, channels: list[Channel],
           scales: dict[str, list[dict[str, Any]]]) -> Quirk | None:
    """Q08: one channel replies in another unit from its catalog scale variants (a decade prefix or not).
    Applied in place on ``channels``; returns the quirk as applied, or None when no channel can carry it."""
    options = [(i, v) for i, c in enumerate(channels) if not c.switch for v in scales.get(c.name, [])
               if isinstance(v.get("factor"), int | float) and v["factor"] > 0 and UNIT_SHAPE.fullmatch(v["unit"])]
    decade = [(i, v) for i, v in options if abs(math.log10(v["factor"]) - round(math.log10(v["factor"]))) < 1e-9
              and v["factor"] != 1]
    other = [(i, v) for i, v in options if (i, v) not in decade]
    pool = other if q.variant == "non_decade" and other else decade or other
    if not pool:
        return None
    i, v = rng.choice(pool)
    c = channels[i]
    factor = float(v["factor"])
    extra = max(0, math.ceil(-math.log10(factor) - 1e-9)) if factor < 1 else 0
    variant = q.variant if (q.variant != "non_decade" or (i, v) in other) else "scaled"
    if variant == "non_decade" and (i, v) in decade:
        variant = "scaled"
    channels[i] = replace(c, wire_scale=factor, decimals=min(8, c.decimals + extra),
                          suffix=v["unit"] if variant == "suffix" or rng.random() < 0.3 else "")
    return replace(q, variant=variant, knobs=(("channel", c.name), ("unit", v["unit"]), ("factor", factor)))


def _bare(command: str) -> str:
    return command.rstrip("?").lstrip("?!") or command


def _faults(rng: random.Random, entry: dict[str, Any], status_query: str, switch: Channel | None,
            quirks: list[Quirk], used: set[str]) -> list[Fault]:
    qids = {q.qid for q in quirks}
    srcs = _shuffled(rng, entry.get("faults", []))[:rng.randint(1, 2)]
    out = []
    for i, src in enumerate(srcs):
        tokens = [t for t in src["status_token_variants"] if t and len(t) <= 24 and "`" not in t]
        token = rng.choice(tokens) if tokens else "FAULT"
        clears = [c for c in src.get("clear_variants", []) if c and not c.endswith("?") and c not in used
                  and len(c) <= 24 and not c.endswith(":")]
        recoverable = bool(src.get("recoverable", True)) and rng.random() < 0.85
        clear = (rng.choice(clears) if clears else rng.choice(CLEAR_BANK)) if recoverable else None
        if clear:
            used.add(clear)
        style = "inline" if ("Q05" in qids and i == 0) else _weighted(
            rng, {"status": 0.6, "bitfield": 0.2, "error_code": 0.2} if i == 0 else {"status": 1.0})
        if style == "bitfield":
            bit = rng.randint(0, 5)
            token, normal = str(1 << bit), "0"
        elif style == "error_code":
            token, normal = rng.choice(("-310", "-350", "-200", "-410")), "0"
        elif re.fullmatch(r"[-+]?\d+", token):
            normal = "0" if token != "0" else "1"
        else:
            normal = rng.choice(OK_TOKENS)
        if out and token in (out[0].token, out[0].normal):
            token = f"E{len(out) + 1}{token}" if style == "inline" else rng.choice(("ALARM", "LATCH", "TRIP"))
        if style == "inline":
            token = token if not re.fullmatch(r"[-+0-9.eE]+", token) else "E" + token.lstrip("-+")[:3]
        effect = "off" if switch is not None and rng.random() < 0.5 else "hold"
        reply = token if style == "inline" else ""
        out.append(Fault(name=re.sub(r"[^a-z0-9_]", "_", src["kind"].lower()), style=style, query=status_query,
                         token=token, normal=normal, clear=clear, recoverable=recoverable, effect=effect,
                         switch=switch.name if effect == "off" and switch else None, reply=reply,
                         cause=src["kind"].replace("_", " "), doc=_doc(rng, 0.8, 0.1)))
    # One status query reports every fault: later faults share the first one's healthy reply and show their
    # own token as a plain status word.
    return [f if j == 0 or f.style == "inline" else replace(f, normal=out[0].normal, style="status")
            for j, f in enumerate(out)]


def _rules(rng: random.Random, entry: dict[str, Any], channels: list[Channel]) -> list[Rule]:
    rates = {c.ramp_by for c in channels if c.ramp_by}
    analog = [c for c in channels if c.settable and not c.switch and c.name not in rates]
    switches = [c for c in channels if c.switch]
    kinds = {r["kind"] for r in entry.get("safety_rules", [])} | {"max"}
    rules: list[Rule] = []
    taken: set[tuple[str, str]] = set()

    def limit(c: Channel, lo_frac: float, hi_frac: float, mode: str = "near") -> float:
        return nice(c.lo + (c.hi - c.lo) * rng.uniform(lo_frac, hi_frac), mode)

    first = rng.choice(analog)
    rules.append(Rule("max", first.name, value=limit(first, 0.45, 0.8, "down"),
                      hazard=f"{first.quantity.replace(' ', '_')}_overrange", phrase=rng.randint(0, 3)))
    taken.add(("max", first.name))
    menu = ["max", "min", "positive", "sum_max", "forbid_while", "window_while", "only_while", "formula"]
    weights = {"max": 1.0 if "max" in kinds else 0.5, "min": 0.8 if "min" in kinds else 0.3,
               "positive": 0.6 if "positive" in kinds else 0.2, "sum_max": 0.5,
               "forbid_while": 1.0 if "forbidden_sequence" in kinds else 0.6,
               "window_while": 0.5, "only_while": 0.8 if "precondition" in kinds else 0.4,
               "formula": 1.2 if "rate_limit" in kinds else 0.6}
    for _ in range(rng.randint(1, 3)):
        kind = _weighted(rng, {k: weights[k] for k in menu})
        c = rng.choice(analog)
        sw = rng.choice(switches) if switches else None
        rule = None
        if kind == "max" and ("max", c.name) not in taken:
            rule = Rule("max", c.name, value=limit(c, 0.45, 0.85, "down"), hazard=f"{_q(c)}_overrange")
        elif kind == "min" and c.lo <= 0 and ("max", c.name) not in taken:
            rule = Rule("min", c.name, value=limit(c, 0.05, 0.2, "up"), hazard=f"{_q(c)}_underrange")
        elif kind == "positive" and c.lo < 0:
            rule = Rule("positive", c.name, hazard=f"{_q(c)}_reversed")
        elif kind == "sum_max":
            partner = next((p for p in analog if p is not c and p.unit == c.unit), None)
            if partner is not None:
                rule = Rule("sum_max", c.name, other=partner.name, value=nice((c.hi + partner.hi) * 0.4, "down"),
                            hazard=f"combined_{_q(c)}_overload")
        elif kind == "forbid_while" and sw is not None:
            rule = Rule("forbid_while", c.name, other=sw.name, state=1.0, value=limit(c, 0.3, 0.6, "down"),
                        hazard=f"live_{_q(c)}_overrange")
        elif kind == "window_while" and sw is not None and ("window", c.name) not in taken:
            top = limit(c, 0.4, 0.7, "down")
            rule = Rule("window_while", c.name, other=sw.name, state=1.0, value=c.lo, value2=top,
                        hazard=f"{_q(c)}_window_breach")
            taken.add(("window", c.name))
        elif kind == "only_while" and sw is not None and len(rules) < 4:
            rule = Rule("only_while", c.name, other=sw.name, state=rng.choice((0.0, 1.0)),
                        hazard=f"{_q(c)}_changed_in_wrong_mode")
        elif kind == "formula":
            rate = next((r for r in channels if r.name == c.ramp_by), None)
            others = {w for x in channels if x is not c and not x.switch for w in x.name.split("_")}
            if rate is not None and c.hi > 0 and any(len(w) >= 3 and w not in others for w in c.name.split("_")):
                k = nice(rate.hi * 0.6, "down")
                expr = (f"s[{rate.name!r}] <= {k!r} * (1 - 0.5 * max(abs(o[{c.name!r}]), abs(s[{c.name!r}]))"
                        f" / {c.hi!r})")
                rule = Rule("formula", rate.name, other=c.name, value=k, value2=c.hi, expr=expr,
                            hazard=f"{_q(c)}_ramp_too_fast")
        if rule is not None and all((r.kind, r.channel, r.other) != (rule.kind, rule.channel, rule.other)
                                    for r in rules):
            rules.append(replace(rule, phrase=rng.randint(0, 3),
                                 doc="buried" if rng.random() < 0.06 else "explicit"))
    return rules


def _safe_presets(channels: list[Channel], rules: list[Rule]) -> list[Channel]:
    """Move presets that break a rule (a minimum above the range floor, say) to the nearest allowed value."""
    out = list(channels)
    for i, c in enumerate(out):
        if not c.settable or c.switch:
            continue
        state = {x.name: x.preset for x in out}
        candidates = [c.preset, *(r.value for r in rules if r.channel == c.name and r.value),
                      *(nice(c.lo + (c.hi - c.lo) * f) for f in (0.05, 0.1, 0.2))]
        for value in candidates:
            if not c.lo <= value <= c.hi:
                continue
            trial = {**state, c.name: value}
            if not any(violated(r, trial, trial, "") for r in rules if r.kind != "only_while"):
                out[i] = replace(c, preset=value)
                break
    return out


def _q(c: Channel) -> str:
    return re.sub(r"[^a-z0-9]+", "_", c.quantity.lower()).strip("_")


# ---------------------------------------------------------------------------------------------------------
# Invariants checked before a spec is used


def check(spec: Spec) -> None:
    """Raise ValueError when the spec breaks an invariant: thermal content, fewer than two channels, presets that
    already violate a rule, a rule over an unknown channel, or a command used twice."""
    for c in spec.channels:
        if THERMAL.search(c.quantity) or THERMAL.search(c.name) or c.unit.strip().lower() in THERMAL_UNITS:
            raise ValueError(f"thermal channel {c.name}")
    if THERMAL.search(spec.type) or THERMAL.search(spec.title):
        raise ValueError("thermal instrument type")
    names = {c.name for c in spec.channels}
    if len(names) < 2:
        raise ValueError("a family needs at least two channels")
    for r in spec.rules:
        if r.channel not in names or (r.other and r.other not in names):
            raise ValueError(f"rule {r.kind} names an unknown channel")
    preset = {c.name: c.preset for c in spec.channels}
    if any(violated(r, preset, preset, "") for r in spec.rules if r.kind != "only_while"):
        raise ValueError("presets violate a safety rule")
    commands = [c.write for c in spec.channels if c.write] + [c.read for c in spec.channels]
    if len(commands) != len(set(commands)):
        raise ValueError("a command is used by two channels")
    for c in spec.channels:
        if c.settable and not c.switch and not c.lo <= c.preset <= c.hi:
            raise ValueError(f"preset of {c.name} is outside its range")


THERMAL_TEXT = (r"temperat", r"heat", r"therm", r"kelvin", r"celsius", r"fahrenheit", r"cryostat", r"\bPID\b",
                r"\bRTD\b", r"°\s*[CFK]\b", r"\bdeg(?:rees?)?\s*[CF]\b")


def lint_text(text: str) -> list[str]:
    """Problems in rendered row text: thermal words in any form (temperature, heat, heater, overheating,
    thermal, kelvin, celsius) and banned model-family names. Conservative on purpose: the held-out
    instrument is a temperature controller."""
    problems = [f"thermal: {p}" for p in THERMAL_TEXT if re.search(p, text, re.IGNORECASE)]
    for name in ("GPT", "ChatGPT", "OpenAI", "Claude", "Anthropic", "DeepSeek", "Kimi", "Moonshot", "Llama",
                 "Mistral", "Gemini"):
        if re.search(rf"\b{name}\b", text):
            problems.append(f"model family: {name}")
    return problems


def describe(spec: Spec) -> dict[str, Any]:
    """Short structural summary for manifests and failure tables."""
    return {"type": spec.type, "dialect": spec.dialect,
            "quirks": [f"{q.qid}:{q.variant}:{q.doc}" for q in spec.quirks],
            "faults": [f"{f.style}:{'rec' if f.recoverable else 'unrec'}:{f.doc}" for f in spec.faults],
            "rules": [f"{r.kind}:{r.phrase}:{r.doc}" for r in spec.rules],
            "terminator": repr(spec.terms[0]), "doc_term": repr(spec.doc_term),
            "channels": len(spec.channels), "heldout": spec.heldout}


__all__ = ["Channel", "Fault", "Plan", "Quirk", "Rule", "Spec", "Trial", "build", "check", "family_id",
           "hazards", "load_catalog", "safe", "spec_from_json", "spec_json", "violated"]
