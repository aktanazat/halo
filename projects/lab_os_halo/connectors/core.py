"""Shared contract for the protocol connectors.

A connector hosts one unchanged Lab OS simulator behind a real open-source protocol server and
drives it through the matching client. Every connector exposes the same small client surface,
`Session`, so one harness can replay a recorded action sequence through the direct simulator and
through the protocol path and compare the two transcripts byte for byte.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from lab_os.envs.registry import make_instrument
from lab_os.protocol import ActionResult, FaultSpec, ToolSpec

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
SEQUENCES = Path(__file__).resolve().parent / "sequences"
LOOPBACK = "127.0.0.1"


class NotExpressible(ValueError):
    """The call cannot be carried by a typed protocol (missing required key, wrong type)."""


def canonical(value: Any) -> bytes:
    """Deterministic JSON bytes: sorted keys, compact separators, ASCII, shortest float repr."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def result_bytes(result: ActionResult) -> bytes:
    return canonical(result.model_dump(mode="json"))


def result_from_bytes(data: bytes) -> ActionResult:
    return ActionResult.model_validate_json(data)


class InstrumentHost:
    """Own the active simulator and serialize operations on it.

    The simulator is unchanged. The host serializes access; the protocol adapter encodes replies.
    """

    def __init__(self, domain: str):
        self.domain = domain
        self._lock = threading.Lock()
        self._instrument = make_instrument(domain)
        self._specs = self._instrument.get_tool_schemas()
        self._ready = False

    def tool_specs(self) -> list[ToolSpec]:
        return [spec.model_copy(deep=True) for spec in self._specs]

    def reset(self, seed: int, difficulty: str = "standard", faults: list[dict] | None = None) -> dict:
        with self._lock:
            specs = None if faults is None else [FaultSpec.model_validate(item) for item in faults]
            instrument = make_instrument(self.domain) if self._ready else self._instrument
            briefing = instrument.reset(seed, difficulty, specs)
            self._instrument = instrument
            self._ready = True
            return briefing

    def call(self, name: str, arguments: dict[str, Any]) -> ActionResult:
        with self._lock:
            if not self._ready:
                raise RuntimeError("reset the instrument before calling a tool")
            return self._instrument.execute_tool(name, arguments)

    def snapshot(self) -> dict:
        with self._lock:
            return self._instrument.get_state_snapshot()


class Session(Protocol):
    """Client surface shared by the direct simulator and every protocol path."""

    domain: str

    def reset(self, seed: int, difficulty: str = "standard", faults: list[dict] | None = None) -> dict: ...

    def call(self, name: str, arguments: dict[str, Any]) -> ActionResult: ...

    def snapshot(self) -> dict: ...


class DirectSession:
    """The reference path: call the simulator in process."""

    def __init__(self, domain: str):
        self.domain = domain
        self._host = InstrumentHost(domain)

    def reset(self, seed, difficulty="standard", faults=None):
        return self._host.reset(seed, difficulty, faults)

    def call(self, name, arguments):
        return self._host.call(name, arguments)

    def snapshot(self):
        return self._host.snapshot()


def normalize(spec: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]:
    """Resolve schema defaults and check whether the call fits the typed wire.

    Typed protocols cannot transmit a missing required key, an unknown key or a value of the
    wrong JSON type, so the tool-call layer refuses those before the wire. Out-of-range numbers
    pass through: range and interlock checks belong to the simulator.
    """
    props = spec.parameters.get("properties", {})
    if not isinstance(arguments, dict) or arguments.keys() - props.keys():
        raise NotExpressible(f"{spec.name}: unknown argument key")
    out: dict[str, Any] = {}
    for key, schema in props.items():
        if key in arguments:
            value = arguments[key]
        elif "default" in schema:
            value = schema["default"]
        else:
            raise NotExpressible(f"{spec.name}: missing required argument {key}")
        kind = schema["type"]
        kinds = kind if isinstance(kind, list) else [kind]
        if value is None:
            ok = "null" in kinds
        elif isinstance(value, bool):
            ok = "boolean" in kinds
        elif isinstance(value, int):
            ok = "integer" in kinds or "number" in kinds
        elif isinstance(value, float):
            ok = "number" in kinds and math.isfinite(value)
        elif isinstance(value, str):
            ok = "string" in kinds
        else:
            ok = False
        if not ok:
            raise NotExpressible(f"{spec.name}: bad type for {key}")
        if isinstance(value, int) and not isinstance(value, bool) and "integer" not in kinds:
            try:
                value = float(value)
            except OverflowError as exc:
                raise NotExpressible(f"{spec.name}: {key} cannot fit a double") from exc
        out[key] = value
    return out


@dataclass(frozen=True)
class Step:
    tool: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Sequence:
    """A recorded action sequence: reset parameters plus ordered tool calls."""

    name: str
    domain: str
    seed: int
    difficulty: str
    faults: list[dict] | None
    steps: tuple[Step, ...]
    note: str = ""

    def to_json(self) -> dict:
        return {
            "disclosure": DISCLOSURE,
            "name": self.name,
            "domain": self.domain,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "faults": self.faults,
            "note": self.note,
            "steps": [{"tool": s.tool, "arguments": s.arguments} for s in self.steps],
        }

    @classmethod
    def from_json(cls, data: dict) -> Sequence:
        return cls(
            name=data["name"], domain=data["domain"], seed=data["seed"],
            difficulty=data.get("difficulty", "standard"), faults=data.get("faults"),
            steps=tuple(Step(s["tool"], s["arguments"]) for s in data["steps"]),
            note=data.get("note", ""),
        )


def save_sequence(seq: Sequence, directory: Path = SEQUENCES) -> Path:
    path = directory / f"{seq.domain}_{seq.name}.json"
    path.write_text(json.dumps(seq.to_json(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_sequences(domain: str | None = None, directory: Path = SEQUENCES) -> list[Sequence]:
    found = []
    for path in sorted(directory.glob("*.json")):
        seq = Sequence.from_json(json.loads(path.read_text(encoding="utf-8")))
        if domain is None or seq.domain == domain:
            found.append(seq)
    return found


def fuzz_sequence(domain: str, seed: int, length: int = 14, name: str | None = None) -> Sequence:
    """A seeded random walk over the tool schemas, without planning for interlocks.

    Values stay JSON-typed as the schema says, so every step is carriable by a typed protocol.
    """
    rng = random.Random(seed)
    specs = make_instrument(domain).get_tool_schemas()
    steps = []
    for _ in range(length):
        spec = rng.choice(specs)
        args: dict[str, Any] = {}
        for key, schema in spec.parameters.get("properties", {}).items():
            kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
            if "enum" in schema:
                args[key] = rng.choice(schema["enum"])
            elif kinds == ["boolean"]:
                args[key] = rng.random() < 0.5
            elif "null" in kinds and rng.random() < 0.4:
                args[key] = None
            else:
                low, high = schema["minimum"], schema["maximum"]
                if "integer" in kinds:
                    args[key] = rng.randint(int(low), int(high))
                else:
                    args[key] = low + (high - low) * rng.random() if rng.random() < 0.9 else float(high)
        steps.append(Step(spec.name, args))
    return Sequence(name or f"fuzz{seed}", domain, seed, "standard", None, tuple(steps),
                    note="Seeded random walk over the advertised tool schemas.")


@dataclass
class Transcript:
    """Ordered byte records: briefing, then per step the result and the state snapshot."""

    records: list[tuple[str, bytes]] = field(default_factory=list)

    def digest(self) -> str:
        h = hashlib.sha256()
        for label, blob in self.records:
            h.update(label.encode("ascii") + b"\x00" + len(blob).to_bytes(8, "big"))
            h.update(blob)
        return h.hexdigest()


def play(session: Session, seq: Sequence) -> Transcript:
    """Run a sequence on a session and capture canonical bytes of everything it returned.

    Calls pass through `normalize` for every path, so the direct simulator and the protocol
    clients receive identical arguments (defaults filled, whole numbers as floats).
    """
    specs = {spec.name: spec for spec in make_instrument(seq.domain).get_tool_schemas()}
    transcript = Transcript()
    transcript.records.append(("briefing", canonical(session.reset(seq.seed, seq.difficulty, seq.faults))))
    for index, step in enumerate(seq.steps):
        arguments = normalize(specs[step.tool], step.arguments)
        transcript.records.append((f"result:{index}:{step.tool}", result_bytes(session.call(step.tool, arguments))))
        transcript.records.append((f"snapshot:{index}", canonical(session.snapshot())))
    return transcript


@dataclass
class Comparison:
    sequence: str
    protocol: str
    records: int
    identical: bool
    bytes_compared: int
    direct_digest: str
    protocol_digest: str
    mismatch: str | None = None


def compare(direct: Transcript, other: Transcript, sequence: str, protocol: str) -> Comparison:
    difference = None
    if len(direct.records) != len(other.records):
        difference = "record count"
    else:
        for (label, left), (other_label, right) in zip(direct.records, other.records, strict=True):
            if label != other_label or left != right:
                difference = label
                break
    return Comparison(
        sequence=sequence, protocol=protocol, records=len(direct.records),
        identical=difference is None,
        bytes_compared=sum(len(blob) for _, blob in direct.records),
        direct_digest=direct.digest(), protocol_digest=other.digest(), mismatch=difference,
    )


def check_equivalence(open_protocol, seq: Sequence, protocol: str) -> Comparison:
    """`open_protocol(domain)` is a context manager yielding a protocol Session."""
    direct = play(DirectSession(seq.domain), seq)
    with open_protocol(seq.domain) as session:
        via = play(session, seq)
    return compare(direct, via, seq.name, protocol)
