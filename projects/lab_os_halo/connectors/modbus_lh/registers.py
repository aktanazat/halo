"""Zero-based Modbus TCP addresses and the liquid-handler wire codecs."""

from __future__ import annotations

import struct
from dataclasses import dataclass

UNIT = 1
COMMAND = 0
STATUS = 1
STATUS_WORDS = 10
EXECUTE = 0
IDLE, BUSY, DONE, ERROR = range(4)
STATUS_NAMES = ("idle", "busy", "done", "error")
START_SESSION = 1
RESET_CHUNK = 2
TOOL_CODES = {
    "lh_read_deck": 16,
    "lh_pick_up_tip": 17,
    "lh_drop_tip": 18,
    "lh_aspirate": 19,
    "lh_dispense": 20,
    "lh_mix": 21,
    "lh_inspect_output": 22,
    "lh_service": 23,
    "emergency_stop": 24,
}
RESET = 16
RESET_WORDS = 3
RESET_TEXT = 32
RESET_TEXT_WORDS = 2048
DIFFICULTIES = ("easy", "standard", "adversarial")
PIPETTES = ("p20", "p300")
WELLS = ("A1", "A2", "A3", "B1", "B2", "B3")
ARG_START = 0x0A00
ARG_STRIDE = 16
RESULT = 0x1000
RESULT_WORDS = 0x4000
SNAPSHOT = 0x5000
SNAPSHOT_WORDS = 0x1000
INPUT_WORDS = 37
DISCRETE_BITS = 4
READ_PAGE = 125
WRITE_PAGE = 123


def encode(fmt: str, value) -> list[int]:
    return bytes_to_words(struct.pack(f">{fmt}", value))


def decode(fmt: str, words: list[int]):
    return struct.unpack(f">{fmt}", words_to_bytes(words))[0]


def bytes_to_words(data: bytes) -> list[int]:
    if len(data) % 2:
        data += b"\x00"
    return list(struct.unpack(f">{len(data) // 2}H", data))


def words_to_bytes(words: list[int]) -> bytes:
    return struct.pack(f">{len(words)}H", *words)


def enum_to_word(choices, value: str) -> int:
    return choices.index(value) + 1 if value in choices else 0


def word_to_enum(choices, word: int) -> str:
    return choices[word - 1] if 1 <= word <= len(choices) else ""


@dataclass(frozen=True)
class Argument:
    key: str
    kind: str
    choices: tuple[str, ...] = ()

    @classmethod
    def from_schema(cls, key: str, schema: dict) -> Argument:
        return cls(key, schema["type"], tuple(schema.get("enum", ())))

    @property
    def words(self) -> int:
        return {"string": 1, "number": 5, "integer": 4}[self.kind]

    def pack(self, value) -> list[int]:
        if self.kind == "string":
            return [enum_to_word(self.choices, value)]
        if self.kind == "number" and isinstance(value, float):
            return [0, *encode("d", value)]
        # Any integer beyond Int64 also exceeds the simulator's advertised range.
        packed = encode("q", max(-(2**63), min(value, 2**63 - 1)))
        return [1, *packed] if self.kind == "number" else packed

    def unpack(self, words: list[int]):
        if self.kind == "string":
            return word_to_enum(self.choices, words[0])
        if self.kind == "integer":
            return decode("q", words)
        match words[0]:
            case 0:
                return decode("d", words[1:])
            case 1:
                return decode("q", words[1:])
            case kind:
                raise ValueError(f"unsupported numeric encoding {kind}")


def argument_base(code: int) -> int:
    return ARG_START + (code - min(TOOL_CODES.values())) * ARG_STRIDE


def arguments_for(spec) -> tuple[Argument, ...]:
    return tuple(
        Argument.from_schema(key, schema)
        for key, schema in spec.parameters.get("properties", {}).items()
    )
