"""Synchronous liquid-handler client using real Modbus TCP register operations."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass

from lab_os.protocol import ActionResult, ToolSpec
from pymodbus.client import ModbusTcpClient

from connectors.core import LOOPBACK, NotExpressible, canonical, normalize, result_from_bytes

from . import registers as r


@dataclass(frozen=True)
class Receipt:
    status: int
    sequence: int
    length: int
    snapshot_length: int
    ok: bool
    step: int
    done: bool
    code: int

    @classmethod
    def decode(cls, words: list[int]) -> Receipt:
        return cls(
            words[0], r.decode("I", words[1:3]), words[3], words[4], bool(words[5]),
            r.decode("I", words[6:8]), bool(words[8]), words[9],
        )


class ModbusSession:
    """The sole mailbox writer; independent clients may monitor its typed state."""

    domain = "liquid_handler"

    def __init__(
        self, port: int, specs: list[ToolSpec], trace: Callable[[str], None] | None = None
    ):
        self.port = port
        self._specs = {spec.name: spec for spec in specs}
        self._trace = trace
        self.last_receipt: Receipt | None = None
        self._client = ModbusTcpClient(LOOPBACK, port=port, timeout=2, retries=0)
        if not self._client.connect():
            self._client.close()
            raise ConnectionError("could not connect to the Modbus TCP endpoint")

    def close(self) -> None:
        self._client.close()

    @staticmethod
    def _checked(response):
        if response.isError():
            raise RuntimeError(f"Modbus transaction failed: {response}")
        return response

    def _holding(self, address: int, count: int) -> list[int]:
        return self._checked(
            self._client.read_holding_registers(address, count=count, slave=r.UNIT)
        ).registers

    def _write(self, address: int, words: list[int]) -> None:
        for offset in range(0, len(words), r.WRITE_PAGE):
            self._checked(self._client.write_registers(
                address + offset, words[offset:offset + r.WRITE_PAGE], slave=r.UNIT
            ))

    def _read_bytes(self, address: int, length: int) -> bytes:
        n = (length + 1) // 2
        words = []
        for offset in range(0, n, r.READ_PAGE):
            words.extend(self._holding(address + offset, min(r.READ_PAGE, n - offset)))
        return r.words_to_bytes(words)[:length]

    def _receipt(self) -> Receipt:
        return Receipt.decode(self._holding(r.STATUS, r.STATUS_WORDS))

    def _dispatch(self, code: int, writes: list[tuple[int, list[int]]]) -> bytes:
        self._checked(self._client.write_coil(r.EXECUTE, False, slave=r.UNIT))
        prior = self._receipt().sequence
        for address, words in writes:
            self._write(address, words)
        self._checked(self._client.write_register(r.COMMAND, code, slave=r.UNIT))
        self._checked(self._client.write_coil(r.EXECUTE, True, slave=r.UNIT))
        deadline = time.monotonic() + 3
        while True:
            receipt = self._receipt()
            if receipt.sequence != prior:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"no Modbus completion for command {code}")
            time.sleep(0.002)
        if receipt.code != code or receipt.status not in (r.DONE, r.ERROR):
            raise RuntimeError("unexpected Modbus completion receipt")
        self.last_receipt = receipt
        data = self._read_bytes(r.RESULT, receipt.length)
        if self._trace is not None:
            fields = [f"HR[{address}]={words}" for address, words in writes]
            fields.extend((f"HR[{r.COMMAND}]={code}", f"COIL[{r.EXECUTE}]=1"))
            staged = "; ".join(fields)
            status = r.STATUS_NAMES[receipt.status]
            self._trace(
                f"WRITE {staged}; READ HR[{r.STATUS}]={status} seq={receipt.sequence}; "
                f"HR[{r.RESULT}] {len(data)} bytes"
            )
        if receipt.status == r.ERROR:
            error = json.loads(data)
            if code in (r.START_SESSION, r.RESET_CHUNK):
                raise ValueError(error)
            raise RuntimeError(error)
        return data

    def reset(
        self, seed: int, difficulty: str = "standard", faults: list[dict] | None = None
    ) -> dict:
        payload = format(seed, "x").encode("ascii") + b"\n"
        if faults is not None:
            payload += canonical(faults)
        difficulty_code = r.enum_to_word(r.DIFFICULTIES, difficulty)
        window = 2 * r.RESET_TEXT_WORDS
        for offset in range(0, len(payload), window):
            chunk = payload[offset:offset + window]
            code = r.START_SESSION if offset + window >= len(payload) else r.RESET_CHUNK
            meta = [len(chunk), difficulty_code, int(offset > 0)]
            data = self._dispatch(code, [(r.RESET, meta), (r.RESET_TEXT, r.bytes_to_words(chunk))])
        return json.loads(data)

    def call(self, name: str, arguments: dict) -> ActionResult:
        spec = self._specs.get(name)
        if spec is None:
            raise NotExpressible(f"unknown tool {name}")
        normalized = normalize(spec, arguments)
        code = r.TOOL_CODES[name]
        words = []
        for arg in r.arguments_for(spec):
            words.extend(arg.pack(normalized[arg.key]))
        writes = [(r.argument_base(code), words)] if words else []
        return result_from_bytes(self._dispatch(code, writes))

    def snapshot(self) -> dict:
        receipt = self._receipt()
        if not receipt.snapshot_length:
            raise RuntimeError("reset the instrument before reading a snapshot")
        data = self._read_bytes(r.SNAPSHOT, receipt.snapshot_length)
        if self._receipt().sequence != receipt.sequence:
            raise RuntimeError("snapshot changed during paged read")
        return json.loads(data)

    def read_live(self) -> dict:
        """Read the last completed snapshot's typed input registers and discrete inputs."""
        prior = self._receipt().sequence
        words = self._checked(self._client.read_input_registers(
            0, count=r.INPUT_WORDS, slave=r.UNIT
        )).registers
        bits = self._checked(self._client.read_discrete_inputs(
            0, count=r.DISCRETE_BITS, slave=r.UNIT
        )).bits
        if self._receipt().sequence != prior:
            raise RuntimeError("snapshot changed during live read")
        return {
            "step": r.decode("I", words[0:2]),
            "budget_remaining": r.decode("d", words[2:6]),
            "tip": {
                "pipette": r.word_to_enum(r.PIPETTES, words[36]),
                "held_uL": r.decode("d", words[6:10]),
            } if bits[0] else None,
            "well_volume_uL": {
                well: r.decode("d", words[10 + 4 * i:14 + 4 * i])
                for i, well in enumerate(r.WELLS)
            },
            "clean_tips": dict(zip(r.PIPETTES, words[34:36], strict=True)),
            "done": bits[1],
            "irreversible_damage": bits[2],
            "readback_pending": bits[3],
        }
