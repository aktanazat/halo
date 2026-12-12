"""Modbus TCP datastore backed by an unchanged simulated liquid handler."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from concurrent.futures import Future
from contextlib import contextmanager

from pymodbus.datastore import ModbusServerContext
from pymodbus.datastore.context import ModbusBaseSlaveContext
from pymodbus.server import ModbusTcpServer
from pymodbus.server.base import ModbusBaseServer

from connectors.core import LOOPBACK, InstrumentHost, canonical, result_bytes

from . import registers as r

logger = logging.getLogger(__name__)


def _live_registers(snapshot: dict) -> tuple[list[int], list[bool]]:
    telemetry = snapshot["telemetry"]
    tip = telemetry["tip"]
    words = [
        *r.encode("I", snapshot["step"]),
        *r.encode("d", snapshot["budget_remaining"]),
        *r.encode("d", tip["held_uL"] if tip else 0.0),
    ]
    for well in r.WELLS:
        words.extend(r.encode("d", telemetry["well_volume_uL"][well]))
    words.extend(telemetry["clean_tips"][pipette] for pipette in r.PIPETTES)
    words.append(r.enum_to_word(r.PIPETTES, tip["pipette"]) if tip else 0)
    bits = [
        tip is not None, snapshot["done"], snapshot["irreversible_damage"],
        bool(snapshot["pending_readback"]),
    ]
    return words, bits


class DeckDatastore(ModbusBaseSlaveContext):
    """Stage mailbox writes and publish each command's receipt and telemetry together."""

    def __init__(self, host: InstrumentHost):
        self.host = host
        self._tools = {
            r.TOOL_CODES[spec.name]: (spec.name, r.arguments_for(spec))
            for spec in host.tool_specs()
        }
        self._writable = [
            (r.COMMAND, 1), (r.RESET, r.RESET_WORDS), (r.RESET_TEXT, r.RESET_TEXT_WORDS),
        ]
        self._writable += [
            (r.argument_base(code), sum(arg.words for arg in args))
            for code, (_, args) in self._tools.items() if args
        ]
        self._holding = [0] * (r.SNAPSHOT + r.SNAPSHOT_WORDS)
        self._readable = [
            (r.COMMAND, r.STATUS_WORDS + 1), *self._writable[1:],
            (r.RESULT, r.RESULT_WORDS), (r.SNAPSHOT, r.SNAPSHOT_WORDS),
        ]
        self._inputs = [0] * r.INPUT_WORDS
        self._discrete = [False] * r.DISCRETE_BITS
        self._execute = False
        self._reset_data = bytearray()
        self._job: asyncio.Task | None = None

    def validate(self, fx, address, count=1):
        match fx:
            case 3:
                spans = self._readable
            case 6 | 16:
                if self._holding[r.STATUS] == r.BUSY:
                    return False
                spans = self._writable
            case 4:
                spans = [(0, r.INPUT_WORDS)]
            case 1 | 5 | 15:
                if fx != 1 and self._holding[r.STATUS] == r.BUSY:
                    return False
                spans = [(r.EXECUTE, 1)]
            case 2:
                spans = [(0, r.DISCRETE_BITS)]
            case _:
                return False
        return count > 0 and any(
            base <= address and address + count <= base + size for base, size in spans
        )

    def getValues(self, fx, address, count=1):
        if fx in (1, 5, 15):
            return [self._execute if index == r.EXECUTE else False
                    for index in range(address, address + count)]
        if fx == 2:
            return [self._discrete[index] if 0 <= index < r.DISCRETE_BITS else False
                    for index in range(address, address + count)]
        source = self._inputs if fx == 4 else self._holding
        return source[address:address + count]

    def setValues(self, fx, address, values):
        if fx in (5, 15):
            on = values[0]
            if on and not self._execute:
                self._holding[r.STATUS] = r.BUSY
                self._job = asyncio.create_task(self._run(self._holding[r.COMMAND]))
            elif not on:
                self._holding[r.STATUS] = r.IDLE
            self._execute = on
        else:
            self._holding[address:address + len(values)] = values

    def _command(self, code: int) -> tuple[bytes, dict | None, tuple[int, int, int]]:
        if code in (r.START_SESSION, r.RESET_CHUNK):
            length, difficulty_code, continuation = self._holding[r.RESET:r.RESET + r.RESET_WORDS]
            if not 0 < length <= 2 * r.RESET_TEXT_WORDS or continuation not in (0, 1):
                raise ValueError("invalid reset transfer header")
            end = r.RESET_TEXT + (length + 1) // 2
            data = r.words_to_bytes(self._holding[r.RESET_TEXT:end])
            if not continuation:
                self._reset_data.clear()
            elif not self._reset_data:
                raise ValueError("no reset transfer to continue")
            self._reset_data.extend(data[:length])
            if code == r.RESET_CHUNK:
                return b"", None, (0, 0, 0)
            seed, separator, faults = self._reset_data.partition(b"\n")
            self._reset_data.clear()
            if not separator:
                raise ValueError("missing reset seed separator")
            difficulty = r.word_to_enum(r.DIFFICULTIES, difficulty_code)
            briefing = self.host.reset(
                int(seed, 16), difficulty, json.loads(faults) if faults else None
            )
            return canonical(briefing), self.host.snapshot(), (0, 0, 0)
        self._reset_data.clear()
        if code not in self._tools:
            raise ValueError(f"unknown command code {code}")
        tool, parameters = self._tools[code]
        address = r.argument_base(code)
        args = {}
        for arg in parameters:
            args[arg.key] = arg.unpack(self._holding[address:address + arg.words])
            address += arg.words
        result = self.host.call(tool, args)
        flags = (int(result.ok), result.step, int(result.done))
        return result_bytes(result), self.host.snapshot(), flags

    async def _run(self, code: int) -> None:
        snapshot_length = self._holding[r.STATUS + 4]
        ok, step, done = 0, 0, 0
        try:
            result, snapshot, (ok, step, done) = await asyncio.to_thread(self._command, code)
            if snapshot is not None:
                state = canonical(snapshot)
                if len(state) > 2 * r.SNAPSHOT_WORDS or len(result) > 2 * r.RESULT_WORDS:
                    raise ValueError("simulator reply exceeds its register block")
                inputs, discrete = _live_registers(snapshot)
                self._store(r.SNAPSHOT, state, snapshot_length)
                self._inputs, self._discrete = inputs, discrete
                snapshot_length = len(state)
            status = r.DONE
        except (ValueError, RuntimeError, TypeError) as exc:
            status, result = r.ERROR, canonical(str(exc))
        except Exception:
            logger.exception("Liquid-handler command failed")
            status, result = r.ERROR, canonical("liquid-handler command failed")
        if len(result) > 2 * r.RESULT_WORDS:
            result = canonical("liquid-handler error exceeds its register block")
        self._store(r.RESULT, result, self._holding[r.STATUS + 3])
        seq = r.decode("I", self._holding[r.STATUS + 1:r.STATUS + 3])
        self._holding[r.STATUS:r.STATUS + r.STATUS_WORDS] = [
            status, *r.encode("I", (seq + 1) % (2**32)), len(result), snapshot_length,
            ok, *r.encode("I", step), done, code,
        ]

    def _store(self, address: int, data: bytes, old_length: int) -> None:
        words = r.bytes_to_words(data)
        span = max(len(words), (old_length + 1) // 2)
        self._holding[address:address + span] = words + [0] * (span - len(words))

    async def wait(self) -> None:
        if self._job is not None:
            await self._job


@contextmanager
def serve(host: InstrumentHost):
    """Serve one unit on a kernel-assigned loopback port; yield the port after binding."""
    ready, shutdown = Future(), Future()

    async def run():
        store = DeckDatastore(host)
        server = ModbusTcpServer(
            ModbusServerContext(slaves={r.UNIT: store}, single=False), address=(LOOPBACK, 0)
        )
        try:
            if not await server.listen():
                raise OSError("could not bind the Modbus TCP endpoint")
            ready.set_result(server.transport.sockets[0].getsockname()[1])
            await asyncio.wrap_future(shutdown)
        finally:
            await server.shutdown()
            await store.wait()
            if ModbusBaseServer.active_server is server:
                ModbusBaseServer.active_server = None

    def run_thread():
        try:
            asyncio.run(run())
        except Exception as exc:
            if ready.done():
                logger.exception("Modbus TCP server failed")
            else:
                ready.set_exception(exc)

    thread = threading.Thread(target=run_thread, name="modbus-lh-server", daemon=True)
    thread.start()
    try:
        yield ready.result(timeout=5)
    finally:
        shutdown.set_result(None)
        thread.join(timeout=5)
        if thread.is_alive():
            raise TimeoutError("Modbus TCP server did not stop")
