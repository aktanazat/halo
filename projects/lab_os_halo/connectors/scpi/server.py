"""A loopback SCPI-over-TCP endpoint for one simulated instrument.

The server speaks IEEE 488.2 over a raw socket (newline terminated messages, `;` separated
units, definite-length binary blocks for bulk replies) and keeps the standard status model:
`*ESR?`, `*ESE`, `*STB?` and a `:SYSTem:ERRor?` queue with standard codes. Every action runs
through `InstrumentHost`; nothing here decides what the simulated instrument does.

Deviations from a full SCPI parser, kept deliberately small: every unit is resolved from the
root (headers after `;` are not relative), a query that fails produces no reply and a queue
entry, and `*RST` resets the interface settings only, never the episode.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import itertools
import json
import re
import socket
import socketserver
import struct
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

from lab_os.protocol import ActionResult

from ..core import LOOPBACK, InstrumentHost, canonical, result_bytes
from .dialects import (
    DIALECTS,
    ERROR,
    ERROR_COUNT,
    NULL_TOKEN,
    REFUSED,
    SESSION_BRIEFING,
    SESSION_DIFFICULTY,
    SESSION_FAULTS,
    SESSION_INITIATE,
    SESSION_SEED,
    SNAPSHOT,
    STANDARD_ERRORS,
    TOOL_LIST,
    Dialect,
    ScpiError,
    ToolCommand,
)

QUEUE_DEPTH = 20
RECV_CHUNK = 1 << 16
_NODE = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_INTEGER = re.compile(r"[+-]?\d+\Z")
_DECIMAL = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\Z")
_QUOTED = re.compile(r'''(?:"(?:[^"]|"")*"|'(?:[^']|'')*')\Z''')
_ESR_CLASS = {1: 32, 2: 16, 3: 8, 4: 4}
_ESR_OPC, _STB_EAV, _STB_ESB = 1, 4, 32

Token = tuple[str, Any]
Handler = Callable[[list[Token]], bytes | None]


def _forms(header: str) -> list[tuple[str, ...]]:
    """Every accepted spelling of a header: each mnemonic in long or short form."""
    options = []
    for node in header.lstrip(":").split(":"):
        short = "".join(c for c in node if not c.islower()).upper()
        options.append(sorted({node.upper(), short}))
    return list(itertools.product(*options))


def _split(message: str, separator: str) -> list[str]:
    parts, quote, start = [], "", 0
    for index, char in enumerate(message):
        if quote:
            quote = "" if char == quote else quote
        elif char in "\"'":
            quote = char
        elif char == separator:
            parts.append(message[start:index])
            start = index + 1
    parts.append(message[start:])
    return parts


def _tokenize(text: str) -> list[Token]:
    """Split program data into ('str'|'int'|'float'|'chars', value) tokens."""
    tokens = []
    for item in _split(text, ",") if text else ():
        piece = item.strip()
        if _QUOTED.fullmatch(piece):
            tokens.append(("str", piece[1:-1].replace(piece[0] * 2, piece[0])))
        elif piece.upper().startswith("HEX_") and _NODE.fullmatch(piece):
            try:
                tokens.append(("str", bytes.fromhex(piece[4:]).decode("utf-8", "surrogatepass")))
            except ValueError as exc:
                raise ScpiError(-104, "invalid HEX_ string") from exc
        elif _INTEGER.match(piece):
            try:
                tokens.append(("int", int(piece)))
            except ValueError as exc:
                raise ScpiError(-104, "integer too long") from exc
        elif _DECIMAL.match(piece):
            tokens.append(("float", float(piece)))
        elif _NODE.fullmatch(piece):
            tokens.append(("chars", piece))
        else:
            raise ScpiError(-102, f"cannot parse {piece[:24]!r}")
    return tokens


def _coerce(schema: dict[str, Any], token: Token, name: str) -> Any:
    """Turn one program-data token into the JSON value the tool schema expects."""
    kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    kind, value = token
    if kind == "chars":
        word = value.upper()
        if word == NULL_TOKEN and "null" in kinds:
            return None
        if "boolean" in kinds and word in ("ON", "OFF"):
            return word == "ON"
        if "string" in kinds:
            return next((item for item in schema.get("enum", ()) if item.upper() == word), value)
    elif kind == "str":
        if "string" in kinds:
            return value
    elif "boolean" in kinds and kind == "int" and value in (0, 1):
        return bool(value)
    elif "number" in kinds or ("integer" in kinds and kind == "int"):
        return value
    raise ScpiError(-104, name)


def _text(value: Any) -> str:
    """Response data for a telemetry or result value."""
    if value is None:
        return NULL_TOKEN
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, str):
        return '"' + value.replace('"', '""') + '"'
    return repr(value) if isinstance(value, float) else str(value)


def _block(payload: bytes) -> bytes:
    digits = str(len(payload))
    return b"#" + str(len(digits)).encode() + digits.encode() + payload


def _expect(args: list[Token], count: int) -> None:
    if len(args) < count:
        raise ScpiError(-109, f"expected {count} parameter(s)")
    if len(args) > count:
        raise ScpiError(-108, f"expected {count} parameter(s)")


def _name(token: Token) -> str:
    if token[0] not in ("str", "chars"):
        raise ScpiError(-104, "expected a name")
    return token[1]


class Interpreter:
    """Command table, status model and staged state for one instrument."""

    def __init__(self, host: InstrumentHost, dialect: Dialect):
        self._host = host
        self._dialect = dialect
        self._specs = {spec.name: spec for spec in host.tool_specs()}
        self._lock = threading.Lock()
        self._errors: deque[tuple[int, str]] = deque()
        self._esr = self._ese = 0
        self._staged: dict[tuple[str, str], Any] = {}
        self._started = False
        self._briefing = b""
        self._last: ActionResult | None = None
        self._table: dict[tuple[tuple[str, ...], bool], Handler] = {}
        self._common: dict[str, Handler] = {}
        self._build()

    def handle(self, message: bytes) -> bytes | None:
        """Run one program message and return the response message, if any."""
        with self._lock:
            try:
                text = message.decode("ascii")
            except UnicodeDecodeError:
                self._push(ScpiError(-102, "non-ASCII input"))
                return None
            replies = []
            for unit in _split(text, ";"):
                try:
                    reply = self._dispatch(unit.strip())
                except ScpiError as exc:
                    self._push(exc)
                    continue
                if reply is not None:
                    replies.append(reply)
            return b";".join(replies) if replies else None

    def _push(self, error: ScpiError) -> None:
        if len(self._errors) >= QUEUE_DEPTH:
            self._errors[-1] = (-350, STANDARD_ERRORS[-350])
        else:
            self._errors.append((error.code, str(error)))
        self._esr |= _ESR_CLASS.get(abs(error.code) // 100, 0)

    def _dispatch(self, unit: str) -> bytes | None:
        if not unit:
            return None
        parts = unit.split(None, 1)
        header, rest = parts[0], parts[1] if len(parts) > 1 else ""
        query = header.endswith("?")
        header = header[:-1] if query else header
        args = _tokenize(rest)
        if header.startswith("*"):
            handler = self._common.get(header.upper() + ("?" if query else ""))
        else:
            nodes = tuple(header.lstrip(":").upper().split(":"))
            if not all(_NODE.match(node) for node in nodes):
                raise ScpiError(-102, header[:32])
            handler = self._table.get((nodes, query))
        if handler is None:
            raise ScpiError(-113, header[:32])
        if header.startswith("*") and (query or header.upper() != "*ESE"):
            _expect(args, 0)
        return handler(args)

    def _add(self, header: str, query: bool, handler: Handler) -> None:
        for form in _forms(header):
            if (form, query) in self._table:
                raise RuntimeError(f"duplicate header {header}")
            self._table[(form, query)] = handler

    def _build(self) -> None:
        self._build_common()
        self._build_system()
        for command in self._dialect.tools:
            self._build_tool(command)
        for reading in self._dialect.readings:
            channels = dict(reading.channels)
            self._add(
                reading.header,
                True,
                lambda args, channels=channels: self._read_state(channels, args),
            )
        self._build_fetch()
        missing = self._specs.keys() - {c.tool for c in self._dialect.tools}
        if missing:
            raise RuntimeError(f"dialect lacks tools: {sorted(missing)}")

    def _build_common(self) -> None:
        def status_byte(_: list[Token]) -> bytes:
            summary = _STB_ESB if self._esr & self._ese else 0
            return str((_STB_EAV if self._errors else 0) | summary).encode()

        def read_esr(_: list[Token]) -> bytes:
            value, self._esr = self._esr, 0
            return str(value).encode()

        def clear(_: list[Token]) -> None:
            self._errors.clear()
            self._esr = 0

        def reset(_: list[Token]) -> None:
            self._staged.clear()
            self._last = None

        def set_ese(args: list[Token]) -> None:
            _expect(args, 1)
            if args[0][0] != "int" or not 0 <= args[0][1] <= 255:
                raise ScpiError(-224, "*ESE")
            self._ese = args[0][1]

        def operation_complete(_: list[Token]) -> None:
            self._esr |= _ESR_OPC

        self._common = {
            "*IDN?": lambda _: self._dialect.idn.encode(),
            "*RST": reset,
            "*CLS": clear,
            "*OPC": operation_complete,
            "*OPC?": lambda _: b"1",
            "*WAI": lambda _: None,
            "*TST?": lambda _: b"0",
            "*ESR?": read_esr,
            "*ESE": set_ese,
            "*ESE?": lambda _: str(self._ese).encode(),
            "*STB?": status_byte,
        }

    def _build_system(self) -> None:
        def next_error(_: list[Token]) -> bytes:
            code, message = self._errors.popleft() if self._errors else (0, STANDARD_ERRORS[0])
            clean = "".join(char if " " <= char <= "~" else "?" for char in message)
            return f"{code},{_text(clean)}".encode("ascii")

        def stage(key: str, convert: Callable[[Token], Any]) -> Handler:
            def handler(args: list[Token]) -> None:
                _expect(args, 1)
                self._staged[("session", key)] = convert(args[0])

            return handler

        def seed(token: Token) -> int:
            if token[0] != "int":
                raise ScpiError(-104, "seed")
            return token[1]

        def faults(token: Token) -> Any:
            if token[0] == "chars" and token[1].upper() == NULL_TOKEN:
                return None
            try:
                return json.loads(_name(token))
            except ValueError as exc:
                raise ScpiError(-224, "faults are not JSON") from exc

        def initiate(args: list[Token]) -> None:
            _expect(args, 0)
            try:
                seed_value = self._staged[("session", "seed")]
            except KeyError:
                raise ScpiError(-109, "seed") from None
            difficulty = self._staged.get(("session", "difficulty"), "standard")
            fault_list = self._staged.get(("session", "faults"))
            try:
                briefing = self._host.reset(seed_value, difficulty, fault_list)
            except (ValueError, TypeError) as exc:
                raise ScpiError(-221, f"reset rejected: {exc}"[:200]) from exc
            self._staged.clear()
            self._briefing = canonical(briefing)
            self._started = True
            self._last = None

        def briefing(_: list[Token]) -> bytes:
            self._require_session()
            return _block(self._briefing)

        def snapshot(_: list[Token]) -> bytes:
            self._require_session()
            return _block(canonical(self._host.snapshot()))

        def tools(_: list[Token]) -> bytes:
            return _block(canonical([s.model_dump(mode="json") for s in self._specs.values()]))

        self._add(ERROR, True, next_error)
        self._add(f"{ERROR}:NEXT", True, next_error)
        self._add(ERROR_COUNT, True, lambda _: str(len(self._errors)).encode())
        self._add(SESSION_SEED, False, stage("seed", seed))
        self._add(SESSION_DIFFICULTY, False, stage("difficulty", _name))
        self._add(SESSION_FAULTS, False, stage("faults", faults))
        self._add(SESSION_INITIATE, False, initiate)
        self._add(SESSION_BRIEFING, True, briefing)
        self._add(SNAPSHOT, True, snapshot)
        self._add(TOOL_LIST, True, tools)

    def _require_session(self) -> None:
        if not self._started:
            raise ScpiError(-200, "no session; stage a seed and send SYST:SESS:INIT")

    def _build_tool(self, command: ToolCommand) -> None:
        properties = self._specs[command.tool].parameters.get("properties", {})
        if {stage.arg for stage in command.params} != properties.keys():
            raise RuntimeError(f"dialect parameters differ from schema for {command.tool}")

        def convert(arg: str, token: Token) -> Any:
            return _coerce(properties[arg], token, arg)

        def trigger(args: list[Token]) -> None:
            self._last = None
            if args:
                _expect(args, len(command.params))
                values = {
                    stage.arg: convert(stage.arg, token)
                    for stage, token in zip(command.params, args, strict=True)
                }
            else:
                values = {}
                for stage in command.params:
                    key = (command.tool, stage.arg)
                    if key not in self._staged:
                        raise ScpiError(-109, stage.arg)
                    values[stage.arg] = self._staged[key]
            for stage in command.params:
                self._staged.pop((command.tool, stage.arg), None)
            self._run(command.tool, values)

        self._add(command.trigger, False, trigger)
        if command.inline:
            return
        for stage in command.params:

            def stage_value(args: list[Token], arg: str = stage.arg) -> None:
                _expect(args, 1)
                self._staged[(command.tool, arg)] = convert(arg, args[0])

            self._add(stage.header, False, stage_value)

    def _run(self, tool: str, values: dict[str, Any]) -> None:
        self._require_session()
        try:
            result = self._host.call(tool, values)
        except Exception as exc:
            raise ScpiError(-200, f"{tool}: {exc}"[:200]) from exc
        self._last = result
        if not result.ok:
            self._push(ScpiError(REFUSED, (result.error or "refused")[:200]))

    def _read_state(self, channels: dict[str, str], args: list[Token]) -> bytes:
        self._require_session()
        if channels.keys() == {""}:
            _expect(args, 0)
            key = channels[""]
        else:
            _expect(args, 1)
            try:
                key = channels[_name(args[0]).upper()]
            except KeyError:
                raise ScpiError(-224, "channel") from None
        return _text(self._host.snapshot()["telemetry"][key]).encode("ascii")

    def _build_fetch(self) -> None:
        fetch = self._dialect.fetch

        def last() -> ActionResult:
            if self._last is None:
                raise ScpiError(-230, "no result since the last trigger")
            return self._last

        def measurement(args: list[Token]) -> Any:
            _expect(args, 1)
            try:
                return last().measurement[_name(args[0])]
            except KeyError:
                raise ScpiError(-224, "no such measurement") from None

        def scalar(args: list[Token]) -> bytes:
            value = measurement(args)
            if isinstance(value, (list, dict)):
                raise ScpiError(-224, "not a scalar")
            return _text(value).encode("ascii")

        def series(args: list[Token]) -> bytes:
            value = measurement(args)
            if not isinstance(value, list) or not all(
                isinstance(x, (int, float)) and not isinstance(x, bool) for x in value
            ):
                raise ScpiError(-224, "not a numeric series")
            return _block(struct.pack(f">{len(value)}d", *value))

        def field(read: Callable[[ActionResult], Any]) -> Handler:
            def handler(args: list[Token]) -> bytes:
                _expect(args, 0)
                return _text(read(last())).encode("ascii")

            return handler

        def whole(args: list[Token]) -> bytes:
            _expect(args, 0)
            return _block(result_bytes(last()))

        self._add(fetch.result, True, whole)
        self._add(fetch.ok, True, field(lambda r: r.ok))
        self._add(fetch.step, True, field(lambda r: r.step))
        self._add(fetch.done, True, field(lambda r: r.done))
        self._add(fetch.budget, True, field(lambda r: r.budget_remaining))
        self._add(fetch.scalar, True, scalar)
        self._add(fetch.series, True, series)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        server: _Server = self.server  # type: ignore[assignment]
        sock = self.request
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(0.2)
        buffer = bytearray()
        while not server.stopping.is_set():
            try:
                data = sock.recv(RECV_CHUNK)
            except TimeoutError:
                continue
            except OSError:
                return
            if not data:
                return
            buffer += data
            while (end := buffer.find(b"\n")) >= 0:
                line = bytes(buffer[:end]).rstrip(b"\r")
                del buffer[: end + 1]
                reply = server.interpreter.handle(line)
                if reply is not None:
                    try:
                        sock.sendall(reply + b"\n")
                    except OSError:
                        return


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = False
    block_on_close = True

    def __init__(self, interpreter: Interpreter):
        self.interpreter = interpreter
        self.stopping = threading.Event()
        super().__init__((LOOPBACK, 0), _Handler)


class ScpiServer:
    """Owns one simulator, one interpreter and one loopback listener on an ephemeral port."""

    def __init__(self, domain: str):
        try:
            self.dialect = DIALECTS[domain]
        except KeyError:
            raise ValueError(f"no SCPI dialect for domain {domain!r}") from None
        self.host = InstrumentHost(domain)
        self._server: _Server | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        assert self._server is not None
        return self._server.server_address[1]

    @property
    def resource_name(self) -> str:
        return f"TCPIP0::{LOOPBACK}::{self.port}::SOCKET"

    def start(self) -> None:
        self._server = _Server(Interpreter(self.host, self.dialect))
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.stopping.set()
        self._server.shutdown()
        self._server.server_close()
        assert self._thread is not None
        self._thread.join()
        self._server = self._thread = None

    def __enter__(self) -> ScpiServer:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
