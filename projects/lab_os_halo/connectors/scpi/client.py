"""PyVISA socket client and Lab OS session adapter."""

from __future__ import annotations

import json
import struct
from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING, Any

from lab_os.protocol import ActionResult, ToolSpec

from ..core import NotExpressible, canonical, normalize, result_from_bytes
from .dialects import (
    ERROR,
    NULL_TOKEN,
    REFUSED,
    SESSION_BRIEFING,
    SESSION_DIFFICULTY,
    SESSION_FAULTS,
    SESSION_INITIATE,
    SESSION_SEED,
    SNAPSHOT,
    TOOL_LIST,
    Dialect,
    short_form,
)
from .server import QUEUE_DEPTH, ScpiServer

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pyvisa import ResourceManager
    from pyvisa.resources import MessageBasedResource


_manager_lock = Lock()
_manager_users = 0


@contextmanager
def _visa_manager() -> Iterator[ResourceManager]:
    import pyvisa  # noqa: PLC0415 - optional client dependency

    # PyVISA shares one manager for a backend. Close it only when all our sessions have exited.
    global _manager_users
    with _manager_lock:
        manager = pyvisa.ResourceManager("@py")
        _manager_users += 1
    try:
        yield manager
    finally:
        with _manager_lock:
            _manager_users -= 1
            if not _manager_users:
                manager.close()


def _string(value: str) -> str:
    if any(not " " <= char <= "~" for char in value):
        return "HEX_" + value.encode("utf-8", "surrogatepass").hex()
    return '"' + value.replace('"', '""') + '"'


def _parameter(value: Any, schema: dict) -> str:
    if value is None:
        return NULL_TOKEN
    if isinstance(value, bool):
        return "ON" if value else "OFF"
    if isinstance(value, str):
        return value.upper() if value in schema.get("enum", ()) else _string(value)
    return repr(value)


class ScpiReplyError(RuntimeError):
    """The SCPI endpoint did not return a usable reply."""


class ScpiClient:
    """Text queries and IEEE definite-length blocks on a PyVISA message resource."""

    def __init__(
        self,
        resource: MessageBasedResource,
        timeout_ms: int = 1500,
        trace: Callable[[str], None] | None = None,
    ):
        self.resource = resource
        self.resource.timeout = timeout_ms
        self.resource.chunk_size = 1 << 20
        self.resource.write_termination = "\n"
        self.resource.read_termination = "\n"
        self._trace = trace

    def write(self, command: str) -> None:
        self._write_units(command)

    def _write_units(self, *commands: str) -> None:
        if self._trace is not None:
            for command in commands:
                self._trace(f">> {command}")
        self.resource.write(";".join(commands))

    def query(self, command: str) -> str:
        self.write(command)
        reply = self.resource.read()
        if self._trace is not None:
            self._trace(f"<< {reply}")
        return reply

    def query_block(self, command: str) -> bytes:
        self.write(command)
        marker = self.resource.read_bytes(2)
        if len(marker) != 2 or marker[:1] != b"#" or not 49 <= marker[1] <= 57:
            raise ScpiReplyError(f"{command}: expected a definite-length IEEE block")
        digits = self.resource.read_bytes(marker[1] - 48)
        if not digits.isdigit():
            raise ScpiReplyError(f"{command}: invalid IEEE block length")
        length = int(digits)
        payload = self.resource.read_bytes(length) if length else b""
        if self.resource.read_bytes(1) != b"\n":
            raise ScpiReplyError(f"{command}: missing block terminator")
        if self._trace is not None:
            self._trace(f"<< IEEE block ({length} bytes)")
        return payload

    def identify(self) -> str:
        return self.query("*IDN?")

    def read_error(self) -> tuple[int, str]:
        code, _, message = self.query(f"{short_form(ERROR)}?").partition(",")
        if len(message) < 2 or message[0] != '"' or message[-1] != '"':
            raise ScpiReplyError("invalid SCPI error queue reply")
        return int(code), message[1:-1].replace('""', '"')

    def _action_errors(self) -> list[tuple[int, str]]:
        if not int(self.query("*ESR?")) & 60:
            return []
        errors = []
        for _ in range(QUEUE_DEPTH + 1):
            code, message = self.read_error()
            if code == 0:
                return errors
            errors.append((code, message))
        raise ScpiReplyError("SCPI error queue did not drain")


class ScpiSession(ScpiClient):
    """A Session that sends typed SCPI program data, then fetches the full action result."""

    def __init__(self, resource: MessageBasedResource, dialect: Dialect, **options: Any):
        super().__init__(resource, **options)
        self.domain = dialect.domain
        self._dialect = dialect
        self._commands = {command.tool: command for command in dialect.tools}
        self._specs = {
            spec["name"]: ToolSpec.model_validate(spec)
            for spec in json.loads(self.query_block(short_form(TOOL_LIST) + "?"))
        }

    def reset(
        self, seed: int, difficulty: str = "standard", faults: list[dict] | None = None
    ) -> dict:
        fault_text = NULL_TOKEN if faults is None else _string(canonical(faults).decode("ascii"))
        self._write_units(
            f"{short_form(SESSION_SEED)} {seed}",
            f"{short_form(SESSION_DIFFICULTY)} {_string(difficulty)}",
            f"{short_form(SESSION_FAULTS)} {fault_text}",
            short_form(SESSION_INITIATE),
        )
        if errors := self._action_errors():
            raise ScpiReplyError(f"session reset failed: {errors}")
        return json.loads(self.query_block(short_form(SESSION_BRIEFING) + "?"))

    def call(self, tool: str, arguments: dict[str, Any]) -> ActionResult:
        try:
            command, spec = self._commands[tool], self._specs[tool]
        except KeyError:
            raise NotExpressible(f"unknown SCPI tool {tool!r}") from None
        values = normalize(spec, arguments)
        properties = spec.parameters.get("properties", {})
        tokens = [_parameter(values[p.arg], properties[p.arg]) for p in command.params]
        trigger = short_form(command.trigger)
        if command.inline:
            self.write(f"{trigger} {','.join(tokens)}")
        else:
            stages = [
                f"{short_form(param.header)} {token}"
                for param, token in zip(command.params, tokens, strict=True)
            ]
            self._write_units(*stages, trigger)
        errors = self._action_errors()
        if any(code != REFUSED for code, _ in errors):
            raise ScpiReplyError(f"{tool}: {errors}")
        result = result_from_bytes(self.query_block(short_form(self._dialect.fetch.result) + "?"))
        if len(errors) != int(not result.ok):
            raise ScpiReplyError(f"{tool}: error queue does not match action result")
        return result

    def snapshot(self) -> dict:
        return json.loads(self.query_block(short_form(SNAPSHOT) + "?"))

    def fetch_series(self, key: str) -> tuple[float, ...]:
        header = short_form(self._dialect.fetch.series)
        payload = self.query_block(f"{header}? {_string(key)}")
        return struct.unpack(f">{len(payload) // 8}d", payload)


@contextmanager
def open_session(
    domain: str,
    *,
    timeout_ms: int = 1500,
    trace: Callable[[str], None] | None = None,
) -> Iterator[ScpiSession]:
    """Start one simulated SCPI listener and connect to it with PyVISA-py."""
    with (
        ScpiServer(domain) as server,
        _visa_manager() as manager,
        manager.open_resource(server.resource_name) as resource,
    ):
        yield ScpiSession(resource, server.dialect, timeout_ms=timeout_ms, trace=trace)
