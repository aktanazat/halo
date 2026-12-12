"""SECS/GEM host client (secsgem) that drives the FIB-SEM equipment endpoint."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any

from connectors.core import LOOPBACK, InstrumentHost, NotExpressible, normalize, result_from_bytes
from connectors.secs_fib import server

TIMEOUT_S = 10.0
ACK_FINISH_LATER = 4  # HCACK "acknowledge, will finish later"


class SecsSession:
    """Session over HSMS: S2F41 remote commands, S6F11 completion events, S1F3 status reads."""

    domain = server.DOMAIN

    def __init__(self, port: int):
        import secsgem.common
        import secsgem.gem
        import secsgem.hsms
        from secsgem.gem.communication_state_machine import CommunicationState
        from secsgem.hsms.connection_state_machine import ConnectionState

        settings = secsgem.hsms.HsmsSettings(
            address=LOOPBACK, port=port,
            connect_mode=secsgem.hsms.HsmsConnectMode.ACTIVE,
            device_type=secsgem.common.DeviceType.HOST,
            t3=TIMEOUT_S, t5=0.5, t6=TIMEOUT_S, t7=TIMEOUT_S,
        )
        self._v = secsgem.secs.variables
        self._specs = {spec.name: spec for spec in InstrumentHost(self.domain).tool_specs()}
        self._host = secsgem.gem.GemHostHandler(settings)
        self._host.register_stream_function(1, 14, server.handle_establish_ack)
        self._done = threading.Event()
        self._event: dict[Any, Any] = {}
        self._host.events.collection_event_received += self._on_event
        self._host.enable()
        try:
            deadline = time.monotonic() + TIMEOUT_S
            while (
                self._host.protocol.connection_state.current != ConnectionState.CONNECTED_SELECTED
                or self._host.communication_state.current != CommunicationState.COMMUNICATING
            ):
                if time.monotonic() > deadline:
                    raise TimeoutError("HSMS selection did not complete")
                time.sleep(0.01)
            self._host.subscribe_collection_event(
                server.CEID_DONE, [server.DVID_PAYLOAD, server.DVID_CALLS]
            )
            self._telemetry_ids = {
                entry["SVNAME"]: entry["SVID"] for entry in self._read(11, [])
                if isinstance(entry["SVID"], int) and entry["SVID"] >= server.SVID_TELEMETRY
            }
        except BaseException:
            self.close()
            raise

    def _on_event(self, data: dict[str, Any]) -> None:
        self._event = {item["dvid"]: item["value"] for item in data["values"]}
        self._done.set()

    def _command(self, name: str, params: OrderedDict) -> bytes:
        self._done.clear()
        ack = self._host.send_remote_command(name, params).HCACK.get()
        if ack != ACK_FINISH_LATER:
            raise RuntimeError(f"remote command {name} refused with HCACK {ack}")
        if not self._done.wait(TIMEOUT_S):
            raise TimeoutError(f"no completion event for {name}")
        payload = self._event[server.DVID_PAYLOAD].encode("ascii")
        if payload.startswith(server.COMMAND_ERROR_PREFIX):
            detail = json.loads(payload[len(server.COMMAND_ERROR_PREFIX):])
            raise RuntimeError(f"remote command {name} failed: {detail}")
        return payload

    def _encode(self, value: Any):
        v = self._v
        if value is None:
            return v.Binary(server.NULL_MARKER)
        if isinstance(value, bool):
            return v.Boolean(value)
        if isinstance(value, int):
            return v.I8(value)
        if isinstance(value, float):
            return v.String(repr(value))  # CPVAL cannot carry floats in secsgem; text is lossless
        return v.String(value)

    def reset(self, seed, difficulty="standard", faults=None):
        params = OrderedDict(
            SEED=self._encode(seed), DIFFICULTY=self._encode(difficulty),
            FAULTS=self._encode(json.dumps(faults, sort_keys=True)),
        )
        return json.loads(self._command(server.START_SESSION, params))

    def call(self, name, arguments):
        spec = self._specs.get(name)
        if spec is None:
            raise NotExpressible(f"unknown SECS/GEM tool {name!r}")
        values = normalize(spec, arguments)
        params = OrderedDict((key, self._encode(value)) for key, value in values.items())
        return result_from_bytes(self._command(name, params))

    def _read(self, function: int, svids: list[int]) -> list[Any]:
        reply = self._host.send_and_waitfor_response(self._host.stream_function(1, function)(svids))
        if reply is None:
            raise TimeoutError(f"no reply to S1F{function}")
        return self._host.settings.streams_functions.decode(reply).get()

    def snapshot(self):
        return json.loads(self._read(3, [server.SVID_SNAPSHOT])[0])

    def telemetry(self) -> dict[str, Any]:
        """Typed status variables read with S1F3, keyed by telemetry name."""
        values = self._read(3, list(self._telemetry_ids.values()))
        return dict(zip(self._telemetry_ids, values, strict=True))

    def close(self) -> None:
        self._host.disable()
