"""SECS/GEM equipment endpoint for the FIB-SEM simulator, built on secsgem's GEM handler.

The equipment runs in its own process (secsgem's passive listener is not safe to stop in a
process that keeps running). Each Lab OS tool is a GEM remote command (S2F41). The command is
acknowledged "will finish later" (HCACK 4), the simulator runs, and a collection event (S6F11)
carries the result. Live telemetry is exposed as status variables (S1F3).

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import socket
from multiprocessing.connection import Connection

from connectors.core import LOOPBACK, InstrumentHost, canonical, result_bytes

DOMAIN = "fib_sem"
PROBE_SEED = 6520600
START_SESSION = "START_SESSION"
CEID_DONE = 5001
DVID_PAYLOAD = 4001
DVID_CALLS = 4002
SVID_SNAPSHOT = 2001
SVID_TELEMETRY = 2100
NULL_MARKER = b""


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind((LOOPBACK, 0))
        return probe.getsockname()[1]


def telemetry_layout() -> list[tuple[str, type]]:
    """Status-variable names and SECS types, read once from a throwaway episode."""
    import secsgem.secs.variables as v

    probe = InstrumentHost(DOMAIN)
    probe.reset(PROBE_SEED)
    layout = []
    for key, value in probe.snapshot()["telemetry"].items():
        if isinstance(value, bool):
            layout.append((key, v.Boolean))
        elif isinstance(value, (int, float)):
            layout.append((key, v.F8))
        elif isinstance(value, str):
            layout.append((key, v.String))
    return layout


def handle_establish_ack(handler, message) -> None:
    """Consume the terminal acknowledgement after crossed S1F13 requests."""
    # secsgem 0.3.0 enters COMMUNICATING when it answers the peer's S1F13.
    # The acknowledgement for its own request then arrives as a stream callback.
    reply = handler.settings.streams_functions.decode(message).get()
    if reply["COMMACK"] != 0:
        handler.logger.warning("S1F14 communication not accepted: COMMACK=%r", reply["COMMACK"])
    if message.header.require_response:
        handler.logger.warning("S1F14 acknowledgement unexpectedly requests a reply")


def _equipment_class():
    import secsgem.gem as gem
    import secsgem.secs.variables as v

    class FibEquipment(gem.GemEquipmentHandler):
        """GEM equipment whose remote commands are the FIB-SEM tools."""

        def __init__(self, settings, host: InstrumentHost):
            super().__init__(settings)
            self._host = host
            self._calls = 0
            self._telemetry = telemetry_layout()
            self.status_variables[SVID_SNAPSHOT] = gem.StatusVariable(
                SVID_SNAPSHOT, "SnapshotJson", "", v.String
            )
            for offset, (key, kind) in enumerate(self._telemetry):
                svid = SVID_TELEMETRY + offset
                self.status_variables[svid] = gem.StatusVariable(
                    svid, key, "", kind, key=key
                )
            self.data_values[DVID_PAYLOAD] = gem.DataValue(
                DVID_PAYLOAD, "PayloadJson", v.String, use_callback=False
            )
            self.data_values[DVID_CALLS] = gem.DataValue(
                DVID_CALLS, "CallCount", v.U4, use_callback=False
            )
            self.collection_events[CEID_DONE] = gem.CollectionEvent(
                CEID_DONE, "CommandDone", [DVID_PAYLOAD, DVID_CALLS]
            )
            self._register(START_SESSION, ["SEED", "DIFFICULTY", "FAULTS"], self._start_session)
            for spec in host.tool_specs():
                params = list(spec.parameters.get("properties", {}))
                self._register(spec.name, params, self._tool_callback(spec))

        def _register(self, name, params, callback):
            self.remote_commands[name] = gem.RemoteCommand(name, name, params, CEID_DONE)
            setattr(self.callbacks, f"rcmd_{name}", callback)

        def _finish(self, payload: bytes) -> None:
            self._calls += 1
            self.data_values[DVID_PAYLOAD].value = payload.decode("ascii")
            self.data_values[DVID_CALLS].value = self._calls

        def _start_session(self, SEED, DIFFICULTY, FAULTS):  # noqa: N803 - SECS parameter names
            faults = json.loads(FAULTS)
            self._finish(canonical(self._host.reset(int(SEED), DIFFICULTY, faults)))

        def _tool_callback(self, spec):
            props = spec.parameters.get("properties", {})

            def decode(key, value):
                if isinstance(value, (bytes, bytearray)):
                    return None
                kinds = props[key]["type"]
                if isinstance(value, str) and "number" in kinds:
                    return float(value)
                return value

            def run(**params):
                arguments = {key: decode(key, value) for key, value in params.items()}
                self._finish(result_bytes(self._host.call(spec.name, arguments)))

            return run

        def on_sv_value_request(self, svid, status_variable):
            if status_variable.svid == SVID_SNAPSHOT:
                return status_variable.value_type(canonical(self._host.snapshot()).decode("ascii"))
            key = status_variable.key
            return status_variable.value_type(self._host.snapshot()["telemetry"][key])

    return FibEquipment


def serve(port: int, control: Connection) -> None:
    """Process entry point: serve one GEM equipment until the parent closes the pipe."""
    import secsgem.common
    import secsgem.hsms

    settings = secsgem.hsms.HsmsSettings(
        address=LOOPBACK,
        port=port,
        connect_mode=secsgem.hsms.HsmsConnectMode.PASSIVE,
        device_type=secsgem.common.DeviceType.EQUIPMENT,
        t3=5.0, t6=5.0, t7=5.0,
    )
    equipment = _equipment_class()(settings, InstrumentHost(DOMAIN))
    equipment.register_stream_function(1, 14, handle_establish_ack)
    equipment.enable()
    control.send("ready")
    try:
        control.recv()
    except EOFError:
        pass
    os._exit(0)


class EquipmentProcess:
    """Spawn and stop the equipment process."""

    def __init__(self) -> None:
        context = multiprocessing.get_context("spawn")
        self.port = free_port()
        self._pipe, child = context.Pipe()
        self._process = context.Process(target=serve, args=(self.port, child), daemon=True)
        self._process.start()
        child.close()
        try:
            if not self._pipe.poll(20) or self._pipe.recv() != "ready":
                raise RuntimeError("SECS/GEM equipment did not start")
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        self._pipe.close()
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=5)
        self._process.close()
