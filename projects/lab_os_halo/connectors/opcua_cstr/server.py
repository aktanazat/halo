"""OPC UA endpoint for the simulated Lab OS CSTR reactor, built on asyncua.

Address space (namespace urn:labos:halo:cstr), all under Objects/CSTR:

* typed read-only Variables for the live reactor state, refreshed after every command;
* one Method per Lab OS tool with typed input arguments and typed outputs;
* StartSession(Seed, Difficulty, FaultsJson) returning the briefing;
* SnapshotJson, the canonical state snapshot used for byte comparison.

The server only calls `InstrumentHost`; the reactor physics stay in the simulator.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass

from asyncua import Server, ua

from connectors.core import LOOPBACK, InstrumentHost, canonical, result_bytes

from ._loop import LoopThread

NAMESPACE_URI = "urn:labos:halo:cstr"
OBJECT_NAME = "CSTR"
SNAPSHOT_NODE = "SnapshotJson"
START_METHOD = "StartSession"
START_INPUTS = ("SeedHex", "Difficulty", "FaultsJson")
_V = ua.VariantType
_OUTPUT_TYPES = {
    "Ok": _V.Boolean,
    "Step": _V.UInt32,
    "Done": _V.Boolean,
    "ReactorTemperature_K": _V.Double,
    "OutletConcentration_mol_L": _V.Double,
    "BudgetRemaining": _V.Double,
    "ResultJson": _V.String,
}
RESULT_OUTPUTS = tuple(_OUTPUT_TYPES)


@dataclass(frozen=True)
class Live:
    """A live Variable: browse name, source key, OPC UA type and where the key lives."""

    name: str
    key: str
    vtype: ua.VariantType
    source: str = "telemetry"


LIVE = (
    Live("ReactorTemperature_K", "T", _V.Double),
    Live("ReactorTemperatureRate_K_s", "dT_dt", _V.Double),
    Live("OutletConcentration_mol_L", "C_A", _V.Double),
    Live("JacketDuty", "jacket_duty", _V.Double),
    Live("CoolantTemperature_K", "coolant_K", _V.Double),
    Live("JacketHeatRemoval_W", "jacket_heat_W", _V.Double),
    Live("ThermalAlarm", "thermal_alarm", _V.Boolean),
    Live("ThermalWarningReason", "thermal_warning_reason", _V.String),
    Live("ThermalWarningTime_s", "thermal_warning_time_s", _V.Double),
    Live("FeedFlow_L_s", "feed_flow_L_s", _V.Double),
    Live("FeedConcentration_mol_L", "feed_concentration_mol_L", _V.Double),
    Live("FeedTemperature_K", "feed_temperature_K", _V.Double),
    Live("Elapsed_s", "elapsed_s", _V.Double),
    Live("Step", "step", _V.UInt32, "snapshot"),
    Live("BudgetRemaining", "budget_remaining", _V.Double, "snapshot"),
    Live("Done", "done", _V.Boolean, "snapshot"),
    Live("IrreversibleDamage", "irreversible_damage", _V.Boolean, "snapshot"),
    Live("PendingReadback", "pending_readback", _V.String, "snapshot"),
)

def method_name(tool: str) -> str:
    """`set_feed` -> `SetFeed`."""
    return "".join(part[:1].upper() + part[1:] for part in tool.split("_"))


def argument_name(key: str) -> str:
    return key[:1].upper() + key[1:]


def input_datatype(schema: dict) -> ua.NodeId:
    """OPC UA data type for one tool argument; `Number` lets Int64 and Double both pass."""
    kind = schema["type"]
    if kind == "number":
        return ua.NodeId(ua.ObjectIds.Number)
    if kind == "integer":
        return ua.NodeId(ua.ObjectIds.Int64)
    if kind == "boolean":
        return ua.NodeId(ua.ObjectIds.Boolean)
    if kind == "string":
        return ua.NodeId(ua.ObjectIds.String)
    raise ValueError(f"argument type {kind!r} has no OPC UA mapping")


def argument(name: str, datatype: ua.NodeId, description: str) -> ua.Argument:
    arg = ua.Argument()
    arg.Name = name
    arg.DataType = datatype
    arg.ValueRank = -1
    arg.ArrayDimensions = []
    arg.Description = ua.LocalizedText(description)
    return arg


def live_value(entry: Live, snapshot: dict) -> ua.DataValue:
    """Typed value for a live node; a null source value becomes a BadNoData status."""
    source = snapshot["telemetry"] if entry.source == "telemetry" else snapshot
    raw = source[entry.key]
    if entry.key == "pending_readback":
        raw = ",".join(raw)
    if raw is None:
        empty = "" if entry.vtype == _V.String else 0.0
        return ua.DataValue(ua.Variant(empty, entry.vtype), ua.StatusCode(ua.StatusCodes.BadNoData))
    if entry.vtype == _V.Double:
        raw = float(raw)
    return ua.DataValue(ua.Variant(raw, entry.vtype))


class CstrServer:
    """The CSTR address space served on a loopback port from a private loop thread."""

    def __init__(self, host: InstrumentHost | None = None):
        self.host = host or InstrumentHost("cstr")
        self.endpoint = ""
        self._loop: LoopThread | None = None
        self._server: Server | None = None
        self._ns = 0

    def start(self) -> None:
        self._loop = LoopThread("opcua-cstr-server")
        self.endpoint = self._loop.run(self._serve())

    def stop(self) -> None:
        if self._loop is None:
            return
        try:
            if self._server is not None:
                self._loop.run(self._server.stop())
        finally:
            self._loop.close()
            self._loop = None
            self._server = None

    async def _serve(self) -> str:
        server = Server()
        await server.init()
        server.set_endpoint(f"opc.tcp://{LOOPBACK}:0/")
        server.set_server_name("Lab OS CSTR simulated endpoint")
        server.set_security_policy([ua.SecurityPolicyType.NoSecurity])
        server.set_identity_tokens([ua.AnonymousIdentityToken])
        self._command_lock = asyncio.Lock()
        self._ns = await server.register_namespace(NAMESPACE_URI)
        self._server = server
        await self._populate(server)
        try:
            await server.start()
        except Exception:
            self._server = None
            raise
        return f"opc.tcp://{LOOPBACK}:{server.bserver.port}/"

    def _nodeid(self, name: str) -> ua.NodeId:
        return ua.NodeId(f"{OBJECT_NAME}.{name}", self._ns)

    def _qname(self, name: str) -> ua.QualifiedName:
        return ua.QualifiedName(name, self._ns)

    async def _populate(self, server: Server) -> None:
        obj = await server.nodes.objects.add_object(
            ua.NodeId(OBJECT_NAME, self._ns), self._qname(OBJECT_NAME)
        )
        for entry in LIVE:
            initial = {_V.String: "", _V.Boolean: False, _V.Double: 0.0}.get(entry.vtype, 0)
            value = ua.Variant(initial, entry.vtype)
            await obj.add_variable(self._nodeid(entry.name), self._qname(entry.name), value)
        await obj.add_variable(
            self._nodeid(SNAPSHOT_NODE), self._qname(SNAPSHOT_NODE), ua.Variant("{}", _V.String)
        )
        outputs = [
            argument(name, ua.NodeId(kind.value), name) for name, kind in _OUTPUT_TYPES.items()
        ]
        await obj.add_method(
            self._nodeid(START_METHOD), self._qname(START_METHOD), self._start_handler,
            [
                argument(START_INPUTS[0], ua.NodeId(ua.ObjectIds.String), "hexadecimal seed"),
                argument(START_INPUTS[1], ua.NodeId(ua.ObjectIds.String), "episode difficulty"),
                argument(
                    START_INPUTS[2], ua.NodeId(ua.ObjectIds.String),
                    "JSON list of fault specs; empty string selects the seeded default",
                ),
            ],
            [argument("BriefingJson", ua.NodeId(ua.ObjectIds.String), "canonical briefing bytes")],
        )
        for spec in self.host.tool_specs():
            props = spec.parameters.get("properties", {})
            inputs = [
                argument(argument_name(key), input_datatype(schema), key)
                for key, schema in props.items()
            ]
            name = method_name(spec.name)
            await obj.add_method(
                self._nodeid(name), self._qname(name),
                self._tool_handler(spec.name, tuple(props)), inputs, outputs,
            )

    async def _publish(self, snapshot: dict) -> None:
        for entry in LIVE:
            await self._server.write_attribute_value(
                self._nodeid(entry.name), live_value(entry, snapshot))
        await self._server.write_attribute_value(
            self._nodeid(SNAPSHOT_NODE),
            ua.DataValue(ua.Variant(canonical(snapshot).decode("ascii"), _V.String)))

    async def _start_handler(self, _parent, seed, difficulty, faults_json):
        text = faults_json.Value
        async with self._command_lock:
            try:
                faults = json.loads(text) if text else None
                briefing = await asyncio.to_thread(
                    self.host.reset, int(seed.Value, 16), difficulty.Value, faults
                )
            except (TypeError, ValueError):
                return _method_error(ua.StatusCodes.BadInvalidArgument)
            await self._publish(self.host.snapshot())
        return [ua.Variant(canonical(briefing).decode("ascii"), _V.String)]

    def _tool_handler(self, tool: str, keys: tuple[str, ...]):
        async def handler(_parent, *variants):
            if len(variants) != len(keys):
                return _method_error(ua.StatusCodes.BadInvalidArgument)
            arguments = {key: variant.Value for key, variant in zip(keys, variants, strict=True)}
            async with self._command_lock:
                try:
                    result = await asyncio.to_thread(self.host.call, tool, arguments)
                except RuntimeError:
                    return _method_error(ua.StatusCodes.BadInvalidState)
                snapshot = self.host.snapshot()
                await self._publish(snapshot)
            telemetry = snapshot["telemetry"]
            outputs = (
                result.ok, result.step, result.done, telemetry["T"], telemetry["C_A"],
                result.budget_remaining, result_bytes(result).decode("ascii"),
            )
            return [
                ua.Variant(value, kind)
                for value, kind in zip(outputs, _OUTPUT_TYPES.values(), strict=True)
            ]

        return handler


def _method_error(code: int) -> ua.CallMethodResult:
    return ua.CallMethodResult(StatusCode_=ua.StatusCode(code))
