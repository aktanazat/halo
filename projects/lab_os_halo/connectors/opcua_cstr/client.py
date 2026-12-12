"""Synchronous `Session` over an asyncua client for the simulated CSTR endpoint.

The tool call becomes an OPC UA Method call with typed arguments; the typed outputs and the
canonical ResultJson string come back and are decoded into an `ActionResult`.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from asyncua import Client, ua
from asyncua.common.node import Node
from lab_os.protocol import ActionResult, ToolSpec

from connectors.core import NotExpressible, normalize, result_from_bytes

from ._loop import LoopThread
from .server import (
    LIVE,
    NAMESPACE_URI,
    OBJECT_NAME,
    RESULT_OUTPUTS,
    SNAPSHOT_NODE,
    START_INPUTS,
    START_METHOD,
    argument_name,
    method_name,
)

_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


def encode_argument(schema: dict, value) -> ua.Variant:
    """Python value to a typed Variant: ints stay Int64, floats stay Double, bool and str as is."""
    kind = schema["type"]
    if kind == "number":
        if isinstance(value, int):
            return ua.Variant(max(_INT64_MIN, min(_INT64_MAX, value)), ua.VariantType.Int64)
        return ua.Variant(value, ua.VariantType.Double)
    if kind == "integer":
        return ua.Variant(max(_INT64_MIN, min(_INT64_MAX, value)), ua.VariantType.Int64)
    if kind == "boolean":
        return ua.Variant(value, ua.VariantType.Boolean)
    return ua.Variant(value, ua.VariantType.String)


class OpcUaSession:
    """Satisfies `connectors.core.Session`; `trace` receives one line per wire operation."""

    domain = "cstr"

    def __init__(
        self, endpoint: str, specs: list[ToolSpec], trace: Callable[[str], None] | None = None
    ):
        self._specs = {spec.name: spec for spec in specs}
        self._trace = trace
        self._loop = LoopThread("opcua-cstr-client")
        self._client = Client(endpoint, timeout=10)
        self.last_outputs: dict = {}
        try:
            self._loop.run(self._connect())
        except BaseException:
            self.close()
            raise

    async def _connect(self) -> None:
        await self._client.connect()
        self._ns = await self._client.get_namespace_index(NAMESPACE_URI)
        self._object = self._client.get_node(ua.NodeId(OBJECT_NAME, self._ns))

    def _node(self, name: str) -> Node:
        return self._client.get_node(ua.NodeId(f"{OBJECT_NAME}.{name}", self._ns))

    def _say(self, line: str) -> None:
        if self._trace is not None:
            self._trace(line)

    def close(self) -> None:
        try:
            self._loop.run(self._client.disconnect())
        finally:
            self._loop.close()

    async def _method(self, name: str, *variants: ua.Variant) -> list:
        node = self._node(name)
        outputs = await self._object.call_method(node, *variants)
        return outputs if isinstance(outputs, list) else [outputs]

    def reset(
        self, seed: int, difficulty: str = "standard", faults: list[dict] | None = None
    ) -> dict:
        text = "" if faults is None else json.dumps(faults, sort_keys=True, separators=(",", ":"))
        variants = (
            ua.Variant(format(seed, "x"), ua.VariantType.String),
            ua.Variant(difficulty, ua.VariantType.String),
            ua.Variant(text, ua.VariantType.String),
        )
        shown = ", ".join(f"{n}={v.Value!r}" for n, v in zip(START_INPUTS, variants, strict=True))
        self._say(f"CALL {START_METHOD}({shown})")
        try:
            (briefing,) = self._loop.run(self._method(START_METHOD, *variants))
        except ua.UaStatusCodeError as exc:
            if exc.code == ua.StatusCodes.BadInvalidArgument:
                raise ValueError("the simulator rejected the reset parameters") from exc
            raise
        self._say(f"  -> BriefingJson ({len(briefing)} chars)")
        return json.loads(briefing)

    def call(self, name: str, arguments: dict) -> ActionResult:
        spec = self._specs.get(name)
        if spec is None:
            raise NotExpressible(f"unknown tool {name}")
        values = normalize(spec, arguments)
        props = spec.parameters.get("properties", {})
        variants = [encode_argument(schema, values[key]) for key, schema in props.items()]
        shown = ", ".join(f"{argument_name(key)}={values[key]!r}" for key in props)
        self._say(f"CALL {method_name(name)}({shown})")
        try:
            outputs = self._loop.run(self._method(method_name(name), *variants))
        except ua.UaStatusCodeError as exc:
            if exc.code == ua.StatusCodes.BadInvalidState:
                raise RuntimeError("reset the instrument before calling a tool") from exc
            raise
        self.last_outputs = dict(zip(RESULT_OUTPUTS, outputs, strict=True))
        self._say("  -> " + ", ".join(f"{k}={self.last_outputs[k]!r}" for k in RESULT_OUTPUTS[:6]))
        return result_from_bytes(self.last_outputs["ResultJson"].encode("ascii"))

    def snapshot(self) -> dict:
        text = self._loop.run(self._node(SNAPSHOT_NODE).read_value())
        return json.loads(text)

    def read_live(self, *names: str) -> dict:
        """Read selected live Variables (or all); a BadNoData node reads as None."""

        names = names or tuple(entry.name for entry in LIVE)

        async def read_all():
            out = {}
            for name in names:
                data = await self._node(name).read_data_value(raise_on_bad_status=False)
                if data.StatusCode.value == ua.StatusCodes.BadNoData:
                    out[name] = None
                else:
                    data.StatusCode.check()
                    out[name] = data.Value.Value
            return out

        values = self._loop.run(read_all())
        for name, value in values.items():
            self._say(f"READ  {OBJECT_NAME}.{name} = {value!r}")
        return values
