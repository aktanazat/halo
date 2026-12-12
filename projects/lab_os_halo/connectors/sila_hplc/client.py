"""Drive the simulated HPLC from the live SiLA feature definition."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from lab_os.envs.registry import make_instrument
from sila2.client import SilaClient

from connectors.core import (
    LOOPBACK,
    ActionResult,
    NotExpressible,
    canonical,
    normalize,
    result_from_bytes,
)

from . import wire
from .server import HplcSilaServer

_INT64 = 2**63


class SilaHplcSession:
    """Drives a running HplcInstrument feature through a SiLA client."""

    domain = "hplc"

    def __init__(self, client: SilaClient) -> None:
        self.feature = client.HplcInstrument
        self._specs = {spec.name: spec for spec in make_instrument("hplc").get_tool_schemas()}

    def reset(
        self, seed: int, difficulty: str = "standard", faults: list[dict] | None = None
    ) -> dict:
        if not -_INT64 <= seed < _INT64:
            raise NotExpressible("seed does not fit a SiLA Integer")
        reply = self.feature.StartSession(
            Seed=seed,
            Difficulty=difficulty,
            FaultsJson="null" if faults is None else canonical(faults).decode("ascii"),
        )
        return json.loads(reply.BriefingJson)

    def invoke(self, name: str, arguments: dict[str, Any]) -> tuple[ActionResult, Any]:
        """Run one command; return the decoded result and the raw typed reply."""
        if name not in wire.COMMANDS:
            raise NotExpressible(f"{name} is not a command of the HplcInstrument feature")
        full = normalize(self._specs[name], arguments)
        command = getattr(self.feature, wire.COMMANDS[name][0])
        reply = command(**wire.encode(name, full))
        return result_from_bytes(reply.ResultJson.encode("ascii")), reply

    def call(self, name: str, arguments: dict[str, Any]) -> ActionResult:
        return self.invoke(name, arguments)[0]

    def snapshot(self) -> dict:
        return json.loads(self.feature.SnapshotJson.get())


@contextmanager
def open_session(domain: str = "hplc", **options: Any) -> Iterator[SilaHplcSession]:
    """Start a loopback SiLA server and client; stop both on exit."""
    if domain != "hplc":
        raise ValueError(f"sila_hplc serves the hplc domain, not {domain!r}")
    if options:
        raise TypeError(f"unexpected options: {sorted(options)}")
    server = HplcSilaServer()
    client = None
    try:
        port = server.start_loopback()
        client = SilaClient(LOOPBACK, port, insecure=True)
        yield SilaHplcSession(client)
    finally:
        try:
            if client is not None:
                client.close()
                client._task_executor.shutdown(wait=True, cancel_futures=True)
        finally:
            server.stop(grace_period=0)
