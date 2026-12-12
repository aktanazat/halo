"""Serve one HPLC simulator over SiLA 2 on loopback."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from queue import Queue
from threading import Lock
from typing import Any

import grpc
from sila2.features.silaservice import SiLAServiceFeature
from sila2.framework import Feature
from sila2.framework.binary_transfer.server_binary_transfer_handler import (
    ServerBinaryTransferHandler,
)
from sila2.framework.errors.defined_execution_error import DefinedExecutionError
from sila2.server import FeatureImplementationBase, SilaServer
from sila2.server.server_attributes import ServerAttributes
from sila2.server.sila_server import ServerState
from sila2.server.silaservice_impl import SiLAServiceImpl

from connectors.core import LOOPBACK, ActionResult, InstrumentHost, canonical, result_bytes

from . import wire

FEATURE_XML = Path(__file__).with_name("HplcInstrument.sila.xml")


class HplcInstrumentImpl(FeatureImplementationBase):
    """HplcInstrument feature backed by one simulator host."""

    def __init__(self, parent_server: SilaServer, feature: Feature, host: InstrumentHost) -> None:
        super().__init__(parent_server)
        self._feature = feature
        self._host = host
        self._started = False
        self._lock = Lock()
        self._ColumnPressure_producer_queue: Queue = Queue()

    def _require_session(self) -> None:
        if not self._started:
            raise DefinedExecutionError(
                self._feature.defined_execution_errors["SessionNotStarted"],
                message="Call StartSession before using the instrument.",
            )

    def _publish(self) -> None:
        pressure = float(self._host.snapshot()["telemetry"]["pressure_bar"])
        self._ColumnPressure_producer_queue.put(pressure)

    def StartSession(self, Seed: int, Difficulty: str, FaultsJson: str, *, metadata):
        faults = json.loads(FaultsJson)
        with self._lock:
            briefing = self._host.reset(Seed, Difficulty, faults)
            self._publish()
            self._started = True
        return canonical(briefing).decode("ascii")

    def _invoke(self, tool: str, params: tuple[Any, ...]) -> tuple[Any, ...]:
        with self._lock:
            self._require_session()
            result = self._host.call(tool, wire.decode(tool, params))
            self._publish()
        return self._reply(tool, result)

    @staticmethod
    def _reply(tool: str, result: ActionResult) -> tuple[Any, ...]:
        outcome = (
            result.ok,
            result.step,
            result.done,
            result.budget_remaining,
            result.error or "",
            result_bytes(result).decode("ascii"),
        )
        if tool == "read_status":
            telemetry = result.telemetry
            if telemetry:
                return outcome + (True, *(telemetry[key] for key in wire.STATUS_FIELDS.values()))
            return outcome + (False, 0.0, 0.0, 0.0, 0.0, False)
        if tool == "run_injection":
            measurement = result.measurement
            return outcome + (measurement.get("time_min", []), measurement.get("uv_mAU", []))
        return outcome

    def SetMethod(self, *params, metadata):
        return self._invoke("set_method", params)

    def FlushLine(self, *params, metadata):
        return self._invoke("flush_line", params)

    def Equilibrate(self, *params, metadata):
        return self._invoke("equilibrate", params)

    def ReadStatus(self, *, metadata):
        return self._invoke("read_status", ())

    def RunInjection(self, *, metadata):
        return self._invoke("run_injection", ())

    def DiagnoseOrPurge(self, *params, metadata):
        return self._invoke("diagnose_or_purge", params)

    def EmergencyStop(self, *, metadata):
        return self._invoke("emergency_stop", ())

    def _snapshot(self) -> dict[str, Any]:
        self._require_session()
        return self._host.snapshot()

    def _telemetry(self, key: str) -> Any:
        return self._snapshot()["telemetry"][key]

    def get_FlowRate(self, *, metadata):
        return float(self._telemetry("flow_mL_min"))

    def get_ColumnTemperature(self, *, metadata):
        return float(self._telemetry("column_temp_C"))

    def get_OrganicFraction(self, *, metadata):
        return float(self._telemetry("organic_phi"))

    def get_Equilibrated(self, *, metadata):
        return bool(self._telemetry("equilibrated"))

    def get_MethodTimeRemaining(self, *, metadata):
        return float(self._telemetry("time_min_remaining"))

    def get_SnapshotJson(self, *, metadata):
        return canonical(self._snapshot()).decode("ascii")

    def ColumnPressure_on_subscription(self, *, metadata):
        self._require_session()
        # None selects the default subscription manager and its cached value.
        return None


class HplcSilaServer(SilaServer):
    """Embed the SiLA feature servicers without constructing a discovery broadcaster."""

    def __init__(self) -> None:
        # The pinned SilaServer constructor eagerly opens multicast sockets even when
        # discovery is disabled at startup. Set up only the library's RPC components.
        self._SilaServer__state = ServerState.NOT_STARTED
        self.attributes = ServerAttributes.create(
            server_name="Lab OS HPLC simulator",
            server_uuid=None,
            server_type="HplcSimulator",
            server_description="Simulated HPLC endpoint on loopback. No real hardware.",
            server_vendor_url="https://example.org/",
            server_version="1.0",
        )
        self.features = {}
        self.feature_servicers = {}
        self.metadata_interceptors = []
        self.children_by_fully_qualified_identifier = {}
        self.generated_ca = None
        self.default_binary_transfer_lifetime = timedelta(minutes=1)
        self._grpc_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="HplcGrpc")
        self.grpc_server = grpc.server(self._grpc_executor)
        self.child_task_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HplcTask")
        self.binary_transfer_handler = ServerBinaryTransferHandler(self)
        self.set_feature_implementation(SiLAServiceFeature, SiLAServiceImpl(self))
        feature = Feature(str(FEATURE_XML))
        self.set_feature_implementation(
            feature, HplcInstrumentImpl(self, feature, InstrumentHost("hplc"))
        )

    def start_loopback(self) -> int:
        port = self.grpc_server.add_insecure_port(f"{LOOPBACK}:0")
        for servicer in self.feature_servicers.values():
            servicer.start()
        self.grpc_server.start()
        self._SilaServer__state = ServerState.RUNNING
        return port

    def stop(self, grace_period: float | None = None) -> None:
        if not self.running:
            return
        for servicer in self.feature_servicers.values():
            servicer.cancel_all_subscriptions()
            servicer.implementation.stop()
            for managers in servicer.observable_property_subscription_managers.values():
                for manager in managers.values():
                    manager.join()
        self.grpc_server.stop(grace_period).wait()
        self._grpc_executor.shutdown(wait=True)
        self.child_task_executor.shutdown(wait=True)
        self._SilaServer__state = ServerState.STOPPED
