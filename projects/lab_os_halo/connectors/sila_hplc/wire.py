"""Map HPLC tools to SiLA fields, with presence flags for nullable numbers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Arg:
    sila: str
    key: str
    nullable: bool = False

    @property
    def has_flag(self) -> str:
        return f"Has{self.sila}"


COMMANDS: dict[str, tuple[str, tuple[Arg, ...]]] = {
    "set_method": (
        "SetMethod",
        (
            Arg("FlowRate", "flow_mL_min"),
            Arg("ColumnTemperature", "temperature_C"),
            Arg("StartOrganicFraction", "start_phi"),
            Arg("EndOrganicFraction", "end_phi", nullable=True),
            Arg("GradientTime", "gradient_min"),
            Arg("RunTime", "run_min"),
            Arg("BufferConcentration", "buffer_mM", nullable=True),
        ),
    ),
    "flush_line": ("FlushLine", (Arg("ColumnVolumes", "column_volumes"),)),
    "equilibrate": ("Equilibrate", (Arg("ColumnVolumes", "column_volumes"),)),
    "read_status": ("ReadStatus", ()),
    "run_injection": ("RunInjection", ()),
    "diagnose_or_purge": ("DiagnoseOrPurge", (Arg("Mode", "mode"),)),
    "emergency_stop": ("EmergencyStop", ()),
}

STATUS_FIELDS = {
    "FlowRate": "flow_mL_min",
    "ColumnPressure": "pressure_bar",
    "ColumnTemperature": "column_temp_C",
    "OrganicFraction": "organic_phi",
    "Equilibrated": "equilibrated",
}


def encode(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Tool arguments (defaults already resolved) to SiLA parameters."""
    wire: dict[str, Any] = {}
    for arg in COMMANDS[tool][1]:
        value = arguments[arg.key]
        wire[arg.sila] = 0.0 if value is None else value
        if arg.nullable:
            wire[arg.has_flag] = value is not None
    return wire


def decode(tool: str, params: tuple[Any, ...]) -> dict[str, Any]:
    """Positional values arrive in feature definition order."""
    values = iter(params)
    arguments: dict[str, Any] = {}
    for arg in COMMANDS[tool][1]:
        value = next(values)
        arguments[arg.key] = None if arg.nullable and not next(values) else value
    return arguments
