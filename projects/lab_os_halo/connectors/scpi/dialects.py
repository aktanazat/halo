"""Command tables for the two simulated SCPI dialects.

Each Lab OS tool maps to one trigger header plus the sub-headers that stage its parameters, so
the mapping lives here as data and the server and client only interpret it. The headers are
styled after SCPI conventions (a Keithley-like tree for the potentiostat, Lake Shore and
Quantum Design-like mnemonics for the cryostat); they are Lab OS simulator commands, not the
command set of any vendor instrument.

All instruments, data and replays are simulated. No real hardware was used.
"""

from __future__ import annotations

from dataclasses import dataclass

IDN_VENDOR = "LABOS"
IDN_SERIAL = "0001"
IDN_FIRMWARE = "1.0"

STANDARD_ERRORS = {
    0: "No error",
    -102: "Syntax error",
    -104: "Data type error",
    -108: "Parameter not allowed",
    -109: "Missing parameter",
    -113: "Undefined header",
    -200: "Execution error",
    -221: "Settings conflict",
    -224: "Illegal parameter value",
    -230: "Data corrupt or stale",
    -350: "Queue overflow",
}

REFUSED = -221
NULL_TOKEN = "NULL"

SESSION_SEED = ":SYSTem:SESSion:SEED"
SESSION_DIFFICULTY = ":SYSTem:SESSion:DIFFiculty"
SESSION_FAULTS = ":SYSTem:SESSion:FAULts"
SESSION_INITIATE = ":SYSTem:SESSion:INITiate"
SESSION_BRIEFING = ":SYSTem:SESSion:BRIEFing"
SNAPSHOT = ":SYSTem:SNAPshot"
TOOL_LIST = ":SYSTem:TOOL:LIST"
ERROR = ":SYSTem:ERRor"
ERROR_COUNT = f"{ERROR}:COUNt"


class ScpiError(Exception):
    """A device error: a standard SCPI code plus optional detail."""

    def __init__(self, code: int, detail: str = ""):
        self.code = code
        text = STANDARD_ERRORS[code]
        super().__init__(f"{text};{detail}" if detail else text)


def short_form(header: str) -> str:
    """Abbreviate each mnemonic to its capitalised part: 'SOURce:VOLTage' -> 'SOUR:VOLT'."""
    lead = ":" if header.startswith(":") else ""
    nodes = header.lstrip(":").split(":")
    return lead + ":".join("".join(c for c in node if not c.islower()) for node in nodes)


@dataclass(frozen=True)
class Stage:
    """One tool parameter and the header that stages it (empty for inline-only commands)."""

    arg: str
    header: str = ""


@dataclass(frozen=True)
class ToolCommand:
    """A tool's trigger header and its parameters.

    A staged command writes each parameter to its own header and then sends the bare trigger.
    With `inline` the client sends the parameters as the comma-separated arguments of the
    trigger itself, in the order of `params`; every trigger accepts that form.
    """

    tool: str
    trigger: str
    params: tuple[Stage, ...] = ()
    inline: bool = False


@dataclass(frozen=True)
class Reading:
    """A typed live-state query backed by the telemetry in the instrument snapshot.

    `channels` maps the query argument (empty string for none) to the telemetry key.
    """

    header: str
    channels: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Fetch:
    """Headers (without the question mark) that read back the last action result."""

    result: str
    ok: str
    step: str
    done: str
    budget: str
    scalar: str
    series: str


@dataclass(frozen=True)
class Dialect:
    domain: str
    model: str
    tools: tuple[ToolCommand, ...]
    readings: tuple[Reading, ...]
    fetch: Fetch

    @property
    def idn(self) -> str:
        return f"{IDN_VENDOR},SIM-{self.model},{IDN_SERIAL},{IDN_FIRMWARE}"


def _single(header: str, key: str) -> Reading:
    return Reading(header, (("", key),))


POTENTIOSTAT = Dialect(
    domain="potentiostat",
    model="POTENTIOSTAT",
    tools=(
        ToolCommand("measure_ocp", ":INITiate:OCP"),
        ToolCommand(
            "run_eis",
            ":INITiate:EIS",
            (
                Stage("f_min_Hz", ":SOURce:FREQuency:STARt"),
                Stage("f_max_Hz", ":SOURce:FREQuency:STOP"),
                Stage("amplitude_mV", ":SOURce:VOLTage:AMPLitude"),
            ),
        ),
        ToolCommand(
            "set_potential_window",
            ":SOURce:VOLTage:WINDow:APPLy",
            (
                Stage("E_min_V", ":SOURce:VOLTage:STARt"),
                Stage("E_max_V", ":SOURce:VOLTage:STOP"),
                Stage("scan_rate_V_s", ":SOURce:VOLTage:SLEW"),
            ),
        ),
        ToolCommand("read_cell_status", ":INITiate:CELL"),
        ToolCommand("run_cv", ":INITiate:CV"),
        ToolCommand(
            "correct_ir_or_recondition",
            ":SERVice:RUN",
            (
                Stage("mode", ":SERVice:MODE"),
                Stage("compensation_fraction", ":SERVice:IR:FRACtion"),
            ),
        ),
        ToolCommand("emergency_stop", ":ABORt"),
    ),
    readings=(
        _single(":SOURce:VOLTage:STARt", "E_min_V"),
        _single(":SOURce:VOLTage:STOP", "E_max_V"),
        _single(":SOURce:VOLTage:SLEW", "scan_rate_V_s"),
        _single(":SENSe:VOLTage:OCP", "ocp_V"),
        _single(":SENSe:CORRection:IR:FRACtion", "compensation_fraction"),
        _single(":SENSe:CONNection:COUNter", "counter_connected"),
        _single(":SENSe:CURRent:PROTection:TRIPped", "compliance_tripped"),
        _single(":OUTPut:STATe", "output_enabled"),
    ),
    fetch=Fetch(
        result=":FETCh:RESult",
        ok=":FETCh:OK",
        step=":FETCh:STEP",
        done=":FETCh:DONE",
        budget=":FETCh:BUDGet",
        scalar=":FETCh:SCALar",
        series=":FETCh:ARRay",
    ),
)

PPMS = Dialect(
    domain="ppms",
    model="PPMS",
    tools=(
        ToolCommand("set_temperature", "SETP", (Stage("temperature_K"),), inline=True),
        ToolCommand(
            "set_switch_heater",
            "PSWitch:APPLy",
            (Stage("enabled", "PSWitch:HEATer"), Stage("psu_current_A", "PSWitch:CURRent")),
        ),
        ToolCommand(
            "set_field",
            "FIELd:RAMP",
            (Stage("field_T"), Stage("rate_T_s")),
            inline=True,
        ),
        ToolCommand(
            "configure_lockin",
            "LIA:APPLy",
            (Stage("excitation_mA", "LIA:EXCitation"), Stage("integration_s", "LIA:INTegration")),
        ),
        ToolCommand("read_telemetry", "TELEmetry:READ"),
        ToolCommand("measure_transport", "XPORT:MEASure"),
        ToolCommand(
            "quench_recovery_or_stabilize",
            "SERVice:RUN",
            (Stage("mode", "SERVice:MODE"), Stage("seconds", "SERVice:TIME")),
        ),
        ToolCommand("emergency_stop", "ESTOP"),
    ),
    readings=(
        Reading("KRDG", (("A", "T_chamber"), ("B", "T_sample"))),
        _single("SETP", "T_setpoint_K"),
        _single("FIELd", "B_field"),
        _single("FIELd:LIMit", "field_limit_T"),
        _single("FIELd:CHARge", "charge_limit_T"),
        _single("PSWitch:STATe", "switch_state"),
        _single("PSWitch:HEATer", "switch_heater_requested"),
        _single("CURRent:PSU", "I_psu_A"),
        _single("CURRent:MAGNet", "I_magnet_A"),
        _single("HELium", "he_level_pct"),
        _single("HTR", "heater_power"),
        _single("LIA:EXCitation", "excitation_mA"),
        _single("LIA:INTegration", "integration_s"),
        _single("SETTled", "settled"),
        _single("QUENched", "quenched"),
    ),
    fetch=Fetch(
        result="LAST:RESult",
        ok="LAST:OK",
        step="LAST:STEP",
        done="LAST:DONE",
        budget="LAST:BUDGet",
        scalar="LAST:SCALar",
        series="LAST:ARRay",
    ),
)

DIALECTS = {dialect.domain: dialect for dialect in (POTENTIOSTAT, PPMS)}
