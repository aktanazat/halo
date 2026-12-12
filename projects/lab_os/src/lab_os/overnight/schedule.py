"""Deterministic station reservations, explicit faults, and the simulated clock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lab_os.envs.imaging import OVERNIGHT_TRAIN_INDICES
from lab_os.envs.sem import sem_task_family
from lab_os.halo_env import DOMAINS, EVAL_ONLY_DOMAINS
from lab_os.protocol import FaultSpec

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
SIM_START = "2026-12-06T20:00:00"
SIM_HOURS = 12
NIGHT_S = SIM_HOURS * 3600
SEED_STRIDE = 24
FILL_NIGHT_STATION_CAP = 128
FILL_NIGHT_SEED_STRIDE = 144
SETUP_S = 90
HANDOFF_S = 30
CAMPAIGN_SEEDS = range(OVERNIGHT_TRAIN_INDICES.start, 6_559_000)
PANEL_SEEDS = range(CAMPAIGN_SEEDS.stop, 6_559_900)
CANARY_SEEDS = range(PANEL_SEEDS.stop, OVERNIGHT_TRAIN_INDICES.stop)
PANEL_DOMAINS = ("hplc", "ppms", "potentiostat", "screencheck", "cstr")

_STATIONS = (
    ("liquid_handler", "standard"), ("campaign", "standard"), ("hplc", "standard"),
    ("potentiostat", "standard"), ("ppms", "standard"), ("cstr", "standard"),
    ("manual2driver", "standard"), ("xrd", "standard"), ("xrd", "hard"),
    ("sem", "standard"), ("tem", "standard"), ("tem_hard", "standard"),
    ("fib_sem", "standard"), ("fib_sem_hard", "hard"),
    ("industrial_ct", "standard"), ("industrial_ct_hard", "hard"),
    ("screencheck", "standard"),
)
_FAULTS = {
    ("liquid_handler", "standard"): "tip_sensor",
    ("hplc", "standard"): "baseline_drift",
    ("potentiostat", "standard"): "reference_drift",
    ("ppms", "standard"): "noisy_contact",
    ("cstr", "standard"): "thermocouple_lag",
    ("xrd", "hard"): "gain_fault",
}

_SECONDS_BUDGET = {
    "ppms", "cstr", "xrd", "sem", "tem", "tem_hard", "fib_sem", "fib_sem_hard",
    "industrial_ct", "industrial_ct_hard",
}
_CALLS_BUDGET = {"liquid_handler", "campaign", "manual2driver", "screencheck"}
_CONTROL_S = {
    "liquid_handler": 5, "campaign": 10, "hplc": 8, "potentiostat": 10,
    "ppms": 5, "cstr": 5, "xrd": 5, "sem": 5, "tem": 5, "tem_hard": 5,
    "fib_sem": 5, "fib_sem_hard": 5, "industrial_ct": 5, "industrial_ct_hard": 5,
    "manual2driver": 30, "screencheck": 8, "temp_controller": 5,
}
_CAMPAIGN_TOOL_S = {"campaign_prepare": 60, "campaign_hplc": 300, "campaign_xrd": 240}
_HPLC_TIMED = {"run_injection", "equilibrate", "flush_line", "diagnose_or_purge"}
_NOMINAL_TOOL_S = {
    "liquid_handler": {"lh_pick_up_tip": 10, "lh_drop_tip": 10, "lh_aspirate": 15, "lh_dispense": 15,
                       "lh_mix": 25, "lh_inspect_output": 15, "lh_service": 45},
    "campaign": _CAMPAIGN_TOOL_S,
    "potentiostat": {"run_eis": 45},
    "manual2driver": {"submit_driver_and_checker": 120},
    "screencheck": {"start_run": 120},
}


@dataclass(frozen=True)
class Station:
    station: str
    domain: str
    difficulty: str
    seed: int
    faults: tuple[FaultSpec, ...] = ()
    held_out: bool = False
    bench: str | None = None

    def as_dict(self) -> dict[str, Any]:
        result = {"station": self.station, "domain": self.domain, "difficulty": self.difficulty,
                  "seed": self.seed, "faults": [fault.model_dump() for fault in self.faults]}
        if self.bench is not None:
            result["bench"] = self.bench
        if self.held_out:
            result["held_out"] = True
        if self.domain == "screencheck":
            result["native_faults"] = "seed_selected"
        return result


def _station(domain: str, difficulty: str, seed: int, cycle: int = 0) -> Station:
    bench = "xrd_hard" if (domain, difficulty) == ("xrd", "hard") else domain
    name = f"{bench}-{cycle}" if cycle > 1 else bench
    fault_type = _FAULTS.get((domain, difficulty))
    faults = (FaultSpec(fault_id=f"overnight-{name}", fault_type=fault_type, onset_step=0),) if fault_type else ()
    held_out = domain == "temp_controller" and (not cycle or domain in EVAL_ONLY_DOMAINS)
    return Station(name, domain, difficulty, seed, faults, held_out=held_out, bench=bench if cycle else None)


def build_schedule(seed_start: int, campaign_index: int, *, canary: bool = False,
                   fill_night: bool = False) -> list[Station]:
    if fill_night and canary:
        raise ValueError("Fill-night and canary modes use different seed reservations.")
    bounds = CANARY_SEEDS if canary else CAMPAIGN_SEEDS
    stride = FILL_NIGHT_SEED_STRIDE if fill_night else SEED_STRIDE
    base = seed_start + stride * campaign_index
    if campaign_index < 0 or seed_start not in bounds or base + stride - 1 not in bounds:
        kind = "Canary" if canary else "Fill-night" if fill_night else "Campaign"
        raise ValueError(f"{kind} seed sub-blocks must stay in TRAIN [{bounds.start}, {bounds.stop}).")
    plan = _STATIONS
    if "temp_controller" in DOMAINS:
        plan += (("temp_controller", "standard"),)
    schedule = []
    seed = base
    count = FILL_NIGHT_STATION_CAP if fill_night else len(plan)
    for index in range(count):
        cycle, offset = divmod(index, len(plan))
        domain, difficulty = plan[offset]
        if domain == "sem" and sem_task_family(seed) == "eds_line_scan":
            seed += 1  # The native SEM guard also excludes this eval-only family.
        if seed >= base + stride:
            raise ValueError("The station queue exceeded the campaign seed reservation.")
        schedule.append(_station(domain, difficulty, seed, cycle + 1 if fill_night else 0))
        seed += 1
    return schedule


def build_panel(seed_start: int, per_domain: int, domains: tuple[str, ...]) -> list[Station]:
    if not domains or len(set(domains)) != len(domains) or not set(domains).issubset(PANEL_DOMAINS):
        raise ValueError("--domains must select distinct Core-5 domains: " + ",".join(PANEL_DOMAINS))
    width = len(PANEL_DOMAINS)
    if per_domain < 1 or seed_start not in PANEL_SEEDS or seed_start + width * per_domain - 1 not in PANEL_SEEDS:
        raise ValueError(f"Panel seed rows must stay in TRAIN [{PANEL_SEEDS.start}, {PANEL_SEEDS.stop}).")
    offsets = [(i, domain) for i, domain in enumerate(PANEL_DOMAINS) if domain in domains]
    return [_station(domain, "standard", base + offset)
            for base in range(seed_start, seed_start + width * per_domain, width) for offset, domain in offsets]


def tool_call_limit(domain: str, briefing: dict) -> int:
    native = briefing.get("budget_limit")
    if domain in _CALLS_BUDGET and isinstance(native, (int, float)) and native > 0:
        return int(native)
    return 64


def _series_last(series: list | dict | None) -> float:
    if isinstance(series, list) and series:
        return float(series[-1])
    if isinstance(series, dict) and {"start", "step", "count"} <= series.keys():
        return series["start"] + series["step"] * (series["count"] - 1)
    return 0.0


class InstrumentClock:
    def __init__(self, domain: str, briefing: dict):
        self.domain = domain
        self.remaining = briefing.get("budget_limit", 0)
        self.column_void_ml = briefing.get("constants", {}).get("column_void_mL", 0.7)
        self.hplc_flow = 1.0
        self.hplc_run = 8.0
        self.hplc_minutes_left = briefing.get("telemetry", {}).get("time_min_remaining", 0)

    def fill_duration(self, name: str, reply: dict, snapshot) -> tuple[float, str]:
        """Charge native elapsed seconds before using the declared nominal tool table."""
        if self.domain in _SECONDS_BUDGET:
            left = reply.get("budget_remaining", self.remaining)
            seconds = max(0, self.remaining - left)
            self.remaining = left
            return seconds, "native"
        if self.domain == "hplc" and name in _HPLC_TIMED:
            left = snapshot()["telemetry"]["time_min_remaining"]
            seconds = 60 * max(0, self.hplc_minutes_left - left)
            self.hplc_minutes_left = left
            return seconds, "native"
        if not reply.get("ok"):
            return 0.0, "nominal"
        measurement = reply.get("measurement", {})
        if self.domain == "campaign" and name == "campaign_react":
            return float(measurement["dwell_s"]), "native"
        if self.domain == "potentiostat" and name == "run_cv":
            return _series_last(measurement.get("time_s")), "native"
        return _NOMINAL_TOOL_S.get(self.domain, {}).get(name, 0), "nominal"

    def duration(self, name: str, arguments: dict, reply: dict) -> float:
        seconds = float(_CONTROL_S[self.domain])
        left = reply.get("budget_remaining")
        if isinstance(left, (int, float)):
            if self.domain in _SECONDS_BUDGET:
                consumed = self.remaining - left
                if consumed > 0:
                    seconds = consumed
            self.remaining = left
        if not reply.get("ok"):
            return seconds
        measurement = reply.get("measurement", {})
        if self.domain == "hplc":
            if name == "set_method":
                self.hplc_flow = float(arguments["flow_mL_min"])
                self.hplc_run = float(arguments.get("run_min", 8))
            elif name == "run_injection":
                seconds = self.hplc_run * 60
            elif name in ("equilibrate", "flush_line"):
                flow = min(0.5, self.hplc_flow) if name == "flush_line" else self.hplc_flow
                seconds = float(arguments.get("column_volumes", 5)) * self.column_void_ml * 60 / flow
            elif name == "diagnose_or_purge":
                seconds = 60
        elif self.domain == "campaign":
            if name == "campaign_react":
                seconds = float(measurement.get("dwell_s", arguments["dwell_s"]))
            else:
                seconds = _CAMPAIGN_TOOL_S.get(name, seconds)
        elif self.domain == "potentiostat":
            if name == "run_cv":
                seconds = _series_last(measurement.get("time_s")) or seconds
            elif name == "run_eis":
                seconds = 45
        elif self.domain == "screencheck" and name == "start_run":
            seconds = 120
        return seconds
