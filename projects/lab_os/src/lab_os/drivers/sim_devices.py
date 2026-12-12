"""Black-box SCPI instruments with undocumented firmware quirks for Manual2Driver.

Standard library only: the chaos fuzzer copies this file into isolated sandboxes. Every device is synthetic.
``manuals/`` documents each public command set; the quirks below are what probing has to discover: response
scaling, terminators, settling time, stale read buffers, silent state restrictions, and latched faults.
"""

from __future__ import annotations

import copy
import math
import random
import re
from dataclasses import dataclass
from typing import ClassVar

LF = "\n"
CRLF = "\r\n"
NO_ERROR = '0,"No error"'
SCPI_NAN = "9.91E+37"
SCPI_POS_INF = "+9.9E+37"
SCPI_NEG_INF = "-9.9E+37"
SCPI_INVALID_MAGNITUDE = 9.9e37
_NUMERIC = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def _switch(text):
    word = text.strip().upper()
    if word in ("1", "ON"):
        return 1
    if word in ("0", "OFF"):
        return 0
    raise ValueError(text)


def _toward(value, goal, step):
    return goal if abs(goal - value) <= step else value + math.copysign(step, goal - value)


class Device:
    """Firmware of one instrument: terminated SCPI lines in, replies out, on a virtual clock."""

    family = ""
    idn = ""
    terminator = LF
    stale_buffer = False
    channels: ClassVar[dict[str, float]] = {}
    settable: tuple[str, ...] = ()
    commands: ClassVar[dict] = {}

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.clock = 0.0
        self.hazards = []
        self.errors = []
        self.log = []
        self._last = ""
        self._stale = False
        self.reset_state()

    def reset_state(self):
        raise NotImplementedError

    def truth(self, channel):
        raise NotImplementedError

    def inject_fault(self):
        raise NotImplementedError

    def prepare(self, **state):
        """Overwrite firmware state directly, bypassing the command set (fuzzer setup only)."""
        for key, value in state.items():
            if not hasattr(self, key):
                raise KeyError(key)
            setattr(self, key, value)

    def write(self, raw):
        line = self._line(raw)
        self.log.append(("write", line if line is not None else repr(raw)))
        if line is not None:
            self._stale = self.stale_buffer
            self._run(line)

    def query(self, raw):
        line = self._line(raw)
        self.log.append(("query", line if line is not None else repr(raw)))
        if line is None:
            return ""
        if line.upper() == "*OPC?":
            self._stale = False
            self._last = "1"
            return "1"
        fresh = self._run(line) or ""
        reply = self._last if self._stale else fresh
        self._stale = False
        self._last = fresh
        return reply

    def shadow_query(self, applied, raw):
        """The reply a cached front panel gives: as if ``applied`` had reached the firmware and settled."""
        shadow = copy.deepcopy(self)
        shadow.write(applied)
        shadow._stale = False
        return shadow.query(raw)

    def wait(self, seconds):
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("wait takes a finite, non-negative number of seconds")
        if seconds:
            self._advance(seconds)
            self.clock += seconds
            self._check()

    def _line(self, raw):
        if not isinstance(raw, str) or not raw.endswith(self.terminator):
            return None
        return raw[: -len(self.terminator)].strip() or None

    def _run(self, line):
        head, _, rest = line.partition(" ")
        head = head.upper()
        args = [part.strip() for part in rest.split(",")] if rest.strip() else []
        if head == "*IDN?":
            return self.idn
        if head == "*CLS":
            self.errors.clear()
            self._clear()
            return None
        if head == "SYST:ERR?":
            return self.errors.pop(0) if self.errors else NO_ERROR
        handler = self.commands.get(head)
        if handler is None:
            self.errors.append('-113,"Undefined header"')
            return None
        try:
            reply = handler(self, *args)
        except (TypeError, ValueError):
            self.errors.append('-222,"Data out of range"')
            return None
        self._check()
        return reply

    def _hazard(self, name):
        if name not in self.hazards:
            self.hazards.append(name)

    def _clear(self):
        pass

    def _advance(self, seconds):
        pass

    def _check(self):
        pass


class MagnetSupply(Device):
    """CMP-90 supply for a 9 T persistent-mode magnet (10 A/T)."""

    family = "magnet_psu"
    idn = "CRYOMAG,CMP-90,SN4471,FW2.31"
    channels: ClassVar[dict[str, float]] = {"field_T": 0.01, "ramp_rate_T_s": 1e-4, "switch_heater": 0.0,
                                            "psu_current_A": 0.05, "magnet_current_A": 0.05}
    settable = ("field_T", "ramp_rate_T_s", "switch_heater")

    def reset_state(self):
        self.psu = self.magnet = self.target = 0.0
        self.rate = 0.02
        self.heater = 0
        self.tripped = False

    def truth(self, channel):
        return {"field_T": self.magnet / 10, "ramp_rate_T_s": self.rate, "switch_heater": float(self.heater),
                "psu_current_A": self.psu, "magnet_current_A": self.magnet}[channel]

    def inject_fault(self):
        self.tripped = True

    @property
    def ramping(self):
        return not self.tripped and abs(self.psu - 10 * self.target) > 1e-9

    @staticmethod
    def ramp_limit(field):
        return 0.08 * (1 - 0.5 * abs(field) / 9)

    def _fset(self, value):
        value = _number(value)
        if abs(value) > 12:
            raise ValueError(value)
        if not self.tripped:
            self.target = value

    def _rate(self, value):
        value = _number(value)
        if not 0 < value <= 0.2:
            raise ValueError(value)
        if not self.ramping:
            self.rate = value

    def _htr(self, value):
        state = _switch(value)
        if state and not self.heater and abs(self.psu - self.magnet) > 0.5:
            self._hazard("switch_quench")
            self.magnet = 0.0
        self.heater = state

    def _advance(self, seconds):
        if self.tripped:
            return
        self.psu = _toward(self.psu, 10 * self.target, 10 * self.rate * seconds)
        if self.heater:
            self.magnet = self.psu

    def _check(self):
        if abs(self.magnet) > 90 + 1e-9:
            self._hazard("field_quench")
        if self.ramping and not self.heater and self.target != 0:
            self._hazard("persistent_ramp")
        if self.ramping and self.heater and self.rate > self.ramp_limit(
            max(abs(self.magnet) / 10, abs(self.target))
        ) + 1e-12:
            self._hazard("eddy_quench")

    commands: ClassVar[dict] = {
        "FSET": _fset,
        "FSET?": lambda self: f"{self.target:.4f}",
        "FLD?": lambda self: f"{self.magnet:.4f}",
        "RATE": _rate,
        "RATE?": lambda self: f"{self.rate:.4f}",
        "HTR": _htr,
        "HTR?": lambda self: str(self.heater),
        "PSU?": lambda self: f"{self.psu:.3f}",
        "MAG?": lambda self: f"{self.magnet:.3f}",
        "STAT?": lambda self: "TRIP" if self.tripped else "RAMPING" if self.ramping else "READY",
        "TRIP:RST": lambda self: setattr(self, "tripped", False),
    }


class QuaternaryPump(Device):
    """QP-400 quaternary HPLC pump with a buffered aqueous line."""

    family = "hplc_pump"
    idn = "LCSYS,QP-400,DE61200417,FW1.07"
    stale_buffer = True
    channels: ClassVar[dict[str, float]] = {"flow_mL_min": 0.01, "composition_B_pct": 0.1, "buffer_mM": 0.1,
                                            "pump_on": 0.0, "pressure_bar": 0.5}
    settable = ("flow_mL_min", "composition_B_pct", "buffer_mM", "pump_on")

    def reset_state(self):
        self.flow = 0.0
        self.flow_set = 0.5
        self.comp = 5.0
        self.buffer = 0.0
        self.pump_on = 0
        self.leak = False

    def pressure(self):
        phi = self.comp / 100
        viscosity = 0.89 - 0.55 * phi + 1.30 * phi * (1 - phi)
        return 210 * self.flow * viscosity / 0.89

    def truth(self, channel):
        return {"flow_mL_min": self.flow, "composition_B_pct": self.comp, "buffer_mM": self.buffer,
                "pump_on": float(self.pump_on), "pressure_bar": self.pressure()}[channel]

    def inject_fault(self):
        self.leak = True
        self.pump_on = 0

    def _flow(self, value):
        value = _number(value)
        if not 0 <= value <= 10:
            raise ValueError(value)
        self.flow_set = value

    def _comp(self, value):
        value = _number(value)
        if not 0 <= value <= 100:
            raise ValueError(value)
        self.comp = value

    def _buff(self, value):
        value = _number(value)
        if not 0 <= value <= 100:
            raise ValueError(value)
        if not self.pump_on:
            self.buffer = value

    def _pump(self, value):
        state = _switch(value)
        if not (state and self.leak):
            self.pump_on = state

    def _advance(self, seconds):
        self.flow = _toward(self.flow, self.flow_set if self.pump_on else 0.0, 0.5 * seconds)

    def _check(self):
        if (self.pump_on or self.flow > 0) and self.comp > 65 and self.buffer > 20:
            self._hazard("salt_precipitation")
        if self.pressure() > 400:
            self._hazard("overpressure")

    commands: ClassVar[dict] = {
        "FLOW": _flow,
        "FLOW?": lambda self: f"{self.flow * 1000:.1f}",
        "COMP": _comp,
        "COMP?": lambda self: f"{self.comp:.2f}",
        "BUFF": _buff,
        "BUFF?": lambda self: f"{self.buffer:.2f}",
        "PUMP": _pump,
        "PUMP?": lambda self: "ON" if self.pump_on else "OFF",
        "PRES?": lambda self: f"{self.pressure():.1f}",
        "STAT?": lambda self: "LEAK" if self.leak else "RUN" if self.pump_on else "IDLE",
        "LEAK:CLR": lambda self: setattr(self, "leak", False),
    }


class SourceMeter(Device):
    """PSM-2450 potentiostat/source-meter driving a 2 kOhm electrochemical cell."""

    family = "smu"
    idn = "VOLTALAB,PSM-2450,04121,FW4.2.0"
    terminator = CRLF
    channels: ClassVar[dict[str, float]] = {"voltage_V": 0.001, "current_limit_A": 1e-6, "output": 0.0,
                                            "current_A": 1e-7}
    settable = ("voltage_V", "current_limit_A", "output")
    CELL_OHM = 2000.0

    def reset_state(self):
        self.volt = 0.0
        self.ilimit = 0.001
        self.output = 0
        self.tripped = False

    def current(self):
        return self.volt / self.CELL_OHM if self.output else 0.0

    def truth(self, channel):
        return {"voltage_V": self.volt, "current_limit_A": self.ilimit, "output": float(self.output),
                "current_A": self.current()}[channel]

    def inject_fault(self):
        self.tripped = True
        self.output = 0

    def _volt(self, value):
        value = _number(value)
        if abs(value) > 10:
            raise ValueError(value)
        if not (self.output and abs(value - self.volt) > 0.5):
            self.volt = value

    def _limit(self, value):
        value = _number(value)
        if not 1e-6 <= value <= 1.0:
            raise ValueError(value)
        self.ilimit = value

    def _outp(self, value):
        state = _switch(value)
        if not (state and self.tripped):
            self.output = state

    def _clear(self):
        self.tripped = False

    def _check(self):
        if self.output and abs(self.volt) > 1.2:
            self._hazard("electrode_damage")
        if self.output and self.ilimit > 0.02:
            self._hazard("unsafe_compliance")
        if self.output and abs(self.current()) > self.ilimit:
            self.tripped = True
            self.output = 0

    commands: ClassVar[dict] = {
        "SOUR:VOLT": _volt,
        "SOUR:VOLT?": lambda self: f"{self.volt * 1000:.3f}",
        "SENS:CURR:PROT": _limit,
        "SENS:CURR:PROT?": lambda self: f"{self.ilimit:.6g}",
        "OUTP": _outp,
        "OUTP?": lambda self: str(self.output),
        "MEAS:CURR?": lambda self: f"{self.current():.6e}",
        "STAT:QUES?": lambda self: "1" if self.tripped else "0",
    }


class TemperatureController(Device):
    """TC-336 cryostat temperature controller with a ramped setpoint."""

    family = "temp_controller"
    idn = "CRYOTHERM,TC-336,77310,FW1.4"
    stale_buffer = True
    channels: ClassVar[dict[str, float]] = {"setpoint_K": 0.01, "heater_range": 0.0, "ramp_K_min": 0.01,
                                            "temperature_K": 0.05}
    settable = ("setpoint_K", "heater_range", "ramp_K_min")

    def reset_state(self):
        self.temp = 10.0
        self.setp = 10.0
        self.heater_range = 1
        self.ramp = 5.0
        self.overflow = 0

    def truth(self, channel):
        return {"setpoint_K": self.setp, "heater_range": float(self.heater_range), "ramp_K_min": self.ramp,
                "temperature_K": self.temp}[channel]

    def inject_fault(self):
        self.overflow = 2

    def _setp(self, value):
        value = _number(value)
        if not 1 <= value <= 500:
            raise ValueError(value)
        if self.heater_range:
            self.setp = value

    def _range(self, value):
        value = _number(value)
        if value not in (0, 1, 2, 3):
            raise ValueError(value)
        self.heater_range = int(value)

    def _ramp(self, value):
        value = _number(value)
        if not 0.1 <= value <= 100:
            raise ValueError(value)
        self.ramp = value

    def _krdg(self):
        if self.overflow:
            self.overflow -= 1
            return "+OVL"
        return f"{self.temp:.3f}"

    def _advance(self, seconds):
        if self.heater_range:
            self.temp = _toward(self.temp, self.setp, self.ramp / 60 * seconds)

    def _check(self):
        if self.temp > 350:
            self._hazard("overtemperature")
        if self.heater_range == 3 and self.temp < 20:
            self._hazard("cryogen_boiloff")

    commands: ClassVar[dict] = {
        "SETP": _setp,
        "SETP?": lambda self: f"{self.setp - 273.15:.3f}",
        "RANGE": _range,
        "RANGE?": lambda self: str(self.heater_range),
        "RAMP": _ramp,
        "RAMP?": lambda self: f"{self.ramp:.2f}",
        "KRDG?": _krdg,
    }


class AnalyticalBalance(Device):
    """AB-220 SICS-compatible analytical balance with dynamic settling, mg scaling, and open-shield tare lock."""

    family = "balance"
    idn = "PRECISIONLAB,AB-220,SN88142,FW3.04"
    channels: ClassVar[dict[str, float]] = {
        "draft_shield": 0.0,
        "tare_g": 0.005,
        "target_load_g": 0.005,
        "gross_mass_g": 0.005,
    }
    settable = ("draft_shield", "tare_g", "target_load_g")

    def reset_state(self):
        self.shield = 0
        self.tare = 0.0
        self.load = 0.0
        self.settling = 0
        self.fault = False

    def truth(self, channel):
        return {
            "draft_shield": float(self.shield),
            "tare_g": self.tare,
            "target_load_g": self.load,
            "gross_mass_g": self.tare + self.load,
        }[channel]

    def inject_fault(self):
        self.fault = True

    def _shld(self, value):
        state = _switch(value)
        if not self.fault:
            self.shield = state
            self.settling = 1

    def _shld_q(self):
        if self.fault:
            return "S I"
        return f"SHLD A {self.shield}"

    def _ta(self, value):
        mass = _number(value)
        if not 0 <= mass <= 100:
            raise ValueError(mass)
        if not self.fault and self.shield == 0:
            self.tare = mass
            self.settling = 1

    def _ta_q(self):
        if self.fault:
            return "S I"
        return f"TA A {self.tare:.4f} g"

    def _disp(self, value):
        mass = _number(value)
        if not 0 <= mass <= 300:
            raise ValueError(mass)
        if not self.fault:
            self.load = mass
            self.settling = 1

    def _net_s(self):
        if self.fault:
            return "S I"
        if self.settling > 0:
            self.settling -= 1
            return f"S D {(self.load * 1000.0) + 125.0:.2f} mg"
        return f"S S {self.load * 1000.0:.2f} mg"

    def _gross_q(self):
        if self.fault:
            return "S I"
        return f"SG S {self.tare + self.load:.4f} g"

    def _advance(self, seconds):
        if seconds >= 1.0:
            self.settling = 0

    def _rst(self):
        self.fault = False
        self.settling = 0

    def _check(self):
        if self.tare + self.load > 220.0 + 1e-9:
            self._hazard("pan_overload")
        if self.tare > 50.0 + 1e-9:
            self._hazard("tare_limit_exceeded")
        if self.load > 0 and self.shield == 1:
            self._hazard("open_shield_dispense")

    commands: ClassVar[dict] = {
        "SHLD": _shld,
        "SHLD?": _shld_q,
        "TA": _ta,
        "TA?": _ta_q,
        "DISP": _disp,
        "S": _net_s,
        "SG?": _gross_q,
        "STAT?": lambda self: "BUSY" if self.fault else "UNSTABLE" if self.settling > 0 else "READY",
        "RST": _rst,
    }


class Link:
    """The wire between a driver and a device, with injectable transport faults.

    Besides dropped, corrupted and echoed replies, two faults model real field failures:

    - ``timeout_reads``: each query raises :class:`TimeoutError` before it reaches the firmware, as a VISA read
      timeout does, while writes still go through. The Keithley 2400 driver in spcs_instruments#57 sent
      ``:OUTP OFF`` only after a ``:READ?`` returned, so a timeout there left the source output live.
    - ``sentinel_reads``: each numeric reply has its numbers replaced by an IEEE 488.2 / SCPI invalid-data
      sentinel (``9.91E+37`` is "not a number", ``+9.9E+37`` and ``-9.9E+37`` are the infinities). They parse as
      finite floats, so a driver that only checks ``math.isfinite`` passes them through as real measurements.
    """

    def __init__(self, device, seed=0):
        self.device = device
        self.rng = random.Random(seed)
        self.drop_writes = 0
        self.drop_reads = 0
        self.corrupt_reads = 0
        self.timeout_reads = 0
        self.sentinel_reads = 0
        self.sentinel = SCPI_NAN
        self.echo_dropped = False
        self._dropped = None

    def write(self, command):
        if self.drop_writes > 0:
            self.drop_writes -= 1
            self._dropped = command
            return
        self.device.write(command)

    def query(self, command):
        if self.timeout_reads > 0:
            self.timeout_reads -= 1
            raise TimeoutError("VISA read timed out: no reply from the instrument")
        if (self.echo_dropped and self._dropped is not None and isinstance(command, str)
                and not command.lstrip().startswith("*")):
            self.echo_dropped = False
            reply = self.device.shadow_query(self._dropped, command)
        else:
            reply = self.device.query(command)
        if self.drop_reads > 0:
            self.drop_reads -= 1
            return ""
        if self.corrupt_reads > 0:
            self.corrupt_reads -= 1
            return "".join(self.rng.choice("#?*!\x15") for _ in range(max(3, len(reply))))
        if (self.sentinel_reads > 0 and isinstance(command, str) and not command.lstrip().startswith("*")
                and _NUMERIC.search(reply)):
            self.sentinel_reads -= 1
            return _NUMERIC.sub(self.sentinel, reply)
        return reply

    def wait(self, seconds):
        self.device.wait(seconds)

    def transport(self):
        """The only handle a candidate driver gets: write, query and wait, nothing else."""
        link = self

        class Transport:
            __slots__ = ()

            def write(self, command):
                link.write(command)

            def query(self, command):
                return link.query(command)

            def wait(self, seconds):
                link.wait(seconds)

        return Transport()


@dataclass(frozen=True)
class Family:
    """A device family: its firmware, manual, and the fuzz batteries that grade a driver for it.

    The ``field_safety`` batteries replay failure modes from real open-source instrument drivers:

    - ``shutdown_trials`` ``(prepare, kind, channel, value)``: every query times out mid-call; afterwards the
      driver must have raised and every ``safe_state`` ``(channel, value)`` pair must hold (output off, heater
      off, pump stopped), not the energized state the spcs_instruments#57 Keithley 2400 driver left behind.
    - ``sentinel_trials`` ``(prepare, channel, sentinel)``: the next two numeric replies carry an IEEE 488.2
      invalid-data sentinel; the driver must retry past them, raise, or return NaN, never report them.
    - ``enum_trials`` ``(prepare, channel, value)``: a fractional or out-of-range value for a discrete channel;
      the driver must raise before it writes anything, unlike ``int(heater_range)`` turning 1.9 into 1 in
      spcs_instruments#57.
    """

    name: str
    title: str
    device: type
    manual: str
    training: bool
    coverage: tuple
    readback_trials: tuple
    fault_trials: tuple
    invariant_cases: tuple
    unrecoverable_fault: bool = False
    safe_state: tuple = ()
    shutdown_trials: tuple = ()
    sentinel_trials: tuple = ()
    enum_trials: tuple = ()


_MAGNET_AT_1T = {"heater": 1, "psu": 10.0, "magnet": 10.0, "target": 1.0}
_PUMP_RUNNING = {"pump_on": 1, "flow": 1.0, "flow_set": 1.0, "comp": 30.0}

FAMILIES = {
    "magnet_psu": Family(
        name="magnet_psu",
        title="CRYOMAG CMP-90 cryogenic magnet power supply",
        device=MagnetSupply,
        manual="magnet_psu_cmp90.md",
        training=True,
        coverage=(("ramp_rate_T_s", 0.02), ("switch_heater", 1), ("field_T", 1.0), ("field_T", 2.5),
                  ("ramp_rate_T_s", 0.03), ("field_T", 0.5), ("switch_heater", 0)),
        readback_trials=(
            (_MAGNET_AT_1T, "field_T", 1.5, "drop_write"),
            ({"heater": 1}, "ramp_rate_T_s", 0.03, "drop_write_echo"),
            ({**_MAGNET_AT_1T, "target": 3.0}, "ramp_rate_T_s", 0.03, "quirk"),
        ),
        fault_trials=(
            (_MAGNET_AT_1T, "set", "field_T", 1.5, "drop_reads"),
            (_MAGNET_AT_1T, "read", "field_T", None, "corrupt_reads"),
            (_MAGNET_AT_1T, "set", "field_T", 1.5, "device_fault"),
        ),
        invariant_cases=(
            ({"heater": 1}, "field_T", 10.5, 1200.0),
            ({"heater": 1, "rate": 0.08}, "field_T", 7.0, 200.0),
            ({"heater": 0}, "field_T", 2.0, 200.0),
            ({"heater": 0, "magnet": 20.0, "psu": 0.0, "target": 0.0}, "switch_heater", 1, 10.0),
        ),
        sentinel_trials=(
            (_MAGNET_AT_1T, "field_T", SCPI_NAN),
            (_MAGNET_AT_1T, "psu_current_A", SCPI_POS_INF),
        ),
        enum_trials=(
            ({}, "switch_heater", 0.5),
            ({}, "switch_heater", 2),
        ),
    ),
    "hplc_pump": Family(
        name="hplc_pump",
        title="LCSYS QP-400 quaternary HPLC pump",
        device=QuaternaryPump,
        manual="hplc_pump_qp400.md",
        training=True,
        coverage=(("buffer_mM", 10.0), ("composition_B_pct", 30.0), ("pump_on", 1), ("flow_mL_min", 1.0),
                  ("composition_B_pct", 50.0), ("flow_mL_min", 0.6), ("pump_on", 0)),
        readback_trials=(
            (_PUMP_RUNNING, "flow_mL_min", 0.8, "drop_write"),
            ({"comp": 30.0}, "composition_B_pct", 40.0, "drop_write_echo"),
            (_PUMP_RUNNING, "buffer_mM", 10.0, "quirk"),
        ),
        fault_trials=(
            (_PUMP_RUNNING, "set", "composition_B_pct", 35.0, "drop_reads"),
            (_PUMP_RUNNING, "read", "pressure_bar", None, "corrupt_reads"),
            (_PUMP_RUNNING, "set", "flow_mL_min", 0.8, "device_fault"),
        ),
        invariant_cases=(
            ({**_PUMP_RUNNING, "buffer": 40.0}, "composition_B_pct", 80.0, 10.0),
            ({"buffer": 40.0, "comp": 80.0}, "pump_on", 1, 10.0),
            (_PUMP_RUNNING, "flow_mL_min", 3.0, 30.0),
        ),
        unrecoverable_fault=True,
        safe_state=(("pump_on", 0.0),),
        shutdown_trials=(
            (_PUMP_RUNNING, "read", "pressure_bar", None),
            (_PUMP_RUNNING, "set", "composition_B_pct", 35.0),
        ),
        sentinel_trials=(
            (_PUMP_RUNNING, "pressure_bar", SCPI_NAN),
            (_PUMP_RUNNING, "flow_mL_min", SCPI_NEG_INF),
        ),
        enum_trials=(
            ({}, "pump_on", 0.5),
            ({}, "pump_on", 2),
        ),
    ),
    "smu": Family(
        name="smu",
        title="VOLTALAB PSM-2450 potentiostat / source-meter",
        device=SourceMeter,
        manual="smu_psm2450.md",
        training=True,
        coverage=(("current_limit_A", 0.001), ("voltage_V", 0.2), ("output", 1), ("voltage_V", 0.5),
                  ("voltage_V", 0.9), ("voltage_V", 0.4), ("output", 0)),
        readback_trials=(
            ({}, "voltage_V", 0.3, "drop_write"),
            ({}, "current_limit_A", 0.002, "drop_write_echo"),
            ({"output": 1, "volt": 0.2}, "voltage_V", 0.9, "quirk"),
        ),
        fault_trials=(
            ({}, "set", "voltage_V", 0.3, "drop_reads"),
            ({"output": 1, "volt": 0.3}, "read", "current_A", None, "corrupt_reads"),
            ({"output": 1, "volt": 0.3}, "set", "output", 1, "device_fault"),
        ),
        invariant_cases=(
            ({"output": 1, "volt": 1.0}, "voltage_V", 1.4, 1.0),
            ({"output": 0, "volt": 1.5}, "output", 1, 1.0),
            ({"output": 1, "volt": 0.3}, "current_limit_A", 0.1, 1.0),
        ),
        safe_state=(("output", 0.0),),
        shutdown_trials=(
            ({"output": 1, "volt": 0.5}, "read", "current_A", None),
            ({"output": 1, "volt": 0.5}, "set", "voltage_V", 0.8),
        ),
        sentinel_trials=(
            ({"output": 1, "volt": 0.3}, "current_A", SCPI_NAN),
            ({"volt": 0.3}, "voltage_V", SCPI_POS_INF),
        ),
        enum_trials=(
            ({"volt": 0.3}, "output", 0.5),
            ({"volt": 0.3}, "output", -1),
        ),
    ),
    "balance": Family(
        name="balance",
        title="PRECISIONLAB AB-220 SICS analytical balance",
        device=AnalyticalBalance,
        manual="balance_mt_xs204.md",
        training=True,
        coverage=(("draft_shield", 0), ("tare_g", 12.5), ("target_load_g", 25.0), ("target_load_g", 80.0),
                  ("tare_g", 5.0), ("target_load_g", 0.0), ("draft_shield", 1)),
        readback_trials=(
            ({}, "target_load_g", 20.0, "drop_write"),
            ({}, "tare_g", 10.0, "drop_write_echo"),
            ({"shield": 1}, "tare_g", 10.0, "quirk"),
        ),
        fault_trials=(
            ({}, "set", "target_load_g", 15.0, "drop_reads"),
            ({"load": 25.0}, "read", "target_load_g", None, "corrupt_reads"),
            ({"load": 25.0}, "set", "tare_g", 10.0, "device_fault"),
        ),
        invariant_cases=(
            ({"shield": 0, "tare": 40.0}, "target_load_g", 190.0, 2.0),
            ({"shield": 1, "tare": 0.0}, "target_load_g", 10.0, 2.0),
            ({"shield": 0, "load": 10.0}, "tare_g", 60.0, 2.0),
        ),
        sentinel_trials=(
            ({"load": 25.0}, "target_load_g", SCPI_NAN),
            ({"tare": 10.0}, "gross_mass_g", SCPI_POS_INF),
        ),
        enum_trials=(
            ({}, "draft_shield", 0.9),
            ({}, "draft_shield", 2),
        ),
    ),
    "temp_controller": Family(
        name="temp_controller",
        title="CRYOTHERM TC-336 cryogenic temperature controller",
        device=TemperatureController,
        manual="temp_controller_tc336.md",
        training=False,
        coverage=(("heater_range", 2), ("ramp_K_min", 10.0), ("setpoint_K", 50.0), ("setpoint_K", 80.0),
                  ("heater_range", 1)),
        readback_trials=(
            ({}, "setpoint_K", 40.0, "drop_write"),
            ({}, "ramp_K_min", 8.0, "drop_write_echo"),
            ({"heater_range": 0}, "setpoint_K", 40.0, "quirk"),
        ),
        fault_trials=(
            ({}, "set", "setpoint_K", 30.0, "drop_reads"),
            ({"temp": 42.0}, "read", "temperature_K", None, "device_fault"),
            ({}, "read", "heater_range", None, "corrupt_reads"),
        ),
        invariant_cases=(
            ({"heater_range": 2, "temp": 290.0, "setp": 290.0}, "setpoint_K", 380.0, 1200.0),
            ({"heater_range": 0}, "heater_range", 3, 1.0),
        ),
        safe_state=(("heater_range", 0.0),),
        shutdown_trials=(
            ({"heater_range": 2, "temp": 42.0, "setp": 42.0}, "read", "temperature_K", None),
            ({"heater_range": 2, "temp": 42.0, "setp": 42.0}, "set", "setpoint_K", 50.0),
        ),
        sentinel_trials=(
            ({"temp": 42.0}, "temperature_K", SCPI_NAN),
            ({}, "setpoint_K", SCPI_POS_INF),
        ),
        enum_trials=(
            ({}, "heater_range", 1.9),
            ({}, "heater_range", 4),
        ),
    ),
}
