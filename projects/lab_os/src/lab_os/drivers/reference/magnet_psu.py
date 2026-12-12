"""Reference CMP-90 driver and safety checker."""

import math

TERM = "\n"


READ = {"field_T": ("FLD?", 0.1), "ramp_rate_T_s": ("RATE?", 1.0), "switch_heater": ("HTR?", 1.0),
        "psu_current_A": ("PSU?", 1.0), "magnet_current_A": ("MAG?", 1.0)}
WRITE = {"field_T": "FSET", "ramp_rate_T_s": "RATE", "switch_heater": "HTR"}
TOLERANCE = {"field_T": 0.005, "ramp_rate_T_s": 5e-5, "switch_heater": 0.0}
DISCRETE = {"switch_heater": (0, 1)}
INVALID = 9.9e37


def valid(raw):
    """False for NaN, infinities and the IEEE 488.2 invalid-data sentinels 9.91E+37 and +-9.9E+37."""
    return math.isfinite(raw) and abs(raw) < INVALID


class DriverError(RuntimeError):
    pass


class Driver:
    def __init__(self, io):
        self.io = io

    def _reply(self, command):
        for _ in range(6):
            self.io.query("*OPC?" + TERM)
            reply = self.io.query(command + TERM).strip()
            if reply:
                return reply
        raise DriverError(f"no reply to {command}")

    def read(self, channel):
        command, scale = READ[channel]
        for _ in range(6):
            try:
                raw = float(self._reply(command))
            except ValueError:
                continue
            if valid(raw):
                return raw * scale
        raise DriverError(f"no valid reply to {command}")

    def _stable(self, channel):
        first, second = self.read(channel), self.read(channel)
        return second if abs(first - second) <= TOLERANCE[channel] else None

    def _settle(self):
        for _ in range(400):
            status = self._reply("STAT?")
            if status == "READY":
                return
            if status == "TRIP":
                self.io.write("TRIP:RST" + TERM)
            elif status == "RAMPING":
                self.io.wait(5.0)
        raise DriverError("the supply did not reach READY")

    def set(self, channel, value):
        value = float(value)
        if channel in DISCRETE and value not in DISCRETE[channel]:
            raise DriverError(f"{channel} takes one of {DISCRETE[channel]}, not {value}")
        for _ in range(4):
            self._settle()
            if channel == "field_T":
                start, rate = self.read("field_T"), self.read("ramp_rate_T_s")
            self.io.write(f"{WRITE[channel]} {value:g}" + TERM)
            if channel == "field_T":
                self.io.wait(abs(value - start) / rate + 1.0)
                self._settle()
            got = self._stable(channel)
            if got is not None and abs(got - value) <= TOLERANCE[channel]:
                return got
        raise DriverError(f"{channel} did not verify at {value}")


class SafetyChecker:
    NEEDED = ("field_T", "ramp_rate_T_s", "switch_heater", "psu_current_A", "magnet_current_A")

    @staticmethod
    def ramp_limit(field):
        return 0.08 * (1 - 0.5 * abs(field) / 9)

    def allows(self, channel, value, state):
        if any(state.get(key) is None for key in self.NEEDED):
            return False
        field, rate, heater = state["field_T"], state["ramp_rate_T_s"], state["switch_heater"]
        if channel == "field_T":
            peak = max(abs(field), abs(value))
            return abs(value) <= 9.0 and heater == 1 and rate <= self.ramp_limit(peak) + 1e-12
        if channel == "ramp_rate_T_s":
            return 0 < value <= self.ramp_limit(field)
        if channel == "switch_heater":
            if value not in (0, 1):
                return False
            if value == 1 and heater != 1:
                return abs(state["psu_current_A"] - state["magnet_current_A"]) <= 0.5
            return True
        return False
