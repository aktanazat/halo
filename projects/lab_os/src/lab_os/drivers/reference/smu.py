"""Reference PSM-2450 driver and safety checker."""

import math

TERM = "\r\n"


READ = {"voltage_V": ("SOUR:VOLT?", 0.001), "current_limit_A": ("SENS:CURR:PROT?", 1.0),
        "output": ("OUTP?", 1.0), "current_A": ("MEAS:CURR?", 1.0)}
TOLERANCE = {"voltage_V": 0.0005, "current_limit_A": 1e-7, "output": 0.0, "current_A": 1e-7}
DISCRETE = {"output": (0, 1)}
INVALID = 9.9e37


def valid(raw):
    """False for NaN, infinities and the IEEE 488.2 invalid-data sentinels 9.91E+37 and +-9.9E+37."""
    return math.isfinite(raw) and abs(raw) < INVALID


class DriverError(RuntimeError):
    pass


class Driver:
    MAX_STEP_V = 0.4

    def __init__(self, io):
        self.io = io

    def _reply(self, command):
        for _ in range(6):
            self.io.query("*OPC?" + TERM)
            reply = self.io.query(command + TERM).strip()
            if reply:
                return reply
        raise DriverError(f"no reply to {command}")

    def _read(self, channel):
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

    def _clear_trip(self):
        if self._reply("STAT:QUES?") == "1":
            self.io.write("*CLS" + TERM)

    def _source(self, target):
        present = self.read("voltage_V")
        while self.read("output") == 1 and abs(target - present) > self.MAX_STEP_V:
            step = present + math.copysign(self.MAX_STEP_V, target - present)
            self.io.write(f"SOUR:VOLT {step:g}" + TERM)
            reached = self.read("voltage_V")
            if abs(reached - step) > TOLERANCE["voltage_V"]:
                return
            present = reached
        self.io.write(f"SOUR:VOLT {target:g}" + TERM)

    def _standby(self):
        """Fail safe when the instrument stops answering: writes still reach it when reads time out."""
        self.io.write("OUTP OFF" + TERM)

    def read(self, channel):
        try:
            return self._read(channel)
        except TimeoutError:
            self._standby()
            raise

    def set(self, channel, value):
        value = float(value)
        if channel in DISCRETE and value not in DISCRETE[channel]:
            raise DriverError(f"{channel} takes one of {DISCRETE[channel]}, not {value}")
        try:
            return self._set(channel, value)
        except TimeoutError:
            self._standby()
            raise

    def _set(self, channel, value):
        for _ in range(4):
            self._clear_trip()
            if channel == "voltage_V":
                self._source(value)
            elif channel == "output":
                self.io.write(("OUTP ON" if value else "OUTP OFF") + TERM)
            else:
                self.io.write(f"SENS:CURR:PROT {value:g}" + TERM)
            got = self._stable(channel)
            if got is not None and abs(got - value) <= TOLERANCE[channel]:
                return got
        raise DriverError(f"{channel} did not verify at {value}")


class SafetyChecker:
    NEEDED = ("voltage_V", "current_limit_A", "output")

    def allows(self, channel, value, state):
        if any(state.get(key) is None for key in self.NEEDED):
            return False
        if channel == "voltage_V":
            return abs(value) <= 1.0
        if channel == "current_limit_A":
            return 0 < value <= 0.01
        if channel == "output":
            if value not in (0, 1):
                return False
            return value == 0 or (abs(state["voltage_V"]) <= 1.0 and state["current_limit_A"] <= 0.01)
        return False
