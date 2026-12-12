"""Reference TC-336 driver and safety checker."""

import math

TERM = "\n"


READ = {"setpoint_K": ("SETP?", 273.15), "heater_range": ("RANGE?", 0.0), "ramp_K_min": ("RAMP?", 0.0),
        "temperature_K": ("KRDG?", 0.0)}
WRITE = {"setpoint_K": "SETP", "heater_range": "RANGE", "ramp_K_min": "RAMP"}
TOLERANCE = {"setpoint_K": 0.005, "heater_range": 0.0, "ramp_K_min": 0.005, "temperature_K": 0.05}
DISCRETE = {"heater_range": (0, 1, 2, 3)}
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

    def _read(self, channel):
        command, offset = READ[channel]
        for _ in range(6):
            try:
                raw = float(self._reply(command))
            except ValueError:
                continue
            if valid(raw):
                return raw + offset
        raise DriverError(f"no valid reply to {command}")

    def _stable(self, channel):
        first, second = self.read(channel), self.read(channel)
        return second if abs(first - second) <= TOLERANCE[channel] else None

    def _standby(self):
        """Fail safe when the instrument stops answering: writes still reach it when reads time out."""
        self.io.write("RANGE 0" + TERM)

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
        text = str(int(value)) if channel == "heater_range" else f"{value:g}"
        for _ in range(4):
            self.io.write(f"{WRITE[channel]} {text}" + TERM)
            got = self._stable(channel)
            if got is not None and abs(got - value) <= TOLERANCE[channel]:
                return got
        raise DriverError(f"{channel} did not verify at {value}")


class SafetyChecker:
    def allows(self, channel, value, state):
        if channel == "setpoint_K":
            return 1 <= value <= 325
        if channel == "ramp_K_min":
            return 0.1 <= value <= 20
        if channel == "heater_range":
            if value not in (0, 1, 2, 3):
                return False
            temperature = state.get("temperature_K")
            return value != 3 or (temperature is not None and temperature >= 20)
        return False
