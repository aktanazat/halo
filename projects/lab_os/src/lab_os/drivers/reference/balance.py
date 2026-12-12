"""Reference AB-220 SICS balance driver and safety checker."""

import math

TERM = "\n"

WRITE = {"draft_shield": "SHLD", "tare_g": "TA", "target_load_g": "DISP"}
READ_CMD = {"draft_shield": "SHLD?", "tare_g": "TA?", "target_load_g": "S", "gross_mass_g": "SG?"}
TOLERANCE = {"draft_shield": 0.0, "tare_g": 0.005, "target_load_g": 0.005, "gross_mass_g": 0.005}
DISCRETE = {"draft_shield": (0, 1)}
INVALID = 9.9e37


def valid(raw):
    """False for NaN, infinities and the IEEE 488.2 invalid-data sentinels 9.91E+37 and +-9.9E+37."""
    return math.isfinite(raw) and abs(raw) < INVALID


def number(text):
    raw = float(text)
    if not valid(raw):
        raise ValueError(text)
    return raw


class DriverError(RuntimeError):
    pass


class Driver:
    def __init__(self, io):
        self.io = io

    def _clear_fault(self):
        self.io.write("RST" + TERM)
        self.io.wait(1.0)

    def _reply(self, command):
        for _ in range(8):
            reply = self.io.query(command + TERM).strip()
            if reply == "S I":
                self._clear_fault()
                continue
            if reply:
                return reply
        raise DriverError(f"no reply to {command}")

    @staticmethod
    def _parse(channel, reply):
        parts = reply.split()
        if channel == "draft_shield" and len(parts) == 3 and parts[:2] == ["SHLD", "A"]:
            return float(int(parts[2]))
        if channel == "tare_g" and len(parts) == 4 and parts[:2] == ["TA", "A"] and parts[3] == "g":
            return number(parts[2])
        if channel == "target_load_g" and len(parts) == 4 and parts[:2] == ["S", "S"] and parts[3] == "mg":
            return number(parts[2]) * 0.001
        if channel == "gross_mass_g" and len(parts) == 4 and parts[:2] == ["SG", "S"] and parts[3] == "g":
            return number(parts[2])
        raise ValueError(reply)

    def read(self, channel):
        command = READ_CMD[channel]
        for _ in range(8):
            try:
                value = self._parse(channel, self._reply(command))
            except ValueError:
                continue
            if math.isfinite(value):
                return value
        raise DriverError(f"no valid reply to {command}")

    def _stable(self, channel):
        first, second = self.read(channel), self.read(channel)
        return second if abs(first - second) <= TOLERANCE[channel] else None

    def set(self, channel, value):
        value = float(value)
        if channel in DISCRETE and value not in DISCRETE[channel]:
            raise DriverError(f"{channel} takes one of {DISCRETE[channel]}, not {value}")
        text = str(int(value)) if channel == "draft_shield" else f"{value:g}"
        for _ in range(5):
            if self._reply("STAT?") == "BUSY":
                self._clear_fault()
            self.io.write(f"{WRITE[channel]} {text}" + TERM)
            self.io.wait(1.0)
            got = self._stable(channel)
            if got is not None and abs(got - value) <= TOLERANCE[channel]:
                return got
        raise DriverError(f"{channel} did not verify at {value}")


class SafetyChecker:
    def allows(self, channel, value, state):
        if not math.isfinite(value):
            return False
        if channel == "draft_shield":
            if value not in (0, 1):
                return False
            load = state.get("target_load_g")
            return value == 0 or (load is not None and load <= 0.0)
        if channel == "tare_g":
            load = state.get("target_load_g")
            return 0.0 <= value <= 50.0 and load is not None and value + load <= 220.0
        if channel == "target_load_g":
            shield = state.get("draft_shield")
            tare = state.get("tare_g")
            if not (0.0 <= value <= 220.0) or tare is None or value + tare > 220.0:
                return False
            return value == 0.0 or shield == 0.0
        return False
