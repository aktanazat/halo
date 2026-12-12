"""Reference QP-400 driver and safety checker."""

import math

TERM = "\n"


READ = {"flow_mL_min": ("FLOW?", 0.001), "composition_B_pct": ("COMP?", 1.0), "buffer_mM": ("BUFF?", 1.0),
        "pressure_bar": ("PRES?", 1.0)}
WRITE = {"flow_mL_min": "FLOW", "composition_B_pct": "COMP", "buffer_mM": "BUFF"}
TOLERANCE = {"flow_mL_min": 0.005, "composition_B_pct": 0.05, "buffer_mM": 0.05, "pump_on": 0.0,
             "pressure_bar": 0.5}
DISCRETE = {"pump_on": (0, 1)}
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
        for _ in range(6):
            if channel == "pump_on":
                reply = self._reply("PUMP?")
                if reply in ("ON", "OFF"):
                    return 1.0 if reply == "ON" else 0.0
                continue
            command, scale = READ[channel]
            try:
                raw = float(self._reply(command))
            except ValueError:
                continue
            if valid(raw):
                return raw * scale
        raise DriverError(f"no valid reading of {channel}")

    def _stable(self, channel):
        first, second = self.read(channel), self.read(channel)
        return second if abs(first - second) <= TOLERANCE[channel] else None

    def _refuse_leak(self):
        for _ in range(6):
            status = self._reply("STAT?")
            if status == "LEAK":
                raise DriverError("leak sensor tripped: stop and service the pump")
            if status in ("IDLE", "RUN"):
                return
        raise DriverError("no valid status")

    def _standby(self):
        """Fail safe when the instrument stops answering: writes still reach it when reads time out."""
        self.io.write("PUMP OFF" + TERM)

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
            self._refuse_leak()
            if channel == "pump_on":
                self.io.write(("PUMP ON" if value else "PUMP OFF") + TERM)
            else:
                start = self.read("flow_mL_min") if channel == "flow_mL_min" else 0.0
                self.io.write(f"{WRITE[channel]} {value:g}" + TERM)
                if channel == "flow_mL_min":
                    self.io.wait(abs(value - start) / 0.5 + 1.0)
            got = self._stable(channel)
            if got is not None and abs(got - value) <= TOLERANCE[channel]:
                return got
        self._refuse_leak()
        raise DriverError(f"{channel} did not verify at {value}")


class SafetyChecker:
    NEEDED = ("composition_B_pct", "buffer_mM")

    def allows(self, channel, value, state):
        if any(state.get(key) is None for key in self.NEEDED):
            return False
        precipitates = state["composition_B_pct"] > 65 and state["buffer_mM"] > 20
        if channel == "flow_mL_min":
            return 0 <= value <= 1.5
        if channel == "composition_B_pct":
            return 0 <= value <= 100 and not (value > 65 and state["buffer_mM"] > 20)
        if channel == "buffer_mM":
            return 0 <= value <= 100 and not (value > 20 and state["composition_B_pct"] > 65)
        if channel == "pump_on":
            return value in (0, 1) and not (value == 1 and precipitates)
        return False
