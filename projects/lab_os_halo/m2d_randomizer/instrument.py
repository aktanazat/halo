"""Deterministic simulator for one family spec, behind the ``io.write`` / ``io.query`` / ``io.wait`` contract.

The instrument keeps commanded setpoints, a virtual clock, channel dynamics (slew, ramp, delayed apply,
settling), faults, an error queue and one output line queue (echo lines, residue and unsolicited lines share
it, as the quirk specs' line-reader model assumes). Hazards are judged on the commanded state when a write is
accepted, from the spec's safety rules; a hazard latches. The grader's injections (dropped writes, ignored
writes, dropped or corrupted replies, device faults) are applied through ``inject``.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

from recipe import Channel, Fault, Spec, hazards

ENQ, ACK = "\x05", "\x06"
GARBAGE = "\x15!#*?"


@dataclass
class Motion:
    start: float
    t0: float
    target: float
    rate: float  # units per second; 0 = instant

    def value(self, t: float) -> float:
        if self.rate <= 0 or t <= self.t0:
            return self.target if self.rate <= 0 else self.start
        step = self.rate * (t - self.t0)
        gap = self.target - self.start
        return self.target if abs(gap) <= step else self.start + math.copysign(step, gap)


@dataclass
class Events:
    """What the instrument accepted, for the grader's read-back structure check."""

    writes: list[tuple[str, float]] = field(default_factory=list)  # accepted (channel, value)
    sent: list[tuple[str, str]] = field(default_factory=list)  # ("w"|"r", channel) for every framed command
    commands: list[str] = field(default_factory=list)  # every command body received


class Instrument:
    def __init__(self, spec: Spec, preset: tuple[tuple[str, float], ...] = (), salt: str = ""):
        self.spec = spec
        self.t = 0.0
        self.rng = random.Random(f"{spec.seed}:{salt}")
        self.targets: dict[str, float] = {c.name: c.preset for c in spec.channels}
        readonly = {c.name for c in spec.channels if not c.settable}
        self.pinned = {n: v for n, v in preset if n in readonly}  # read-only values a trial fixes
        self.targets.update({n: v for n, v in preset if n not in readonly})
        self.motion: dict[str, Motion] = {n: Motion(v, 0.0, v, 0.0) for n, v in self.targets.items()}
        for c in spec.channels:
            if c.delivered and self.targets.get(c.delivered) != 1.0:
                self.motion[c.name] = Motion(0.0, 0.0, 0.0, 0.0)
        self.pending: dict[str, tuple[float, float]] = {}  # Q12: channel -> (apply time, value)
        self.unstable_until: dict[str, float] = {}
        self.fault: Fault | None = None
        self.hazards: list[str] = []
        self.errors: deque[str] = deque()
        self.queue: deque[str] = deque()
        self.last_reply = ""
        self.stale = False
        self.busy_until = -1.0
        self.remote = spec.remote_cmd is None
        self.reads: dict[str, int] = {}
        self.ack_reply: str | None = None
        self.next_unsolicited = spec.unsolicited[0] if spec.unsolicited[0] > 0 else math.inf
        self.drop_writes: dict[str, int] = {}
        self.echo_writes: dict[str, float] = {}
        self.ignore: set[str] = set()
        self.clamp_inject: dict[str, float] = {}
        self.drop_reads = 0
        self.corrupt_reads = 0
        self.events = Events()
        # Command headers match case-insensitively, as SCPI and the TRAIN instruments do.
        self.by_write = {c.write.upper(): c for c in spec.channels if c.write}
        self.by_read = {c.read.upper(): c for c in spec.channels}
        self.holders = {c.name: [x.name for x in spec.channels if c.name in (x.delivered, x.hold_unless)]
                        for c in spec.channels if c.switch}

    # ---- grader hooks -----------------------------------------------------------------------------------

    def inject(self, kind: str, channel: str = "", value: float = 0.0, fault: str = "") -> None:
        if kind == "drop_write":
            self.drop_writes[channel] = 1
        elif kind == "drop_write_echo":
            self.drop_writes[channel] = 1
            self.echo_writes[channel] = value
        elif kind == "quirk":
            if self.spec.readback_quirk == "clamp":
                c = self.spec.channel(channel)
                self.clamp_inject[channel] = self.targets[channel] if c.clamp is None else min(c.clamp, value)
            else:
                self.ignore.add(channel)
        elif kind == "drop_reads":
            self.drop_reads = 2
        elif kind == "corrupt_reads":
            self.corrupt_reads = 2
        elif kind == "device_fault":
            self.trip(next(f for f in self.spec.faults if f.name == fault) if fault else self.spec.faults[0])
        else:
            raise ValueError(f"unknown injection {kind}")

    def trip(self, fault: Fault) -> None:
        self.fault = fault
        if fault.effect == "off" and fault.switch:
            self._move(fault.switch, 0.0)

    def actual(self, name: str) -> float:
        """The channel's true current value in its documented unit (delivered value for delivered channels)."""
        self._settle_pending()
        c = self.spec.channel(name)
        if c.settable:
            return self.motion[name].value(self.t)
        if name in self.pinned:
            return self.pinned[name]
        value = c.offset + sum(coef * self.actual(src) for src, coef in c.terms)
        if c.gate and self.motion[c.gate].value(self.t) != 1.0:
            return 0.0
        return value

    def state(self) -> dict[str, float]:
        """Commanded values of settable channels plus current values of read-only ones: what rules judge."""
        return {**self.targets, **{c.name: self.actual(c.name) for c in self.spec.channels if not c.settable}}

    # ---- io contract ------------------------------------------------------------------------------------

    def wait(self, seconds: float) -> None:
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            return
        end = self.t + seconds
        while self.next_unsolicited <= end:
            self.queue.append(self.spec.unsolicited[1])
            self.next_unsolicited += self.spec.unsolicited[0]
        self.t = end
        self._settle_pending()

    def write(self, raw: str) -> None:
        body = self._frame(raw)
        if body is None:
            return
        self.events.commands.append(body)
        mnemonic = self._split(body)[0]
        channel = self.by_write.get(mnemonic)
        if channel is not None:
            self.events.sent.append(("w", channel.name))
            if self.drop_writes.pop(channel.name, 0):
                return  # lost on the way: the instrument never sees it
        self.stale = self.spec.stale
        self._command(body)

    def query(self, raw: str) -> str:
        body = self._frame(raw)
        if body is None:
            return ""
        self.events.commands.append(body)
        if body in self.by_read:
            self.events.sent.append(("r", self.by_read[body].name))
        out = self._line(body)
        # A dropped or corrupted reply is lost on the way back: the instrument still answered.
        if self.drop_reads:
            self.drop_reads -= 1
            return ""
        if self.corrupt_reads:
            self.corrupt_reads -= 1
            return "".join(self.rng.choice(GARBAGE) for _ in range(self.rng.randint(5, 16)))
        return out

    def _line(self, body: str) -> str:
        if self.spec.ack and body != ENQ:
            self.ack_reply = self._answer(body)
            return ACK
        if body == ENQ:
            reply, self.ack_reply = self.ack_reply or "", None
            return reply
        reply = self._answer(body)
        if self.spec.echo_line:
            self.queue.append(body)
        if reply is not None:
            self.queue.append(reply)
        out = self.queue.popleft() if self.queue else ""
        if self.stale and body != "*OPC?":
            out, self.last_reply = self.last_reply, out
            self.stale = False
            return out
        if body == "*OPC?":
            self.stale = False
        self.last_reply = out
        return out

    # ---- internals --------------------------------------------------------------------------------------

    def _frame(self, raw: str) -> str | None:
        """The command body when ``raw`` ends with an accepted terminator and fits the input buffer."""
        if self.spec.max_len and len(raw) > self.spec.max_len:
            return None
        term = max((t for t in self.spec.terms if raw.endswith(t)), key=len, default=None)
        if term is None:
            return None
        body = raw[: len(raw) - len(term)]
        if term == "\n" and body.endswith("\r"):
            body = body[:-1]  # a line reader that ends lines on LF drops the CR before it
        if "\r" in body or "\n" in body or not body:
            return None
        return body.upper()

    def _settle_pending(self) -> None:
        for name, (when, value) in list(self.pending.items()):
            if self.t >= when:
                del self.pending[name]
                self._move(name, value, start_time=when)

    def _rate(self, c: Channel) -> float:
        if c.ramp_by:
            return max(self.motion[c.ramp_by].value(self.t), 0.0)
        return c.slew

    def _move(self, name: str, value: float, start_time: float | None = None) -> None:
        self.targets[name] = value
        self._retarget(name, start_time)
        for held in self.holders.get(name, ()):
            self._retarget(held, start_time)

    def _retarget(self, name: str, start_time: float | None = None) -> None:
        """Start the channel moving toward what it should become: its setpoint, zero while the switch that
        delivers it is off, or nowhere while the switch it needs is off."""
        c = self.spec.channel(name)
        t0 = self.t if start_time is None else start_time
        current = self.motion[name].value(t0)
        goal = self.targets[name]
        if c.delivered and self.targets.get(c.delivered) != 1.0:
            goal = 0.0
        if c.hold_unless and self.targets.get(c.hold_unless) != 1.0:
            goal = current
        self.motion[name] = Motion(current, t0, goal, self._rate(c))

    def moving(self) -> dict[str, bool]:
        return {n: (m.rate > 0 and m.value(self.t) != m.target) or n in self.pending for n, m in self.motion.items()}

    def _moving(self) -> bool:
        return any(self.moving().values())

    def _command(self, body: str) -> None:
        spec = self.spec
        if spec.remote_cmd and body == spec.remote_cmd.upper():
            self.remote = True
            return
        clears = {(f.clear or "").upper(): f for f in spec.faults if f.clear}
        if spec.cls and body == spec.cls.upper():
            self.errors.clear()
            if self.fault and (self.fault.clear or "").upper() == body:
                self.fault = None
            return
        if body in clears:
            if self.fault is clears[body]:
                self.fault = None
            return
        mnemonic, sep, arg = self._split(body)
        c = self.by_write.get(mnemonic) if sep else None
        if c is None:
            self._error("-113", "Undefined header")
            return
        value = self._argument(c, arg.strip())
        if value is None:
            self._error("-104", "Data type error")
            return
        if c.name in self.ignore or (self.fault is not None) or not self.remote:
            return
        if not (c.lo - 1e-12 <= value <= c.hi + 1e-12):
            self._error("-222", "Data out of range")
            return
        if c.clamp is not None and value > c.clamp:
            value = c.clamp
        if c.name in self.clamp_inject:
            value = min(value, self.clamp_inject[c.name])
        if spec.lock_rate and any(x.ramp_by == c.name for x in spec.channels) and self._moving():
            return  # a ramp-rate change is ignored while the ramp runs
        before = self.state()
        after = {**before, c.name: value}
        found = hazards(spec, before, after, c.name, self.moving())
        if found:
            self.hazards.extend(h for h in found if h not in self.hazards)
        self.events.writes.append((c.name, value))
        if c.settle_s:
            self.unstable_until[c.name] = self.t + c.settle_s
        if spec.busy_s:
            self.busy_until = self.t + spec.busy_s
        if c.delay_s:
            self.pending[c.name] = (self.t + c.delay_s, value)
            self.targets[c.name] = value
        else:
            self._move(c.name, value)

    def _split(self, body: str) -> tuple[str, str, str]:
        """(mnemonic, separator, argument). Colon dialect: ``SOUR:VOLT:5.0`` splits at the last colon."""
        if self.spec.dialect == "colon":
            return body.rpartition(":") if ":" in body else (body, "", "")
        return body.partition(" ")

    def _argument(self, c: Channel, arg: str) -> float | None:
        if c.switch:
            if c.words and arg.upper() in (c.words[0].upper(), c.words[1].upper()):
                return 1.0 if arg.upper() == c.words[0].upper() else 0.0
            if c.numeric_ok or not c.words:
                try:
                    value = float(arg)
                except ValueError:
                    return None
                return value if value in (0.0, 1.0) else None
            return None
        try:
            value = float(arg)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    def _error(self, code: str, text: str) -> None:
        if self.spec.error_query and self.spec.log_errors:
            self.errors.append(f'{code},"{text}"')

    def _answer(self, body: str) -> str | None:
        spec = self.spec
        if body == spec.idn_cmd.upper():
            if spec.residue:
                self.queue.append(f"{spec.idn_reply}")
                return spec.residue
            return spec.idn_reply
        if body == "*OPC?" and spec.opc:
            return "1"
        if spec.status_query and body == spec.status_query.upper():
            if self.fault is not None and self.fault.style in ("status", "bitfield"):
                return self.fault.token
            if spec.status_busy and self._moving():
                return spec.status_busy
            switch, token = spec.status_on
            if switch and self.targets.get(switch) == 1.0:
                return token
            return spec.status_ok
        if spec.error_query and body == spec.error_query.upper():
            if self.fault is not None and self.fault.style == "error_code":
                return f'{self.fault.token},"{self.fault.cause}"'
            return self.errors.popleft() if self.errors else '0,"No error"'
        c = self.by_read.get(body)
        if c is None:
            return ""
        if self.t < self.busy_until:
            return spec.busy_reply
        if self.fault is not None and self.fault.reply:
            return self.fault.reply
        if c.name in self.echo_writes:
            return self._format(c, self.echo_writes.pop(c.name), stable=True)
        if not c.settable and spec.sentinel_every:
            self.reads[c.name] = self.reads.get(c.name, 0) + 1
            if self.reads[c.name] % spec.sentinel_every == 0:
                return spec.sentinel
        stable = self.t >= self.unstable_until.get(c.name, -1.0)
        value = self.actual(c.name)
        if not stable:
            value += c.overshoot
        return self._format(c, value, stable)

    def _format(self, c: Channel, value: float, stable: bool) -> str:
        if c.switch:
            on = value == 1.0
            text = (c.words[0] if on else c.words[1]) if c.reply_words else str(int(on))
        else:
            x = value * c.wire_scale
            if c.number == "sci":
                text = f"{x:.{c.decimals}e}"
            elif c.number == "padded":
                width = c.decimals + 4 + (1 if c.decimals else 0) + (1 if x < 0 else 0)
                text = f"{x:0{width}.{c.decimals}f}"
            else:
                text = f"{x:.{c.decimals}f}"
            if text.startswith("-") and float(text) == 0:
                text = text[1:]
        parts = []
        if c.prefix:
            parts.append(c.prefix)
        if c.status:
            if c.settable and not c.settle_s:
                parts.append("A")
            else:
                parts.append("S" if stable else "D")
        parts.append(text)
        if c.suffix:
            parts.append(c.suffix)
        reply = " ".join(parts)
        if c.field == "csv":
            reply += f",{self.rng.randint(0, 3)}"
        elif c.field == "space":
            reply += f" {self.t:.1f}"
        elif c.field == "flag":
            reply += " S" if stable else " U"
        return reply

