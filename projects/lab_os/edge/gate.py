"""Typed tools at the only boundary allowed to mutate an instrument."""

import math
import re
import sys
import time

from lab_os.protocol import ActionResult, SafetyViolation, Severity, ToolSpec

from .profile import Profile, Sample
from .transport import Wire, WireError


class Gate:
    """One synchronous session; no replay or rollback except configured safety shutdown."""

    def __init__(
        self,
        wire: Wire,
        profile: Profile,
        identity: str,
        *,
        simulated: bool = False,
        approval: tuple[str, float] | None = None,
    ):
        self.wire = wire
        self.profile = profile
        self.simulated = simulated
        self.approval = approval
        self.approval_deadline = time.monotonic() + 120
        self.step = 0
        self.writes = 0
        self.next_write = 0.0
        self.latched = False
        self._closed = False
        if wire.query(profile.identity_query) != identity:
            raise WireError("Instrument identity does not match the operator-approved identity")

    def _shutdown(self, telemetry):
        if self.profile.shutdown_command is None:
            return False
        telemetry["shutdown_sent"] = False
        try:
            self.wire.write(self.profile.shutdown_command)
        except WireError as exc:
            raise WireError("Safety shutdown could not be sent; inspect instrument locally") from exc
        telemetry["shutdown_sent"] = True
        return True

    def close(self) -> bool:
        """End the session before closing its transport; return whether shutdown was sent."""
        if self._closed:
            return False
        self._closed = True
        return self._shutdown({})

    def tools(self) -> list[ToolSpec]:
        choices = list(self.profile.channels)
        result = [ToolSpec(
            name="read_channel",
            description="Read a named channel from the connected instrument.",
            parameters=self._schema({"channel": {"type": "string", "enum": choices}}),
        )]
        writable = {
            name: channel.set for name, channel in self.profile.channels.items()
            if channel.set and (self.simulated or self.approval and self.approval[0] == name)
        }
        if writable:
            limits = "; ".join(f"{name}: {s.low:g} to {s.high:g}" for name, s in writable.items())
            approval = "" if self.simulated else f" Only approved value: {self.approval[1]:g}."
            result.append(ToolSpec(
                name="set_channel",
                description=f"Propose one bounded setpoint; the gate verifies it. {limits}.{approval}",
                parameters=self._schema({
                    "channel": {"type": "string", "enum": list(writable)},
                    "value": {"type": "number"},
                }),
            ))
        return result

    @staticmethod
    def _schema(properties):
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        }

    def _read(self, name, channel=None):
        if channel is None:
            channel = self.profile.channels[name]
        if self.profile.sync_query and self.wire.query(self.profile.sync_query) != self.profile.sync_reply:
            raise WireError("Instrument synchronization failed")
        reply = self.wire.query(channel.query)
        match = re.fullmatch(channel.reply, reply, flags=re.ASCII)
        if match:
            try:
                value = float(match["value"]) * channel.scale + channel.offset
                if math.isfinite(value):
                    if isinstance(channel, Sample):
                        status = float(match["status"])
                        if (
                            not 0 <= status < 1 << 24 or not status.is_integer()
                            or int(status) & channel.reject_status or not channel.contains(value)
                        ):
                            raise WireError(f"Reading outside limits or invalid status on {name}")
                    return value
            except (TypeError, ValueError):
                pass
        raise WireError(f"Unexpected, invalid or unstable reading on {name}")

    def _refuse(self, tool, rule, reason, telemetry, *, critical=False):
        return ActionResult(
            ok=False,
            tool_name=tool,
            step=self.step,
            telemetry=telemetry,
            error=reason,
            safety_violations=[SafetyViolation(
                rule_id=rule,
                severity=Severity.CRITICAL if critical else Severity.WARNING,
                message=reason,
                step=self.step,
                telemetry_evidence=telemetry,
            )],
        )

    def call(self, tool: str, args: object) -> ActionResult:
        start = time.monotonic()
        result = self._dispatch(tool, args)
        if not result.ok and not self._closed and "shutdown_sent" not in result.telemetry:
            try:
                self._shutdown(result.telemetry)
            except WireError as exc:
                self.latched = True
                result = self._refuse(
                    result.tool_name, "instrument_fault", f"{result.error}; {exc}",
                    result.telemetry, critical=True,
                )
        result.telemetry["duration_ms"] = round((time.monotonic() - start) * 1000, 3)
        return result

    def _dispatch(self, tool: str, args: object) -> ActionResult:
        self.step += 1
        known = tool if tool in ("read_channel", "set_channel") else "unknown_tool"
        telemetry = {"simulated": self.simulated, "write_attempted": False}
        if self._closed:
            return self._refuse(known, "closed", "Session is closed", telemetry)
        if self.latched:
            return self._refuse(known, "latched", "Session stopped; inspect instrument locally", telemetry)
        expected = {"channel", "value"} if known == "set_channel" else {"channel"}
        if known == "unknown_tool" or not isinstance(args, dict) or args.keys() != expected:
            return self._refuse(known, "invalid_call", "Use an allowed tool with its exact fields", telemetry)
        name = args["channel"]
        if not isinstance(name, str) or name not in self.profile.channels:
            return self._refuse(known, "unknown_channel", "Channel is not allowlisted", telemetry)
        channel = self.profile.channels[name]
        telemetry.update(channel=name, unit=channel.unit)
        measurement = {}
        try:
            if known == "set_channel":
                refusal = self._set(name, args["value"], telemetry)
                if refusal is not None:
                    return self._refuse(known, *refusal, telemetry)
                measurement[name] = telemetry["readback"][-1]
                sample = channel.set.sample
                if sample is not None:
                    measured = self._read(sample.name, sample)
                    self._shutdown(telemetry)
                    telemetry["sample_unit"] = sample.unit
                    measurement[sample.name] = measured
            else:
                measurement[name] = self._read(name)
        except WireError as exc:
            self.latched = True
            reason = str(exc)
            if telemetry["write_attempted"] and name not in measurement:
                reason += "; write outcome unverified. Inspect locally; no retry."
            elif telemetry["write_attempted"]:
                reason += "; inspect locally; no retry."
            return self._refuse(known, "instrument_fault", reason, telemetry, critical=True)
        return ActionResult(
            ok=True,
            tool_name=known,
            step=self.step,
            telemetry=telemetry,
            measurement=measurement,
        )

    def _set(self, name, raw, telemetry):
        spec = self.profile.channels[name].set
        if spec is None or (not self.simulated and self.approval is None):
            return "read_only", "Writes are not authorized for this channel"
        if type(raw) not in (int, float) or not -sys.float_info.max <= raw <= sys.float_info.max:
            return "invalid_value", "Setpoint must be a finite JSON number"
        value = float(raw)
        telemetry["requested"] = value
        if not spec.contains(value):
            return "bounds", f"Allowed range is {spec.low:g} to {spec.high:g} {telemetry['unit']}"
        if spec.integer and not value.is_integer():
            return "invalid_value", "Setpoint must be an integer"
        if not self.simulated and self.approval != (name, value):
            return "not_approved", "Proposal is not the exact operator-approved channel and value"
        if self.writes >= (4 if self.simulated else 1):
            return "write_budget", "Session write budget is exhausted"
        if time.monotonic() < self.next_write:
            return "rate_limit", f"Wait {self.profile.write_gap_s:g} s between writes"
        for prerequisite, bounds in spec.requires.items():
            observed = self._read(prerequisite)
            telemetry.setdefault("prerequisites", {})[prerequisite] = observed
            if not bounds.contains(observed):
                return "prerequisite", f"{prerequisite} must be in [{bounds.low:g}, {bounds.high:g}]"
        for query, reply in spec.requires_reply.items():
            if not re.fullmatch(reply, self.wire.query(query), flags=re.ASCII):
                return "prerequisite", f"Unexpected instrument setting from {query}"
        baseline = self._read(name)
        telemetry["before"] = baseline
        if not spec.contains(baseline):
            return "baseline_bounds", "Current setpoint outside the approved range; inspect locally"
        if abs(value - baseline) > spec.max_delta:
            return "max_delta", f"Maximum change is {spec.max_delta:g} {telemetry['unit']}"
        if abs(value - baseline) <= spec.tolerance:
            return "already_at_target", "Already within read-back tolerance; no write needed"
        if not self.simulated and time.monotonic() > self.approval_deadline:
            return "approval_expired", "Operator approval expired; no write sent"
        self.writes += 1
        telemetry["write_attempted"] = True
        command = spec.command.replace("{value}", str(int(value)) if spec.integer else repr(value))
        if spec.ack is None:
            self.wire.write(command)
        elif not re.fullmatch(spec.ack, self.wire.query(command), flags=re.ASCII):
            raise WireError("Write was not acknowledged")
        time.sleep(spec.settle_s)
        telemetry["readback"] = readings = [self._read(name)]
        time.sleep(0.1)
        readings.append(self._read(name))
        if any(abs(got - value) > spec.tolerance for got in readings):
            raise WireError(f"Read-back did not confirm {value:g} {telemetry['unit']}")
        if abs(readings[0] - readings[1]) > spec.tolerance:
            raise WireError("Read-back was unstable")
        self.next_write = time.monotonic() + self.profile.write_gap_s
        return None
