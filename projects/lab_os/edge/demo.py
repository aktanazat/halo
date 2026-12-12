"""Run the simulated socket demo or one bounded session against an instrument."""

import argparse
import json
import math
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import pyvisa

from lab_os.drivers.sim_devices import AnalyticalBalance, TemperatureController

from .gate import Gate
from .model import ModelError, model_actions
from .profile import Profile
from .simulator import listening
from .transport import WireError, serial_wire, visa_wire

HERE = Path(__file__).resolve().parent
SIMS = {
    "temp_controller": (TemperatureController, "temperature_K", "setpoint_K", 400, 12, 13),
    "balance": (AnalyticalBalance, "gross_mass_g", "tare_g", 60, 5, 6),
}


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--sim", choices=SIMS, help="default: temp_controller on a loopback socket")
    target.add_argument("--serial", metavar="PORT", help="local serial port (e.g. /dev/serial/by-id/...) ")
    target.add_argument("--visa", metavar="RESOURCE", help="PyVISA-py TCPIP resource")
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--framing", default="8N1", help="serial bits/parity/stop bits, e.g. 7E1")
    parser.add_argument("--profile", type=Path, help="operator-reviewed TOML, required on hardware")
    parser.add_argument("--identity", help="exact expected hardware identity reply (surrounding spaces ignored)")
    parser.add_argument("--approve-set", nargs=2, metavar=("CHANNEL", "VALUE"), help="one approved live write")
    parser.add_argument("--endpoint", help="OpenAI-compatible API base URL, typically ending /v1")
    parser.add_argument("--model", help="served model name; omit for scripted actions")
    parser.add_argument("--task", help="task text for the model endpoint")
    parser.add_argument("--json", action="store_true", help="JSONL audit events rather than terminal text")
    args = parser.parse_args(argv)
    live = bool(args.serial or args.visa)
    if live != bool(args.profile and args.identity) or (not live and (args.profile or args.identity)):
        parser.error("Hardware sessions require --profile and --identity; simulation uses built-ins")
    if args.profile and args.profile.resolve() in {HERE / f"{name}.toml" for name in SIMS}:
        parser.error("Simulated instrument profiles are not permitted on hardware")
    if not re.fullmatch(r"[5678][NEOMS][12]", args.framing) or args.baud <= 0:
        parser.error("Invalid serial baud or framing")
    if bool(args.endpoint) != bool(args.model) or (args.task and not args.model):
        parser.error("Supply --endpoint and --model together; --task is for model runs only")
    if live and args.model and not args.task:
        parser.error("A hardware model session requires an explicit --task")
    if args.approve_set:
        if not live:
            parser.error("--approve-set is only for supervised hardware sessions")
        name, text = args.approve_set
        try:
            number = float(text)
        except ValueError:
            parser.error("Approval value must be numeric")
        if not math.isfinite(number):
            parser.error("Approval value must be finite")
        args.approve_set = (name, number)
    if not live and not args.sim:
        args.sim = "temp_controller"
    return args


def scripted(gate, sim, approval):
    if sim:
        _, read, write, unsafe, safe, too_soon = SIMS[sim]
        yield gate.call("read_channel", {"channel": read})
        for value in (unsafe, safe, too_soon):
            if gate.latched:
                return
            yield gate.call("set_channel", {"channel": write, "value": value})
        yield gate.call("read_channel", {"channel": write})
    else:
        for name in gate.profile.channels:
            yield gate.call("read_channel", {"channel": name})
            if gate.latched:
                return
        if approval:
            yield gate.call("set_channel", {"channel": approval[0], "value": approval[1]})


class Console:
    def __init__(self, structured):
        self.structured = structured

    def event(self, kind, text, **fields):
        if self.structured:
            print(json.dumps({"event": kind, "time_s": time.time(), **fields}), flush=True)
        else:
            print(text, flush=True)

    def result(self, result):
        tel = result.telemetry
        channel = tel.get("channel", "-")
        unit = tel.get("unit", "")
        if not result.ok:
            status = "FAULT" if result.safety_violations[0].rule_id == "instrument_fault" else "REFUSED"
            detail = result.error
            if status == "REFUSED" and not tel["write_attempted"]:
                detail += "; no proposed write sent" if tel.get("shutdown_sent") else "; no write sent"
        elif tel["write_attempted"]:
            status = "VERIFIED"
            first, second = tel["readback"]
            detail = f"Read-back 1: {first:g} {unit}  |  Read-back 2: {second:g} {unit}"
            if "sample_unit" in tel:
                reading = next(value for name, value in result.measurement.items() if name != channel)
                detail += f"  |  Sample: {reading:g} {tel['sample_unit']}"
        else:
            status = "OBSERVED"
            detail = f"{result.measurement[channel]:g} {unit}"
        if tel.get("shutdown_sent"):
            detail += "; safety shutdown sent (not confirmed)"
        verb = "READ" if result.tool_name == "read_channel" else "SET"
        goal = f" = {tel['requested']:g} {unit}" if "requested" in tel else ""
        text = f"\n{result.step:02d}  {verb} {channel}{goal}\n    {status}   {detail}"
        self.event("tool_result", text, **result.model_dump(mode="json"))


def run(args):
    out = Console(args.json)
    try:
        with ExitStack() as stack:
            if args.sim:
                device = SIMS[args.sim][0](seed=0)
                profile = Profile.load(HERE / f"{args.sim}.toml")
                address = stack.enter_context(listening(device))
                transport = visa_wire(address, profile.terminator)
                identity = device.idn
                label = "SICS-style balance" if args.sim == "balance" else "SCPI temperature controller"
                route = f"SIMULATED | {label} | PyVISA + local TCP"
            else:
                profile = Profile.load(args.profile)
                identity = args.identity.strip()
                if args.approve_set:
                    channel, value = args.approve_set
                    spec = profile.channels[channel].set if channel in profile.channels else None
                    if spec is None or not spec.contains(value):
                        raise ValueError("Approval must be an allowlisted channel and in-range value")
                route = "PHYSICAL | read-only" if args.approve_set is None else "PHYSICAL | one armed write"
                if profile.shutdown_command and args.approve_set is None:
                    route = "PHYSICAL | reads plus safety shutdown"
                transport = (
                    visa_wire(args.visa, profile.terminator) if args.visa else
                    serial_wire(args.serial, profile.terminator, baud=args.baud, framing=args.framing)
                )
            wire = stack.enter_context(transport)
            gate = Gate(wire, profile, identity, simulated=bool(args.sim), approval=args.approve_set)
            stack.callback(gate.close)
            policy = "Model proposals" if args.model else "Scripted policy (no model)"
            out.event(
                "start", f"LAB OS  /  EDGE SIDECAR\n{route}\n{policy} | Instrument identity matched",
                simulated=bool(args.sim), model_used=bool(args.model), mode=route,
            )
            if args.model:
                task = args.task or "Read a channel, then demonstrate one safe setpoint change and verify it."
                actions = model_actions(gate, endpoint=args.endpoint, model=args.model, task=task)
            else:
                actions = scripted(gate, args.sim, args.approve_set)
            verified = refused = 0
            for result in actions:
                out.result(result)
                verified += bool(result.ok and result.telemetry["write_attempted"])
                refused += not result.ok and not gate.latched
            shutdown = gate.close()
            shutdown_text = " | safety shutdown sent (not confirmed)" if shutdown else ""
            out.event(
                "end",
                f"\nSESSION {'STOPPED' if gate.latched else 'CLOSED'}"
                f"   {verified} verified writes | {refused} refusals{shutdown_text}",
                latched=gate.latched, verified_writes=verified, refusals=refused,
                **({"shutdown_sent": True} if shutdown else {}),
            )
            if args.sim and not args.model:
                return int(gate.latched or verified != 1 or refused != 2 or bool(device.hazards))
            return int(gate.latched or (args.approve_set is not None and verified != 1))
    except (OSError, ValueError, WireError, ModelError, pyvisa.errors.VisaIOError) as exc:
        text = str(exc) if isinstance(exc, (WireError, ModelError, ValueError)) else type(exc).__name__
        out.event("error", f"SESSION STOPPED   {text}", reason=text)
        return 1


def main():
    sys.exit(run(parse(sys.argv[1:])))


if __name__ == "__main__":
    main()
