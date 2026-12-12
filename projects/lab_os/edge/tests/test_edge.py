import json
import os
import select
import threading
from pathlib import Path

import pytest
from edge.demo import parse, run
from edge.gate import Gate
from edge.profile import Profile
from edge.simulator import listening
from edge.transport import LineWire, WireError, visa_wire

from lab_os.drivers.sim_devices import TemperatureController

EDGE = Path(__file__).resolve().parents[1]
CHANNEL = "setpoint_K"


def setpoint(gate, value):
    return gate.call("set_channel", {"channel": CHANNEL, "value": value})


def rule(result):
    return result.safety_violations[0].rule_id


@pytest.mark.parametrize(
    ("device", "expected"), [("temp_controller", {"setpoint_K": 12}), ("balance", {"tare_g": 5})],
)
def test_socket_demo(device, expected, capsys):
    assert run(parse(["--sim", device, "--json"])) == 0
    messages = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    start, read, unsafe, written, cooldown, final, end = messages
    assert start["simulated"] and "local TCP" in start["mode"]
    assert read["ok"]
    assert unsafe["safety_violations"][0]["rule_id"] == "bounds"
    assert not unsafe["telemetry"]["write_attempted"]
    assert written["telemetry"]["readback"] == pytest.approx([*expected.values()] * 2)
    assert written["telemetry"]["write_attempted"]
    assert cooldown["safety_violations"][0]["rule_id"] == "rate_limit"
    assert not cooldown["telemetry"]["write_attempted"]
    assert final["measurement"] == pytest.approx(expected)
    assert end["verified_writes"] == 1 and end["refusals"] == 2 and not end["latched"]


def test_no_control_bytes_on_rejected_proposals():
    device = TemperatureController()
    profile = Profile.load(EDGE / "temp_controller.toml")
    with listening(device) as address, visa_wire(address, profile.terminator) as wire:
        gate = Gate(wire, profile, device.idn, simulated=True)
        assert rule(gate.call("scpi", {"command": "RANGE 3"})) == "invalid_call"
        assert rule(setpoint(gate, "10\nRANGE 3")) == "invalid_value"
        assert rule(setpoint(gate, True)) == "invalid_value"
        assert rule(setpoint(gate, float("nan"))) == "invalid_value"
        assert rule(setpoint(gate, 10**400)) == "invalid_value"
        assert rule(setpoint(gate, 30)) == "max_delta"
        assert rule(setpoint(gate, 10)) == "already_at_target"
        device.prepare(heater_range=0)
        assert rule(setpoint(gate, 12)) == "prerequisite"
    assert not [line for direction, line in device.log if direction == "write"]


def test_mismatch_latches_without_resending_write():
    class IgnoringController(TemperatureController):
        def write(self, raw):
            self.log.append(("write", raw.strip()))

    device = IgnoringController()
    profile = Profile.load(EDGE / "temp_controller.toml")
    with listening(device) as address, visa_wire(address, profile.terminator) as wire:
        gate = Gate(wire, profile, device.idn, simulated=True)
        result = setpoint(gate, 12)
        assert rule(result) == "instrument_fault"
        assert result.telemetry["write_attempted"]
        assert result.telemetry["readback"] == pytest.approx([10, 10])
        assert "write outcome unverified" in result.error
        assert gate.latched
        assert rule(setpoint(gate, 11)) == "latched"
        assert rule(gate.call("read_channel", {"channel": CHANNEL})) == "latched"
    assert [line for direction, line in device.log if direction == "write"] == ["SETP 12.0"]


def test_physical_authorization_scope_and_identity_over_socket():
    device = TemperatureController()
    profile = Profile.load(EDGE / "temp_controller.toml")
    with listening(device) as address, visa_wire(address, profile.terminator) as wire:
        with pytest.raises(WireError, match="identity"):
            Gate(wire, profile, "wrong")
        readonly = Gate(wire, profile, device.idn)
        assert [tool.name for tool in readonly.tools()] == ["read_channel"]
        assert rule(setpoint(readonly, 12)) == "read_only"
        armed = Gate(wire, profile, device.idn, approval=(CHANNEL, 12))
        assert rule(setpoint(armed, 13)) == "not_approved"
        assert setpoint(armed, 12).ok
        assert rule(setpoint(armed, 12)) == "write_budget"
    assert [line for direction, line in device.log if direction == "write"] == ["SETP 12.0"]


@pytest.mark.parametrize("ack", [b"OK\n", b"ERROR\n"])
def test_write_ack_consumed_before_readback(ack):
    profile = Profile.model_validate({
        "identity_query": "*IDN?",
        "channels": {CHANNEL: {
            "query": "SETP?", "reply": r"(?P<value>\d+)", "unit": "K",
            "set": {
                "command": "SETP {value}", "ack": "OK", "low": 5, "high": 20,
                "max_delta": 5, "tolerance": 0, "settle_s": 0,
            },
        }},
    })
    expected = [(b"*IDN?\n", b"controller\n"), (b"SETP?\n", b"10\n"), (b"SETP 12.0\n", ack)]
    if ack == b"OK\n":
        expected += [(b"SETP?\n", b"12\n")] * 2
    exchanges = iter(expected)
    pending = []

    def send(data):
        assert not pending
        request, reply = next(exchanges)
        assert data == request
        pending.append(reply)
        return len(data)

    gate = Gate(LineWire(send, pending.pop, "\n"), profile, "controller", approval=(CHANNEL, 12))
    result = setpoint(gate, 12)
    assert result.telemetry["write_attempted"]
    assert not pending and next(exchanges, None) is None
    if ack == b"OK\n":
        assert result.ok and result.telemetry["readback"] == [12, 12]
    else:
        assert gate.latched and rule(result) == "instrument_fault"
        assert "write outcome unverified" in result.error


@pytest.mark.skipif(not hasattr(os, "openpty"), reason="PTY requires POSIX")
def test_pilot_profile_over_real_serial_pty(capsys):
    reply = b'I4 A "PILOT-SERIAL"\r\n'
    master, slave = os.openpty()
    seen = []

    def device():
        chars = bytearray()
        responses = {b"I4\r\n": reply, b"S\r\n": b"S S      -12.375 g\r\n"}
        while len(seen) < 2 and select.select([master], [], [], 2)[0]:
            chars.extend(os.read(master, 512))
            if chars.endswith(b"\r\n"):
                request = bytes(chars)
                seen.append(request)
                if request in responses:
                    os.write(master, responses[request])
                chars.clear()

    worker = threading.Thread(target=device)
    worker.start()
    try:
        assert run(parse([
            "--serial", os.ttyname(slave), "--identity", reply.decode().strip(),
            "--profile", str(EDGE / "mt_sics_readonly.toml"), "--json",
        ])) == 0
    finally:
        worker.join(timeout=3)
        os.close(master)
        os.close(slave)
    start, result, end = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert seen == [b"I4\r\n", b"S\r\n"]
    assert not start["simulated"] and result["measurement"] == {"net_mass_g": -12.375}
    assert end["verified_writes"] == 0
