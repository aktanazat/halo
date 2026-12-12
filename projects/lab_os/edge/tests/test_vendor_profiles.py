import json
from pathlib import Path

import pytest
from edge.demo import parse, run
from edge.gate import Gate
from edge.profile import Profile
from edge.simulator import listening
from edge.transport import visa_wire

EDGE = Path(__file__).resolve().parents[1]
LAKE = "LSCI,MODEL336,1234567/0000000,1.0"
SMU = "KEITHLEY INSTRUMENTS INC.,MODEL 2400,1234567,C34"


class Instrument:
    def __init__(self, identity, terminator, registers, *, ignore=False):
        self.terminator = terminator
        self.registers = {"*IDN?": identity, **registers}
        self.ignore = ignore
        self.queries = []
        self.writes = []

    def wait(self, _seconds):
        pass

    def query(self, line):
        command = line.strip()
        self.queries.append(command)
        if command == ":READ?":
            assert self.registers[":OUTP?"] == "1"
        return self.registers[command]

    def write(self, line):
        command = line.strip()
        self.writes.append(command)
        head, arg = command.split(" ", 1)
        if head in {"SETP", "RANGE"}:
            output, arg = arg.split(",", 1)
            register = f"{head}? {output}"
        else:
            register = head + "?"
        assert register in self.registers
        if not self.ignore:
            self.registers[register] = "0" if arg == "OFF" else arg


def session(capsys, dev, profile, identity, *approval):
    with listening(dev) as address:
        options = ["--approve-set", *approval] if approval else []
        args = parse(["--visa", address, "--profile", str(EDGE / profile), "--identity", identity, "--json", *options])
        code = run(args)
    return code, [json.loads(line) for line in capsys.readouterr().out.splitlines()]


@pytest.mark.parametrize(("profile", "identity", "ending", "channel", "value", "writes"), [
    ("lake_shore_336.toml", LAKE, "\r\n", "setpoint_K", 100, []),
    ("lake_shore_336.toml", LAKE, "\r\n", "heater_range", 2, []),
    ("keithley_2400.toml", SMU, "\r", "compliance_A", 0.005, [":OUTP OFF"]),
])
def test_gate_bounds(profile, identity, ending, channel, value, writes):
    dev = Instrument(identity, ending, {":OUTP?": "1"})
    with listening(dev) as address, visa_wire(address, ending) as wire:
        gate = Gate(wire, Profile.load(EDGE / profile), identity, approval=(channel, value))
        result = gate.call("set_channel", {"channel": channel, "value": value})
        assert result.safety_violations[0].rule_id == "bounds"
        assert not result.telemetry["write_attempted"]
    assert dev.queries == ["*IDN?"] and dev.writes == writes


@pytest.mark.parametrize(("channel", "value", "override", "expected", "sent"), [
    ("heater_range", "0.5", {}, "invalid_value", []),
    ("setpoint_K", "77.5", {"RANGE? 1": "3"}, "prerequisite", []),
    ("setpoint_K", "77.5", {"RAMP? 1": "1,0"}, "prerequisite", []),
    ("setpoint_K", "77.5", {"RAMP? 1": "1,2"}, "prerequisite", []),
    ("setpoint_K", "77.5", {"INTYPE? A": "2,1,0,1,2"}, "prerequisite", []),
    ("setpoint_K", "77.5", {}, "verified", ["SETP 1,77.5"]),
    ("setpoint_K", "77.5", {"ignore": True}, "instrument_fault", ["SETP 1,77.5"]),
    ("heater_range", "1", {"RANGE? 1": "0"}, "verified", ["RANGE 1,1"]),
])
def test_lake_shore(capsys, channel, value, override, expected, sent):
    dev = Instrument(LAKE, "\r\n", {
        "KRDG? A": "+77.0", "RDGST? A": "000", "INTYPE? A": "2,1,0,1,1", "OUTMODE? 1": "1,1,0",
        "RAMP? 1": "1,0.5", "RAMPST? 1": "0", "RANGE? 1": "1", "SETP? 1": "+77.0",
        **{key: text for key, text in override.items() if key != "ignore"},
    }, ignore=override.get("ignore", False))
    code, events = session(capsys, dev, "lake_shore_336.toml", LAKE, channel, value)
    assert code == (0 if expected == "verified" else 1)
    assert dev.writes == sent
    result = events[-2]
    if expected == "verified":
        assert result["telemetry"]["readback"] == [float(value), float(value)]
    else:
        assert result["safety_violations"][0]["rule_id"] == expected


@pytest.mark.parametrize(("approval", "updates", "expected", "sent"), [
    ((), {}, "closed", [":OUTP OFF"]),
    (("compliance_A", "0.0002"), {}, "verified", [":SENS:CURR:PROT 0.0002", ":OUTP OFF"]),
    (("voltage_V", "0.25"), {}, "verified", [":SOUR:VOLT 0.25", ":OUTP OFF"]),
    (("output", "1"), {":SENS:CURR:PROT?": "0.005"}, "prerequisite", [":OUTP OFF"] * 2),
    (("output", "1"), {":SOUR:FUNC?": "CURR"}, "prerequisite", [":OUTP OFF"] * 2),
    (("output", "1"), {}, "verified", [":OUTP 1", ":OUTP OFF", ":OUTP OFF"]),
    (("output", "1"), {":READ?": "+1E-4,+2.0488E4"}, "instrument_fault", [":OUTP 1", ":OUTP OFF", ":OUTP OFF"]),
    (("output", "1"), {"*IDN?": "OTHER"}, "identity", []),
])
def test_keithley(capsys, approval, updates, expected, sent):
    dev = Instrument(SMU, "\r", {
        ":OUTP?": "0", ":SOUR:VOLT?": "+0.1", ":SENS:CURR:PROT?": "+1E-4", ":SOUR:FUNC?": "VOLT",
        ":SOUR:VOLT:MODE?": "FIX", ":SOUR:CLR:AUTO?": "0", ":ARM:COUN?": "1", ":TRIG:COUN?": "1",
        ":ARM:SOUR?": "IMM", ":TRIG:SOUR?": "IMM", ":FORM:ELEM?": "CURR,STAT",
        ':SENS:FUNC:STAT? "CURR"': "1", ':SENS:FUNC:STAT? "RES"': "0", ":READ?": "+5E-5,+2.0480E4",
        **updates,
    })
    code, events = session(capsys, dev, "keithley_2400.toml", SMU, *approval)
    assert code == (0 if expected in {"closed", "verified"} else 1)
    assert dev.writes == sent
    assert (":READ?" in dev.queries) == (":OUTP 1" in sent)
    assert dev.registers[":OUTP?"] == "0"
    if expected == "identity":
        assert dev.queries == ["*IDN?"]
    else:
        assert events[-1]["shutdown_sent"]
        result = events[-2]
        if expected in {"prerequisite", "instrument_fault"}:
            assert result["safety_violations"][0]["rule_id"] == expected
            assert result["telemetry"]["shutdown_sent"]
            assert result["telemetry"]["write_attempted"] == (expected == "instrument_fault")
        elif approval == ("output", "1"):
            assert result["measurement"] == {"output": 1, "current_A": pytest.approx(5e-5)}
