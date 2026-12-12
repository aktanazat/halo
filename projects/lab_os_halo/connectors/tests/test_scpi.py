"""Exercise simulated SCPI endpoints with both PyVISA backends."""

import socket
import struct
import threading
from contextlib import ExitStack
from pathlib import Path

import pytest
from connectors.core import DirectSession, Sequence, Step, compare, load_sequences, play
from connectors.scpi import open_session
from connectors.scpi.client import ScpiClient
from connectors.scpi.dialects import DIALECTS, short_form
from connectors.scpi.server import ScpiServer

pyvisa = pytest.importorskip("pyvisa", reason="optional connector dependency pyvisa not installed")
pytest.importorskip("pyvisa_py", reason="optional connector dependency pyvisa-py not installed")

REPLAY_NAMES = ("scripted", "refused", "faulted", "fuzz_17", "fuzz_41")


@pytest.mark.parametrize("domain", tuple(DIALECTS))
@pytest.mark.parametrize("name", REPLAY_NAMES)
def test_recorded_replay(domain, name):
    sequence = next(seq for seq in load_sequences(domain) if seq.name == name)
    _assert_equivalent(sequence)


def _assert_equivalent(sequence):
    direct = play(DirectSession(sequence.domain), sequence)
    with open_session(sequence.domain, timeout_ms=750) as session:
        via = play(session, sequence)
    comparison = compare(direct, via, sequence.name, "scpi")
    assert comparison.identical, comparison
    print(  # noqa: T201 - transcript counts for the verification receipt
        f"{sequence.domain}/{sequence.name}: {len(sequence.steps)} steps, "
        f"{comparison.records} records, {comparison.bytes_compared} bytes"
    )


@pytest.mark.parametrize(
    ("domain", "steps"),
    (
        ("potentiostat", (
            Step("correct_ir_or_recondition", {"mode": 'wrong "mode";, text'}),
            Step("correct_ir_or_recondition", {"mode": "unknown\n\u03bb"}),
            Step("correct_ir_or_recondition", {"mode": "DIAGNOSE"}),
            Step("set_potential_window", {
                "E_min_V": -0.0, "E_max_V": 0.32500000000000007, "scan_rate_V_s": 0.1,
            }),
        )),
        ("ppms", (
            Step("set_switch_heater", {"enabled": True, "psu_current_A": None}),
            Step("read_telemetry", {}),
            Step("set_field", {"field_T": 0.25000000000000006}),
            Step("read_telemetry", {}),
            Step("set_temperature", {"temperature_K": 1e100}),
        )),
    ),
)
def test_lossless_parameters_and_simulator_side_rejections(domain, steps):
    _assert_equivalent(Sequence("wire_values", domain, 2, "standard", [], steps))


@pytest.mark.parametrize("domain", tuple(DIALECTS))
def test_live_typed_readings_match_snapshot_without_advancing(domain):
    dialect = DIALECTS[domain]
    with open_session(domain, timeout_ms=600) as session:
        assert session.identify() == dialect.idn
        session.reset(2, faults=[])
        _check_readings(session, dialect)
        if domain == "potentiostat":
            assert session.call("measure_ocp", {}).ok
        else:
            assert session.call("set_temperature", {"temperature_K": 15}).ok
            assert session.call("quench_recovery_or_stabilize", {"seconds": 20}).ok
        assert session.snapshot()["pending_readback"]
        _check_readings(session, dialect)


def _check_readings(session, dialect):
    baseline = session.snapshot()
    seen = set()
    for reading in dialect.readings:
        for channel, key in reading.channels:
            command = f"{short_form(reading.header)}? {channel}".rstrip()
            reply = session.query(command)
            value = baseline["telemetry"][key]
            if value is None:
                assert reply == "NULL"
            elif isinstance(value, bool):
                assert reply == str(int(value))
            elif isinstance(value, str):
                assert reply == f'"{value}"'
            else:
                assert reply == repr(value)
            seen.add(key)
    assert seen == baseline["telemetry"].keys()
    assert session.snapshot() == baseline


def _check_result_fields(session, result):
    fetch = DIALECTS[session.domain].fetch
    for header, value in (
        (fetch.ok, int(result.ok)),
        (fetch.step, result.step),
        (fetch.done, int(result.done)),
        (fetch.budget, result.budget_remaining),
    ):
        assert session.query(f"{short_form(header)}?") == repr(value)
    return short_form(fetch.scalar)


def test_binary_cv_and_typed_result():
    with open_session("potentiostat", timeout_ms=750) as session:
        session.reset(2, faults=[])
        result = session.call("measure_ocp", {})
        scalar = _check_result_fields(session, result)
        assert session.query(f'{scalar}? "ocp_V"') == repr(result.measurement["ocp_V"])
        session.call("read_cell_status", {})
        cv = session.call("run_cv", {})
        assert cv.ok
        _check_result_fields(session, cv)
        for key in ("time_s", "potential_V", "current_A"):
            expected = tuple(cv.measurement[key])
            assert len(expected) == 181
            assert session.fetch_series(key) == expected
        current = cv.measurement["current_A"]
        assert b"\n" in struct.pack(f">{len(current)}d", *current)


def test_ppms_typed_transport_and_refusal_queue():
    with open_session("ppms", timeout_ms=600) as session:
        session.reset(2, faults=[])
        result = session.call("measure_transport", {})
        assert result.ok
        scalar = _check_result_fields(session, result)
        assert session.query(f'{scalar}? "voltage_uV"') == repr(result.measurement["voltage_uV"])
        session.write("field:ramp 1.0,0.019")
        assert session.query("LAST:OK?") == "0"
        assert session.query("LAST:STEP?") == "1"
        assert session.query("*ESR?") == "16"
        code, message = session.read_error()
        assert code == -221 and "driven mode" in message
        assert session.read_error() == (0, "No error")
        _check_result_fields(session, session.call("emergency_stop", {}))
        assert session.query("LAST:DONE?") == "1"


def test_registers_error_queue_and_interface_reset():
    with open_session("potentiostat", timeout_ms=150) as session:
        session.reset(2, faults=[])
        session.call("measure_ocp", {})
        baseline = session.snapshot()
        session.write("*ESE 33;*OPC;bad:header;:sour:voltage:start 'not a voltage'")
        assert session.query("*STB?;*ESR?;*STB?") == "36;33;4"
        assert session.query(":SYST:ERR:COUN?") == "2"
        assert [session.read_error()[0] for _ in range(3)] == [-113, -104, 0]
        session.write(':SOUR:VOLT:STAR "unclosed')
        session.write(":SOUR:VOLT:STOP 0.33;*RST;:SOUR:VOLT:WIND:APPL;*IDN? extra")
        assert [session.read_error()[0] for _ in range(4)] == [-102, -109, -108, 0]
        assert session.snapshot() == baseline
        session.write("*ESE 256")
        assert session.read_error()[0] == -224
        with pytest.raises(pyvisa.errors.VisaIOError) as error:
            session.query(":FETC:STEP?")
        assert error.value.error_code == pyvisa.constants.StatusCode.error_timeout
        assert session.read_error()[0] == -230
        session.write("*CLS")
        assert session.query("*ESR?;*STB?;*OPC?;*TST?") == "0;0;1;0"


def test_loopback_listener_and_threads_close_on_exit():
    baseline = set(threading.enumerate())
    with ExitStack() as peers:
        with ScpiServer("ppms") as server:
            _, host, port, kind = server.resource_name.split("::")
            assert (host, kind) == ("127.0.0.1", "SOCKET")
            assert server._server is not None
            listener = server._server.socket
            assert listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
            idle = peers.enter_context(socket.create_connection((host, int(port)), timeout=0.5))
            idle.sendall(b"*OPC?\n")
            with idle.makefile("rb") as replies:
                assert replies.readline() == b"1\n"
        assert idle.recv(1) == b""
    assert set(threading.enumerate()) <= baseline
    # Windows can delay refusing a loopback connect; check the actual socket.
    assert listener.fileno() == -1


def test_sessions_close_independently():
    with open_session("ppms", timeout_ms=600) as ppms:
        with open_session("potentiostat", timeout_ms=600) as cell:
            assert "SIM-POTENTIOSTAT" in cell.identify()
        assert "SIM-PPMS" in ppms.identify()


def test_static_identity_helpers_use_sim_backend():
    pytest.importorskip(
        "pyvisa_sim", reason="optional connector dependency pyvisa-sim not installed"
    )
    fixture = Path(__file__).resolve().parents[1] / "scpi" / "identity_sim.yaml"
    manager = pyvisa.ResourceManager(f"{fixture}@sim")
    try:
        with manager.open_resource("ASRL1::INSTR") as resource:
            client = ScpiClient(resource, timeout_ms=300)
            assert client.identify() == "LABOS,SIM-IDENTITY,0001,1.0"
            client.write("BOGUS")
            assert client.read_error() == (-113, "Undefined header")
            assert client.read_error() == (0, "No error")
    finally:
        manager.close()
