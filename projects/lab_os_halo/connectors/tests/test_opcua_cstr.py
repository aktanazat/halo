"""Exercise real asyncua calls against the in-process CSTR reference."""

import threading

import pytest

from connectors.core import DirectSession, canonical, compare, load_sequences, play, result_bytes
from connectors.opcua_cstr import open_session

pytest.importorskip("asyncua", reason="optional connector dependency asyncua not installed")

DOMAIN = "cstr"
SEQUENCES = load_sequences(DOMAIN)


@pytest.fixture(scope="module")
def session():
    previous = set(threading.enumerate())
    with open_session(DOMAIN) as active:
        yield active
    assert not [
        thread for thread in set(threading.enumerate()) - previous
        if thread.name.startswith("opcua-cstr-")
    ]


@pytest.mark.parametrize("sequence", SEQUENCES, ids=lambda seq: seq.name)
def test_wire_matches_direct(session, sequence):
    comparison = compare(
        play(DirectSession(DOMAIN), sequence), play(session, sequence), sequence.name, "opcua"
    )
    assert comparison.identical, comparison
    print(f"{sequence.name}: {len(sequence.steps)} steps, {comparison.bytes_compared} bytes")


def test_typed_method_output_and_live_variables(session):
    session.reset(1, faults=[])
    result = session.call("read_reactor_state", {})
    typed = session.last_outputs
    assert typed["Ok"] is result.ok
    assert typed["Step"] == result.step and type(typed["Step"]) is int
    assert typed["Done"] is result.done
    assert typed["BudgetRemaining"] == result.budget_remaining
    assert typed["ReactorTemperature_K"] == result.telemetry["T"]
    assert typed["OutletConcentration_mol_L"] == result.telemetry["C_A"]
    assert typed["ResultJson"].encode("ascii") == result_bytes(result)

    session.call("set_cooling", {"coolant_K": 275, "jacket_duty": 1.0})
    session.call("read_reactor_state", {})
    result = session.call("read_reactor_state", {"wait_s": 30.25})
    live = session.read_live()
    assert live["ReactorTemperature_K"] == result.telemetry["T"]
    assert live["OutletConcentration_mol_L"] == result.telemetry["C_A"]
    assert live["CoolantTemperature_K"] == 275.0
    assert live["Elapsed_s"] == 30.25
    assert live["ThermalAlarm"] is False
    assert live["ThermalWarningTime_s"] is None
    assert live["Step"] == result.step + 1

    stopped = session.call("emergency_stop", {})
    assert stopped.done is True and session.last_outputs["Done"] is True
    assert session.read_live("FeedFlow_L_s", "Done") == {"FeedFlow_L_s": 0.0, "Done": True}


def test_bad_reset_is_a_method_error(session):
    with pytest.raises(ValueError, match="rejected the reset"):
        session.reset(1, difficulty="unknown")


def test_seed_beyond_uint64_matches_direct(session):
    seed = 2**17600 + 7
    expected = DirectSession(DOMAIN).reset(seed)
    assert canonical(session.reset(seed)) == canonical(expected)
