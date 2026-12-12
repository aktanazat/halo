"""Offline HSMS equipment/host tests against the unchanged FIB-SEM simulator."""

import pytest

from connectors.core import DirectSession, compare, load_sequences, play
from connectors.secs_fib import open_session
from connectors.secs_fib.server import DVID_CALLS

pytest.importorskip("secsgem", reason="optional connector dependency secsgem not installed")


@pytest.fixture(scope="module")
def client():
    with open_session("fib_sem") as session:
        yield session


@pytest.mark.parametrize("sequence", load_sequences("fib_sem"), ids=lambda seq: seq.name)
def test_transcript_matches_direct_path(client, sequence):
    direct = play(DirectSession("fib_sem"), sequence)
    via = play(client, sequence)
    comparison = compare(direct, via, sequence.name, "SECS/GEM")
    assert comparison.identical, comparison.mismatch


def test_typed_status_and_simulator_refusal(client):
    client.reset(6520600, faults=[])
    refused = client.call("fib_mill", {"mode": "rough", "seconds": 20.0})
    assert not refused.ok
    assert client.telemetry() == client.snapshot()["telemetry"]


def test_invalid_commands_report_completion_errors_and_allow_reset():
    seed = 6520600
    with open_session("fib_sem") as session:
        with pytest.raises(RuntimeError, match="START_SESSION failed: Unknown difficulty"):
            session.reset(seed, difficulty="invalid", faults=[])
        assert session._event[DVID_CALLS] == 0
        with pytest.raises(RuntimeError, match="reset the instrument before calling a tool"):
            session.call("fib_pump", {"seconds": 20.0})
        assert session._event[DVID_CALLS] == 0

        assert session.reset(seed, faults=[]) == DirectSession("fib_sem").reset(seed, faults=[])
        assert session._event[DVID_CALLS] == 1
