"""Offline HSMS equipment/host tests against the unchanged FIB-SEM simulator."""

import pytest

from connectors.core import DirectSession, compare, load_sequences, play
from connectors.secs_fib import open_session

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
