"""Core replay checks with no optional protocol library."""

import pytest

from connectors.core import (
    DirectSession,
    InstrumentHost,
    NotExpressible,
    Transcript,
    compare,
    load_sequences,
    normalize,
    play,
)


def test_recorded_replay_is_repeatable():
    sequence = next(seq for seq in load_sequences("fib_sem") if seq.name == "refusals")
    session = DirectSession(sequence.domain)
    actual = play(session, sequence)
    expected = play(session, sequence)
    assert actual.records == expected.records
    assert actual.digest() == expected.digest()


def test_rejected_reset_preserves_active_episode_and_fault_schedule():
    domain = "liquid_handler"
    faults = [{"fault_id": "sensor", "fault_type": "tip_sensor", "onset_step": 1}]
    control, session = DirectSession(domain), DirectSession(domain)
    control.reset(1, faults=faults)
    session.reset(1, faults=faults)

    with pytest.raises(ValueError, match="unsupported fault type"):
        session.reset(2, faults=[{**faults[0], "fault_type": "unknown"}])

    assert session.snapshot() == control.snapshot()
    assert session.call("lh_read_deck", {}) == control.call("lh_read_deck", {})
    expected = control.call("lh_pick_up_tip", {"pipette": "p20"})
    assert not expected.ok
    assert session.call("lh_pick_up_tip", {"pipette": "p20"}) == expected


def test_typed_transport_leaves_range_checks_to_the_simulator():
    host = InstrumentHost("fib_sem")
    spec = next(spec for spec in host.tool_specs() if spec.name == "fib_pump")
    assert normalize(spec, {"seconds": -20}) == {"seconds": -20.0}
    with pytest.raises(NotExpressible, match="bad type"):
        normalize(spec, {"seconds": "slow"})


def test_comparison_locates_a_different_reply():
    direct = Transcript([("briefing", b"{}"), ("result:0:check", b"true")])
    wire = Transcript([("briefing", b"{}"), ("result:0:check", b"false")])
    result = compare(direct, wire, "test", "fixture")
    assert not result.identical
    assert result.mismatch == "result:0:check"
    assert result.direct_digest != result.protocol_digest
