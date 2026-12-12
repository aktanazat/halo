"""Exercise real Modbus TCP register transactions against the in-process deck reference."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from connectors.core import (
    LOOPBACK,
    DirectSession,
    InstrumentHost,
    Sequence,
    Step,
    compare,
    load_sequences,
    play,
)
from connectors.modbus_lh import open_session
from connectors.modbus_lh import registers as r

pytest.importorskip("pymodbus", reason="optional connector dependency pymodbus not installed")

DOMAIN = "liquid_handler"
SEQUENCES = load_sequences(DOMAIN)


@pytest.mark.parametrize("sequence", SEQUENCES, ids=lambda seq: seq.name)
def test_wire_matches_direct(sequence):
    with open_session(DOMAIN) as session:
        via = play(session, sequence)
    comparison = compare(play(DirectSession(DOMAIN), sequence), via, sequence.name, "modbus")
    assert comparison.identical, comparison
    print(f"{sequence.name}: {len(sequence.steps)} steps, {comparison.bytes_compared} bytes")


def test_live_words_match_snapshot_and_typed_receipt_matches_result():
    with open_session(DOMAIN) as session:
        briefing = session.reset(1, faults=[])
        # A briefing requires multiple FC03 response pages.
        assert session.last_receipt.length > 2 * r.READ_PAGE
        assert briefing["domain"] == DOMAIN
        session.call("lh_read_deck", {})
        session.call("lh_pick_up_tip", {"pipette": "p20"})
        result = session.call("lh_aspirate", {"well": "A1", "volume_uL": 13.062500000000002})
        receipt = session.last_receipt
        snapshot = session.snapshot()
        live = session.read_live()
        assert receipt.ok is result.ok is True
        assert receipt.step == result.step
        assert receipt.done is result.done is False
        assert receipt.code == r.TOOL_CODES[result.tool_name]
        assert live["tip"]["held_uL"] == snapshot["telemetry"]["tip"]["held_uL"]
        assert live["tip"]["pipette"] == snapshot["telemetry"]["tip"]["pipette"]
        assert live["well_volume_uL"] == snapshot["telemetry"]["well_volume_uL"]
        assert live["clean_tips"] == snapshot["telemetry"]["clean_tips"]
        assert live["budget_remaining"] == snapshot["budget_remaining"]
        assert live["step"] == snapshot["step"]

        blocked = session.call("lh_aspirate", {"well": "A1", "volume_uL": 30})
        assert session.last_receipt.status == r.DONE  # Transport succeeded; simulator refused.
        assert session.last_receipt.ok is blocked.ok is False
        assert blocked.safety_violations


def test_second_connection_observes_busy_and_completion(monkeypatch):
    from pymodbus.client import ModbusTcpClient

    from connectors.modbus_lh.client import ModbusSession, Receipt
    from connectors.modbus_lh.server import serve

    host = InstrumentHost(DOMAIN)
    call = host.call
    started, release = threading.Event(), threading.Event()

    def gated_call(name, arguments):
        if name == "lh_pick_up_tip":
            started.set()
            if not release.wait(timeout=2):
                raise TimeoutError("monitor did not release the gated simulator call")
        return call(name, arguments)

    monkeypatch.setattr(host, "call", gated_call)
    previous = set(threading.enumerate())
    with serve(host) as port:
        session = ModbusSession(port, host.tool_specs())
        monitor = ModbusTcpClient(LOOPBACK, port=port, timeout=1, retries=0)
        try:
            assert monitor.connect()

            def receipt():
                response = monitor.read_holding_registers(r.STATUS, count=r.STATUS_WORDS)
                assert not response.isError()
                return Receipt.decode(response.registers)

            def tips():
                response = monitor.read_input_registers(34, count=3)
                assert not response.isError()
                return response.registers

            assert receipt().status == r.IDLE
            session.reset(1, faults=[])
            session.call("lh_read_deck", {})
            prior = receipt()
            assert prior.status == r.DONE
            assert tips() == [4, 7, 0]
            with ThreadPoolExecutor(max_workers=1) as sender:
                action = sender.submit(session.call, "lh_pick_up_tip", {"pipette": "p20"})
                try:
                    assert started.wait(timeout=1)
                    busy = receipt()
                    assert busy.status == r.BUSY and busy.sequence == prior.sequence
                    assert tips() == [4, 7, 0]
                finally:
                    release.set()
                result = action.result(timeout=2)
            complete = receipt()
            assert complete.status == r.DONE and complete.sequence == prior.sequence + 1
            assert complete.ok is result.ok is True and complete.step == result.step
            assert tips() == [3, 7, 1]
            assert not monitor.write_coil(r.EXECUTE, False).isError()
            assert receipt().status == r.IDLE
        finally:
            monitor.close()
            session.close()
    assert not [
        thread for thread in set(threading.enumerate()) - previous
        if thread.name == "modbus-lh-server"
    ]


def test_live_read_rejects_interleaved_command_completion(monkeypatch):
    from connectors.modbus_lh.client import ModbusSession

    with open_session(DOMAIN) as writer:
        writer.reset(1, faults=[])
        assert writer.call("lh_read_deck", {}).ok
        monitor = ModbusSession(writer.port, [])
        try:
            assert monitor.read_live()["tip"] is None
            read_bits = monitor._client.read_discrete_inputs

            def read_after_pickup(*args, **kwargs):
                assert writer.call("lh_pick_up_tip", {"pipette": "p20"}).ok
                return read_bits(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(monitor._client, "read_discrete_inputs", read_after_pickup)
                with pytest.raises(RuntimeError, match="snapshot changed during live read"):
                    monitor.read_live()

            assert monitor.read_live()["tip"] == {"pipette": "p20", "held_uL": 0.0}
        finally:
            monitor.close()


def test_transport_error_can_be_acknowledged():
    with open_session(DOMAIN) as session:
        with pytest.raises(RuntimeError, match="reset the instrument"):
            session.call("lh_read_deck", {})
        assert session.last_receipt.status == r.ERROR
        session.reset(1, faults=[])
        assert session.call("lh_read_deck", {}).ok


def test_extended_seed_and_paged_fault_schedule_match_direct():
    seed = 2**17600 + 7
    faults = [
        {"fault_id": f"tip-check-{i}-" + "x" * 600, "fault_type": "tip_sensor", "onset_step": 1}
        for i in range(8)
    ]
    steps = (Step("lh_read_deck", {}),) * 2
    sequence = Sequence("windowed-reset", DOMAIN, seed, "standard", faults, steps)
    expected = play(DirectSession(DOMAIN), sequence)
    with open_session(DOMAIN) as session:
        assert play(session, sequence).records == expected.records
