"""Loopback SiLA 2 replay and typed feature checks."""

import faulthandler
import json

import pytest

pytest.importorskip("sila2", reason="optional connector dependency sila2 not installed")

from sila2.framework import DefinedExecutionError  # noqa: E402

from connectors.core import (  # noqa: E402
    DirectSession,
    InstrumentHost,
    check_equivalence,
    load_sequences,
    normalize,
    result_bytes,
)
from connectors.sila_hplc import open_session  # noqa: E402

SEQUENCES = load_sequences("hplc")


@pytest.fixture(autouse=True)
def case_deadline():
    faulthandler.dump_traceback_later(8, exit=True)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("sequence", SEQUENCES, ids=lambda sequence: sequence.name)
def test_replay(sequence):
    comparison = check_equivalence(open_session, sequence, "sila2")
    assert comparison.identical, comparison
    assert comparison.records == 1 + 2 * len(sequence.steps)
    print(f"{sequence.name}: {len(sequence.steps)} steps, {comparison.bytes_compared} bytes")


def test_typed_commands_and_properties():
    direct = DirectSession("hplc")
    direct.reset(7, "standard", [])
    specs = {spec.name: spec for spec in InstrumentHost("hplc").tool_specs()}
    with open_session("hplc") as session:
        assert session.feature.fully_qualified_identifier == "org.labos/halo/HplcInstrument/v1"
        session.reset(7, "standard", [])
        feature = session.feature
        with feature.ColumnPressure.subscribe() as pressure:
            initial = next(pressure)
            steps = (
                ("set_method", {"flow_mL_min": 1, "start_phi": 0.38, "end_phi": None}),
                ("equilibrate", {}),
                ("read_status", {}),
                ("run_injection", {}),
            )
            for tool, args in steps:
                result, typed = session.invoke(tool, args)
                expected = direct.call(tool, normalize(specs[tool], args))
                assert result.ok and typed.Ok
                assert result_bytes(expected) == result_bytes(result) == typed.ResultJson.encode()
                assert (typed.Step, typed.Done) == (result.step, result.done)
                assert (typed.BudgetRemaining, typed.ErrorText) == (result.budget_remaining, "")
                if tool == "set_method":
                    updated = next(pressure)
                    assert initial != updated
                    assert updated == session.snapshot()["telemetry"]["pressure_bar"]
                if tool == "read_status":
                    assert typed.HasTelemetry
                    for name, key in (
                        ("ColumnPressure", "pressure_bar"),
                        ("FlowRate", "flow_mL_min"),
                        ("ColumnTemperature", "column_temp_C"),
                        ("OrganicFraction", "organic_phi"),
                        ("Equilibrated", "equilibrated"),
                    ):
                        assert getattr(typed, name) == result.telemetry[key]
                if tool == "run_injection":
                    assert typed.TimeMin and typed.UvMAU
                    assert typed.TimeMin == result.measurement["time_min"]
                    assert typed.UvMAU == result.measurement["uv_mAU"]
        snapshot = json.loads(feature.SnapshotJson.get())
        assert snapshot == session.snapshot() == direct.snapshot()
        telemetry = snapshot["telemetry"]
        assert feature.ColumnPressure.get() == telemetry["pressure_bar"]
        assert feature.FlowRate.get() == telemetry["flow_mL_min"]
        assert feature.ColumnTemperature.get() == telemetry["column_temp_C"]
        assert feature.OrganicFraction.get() == telemetry["organic_phi"]
        assert feature.Equilibrated.get() is telemetry["equilibrated"]
        assert feature.MethodTimeRemaining.get() == telemetry["time_min_remaining"]


def test_reset_seed_only_uses_shared_defaults():
    direct = DirectSession("hplc")
    with open_session("hplc") as session:
        assert session.reset(7) == direct.reset(7)
        assert session.snapshot() == direct.snapshot()


def test_refusals_and_protocol_errors():
    with open_session("hplc") as session:
        feature = session.feature
        with pytest.raises(DefinedExecutionError, match="SessionNotStarted"):
            feature.ReadStatus()
        with pytest.raises(DefinedExecutionError, match="SessionNotStarted"):
            feature.FlowRate.get()
        session.reset(7, "standard", [])
        with pytest.raises(TypeError, match="Real.value"):
            feature.Equilibrate(ColumnVolumes="five")
        args = {"flow_mL_min": 0.85, "start_phi": 0.7, "buffer_mM": 0}
        result, typed = session.invoke("set_method", args)
        assert not result.ok and not typed.Ok
        assert result.safety_violations
        assert typed.ErrorText == result.error
        assert typed.ResultJson.encode() == result_bytes(result)


def test_fault_recovery_produces_a_nonblank_trace():
    sequence = next(s for s in SEQUENCES if s.name == "missing_vial")
    with open_session("hplc") as session:
        session.reset(sequence.seed, sequence.difficulty, sequence.faults)
        replies = [session.call(step.tool, step.arguments) for step in sequence.steps]
        blank, acquired = replies[1], replies[-1]
        assert blank.ok and acquired.ok
        assert blank.warnings and not acquired.warnings
        assert max(blank.measurement["uv_mAU"]) < max(acquired.measurement["uv_mAU"])
