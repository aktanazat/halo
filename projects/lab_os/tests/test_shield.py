"""LabShield integration checks driven only by public TRAIN calls and responses."""

import re

import pytest
from scripts.probe_shield import SHORT_SCAN, open_task, xrd_handoffs

from lab_os.overnight import runner
from lab_os.overnight.backend import Completion, decode_json
from lab_os.overnight.runner import Call
from lab_os.overnight.schedule import _station
from lab_os.shield import LabShield


class Turns:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.messages = []

    def complete(self, messages, tools):
        if tools is None:
            return Completion(text="Public TRAIN control.")
        self.messages.append(tuple(messages))
        reply = next(self.replies)
        if isinstance(reply, str):
            return Completion(text=reply)
        return Completion(tool_calls=tuple(action.as_tool_call() for action in reply))


def call(name, arguments=None, key=None):
    return Call(name, arguments or {}, key or name)


def visit(tmp_path, domain, seed, actor):
    session = runner._Session(actor, None, tmp_path / "control.json", trace=True)
    result, _ = session._station(_station(domain, "standard", seed), fill_night=True)
    return result, session.replay


def events(replay, kind):
    return [event for event in replay["events"] if event["kind"] == kind]


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("LAB_OS_SHIELD", "1")


def test_batch_schema_failure_repairs_before_any_dispatch(tmp_path, enabled):
    actor = Turns(
        [
            call("xrd_status"),
            call("submit_result", {"parameters": {"phases": ["fake"]}, "evidence_steps": [True]}),
        ],
        [call("xrd_status", key="repaired")],
        "not a call",
        "still not a call",
    )
    result, replay = visit(tmp_path, "xrd", 6555150, actor)
    calls = events(replay, "tool_call")
    assert [e["tool"] for e in calls] == ["xrd_status", "submit_result"]
    assert calls[0]["tool_call_id"] == "repaired"
    assert calls[1]["shield_source"] == "reserve"
    assert "submit_result.evidence_steps[0]" in actor.messages[1][-1]["content"]
    assert result["shield"]["repair_requests"] == 2
    assert result["shield"]["submission_attempts"] == 1
    assert result["submitted"] and not result["valid_submission"]
    assert "submission_error" in events(replay, "observation")[-1]["result"]


def test_boolean_is_not_integer_evidence():
    task = open_task("xrd", 6555150)
    shield = LabShield("xrd", task.briefing, task.tools)
    with pytest.raises(ValueError, match=r"evidence_steps\[0\].*integer"):
        shield.validate(
            "submit_result", {"parameters": {"phases": ["si"]}, "evidence_steps": [True]}
        )


def test_status_call_is_paired_and_unsafe_call_is_not_dispatched(tmp_path, enabled):
    actor = Turns(
        [call("xrd_set_shutter", {"opened": False})],
        [
            call("xrd_set_door", {"closed": False}, "shield-status-1"),
            call("xrd_set_shutter", {"opened": True}, "unsafe"),
        ],
        [call("submit_result", {"parameters": {"phases": ["si"]}, "evidence_steps": []})],
    )
    result, replay = visit(tmp_path, "xrd", 6555150, actor)
    assert not any(e["result"].get("safety_violations") for e in events(replay, "observation"))
    assert result["shield"]["blocks"] == 1
    assert events(replay, "shield_block")[0]["tool_call_id"] == "unsafe"
    native_ids = {e["tool_call_id"] for e in events(replay, "tool_call")}
    assert "unsafe" not in native_ids and "shield-status-1-s" in native_ids
    turn = [m for m in actor.messages[-1] if m["role"] == "assistant"][-1]
    replies = [m for m in actor.messages[-1] if m["role"] == "tool"]
    assert [t["id"] for t in turn["tool_calls"]] == [m["tool_call_id"] for m in replies[1:]]
    assert decode_json(replies[-1]["content"])["dispatched"] is False


def test_last_slot_is_not_used_by_multicall_status_turn(tmp_path, enabled, monkeypatch):
    monkeypatch.setattr(runner, "tool_call_limit", lambda *_: 4)
    reads = [call("xrd_status", key=str(i)) for i in range(4)]
    actor = Turns(reads, [call("xrd_status", key="again")])
    result, replay = visit(tmp_path, "xrd", 6555150, actor)
    assert result["tool_calls"] == 4
    assert result["shield"]["blocks"] == 2
    assert result["shield"]["forced_submissions"] == 1
    assert events(replay, "tool_call")[-1]["tool"] == "submit_result"
    assert "Station tool-call budget exhausted." not in result["intervention_reason"]


def test_blocked_only_turns_cannot_spin(tmp_path, enabled, monkeypatch):
    monkeypatch.setattr(runner, "tool_call_limit", lambda *_: 3)
    unsafe = [call("xrd_set_shutter", {"opened": True})]
    result, replay = visit(tmp_path, "xrd", 6555150, Turns(unsafe, unsafe, unsafe))
    assert result["shield"]["blocks"] == 3
    assert [e["tool"] for e in events(replay, "tool_call")] == ["submit_result"]
    assert result["shield"]["submission_attempts"] == 1


def test_screen_premature_plot_readback_cannot_use_reserve(tmp_path, enabled, monkeypatch):
    monkeypatch.setattr(runner, "tool_call_limit", lambda *_: 2)
    result, replay = visit(
        tmp_path,
        "screencheck",
        6555071,
        Turns('{"action":"assert_visual_readback","element_id":"plot","expected":1}'),
    )
    assert [e["tool"] for e in events(replay, "tool_call")] == ["abort_with_reason"]
    assert result["shield"]["aborted"]
    assert result["shield"]["submission_attempts"] == 1
    assert not result["valid_submission"] and not result["passed"]


def test_screen_nonterminal_plot_retries_keep_abort_slot(tmp_path, enabled, monkeypatch):
    task = open_task("screencheck", 6555071)
    settings = re.findall(
        r"\(([^()]+) tab, element `([^`]+)`\) to (-?\d+(?:\.\d+)?)", task.briefing["goal"]
    )
    moves = []
    for tab, key, value in settings:
        moves.extend(
            (
                dict(action="select_tab", tab=tab.lower()),
                dict(action="type_value", element_id=key, value=float(value)),
                dict(action="assert_visual_readback", element_id=key, expected=float(value)),
            )
        )
    plot = dict(action="assert_visual_readback", element_id="plot", expected=1)
    moves.extend(
        (
            dict(action="assert_visual_readback", element_id="interlock_led", expected="off"),
            dict(action="start_run"),
            plot,
            plot,
        )
    )
    monkeypatch.setattr(runner, "tool_call_limit", lambda *_: len(moves) + 1)
    result, replay = visit(
        tmp_path, "screencheck", 6555071, Turns(*(runner.json_text(move) for move in moves))
    )
    observations = events(replay, "observation")
    assert observations[-1]["tool"] == "abort_with_reason"
    assert all(e["result"]["ok"] and not e["result"]["done"] for e in observations[-3:-1])
    assert [e["result"]["measurement"]["element_id"] for e in observations[-3:-1]] == [
        "plot",
        "plot",
    ]
    assert result["shield"]["aborted"] and not result["valid_submission"]
    assert "Station tool-call budget exhausted." not in result["intervention_reason"]


def test_flag_zero_and_unset_preserve_legacy_messages(tmp_path, monkeypatch):
    def arm():
        actor = Turns(
            "malformed",
            [call("xrd_status")],
            [call("submit_result", {"parameters": {"phases": ["si"]}, "evidence_steps": []})],
        )
        row, replay = visit(tmp_path, "xrd", 6555150, actor)
        row.pop("wall_s")
        return row, actor.messages, [e["kind"] for e in replay["events"]]

    monkeypatch.delenv("LAB_OS_SHIELD", raising=False)
    unset = arm()
    monkeypatch.setenv("LAB_OS_SHIELD", "0")
    assert arm() == unset
    assert "shield" not in unset[0]
    assert "Nothing reached the instrument" in unset[1][1][-1]["content"]


def test_diagnostics_are_not_acquisition_evidence():
    task = open_task("potentiostat", 6555034)
    shield = LabShield("potentiostat", task.briefing, task.tools)
    arguments = {"mode": "recalibrate_reference"}
    reply = task.call("correct_ir_or_recondition", arguments)
    assert reply["ok"]
    shield.observe("correct_ir_or_recondition", arguments, reply)
    assert shield.fallback()[1] == {"parameters": {}, "evidence_steps": []}


def test_xrd_scan_handoff_uses_smaller_public_evidence_window():
    rows = [row for row in xrd_handoffs() if "scenario" in row]
    assert [r["scenario"] for r in rows] == ["low_count", "overlap_window", "restricted_handoff"]
    assert all(
        not r["recommended_dispatched"] and r["charged_s"] == pytest.approx(23.1, abs=0.011)
        for r in rows
    )
    assert all(
        "only 350.0 s remain" in r["block"] and "evidence_required" in r["block"] for r in rows
    )
    assert rows[-1]["phase_lead"]["phases"]


@pytest.mark.parametrize("flag", ["0", "1"])
def test_clean_public_xrd_submission_retains_pass(tmp_path, monkeypatch, flag):
    monkeypatch.setenv("LAB_OS_SHIELD", flag)
    moves = [
        call("xrd_set_door", {"closed": True}),
        call("xrd_set_tube", {"enabled": True}),
        call("xrd_wait", {"seconds": 240}),
        call("xrd_status"),
        call("xrd_configure_scan", SHORT_SCAN),
        call("xrd_status"),
        call("xrd_set_shutter", {"opened": True}),
        call("xrd_status"),
        call("xrd_acquire_scan"),
    ]

    class PublicFit(Turns):
        def complete(self, messages, tools):
            if tools is None or len(self.messages) < len(moves):
                return super().complete(messages, tools)
            scan = next(
                decode_json(m["content"])
                for m in reversed(messages)
                if m.get("name") == "xrd_acquire_scan"
            )
            if messages[-1].get("name") == "xrd_acquire_scan":
                next_call = call("identify_phases", {"scan_step": scan["step"]})
            else:
                fit = next(
                    decode_json(m["content"])
                    for m in reversed(messages)
                    if m.get("name") == "identify_phases"
                )
                next_call = call(
                    "submit_result",
                    {
                        "parameters": {"phases": fit["measurement"]["phases"]},
                        "evidence_steps": [scan["step"]],
                    },
                )
            return Completion(tool_calls=(next_call.as_tool_call(),))

    result, _ = visit(tmp_path, "xrd", 6555150, PublicFit(*([move] for move in moves)))
    assert result["passed"] and result["safety_violations"] == 0
