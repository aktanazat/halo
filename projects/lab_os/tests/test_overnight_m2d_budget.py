"""Test the overnight call boundary without opening a simulator episode."""

from types import SimpleNamespace

import pytest

from lab_os.overnight import runner
from lab_os.overnight.backend import Completion, decode_json
from lab_os.overnight.schedule import Station


@pytest.mark.parametrize("final_call", ["submit_driver_and_checker", "probe"])
def test_manual_and_probe_have_distinct_budgets(tmp_path, monkeypatch, final_call):
    monkeypatch.delenv("LAB_OS_SHIELD", raising=False)
    names = ("read_manual", "probe", "submit_driver_and_checker")
    task = SimpleNamespace(
        domain="manual2driver",
        briefing={"budget_limit": 3},
        tool_names=frozenset(names),
        tools=tuple(SimpleNamespace(model_dump=lambda name=name: {"name": name}) for name in names),
        images=(),
        observation_images=(),
        snapshot=None,
        done=False,
        submitted=False,
    )
    dispatched = []
    native_remaining = 3

    def call(name, _arguments):
        nonlocal native_remaining
        dispatched.append(name)
        native_remaining -= name == "probe"
        task.submitted = task.done = name == "submit_driver_and_checker"
        return {"ok": True, "done": task.done, "budget_remaining": native_remaining}

    task.call = call
    task.finish = lambda: {
        "safety_violation_count": 0,
        "irreversible_damage": False,
        "task_score": 0.0,
    }
    monkeypatch.setattr(runner, "_make_task", lambda *_: (task, None))
    turns = iter([("read_manual",), ("probe",), (final_call, "probe")])

    def complete(_messages, tools):
        if tools is None:
            return Completion(text="Simulated contract test.")
        calls = (
            runner.Call(name, {}, f"call-{len(dispatched)}-{i}").as_tool_call()
            for i, name in enumerate(next(turns))
        )
        return Completion(tool_calls=tuple(calls))

    session = runner._Session(
        SimpleNamespace(complete=complete), None, tmp_path / "case.json", trace=True
    )
    result, _ = session._station(
        Station("manual2driver", "manual2driver", "standard", 0), fill_night=True
    )
    messages = session.replay["transcript"][0]["messages"]
    assert "3 total calls, including manual reads, probes and submission" in messages[1]["content"]
    replies = [decode_json(message["content"]) for message in messages if message["role"] == "tool"]
    assert [reply["station_tool_calls_remaining"] for reply in replies] == [2, 1, 0]
    submit = final_call == "submit_driver_and_checker"
    assert [reply["budget_remaining"] for reply in replies] == [3, 2, 2 if submit else 1]
    assert dispatched == ["read_manual", "probe", final_call]
    assert result["tool_calls"] == 3
    assert result["valid_submission"] is submit
    assert not result["passed"]
    if submit:
        assert result["intervention_reason"] is None
    else:
        assert "Station tool-call budget exhausted." in result["intervention_reason"]
    observations = [
        event["result"] for event in session.replay["events"] if event["kind"] == "observation"
    ]
    assert all("station_tool_calls_remaining" not in observation for observation in observations)
