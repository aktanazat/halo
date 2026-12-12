"""Round-trip all ScreenCheck action types through the pinned native template."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot_native import convert, native_contract
from pilot_tool_parse import parse_tool_call


@pytest.fixture(scope="module")
def native_inputs():
    for name in ("PILOT_ENV", "PILOT_WRAPPER", "PILOT_ASSETS"):
        if not os.environ.get(name):
            pytest.skip(f"native pilot inputs are unavailable: {name} is unset")
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as exc:
        if exc.name != "transformers":
            raise
        pytest.skip("optional transformers integration is unavailable")

    tools, mapping = native_contract(os.environ["PILOT_ENV"], os.environ["PILOT_WRAPPER"])
    tokenizer = AutoTokenizer.from_pretrained(os.environ["PILOT_ASSETS"], local_files_only=True)
    return tools, mapping, tokenizer


@pytest.mark.parametrize(
    "action",
    [
        {"action": "click", "element_id": "run_button"},
        {"action": "type_value", "element_id": "run_time", "value": 22.0},
        {"action": "select_tab", "tab": "Column"},
        {"action": "dismiss_modal"},
        {"action": "assert_visual_readback", "element_id": "interlock_led", "expected": "green"},
        {"action": "abort_with_reason", "reason": "interlock active"},
        {"action": "start_run"},
    ],
)
def test_native_action_roundtrip(action, native_inputs):
    tools, mapping, tokenizer = native_inputs
    row = {"messages": [{"role": "assistant", "content": json.dumps(action)}]}
    native = convert(row, tools)
    rendered = tokenizer.apply_chat_template(native, tokenize=False, add_generation_prompt=False)
    calls = parse_tool_call(rendered[rendered.index("<|tool_call>") :])
    mapped, error = mapping(calls)
    assert error is None
    assert mapped == action
