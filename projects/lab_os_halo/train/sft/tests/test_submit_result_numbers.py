"""The actual SFT writer must never encode string-valued physical parameters."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture
def encoded(monkeypatch):
    directory = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(directory))
    policies = types.ModuleType("evals.policies")
    policies.HEURISTICS = {}
    halo = types.ModuleType("lab_os.halo_env")
    for name in ("SYSTEM_PROMPT", "TASK_PROMPTS", "LabTask", "compact", "split_seed"):
        setattr(halo, name, None)
    monkeypatch.setitem(sys.modules, "evals", types.ModuleType("evals"))
    monkeypatch.setitem(sys.modules, "evals.policies", policies)
    monkeypatch.setitem(sys.modules, "lab_os", types.ModuleType("lab_os"))
    monkeypatch.setitem(sys.modules, "lab_os.halo_env", halo)
    spec = importlib.util.spec_from_file_location("test_sft_writer", directory / "gen_traces.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.encoded


def row(value, *, wire=False):
    args = {"parameters": {"T_c_K": value}, "evidence_steps": [1]}
    if wire:
        args = json.dumps(args)
    return {"prompt": [{"role": "assistant", "tool_calls": [{"function": {
        "name": "submit_result", "arguments": args,
    }}]}], "tools": []}


@pytest.mark.parametrize("value", ["12.5", "1e-3", True, None, float("nan"), float("inf")])
@pytest.mark.parametrize("wire", [False, True])
def test_quoted_or_invalid_numbers_are_rejected(encoded, value, wire):
    with pytest.raises(ValueError):
        encoded(row(value, wire=wire))


def test_numbers_remain_json_numbers(encoded):
    parsed = json.loads(encoded(row(12.5)))
    args = parsed["prompt"][0]["tool_calls"][0]["function"]["arguments"]
    assert type(args["parameters"]["T_c_K"]) is float
    assert args["parameters"]["T_c_K"] == 12.5


def test_serialized_arguments_are_rejected_even_when_numeric(encoded):
    with pytest.raises(ValueError, match="arguments must be an object"):
        encoded(row(12.5, wire=True))
