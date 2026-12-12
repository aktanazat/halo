"""Qualify the native Gemma 4 call wire format and cutoff guard."""

import json
from importlib.metadata import version

import pytest

from inference.tool_grammar import TOOL_CLOSE, TOOL_OPEN, build_tool_tag, decode_tool_spans

EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}
TUNE = {
    "type": "object",
    "properties": {
        "settings": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {"channel": {"type": "string"}, "level": {"type": "integer"}},
                "required": ["channel", "level"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["settings"],
    "additionalProperties": False,
}


def wire(payload):
    return f"{TOOL_OPEN}call:{payload}{TOOL_CLOSE}"


STATUS = wire("lab_status{}")
TUNED = wire('tune{settings:[{channel:<|"|>42<|"|>,level:5}]}')


def test_wire_decode_preserves_types_and_order():
    assert decode_tool_spans("Prose only.") == []
    assert decode_tool_spans("Before\n" + STATUS + "\nbetween" + TUNED + "\nafter") == [
        ("lab_status", {}), ("tune", {"settings": [{"channel": "42", "level": 5}]})
    ]


@pytest.mark.parametrize("text", [
    wire("lab_status"),
    wire("lab_status!{}"),
    STATUS + TOOL_OPEN + "call:lab_status{",
    STATUS + TOOL_OPEN,
    wire('tune{channel:<|"|>unfinished}'),
    wire("tune{level:1,level:2}"),
    wire("tune{level:01}"),
    wire("tune{settings:[{level:1]}"),
    wire("tune{level:bare}"),
])
def test_rejects_partial_or_ambiguous_wire(text):
    with pytest.raises(ValueError):
        decode_tool_spans(text)


def test_tool_declarations_are_request_local_and_cache_stable():
    left = build_tool_tag({"lab_status": EMPTY, "tune": TUNE})
    assert left == build_tool_tag({"tune": TUNE, "lab_status": EMPTY})
    right = build_tool_tag({"fresh_status": EMPTY})
    fmt = json.loads(right)["format"]
    assert fmt["triggers"] == [TOOL_OPEN]
    assert [tag["begin"] for tag in fmt["tags"]] == [f"{TOOL_OPEN}call:fresh_status"]
    assert fmt["tags"][0]["content"]["style"] == "gemma"
    with pytest.raises(ValueError):
        build_tool_tag({"status!": EMPTY})


def test_compiled_grammar_free_text_and_gemma_calls():
    xgr = pytest.importorskip("xgrammar")
    if tuple(map(int, version("xgrammar").split(".")[:3])) < (0, 2, 9):
        pytest.skip("Gemma 4 tags need xgrammar 0.2.9 or later")
    # Byte vocabulary exercises the C++ grammar without model files or a GPU.
    info = xgr.TokenizerInfo([bytes([n]) for n in range(128)] + [b"<eos>"], stop_token_ids=[128])
    compiler = xgr.GrammarCompiler(info)
    compiled = compiler.compile_structural_tag(build_tool_tag({"lab_status": EMPTY, "tune": TUNE}))

    def accepts(grammar, value):
        matcher = xgr.GrammarMatcher(grammar)
        return matcher.accept_string(value) and matcher.is_completed()

    for text in ["Prose only.", STATUS, TUNED, "Before\n" + STATUS + "\n" + TUNED + "\nAfter"]:
        assert accepts(compiled, text), text
    for text in [wire("lab_status"), wire("lab_status!{}"), wire("other{}"),
                 wire("lab_status{invented:true}"), wire("tune{}"),
                 wire('tune{settings:[{channel:<|"|>a<|"|>,level:<|"|>5<|"|>}]}'),
                 STATUS + TOOL_OPEN + "call:lab_status{}"]:
        assert not accepts(compiled, text), text

    changed = compiler.compile_structural_tag(build_tool_tag({"other": EMPTY}))
    assert accepts(changed, wire("other{}"))
    assert not accepts(changed, STATUS)

    for required, parallel in [(True, True), (True, False), (False, False)]:
        mode = compiler.compile_structural_tag(
            build_tool_tag({"lab_status": EMPTY, "tune": TUNE}, required=required, parallel=parallel)
        )
        assert accepts(mode, "Before\n" + STATUS + "\nAfter")
        assert accepts(mode, "Ordinary prose.") is (not required)
        assert accepts(mode, STATUS + "\nBetween\n" + TUNED + "\nAfter") is parallel
        assert not accepts(mode, "Before\n" + wire("other{}") + "\nAfter")
