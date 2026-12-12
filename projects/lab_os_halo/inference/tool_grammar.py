"""Request-local xgrammar constraints for the native Gemma 4 call format."""

import json
import re

TOOL_OPEN = "<|tool_call>"
TOOL_CLOSE = "<tool_call|>"
_STRING_DELIMITER = '<|"|>'
_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}", re.ASCII)
_CALL = re.compile(
    re.escape(TOOL_OPEN) + r"call:([a-zA-Z0-9_-]{1,64})\{(.*?)\}" + re.escape(TOOL_CLOSE),
    re.DOTALL,
)

_TOKEN = re.compile(
    r'\s*(?:(?P<key>[A-Za-z0-9_.-]+)(?=\s*:)|(?P<quote><\|"\|>)'
    r"|(?P<literal>[{}\[\],:]|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    r"|true|false|null))",
    re.ASCII,
)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate argument key: {key!r}")
        result[key] = value
    return result


def _native_object(body: str) -> dict:
    pos, tokens = 0, []
    while pos < len(body):
        token = _TOKEN.match(body, pos)
        if token is None:
            raise ValueError("Invalid Gemma argument token.")
        pos = token.end()
        if token["quote"]:
            end = body.find(_STRING_DELIMITER, pos)
            if end == -1:
                raise ValueError("Unterminated Gemma string.")
            tokens.append(json.dumps(body[pos:end], ensure_ascii=False))
            pos = end + len(_STRING_DELIMITER)
        elif token["key"] is not None:
            tokens.append(json.dumps(token["key"]))
        else:
            tokens.append(token["literal"])
    # Token separators prevent malformed values such as `01` or `t rue`
    # from being accidentally fused into valid JSON tokens.
    return json.loads(" ".join(tokens), object_pairs_hook=_unique_keys)


def build_tool_tag(schemas: dict, *, required: bool = False, parallel: bool = True) -> str:
    """Build a structural tag that permits prose until the native tool opener.

    Gemma 4 does not generate JSON directly: xgrammar's Gemma style uses bare
    keys and native string delimiters, including in nested objects and arrays.
    A trigger on the opener (not on a known name) also catches invented names.
    """
    if not schemas:
        raise ValueError("A tool constraint needs at least one function.")
    tags = []
    for name, schema in sorted(schemas.items()):
        if not _NAME.fullmatch(name):
            raise ValueError(f"Invalid function name: {name!r}")
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise ValueError(f"Expected an object schema for function {name!r}.")
        tags.append(
            {
                "type": "tag",
                "begin": f"{TOOL_OPEN}call:{name}",
                "content": {
                    "type": "json_schema",
                    "style": "gemma",
                    "json_schema": schema,
                    "excludes": [TOOL_OPEN, TOOL_CLOSE, _STRING_DELIMITER],
                },
                "end": TOOL_CLOSE,
            }
        )
    prose = {"type": "any_text", "excludes": [TOOL_OPEN, TOOL_CLOSE]}
    repeated = {
        "type": "triggered_tags",
        "triggers": [TOOL_OPEN],
        "tags": tags,
        "excludes": [TOOL_CLOSE],
    }
    if required or not parallel:
        # xgrammar's at_least_one starts with a call, not with free text.
        # Use explicit prose boundaries and a mandatory call instead.
        one = {"type": "or", "elements": tags}
        fmt = {"type": "sequence", "elements": [prose, one, repeated if parallel else prose]}
        if not required:
            fmt = {"type": "or", "elements": [prose, fmt]}
    else:
        fmt = repeated
    return json.dumps(
        {"type": "structural_tag", "format": fmt},
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    )


def decode_tool_spans(text: str) -> list[tuple[str, dict]]:
    """Decode all native tool spans exactly, without guessing truncated fields."""
    calls = []
    end = 0
    while (start := text.find(TOOL_OPEN, end)) != -1:
        call = _CALL.match(text, start)
        if call is None or TOOL_OPEN in call[2] or TOOL_CLOSE in call[2]:
            raise ValueError("Malformed or incomplete Gemma tool span.")
        calls.append((call[1], _native_object("{" + call[2] + "}")))
        end = call.end()
    return calls
