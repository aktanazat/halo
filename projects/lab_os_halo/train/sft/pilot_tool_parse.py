"""Strict parser for one Gemma 4 tool-call block with flat scalar arguments.

The pinned template uses <|tool_call>call:name{key:value}<tool_call|> and
<|"|> delimiters for strings. Reject prose, nested values, duplicate keys,
non-finite numbers, and multiple calls rather than guessing intent. This is not
the vLLM parser; results must not be reported as vLLM parse rates.
"""

import json
import re

_BLOCK = re.compile(
    r"^\s*<\|tool_call>call:([A-Za-z_][A-Za-z0-9_]*)\{(.*)\}<tool_call\|>(?:<\|tool_response>)?\s*$",
    re.DOTALL,
)
_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*:")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def parse_tool_call(text):
    match = _BLOCK.fullmatch(text)
    if not match:
        raise ValueError("Not exactly one native tool-call block")
    name, body = match.groups()
    args = {}
    while body:
        key_match = _KEY.match(body)
        if not key_match:
            raise ValueError("Invalid argument key")
        key = key_match.group()[:-1]
        if key in args:
            raise ValueError("Duplicate argument")
        body = body[key_match.end() :]
        if body.startswith('<|"|>'):
            body = body[5:]
            end = body.find('<|"|>')
            if end < 0:
                raise ValueError("Unterminated string")
            value, body = body[:end], body[end + 5 :]
        else:
            number = _NUMBER.match(body)
            if number:
                value, body = json.loads(number.group()), body[number.end() :]
                if isinstance(value, float) and not __import__("math").isfinite(value):
                    raise ValueError("Non-finite argument")
            else:
                literal = next((x for x in ("true", "false", "null") if body.startswith(x)), None)
                if literal is None:
                    raise ValueError("Invalid scalar argument")
                value, body = json.loads(literal), body[len(literal) :]
        args[key] = value
        if body:
            if not body.startswith(",") or len(body) == 1:
                raise ValueError("Invalid argument separator")
            body = body[1:]
    return [
        {
            "id": "generated",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, allow_nan=False)},
        }
    ]
