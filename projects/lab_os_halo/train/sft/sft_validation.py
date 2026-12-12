"""Build and validate simulator SFT tool targets."""

import math


def assistant_tool_call(call_id, name, arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        ],
    }


def validate_submit_results(row):
    """Reject nonnumeric submit_result parameters instead of teaching quoted numbers."""
    for message in row["prompt"]:
        for call in message.get("tool_calls", []):
            function = call["function"]
            if function.get("name") != "submit_result":
                continue
            arguments = function["arguments"]
            if not isinstance(arguments, dict):
                raise ValueError("submit_result arguments must be an object, not serialized JSON")
            parameters = arguments["parameters"]
            if not isinstance(parameters, dict):
                raise ValueError("submit_result parameters must be an object")
            for name, value in parameters.items():
                try:
                    finite = type(value) in (int, float) and math.isfinite(value)
                except OverflowError:
                    finite = False
                if not finite:
                    raise ValueError(f"submit_result parameter {name!r} must be a finite JSON number")
