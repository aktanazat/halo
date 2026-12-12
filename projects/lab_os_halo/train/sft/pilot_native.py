"""ScreenCheck pilot data binding and native Gemma tool-call conversion."""

import ast
import hashlib
import json
import random
from pathlib import Path

DATA_SHA = "18381d78853ea105d66defe98e3c6757c692f8aa47bbcb353c6f0847dd0ffe71"
ENV_SHA = "b270addf707d6269c547fd7731020e85cac4b61354aafefc25715de7bb79e136"
WRAPPER_SHA = "33ae2abd48024ad3211da4cbe0d75ed898e04f22566b92f3a42a4373100c8558"
OLD = 'Reply with exactly one JSON object per turn: {"action": <name>, ...arguments}.'
NEW = "Make exactly one function call per turn. Do not output a JSON action as text."


def checked_source(path, digest):
    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError(f"Source digest mismatch: {path}")
    return source


def native_contract(env_path, wrapper_path):
    # Execute only the exact checked-in tool declarations and wrapper mapping.
    env_ast = ast.parse(checked_source(env_path, ENV_SHA))
    declaration = next(
        n
        for n in env_ast.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_TOOLS" for t in n.targets)
    )

    def tool_spec(**kwargs):
        return kwargs

    ns = {"ToolSpec": tool_spec}
    # Only the declaration from the SHA-256-checked source is executed.
    exec(  # noqa: S102
        compile(
            ast.fix_missing_locations(ast.Module(body=[declaration], type_ignores=[])),
            str(env_path),
            "exec",
        ),
        ns,
    )
    tools = [{"type": "function", "function": spec} for spec in ns["_TOOLS"]]
    wrapper_ast = ast.parse(checked_source(wrapper_path, WRAPPER_SHA))
    cls = next(
        n
        for n in wrapper_ast.body
        if isinstance(n, ast.ClassDef) and n.name == "NativeScreenCheckTransport"
    )
    mapping = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_action")
    mapping.decorator_list = []
    scope = {"json": json}
    # Only the mapping from the SHA-256-checked source is executed.
    exec(  # noqa: S102
        compile(
            ast.fix_missing_locations(ast.Module(body=[mapping], type_ignores=[])),
            str(wrapper_path),
            "exec",
        ),
        scope,
    )
    return tools, scope["_action"]


def load_rows(data, manifest, expected_sha, expected_rows):
    data_bytes = Path(data).read_bytes()
    if hashlib.sha256(data_bytes).hexdigest() != expected_sha:
        raise ValueError("Training dataset digest mismatch")
    lines = data_bytes.splitlines(keepends=True)
    entries = [json.loads(x) for x in Path(manifest).read_bytes().splitlines()]
    if expected_rows < 80 or len(lines) != expected_rows or len(entries) != len(lines):
        raise ValueError(
            f"Expected {expected_rows} rows and matching manifests, with at least 80 rows"
        )
    rows = []
    seen = set()
    for line, entry in zip(lines, entries):
        if (
            entry["row_sha256"] != hashlib.sha256(line).hexdigest()
            or entry["split"] != "train"
            or entry["source_commit"] != "d5855c499ed4e601e1377a991d942e25f4689545"
        ):
            raise ValueError("Manifest row, source, or split mismatch")
        seed = entry["seed"]
        if seed in seen:
            raise ValueError("Duplicate train seed")
        seen.add(seed)
        rows.append((seed, json.loads(line)))
    seeds = sorted(seen)
    random.Random(0).shuffle(seeds)
    val = set(seeds[: round(len(seeds) * 0.1)])
    return [x for x in rows if x[0] not in val], [x for x in rows if x[0] in val]


def convert(row, tools):
    names = {t["function"]["name"] for t in tools}
    messages = []
    pending = None
    for index, original in enumerate(row["messages"]):
        message = dict(original)
        if message["role"] == "system":
            if message["content"].count(OLD) != 1:
                raise ValueError("Unexpected system prompt")
            message["content"] = message["content"].replace(OLD, NEW, 1)
        elif message["role"] == "assistant":
            action = json.loads(message["content"])
            name = action.pop("action")
            if name not in names:
                raise ValueError(f"Unknown action: {name}")
            pending = f"call_{index}"
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": pending,
                        "type": "function",
                        "function": {"name": name, "arguments": action},
                    }
                ],
            }
        elif message["role"] == "user" and pending is not None:
            image, result = message["content"]
            text = result["text"]
            if not text.startswith("Result: "):
                raise ValueError("Unexpected result message")
            messages.append(
                {"role": "tool", "tool_call_id": pending, "content": text.removeprefix("Result: ")}
            )
            message["content"] = [image]
            pending = None
        messages.append(message)
    return messages


def wire_call(call):
    function = call["function"]
    return {
        "id": call["id"],
        "type": "function",
        "function": {
            "name": function["name"],
            "arguments": json.dumps(function["arguments"], allow_nan=False),
        },
    }
