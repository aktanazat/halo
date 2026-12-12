"""Opt-in OpenAI transport for the pinned ScreenCheck chat loop."""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from functools import wraps
from unittest.mock import patch

_JSON_INSTRUCTION = 'Reply with exactly one JSON object per turn: {"action": <name>, ...arguments}.'
_TOOL_INSTRUCTION = 'Make exactly one function call per turn. Do not output a JSON action as text.'


class NativeScreenCheckTransport:
    def __init__(self, client, task, endpoint_error):
        self.client = client
        self.endpoint_error = endpoint_error
        self.tools = [{"type": "function", "function": {"name": spec.name, "description": spec.description,
                                                         "parameters": spec.parameters}} for spec in task.tools]
        self.history = []
        self.pending = None

    def complete(self, messages, _tools, seed):
        if not self.history:
            prompt, screenshot = messages
            self.history.extend(({**prompt, "content": self._system_prompt(prompt["content"])},
                                 screenshot))
        else:
            screenshot = messages[-1]
            if self.pending is not None:
                image, result = screenshot["content"]
                self.history.append({"role": "tool", "tool_call_id": self.pending,
                                     "content": result["text"].removeprefix("Result: ")})
                screenshot = {**screenshot, "content": [image]}
            else:
                image, _ = screenshot["content"]
                screenshot = {**screenshot, "content": [image, {"type": "text", "text":
                              "Your last response did not contain exactly one valid function call. Try again."}]}
            self.history.append(screenshot)
        reply = self._request(seed)
        action, reason = self._action(reply.get("tool_calls"))
        if reason:
            self.pending = None
            self.history.append({"role": "assistant", "content": f"Invalid function call: {reason}."})
            return {"content": f"native_transport:{reason}"}
        call, = reply["tool_calls"]
        self.pending = call["id"]
        self.history.append({"role": "assistant", "content": reply.get("content") or "", "tool_calls": [call]})
        return {"content": json.dumps(action, allow_nan=False)}

    @staticmethod
    def _system_prompt(text):
        if _JSON_INSTRUCTION not in text:
            raise ValueError("Unrecognized pinned ScreenCheck output instruction")
        return text.replace(_JSON_INSTRUCTION, _TOOL_INSTRUCTION, 1)

    @staticmethod
    def _action(calls):
        if not calls:
            return None, "no_tool_call"
        if not isinstance(calls, list):
            return None, "malformed_tool_call"
        if len(calls) != 1:
            return None, "multiple_tool_calls"
        call = calls[0]
        if (not isinstance(call, dict) or call.get("type") != "function"
                or not isinstance(call.get("id"), str) or not call["id"]):
            return None, "malformed_tool_call"
        function = call.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            return None, "malformed_tool_call"
        raw = function.get("arguments")
        if not isinstance(raw, str):
            return None, "malformed_arguments"
        try:
            arguments = json.loads(raw)
            if not isinstance(arguments, dict) or "action" in arguments:
                return None, "malformed_arguments"
            json.dumps(arguments, allow_nan=False)
        except ValueError:
            return None, "malformed_arguments"
        return {"action": function["name"], **arguments}, None

    def _request(self, seed):
        client = self.client
        body = {"model": client.model, "messages": self.history, "temperature": client.temperature,
                "max_tokens": client.max_tokens, "seed": seed, "tools": self.tools, "tool_choice": "auto"}
        headers = {"Content-Type": "application/json"}
        if client.api_key:
            headers["Authorization"] = f"Bearer {client.api_key}"
        request = urllib.request.Request(client.url, data=json.dumps(body).encode(), headers=headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=client.timeout) as response:
                    return json.load(response)["choices"][0]["message"]
            except urllib.error.HTTPError as exc:
                if exc.code not in client.RETRY_STATUS or attempt == 3:
                    raise self.endpoint_error(f"{client.url} returned {exc.code}: {exc.read()[:300]!r}") from exc
            except urllib.error.URLError as exc:
                if attempt == 3:
                    raise self.endpoint_error(f"{client.url} unreachable: {exc.reason}") from exc
            except (ValueError, LookupError, TypeError) as exc:
                raise self.endpoint_error(f"{client.url} answered without a message: {exc!r}"[:400]) from exc
            time.sleep(2 ** (attempt + 1))
        raise AssertionError("unreachable")


def wrap_chat(run_chat, endpoint_error):
    @wraps(run_chat)
    def wrapped(task, client, recorder, max_turns, seed):
        if task.domain == "screencheck":
            client = NativeScreenCheckTransport(client, task, endpoint_error)
        return run_chat(task, client, recorder, max_turns, seed)

    return wrapped


def main(argv=None):
    from evals import run_baselines

    args = list(sys.argv[1:] if argv is None else argv)
    flag = "--screencheck-native-tools"
    if flag not in args:
        return run_baselines.main(args)
    args.remove(flag)
    parsed = run_baselines.parse_args(args)
    if parsed.policy != "openai" or "screencheck" not in parsed.suites:
        raise SystemExit(f"{flag} requires --policy openai --vision and ScreenCheck in --suites")
    with patch.object(run_baselines, "run_chat", wrap_chat(run_baselines.run_chat, run_baselines.EndpointError)):
        return run_baselines.main(args)


if __name__ == "__main__":
    main()
