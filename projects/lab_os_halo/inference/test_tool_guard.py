import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pytest

from inference.tool_guard import _proxy_handler, check_calls, guarded_chat

SCHEMA = {
    "type": "object",
    "properties": {"conversion": {"type": "number"}},
    "required": ["conversion"],
}
TOOLS = [{"type": "function", "function": {"name": "submit_result", "parameters": SCHEMA}}]
BODY = {
    "model": "test",
    "messages": [{"role": "user", "content": "Report the fit."}],
    "tools": TOOLS,
}


def call(args, *, name="submit_result", call_id="call-a"):
    return {"type": "function", "id": call_id, "function": {"name": name, "arguments": args}}


def response(*calls, content=None):
    return {
        "choices": [
            {"message": {"role": "assistant", "content": content, "tool_calls": list(calls)}}
        ]
    }


@pytest.mark.parametrize(
    ("tool_call", "kind", "detail"),
    [
        (call("{}", name="reset"), "unknown_tool", "reset"),
        (
            call('{"conversion":0.4,"cold_steady_conversion":0.4}'),
            "undeclared_key",
            "cold_steady_conversion",
        ),
        (call('{"conversion":"0.4"}'), "schema", "expected number"),
        (call('{"conversion":'), "malformed_arguments", "Expecting value"),
        (call("[0.4]"), "malformed_arguments", "expected a JSON object"),
        (call({"conversion": 0.4}), "malformed_arguments", "expected a JSON string"),
        (call('{"conversion":NaN}'), "malformed_arguments", "NaN is not JSON"),
        (call('{"conversion":0.4,"conversion":0.2}'), "malformed_arguments", "duplicate JSON key"),
    ],
)
def test_invalid_call(tool_call, kind, detail):
    (violation,) = check_calls(TOOLS, response(tool_call)["choices"][0]["message"])
    assert violation["kind"] == kind
    assert violation["tool"] == tool_call["function"]["name"]
    assert detail in violation["detail"]


def test_additional_properties_at_each_object():
    schema = {
        "type": "object",
        "properties": {
            "nested": {
                "type": "array",
                "items": {"type": "object", "properties": {"value": {"type": "integer"}}},
            },
            "free": {"type": "object", "additionalProperties": True},
            "typed": {"type": "object", "additionalProperties": {"type": "integer"}},
            "closed": {"type": "object", "additionalProperties": False},
        },
    }
    tools = [{"type": "function", "function": {"name": "submit_result", "parameters": schema}}]
    args = {
        "nested": [{"value": 1}],
        "free": {"arbitrary": {"value": True}},
        "typed": {"count": 2},
        "closed": {},
    }

    def check():
        return check_calls(tools, {"tool_calls": [call(json.dumps(args))]})

    assert check() == []
    args["typed"]["count"] = "2"
    (violation,) = check()
    assert violation["kind"] == "schema" and "typed.count" in violation["detail"]
    args["typed"]["count"] = 2
    args["nested"][0]["extra"] = 1
    (violation,) = check()
    assert violation["kind"] == "undeclared_key" and "nested[0]" in violation["detail"]
    del args["nested"][0]["extra"]
    args["closed"]["extra"] = 1
    (violation,) = check()
    assert violation["kind"] == "undeclared_key" and "closed" in violation["detail"]


@pytest.mark.parametrize(
    ("content", "name"),
    [
        ("Checking. <|tool_call>broken", None),
        ("call:submit_result{conversion:", "submit_result"),
    ],
)
def test_malformed_span_has_user_repair(content, name):
    initial = response(content=content)
    initial_message = initial["choices"][0]["message"]
    del initial_message["tool_calls"]
    repaired = response(call('{ "conversion": 0.40 }'))
    requests = []

    def post(body):
        requests.append(body)
        return (initial, repaired)[len(requests) - 1]

    visible, record = guarded_chat(post, BODY)
    assert visible is repaired
    assert len(requests) == 2 and record["retried"] and record["second"] == []
    (violation,) = record["first"]
    assert violation["kind"] == "malformed_span" and violation["tool"] == name
    compact_schema = json.dumps(SCHEMA if name else None, separators=(",", ":"))
    assert requests[1]["messages"][-2:] == [
        initial_message,
        {
            "role": "user",
            "content": "Tool call rejected: Native tool-call syntax in content did not produce a parsed call. "
            f"Declared schema for {name or 'unknown tool'}: {compact_schema}. Re-issue the call.",
        },
    ]


@pytest.mark.parametrize(
    "initial", [response(call('{ "conversion": 4.00e-1 }')), response(content="Done.")]
)
def test_valid_turn_does_not_retry(initial):
    requests = []

    def post(body):
        requests.append(body)
        return initial

    visible, record = guarded_chat(post, BODY)
    assert requests == [BODY]
    assert visible is initial
    assert record == {"first": [], "retried": False, "second": None}


def test_single_retry_does_not_rewrite_calls():
    initial = response(
        call('{"conversion":0.4}', call_id="good"),
        call('{"conversion":"wrong"}', call_id="wrong-type"),
        call('{ "conversion": .4 }', call_id="invalid-json"),
        content="Preserve this prose.",
    )
    arguments = ' { "conversion": 0.4, "cold_steady_conversion": 0.5 } '
    still_invalid = response(call(arguments, call_id="still-invalid"), content="unchanged")
    requests = []

    def post(body):
        requests.append(body)
        return (initial, still_invalid)[len(requests) - 1]

    visible, record = guarded_chat(post, BODY)
    assert visible is still_invalid
    (retry_call,) = visible["choices"][0]["message"]["tool_calls"]
    assert retry_call["function"]["arguments"].encode() == arguments.encode()
    assert len(requests) == 2 and requests[0] is BODY
    assert len(BODY["messages"]) == 1
    opening, assistant, *repairs = requests[1]["messages"]
    assert opening is BODY["messages"][0]
    assert assistant is initial["choices"][0]["message"]
    assert [repair["tool_call_id"] for repair in repairs] == ["wrong-type", "invalid-json"]
    compact_schema = json.dumps(SCHEMA, separators=(",", ":"))
    assert repairs[0] == {
        "role": "tool",
        "tool_call_id": "wrong-type",
        "content": (
            "Tool call rejected: submit_result.conversion: expected number. "
            f"Declared schema for submit_result: {compact_schema}. Re-issue the call."
        ),
    }
    assert record["retried"] and [e["kind"] for e in record["first"]] == [
        "schema",
        "malformed_arguments",
    ]
    assert [e["kind"] for e in record["second"]] == ["undeclared_key"]


@contextmanager
def listening(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def test_proxy_preserves_wire_data_and_passes_other_routes():
    initial = response(call('{"conversion":0,"cold_steady_conversion":0}'))
    retry = response(call(' { "conversion": 0.1 } '))
    retry_bytes = json.dumps(retry, indent=2).encode()
    events = b"data: <|tool_call>unparsed\n\ndata: [DONE]\n\n"
    requests = []

    class Upstream(BaseHTTPRequestHandler):
        def do_GET(self):
            self._reply(200, b'{"object":"list"}', "application/json")

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, data, self.headers.get("Authorization")))
            if self.path == "/v1/fail":
                self._reply(422, b'{"error":"upstream"}', "application/json")
            elif json.loads(data).get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(f"{len(events):x}\r\n".encode() + events + b"\r\n0\r\n\r\n")
            else:
                payload = retry_bytes if len(requests) == 2 else json.dumps(initial).encode()
                self._reply(200, payload, "application/json")

        def _reply(self, status, payload, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("X-Upstream-Header", "kept")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    log = StringIO()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer loopback-test"}
    initial_bytes = json.dumps(BODY, indent=1).encode()
    stream_bytes = json.dumps({**BODY, "stream": True}).encode()
    with (
        listening(Upstream) as upstream,
        listening(_proxy_handler(urlsplit(upstream), log)) as proxy,
    ):
        chat = proxy + "/v1/chat/completions"
        with urlopen(Request(chat, data=initial_bytes, headers=headers), timeout=5) as reply:
            assert reply.read() == retry_bytes
            assert reply.headers["X-Upstream-Header"] == "kept"
        with urlopen(Request(chat, data=stream_bytes, headers=headers), timeout=5) as reply:
            assert reply.headers["Content-Type"] == "text/event-stream"
            assert reply.read() == events
        with urlopen(proxy + "/v1/models", timeout=5) as reply:
            assert reply.read() == b'{"object":"list"}'
        with (
            pytest.raises(HTTPError) as exc,
            urlopen(Request(proxy + "/v1/fail", data=b"{}"), timeout=5),
        ):
            pass
        with exc.value as error:
            assert error.code == 422 and error.read() == b'{"error":"upstream"}'

    sent, retry_request, streamed, rejected = requests
    assert sent == ("/v1/chat/completions", initial_bytes, "Bearer loopback-test")
    assert streamed == (sent[0], stream_bytes, sent[2]) and rejected[0] == "/v1/fail"
    assert retry_request[0] == sent[0] and retry_request[2] == sent[2]
    repaired_messages = json.loads(retry_request[1])["messages"]
    assert repaired_messages[-2] == initial["choices"][0]["message"]
    assert repaired_messages[-1]["tool_call_id"] == "call-a"
    (record,) = map(json.loads, log.getvalue().splitlines())
    assert record["retried"] and record["second"] == []
    assert record["first"][0]["kind"] == "undeclared_key"
