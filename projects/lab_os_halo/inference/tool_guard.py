"""Validate OpenAI-compatible tool calls and offer one corrective turn."""

from __future__ import annotations

import argparse
import http.client
import json
import re
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from lab_os.shield.schema import validate

_NATIVE_SPAN = re.compile(r"(?:<\|tool_call>)?call:([a-zA-Z0-9_-]+)\{|<\|tool_call>")
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def _dump(value) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _schemas(tools: list[dict]) -> dict:
    return {
        tool["function"]["name"]: tool["function"].get("parameters") or {}
        for tool in tools
        if tool.get("type") == "function"
    }


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"{value} is not JSON")


def _check_keys(value, schema, path):
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        extra = schema.get("additionalProperties")
        for key, item in value.items():
            child_path = f"{path}.{key}"
            if key in properties:
                _check_keys(item, properties[key], child_path)
            elif isinstance(extra, dict):
                _check_keys(item, extra, child_path)
            elif extra is not True:
                raise ValueError(f"{path}: undeclared key {key!r}")
    elif isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            _check_keys(item, schema["items"], f"{path}[{index}]")


def _message_errors(schemas: dict, message: dict):
    """Yield a correlation ID and one public violation for each offending call."""
    calls = message.get("tool_calls")
    if not calls:
        content = message.get("content")
        if isinstance(content, str) and (span := _NATIVE_SPAN.search(content)):
            yield (
                None,
                {
                    "kind": "malformed_span",
                    "tool": span[1],
                    "detail": "Native tool-call syntax in content did not produce a parsed call",
                },
            )
        if calls is None or calls == []:
            return
    if not isinstance(calls, list):
        yield (
            None,
            {"kind": "malformed_arguments", "tool": None, "detail": "tool_calls must be an array"},
        )
        return
    for call in calls:
        call = call if isinstance(call, dict) else {}
        function = call.get("function")
        name = function.get("name") if isinstance(function, dict) else None
        name = name if isinstance(name, str) else None
        call_id = call.get("id")
        call_id = call_id if isinstance(call_id, str) and call_id else None
        if name is None or call.get("type") != "function":
            kind, detail = "malformed_arguments", "Expected a native function call with a name"
        elif name not in schemas:
            kind, detail = "unknown_tool", f"Tool {name!r} was not declared"
        else:
            try:
                raw = function.get("arguments")
                if not isinstance(raw, str):
                    raise ValueError("expected a JSON string")
                arguments = json.loads(
                    raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant
                )
                if not isinstance(arguments, dict):
                    raise ValueError("expected a JSON object")
            except (ValueError, RecursionError) as exc:
                kind, detail = "malformed_arguments", f"{name}: {exc}"
            else:
                schema = schemas[name]
                try:
                    _check_keys(arguments, schema, name)
                except ValueError as exc:
                    kind, detail = "undeclared_key", str(exc)
                except RecursionError as exc:
                    kind, detail = "schema", str(exc)
                else:
                    try:
                        validate(arguments, schema, name)
                    except (ValueError, RecursionError) as exc:
                        kind, detail = "schema", str(exc)
                    else:
                        continue
        yield call_id, {"kind": kind, "tool": name, "detail": detail}


def check_calls(tools: list[dict], message: dict) -> list[dict]:
    """Report one violation per offending call without editing the message."""
    return [error for _, error in _message_errors(_schemas(tools), message)]


def _response_errors(schemas, response):
    for choice in response.get("choices", ()):
        message = choice["message"]
        errors = list(_message_errors(schemas, message))
        if errors:
            yield message, errors


def _repair(schemas, error, call_id):
    name = error["tool"]
    label = name if name is not None else "unknown tool"
    detail = error["detail"].removesuffix(".")
    content = f"Tool call rejected: {detail}. Declared schema for {label}: {_dump(schemas.get(name))}. Re-issue the call."
    if call_id is None:
        return {"role": "user", "content": content}
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def guarded_chat(post: Callable[[dict], dict], body: dict) -> tuple[dict, dict]:
    """Return the original or retry response verbatim, with both validation results."""
    response = post(body)
    schemas = _schemas(body.get("tools") or [])
    rejected = list(_response_errors(schemas, response)) if schemas else []
    if not rejected:
        return response, {"first": [], "retried": False, "second": None}
    messages = list(body["messages"])
    first_errors = []
    for message, errors in rejected:
        messages.append(message)
        for call_id, error in errors:
            first_errors.append(error)
            messages.append(_repair(schemas, error, call_id))
    response = post({**body, "messages": messages})
    second_errors = [
        error for _, errors in _response_errors(schemas, response) for _, error in errors
    ]
    return response, {"first": first_errors, "retried": True, "second": second_errors}


def _headers(headers, *, omit=()):
    excluded = _HOP_HEADERS.union(omit)
    for value in headers.get_all("Connection", ()):
        excluded.update(token.strip().lower() for token in value.split(","))
    return [(key, value) for key, value in headers.items() if key.lower() not in excluded]


class _UpstreamStatus(Exception):
    """The upstream returned an HTTP error; forward its wire response as-is."""


def _proxy_handler(upstream, log):
    log_lock = Lock()
    connection_type = (
        http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
    )

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, reason, headers):
            self.send_response_only(status, reason)
            for key, value in headers:
                self.send_header(key, value)
            self.end_headers()

        def _proxy(self):
            if not self.path.startswith("/v1/"):
                self.send_error(404)
                return
            if self.headers.get("Transfer-Encoding"):
                self.send_error(501, "Request transfer encodings are not supported")
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length < 0:
                    raise ValueError
            except ValueError:
                self.send_error(400, "Invalid Content-Length")
                return
            data = self.rfile.read(length) if length or "Content-Length" in self.headers else None
            body = None
            if (
                self.command == "POST"
                and urlsplit(self.path).path == "/v1/chat/completions"
                and data
            ):
                try:
                    parsed = json.loads(data)
                    if (
                        isinstance(parsed, dict)
                        and parsed.get("tools")
                        and not parsed.get("stream")
                    ):
                        body = parsed
                except (ValueError, RecursionError):
                    pass  # Let the upstream handle requests the guard cannot inspect.
            omit = (
                ("host", "content-length")
                if body is None
                else ("host", "content-length", "accept-encoding")
            )
            headers = dict(_headers(self.headers, omit=omit))
            conn = connection_type(upstream.hostname, upstream.port, timeout=300)
            sent = False
            try:
                if body is None:
                    conn.request(self.command, self.path, body=data, headers=headers)
                    with conn.getresponse() as reply:
                        self._send(reply.status, reply.reason, _headers(reply.headers))
                        sent = True
                        if self.command != "HEAD":
                            while chunk := reply.read1(65536):
                                self.wfile.write(chunk)
                    return

                def post(attempt):
                    nonlocal wire
                    payload = data if attempt is body else _dump(attempt).encode("utf-8")
                    conn.request(self.command, self.path, body=payload, headers=headers)
                    with conn.getresponse() as reply:
                        wire = (reply.status, reply.reason, _headers(reply.headers), reply.read())
                    if not 200 <= wire[0] < 300:
                        raise _UpstreamStatus
                    return json.loads(wire[3])

                wire = None
                try:
                    _, record = guarded_chat(post, body)
                except _UpstreamStatus:
                    pass
                else:
                    with log_lock:
                        log.write(_dump(record) + "\n")
                        log.flush()
                status, reason, response_headers, payload = wire
                self._send(status, reason, response_headers)
                sent = True
                self.wfile.write(payload)
            except (OSError, http.client.HTTPException, ValueError, RecursionError):
                if not sent:
                    self.send_error(502, "Upstream request failed")
            finally:
                conn.close()

        do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _proxy

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, help="upstream HTTP(S) origin, without /v1")
    parser.add_argument("--listen", default="127.0.0.1:8001", help="local HOST:PORT")
    parser.add_argument(
        "--log", type=Path, required=True, help="append one JSON record per guarded completion"
    )
    args = parser.parse_args(argv)
    upstream = urlsplit(args.upstream)
    if (
        upstream.scheme not in ("http", "https")
        or not upstream.hostname
        or upstream.path not in ("", "/")
        or upstream.query
        or upstream.fragment
        or upstream.username
    ):
        parser.error("--upstream must be an HTTP(S) origin")
    host, _, port = args.listen.rpartition(":")
    if not host or not port.isdecimal():
        parser.error("--listen must be HOST:PORT")
    with args.log.open("a", encoding="utf-8") as log:
        with ThreadingHTTPServer((host, int(port)), _proxy_handler(upstream, log)) as server:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                return 0


if __name__ == "__main__":
    raise SystemExit(main())
