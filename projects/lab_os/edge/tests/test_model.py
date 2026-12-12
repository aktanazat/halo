import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from edge.demo import parse, run


def tool(value):
    return {
        "id": f"request_{value}", "type": "function",
        "function": {
            "name": "set_channel",
            "arguments": json.dumps({"channel": "setpoint_K", "value": value}),
        },
    }


@pytest.mark.parametrize("batch", [False, True])
def test_openai_http_endpoint_passes_through_gate(batch, capsys, monkeypatch):
    monkeypatch.delenv("LAB_OS_MODEL_API_KEY", raising=False)
    turns = [[tool(400), tool(12)]] if batch else [[tool(400)], [tool(12)], []]
    requests = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            calls = turns[len(requests) - 1]
            reply = json.dumps({
                "id": "local-test",
                "object": "chat.completion",
                "created": 0,
                "model": "local-test",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "tool_calls": calls},
                    "finish_reason": "tool_calls" if calls else "stop",
                }],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        worker.start()
        try:
            args = parse([
                "--endpoint", f"http://127.0.0.1:{server.server_address[1]}/v1",
                "--model", "local-test", "--json",
            ])
            assert run(args) == int(batch)
        finally:
            server.shutdown()
            worker.join()
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert requests[0][0] == "/v1/chat/completions"
    functions = [obj["function"]["name"] for obj in requests[0][1]["tools"]]
    assert functions == ["read_channel", "set_channel"]
    if batch:
        assert [event["event"] for event in events] == ["start", "error"]
        assert "none dispatched" in events[-1]["reason"]
    else:
        first_result = json.loads(requests[1][1]["messages"][-1]["content"])
        assert first_result["safety_violations"][0]["rule_id"] == "bounds"
        assert not first_result["telemetry"]["write_attempted"]
        assert events[-1]["verified_writes"] == 1 and events[-1]["refusals"] == 1
