import importlib.util
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import pytest

spec = importlib.util.spec_from_file_location(
    "serve_pair", Path(__file__).with_name("serve_pair.py")
)
serve_pair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve_pair)


def test_dry_run_never_creates_and_uses_budget_margin(capsys):
    runner = SimpleNamespace(
        gpu_catalog=lambda secure, count: {},
        price_plan=lambda spec, catalog: {"hourly_upper_usd": 4.0},
    )
    argv = [
        "--dry-run",
        "--gpu",
        "H100",
        "--gpu-count",
        "2",
        "--run-id",
        "test",
        "--ref",
        "HEAD",
        "--tuned-blob",
        "vault/tuned",
        "--tuned-sha256",
        "b" * 64,
        "--tuned-subdir",
        "model",
        "--lab-os-bundle",
        "bundle",
        "--lab-os-sha256",
        "c" * 64,
    ]
    with patch.object(serve_pair.subprocess, "call", side_effect=AssertionError("created")):
        assert serve_pair.main(argv, runner) == 0
    import json

    result = json.loads(capsys.readouterr().out)
    raw_seconds = 12 * 3600 / 4
    assert result["lifetime_seconds"] == raw_seconds - max(600, 0.10 * raw_seconds)
    assert serve_pair.lifetime_seconds(12, 36) == 600


def test_readiness_with_stub_endpoints():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"data":[{"id":"base"},{"id":"tuned"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1/models"
        alive = SimpleNamespace(poll=lambda: None)
        serve_pair._wait_ready([alive, alive], [("base", url), ("tuned", url)], 5)
        with pytest.raises(RuntimeError, match="tuned server failed"):
            dead = SimpleNamespace(poll=lambda: 1)
            serve_pair._wait_ready([alive, dead], [("base", url), ("tuned", url)], 5)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
