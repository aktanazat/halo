"""CPU integration check using real TRAIN resets and a scripted HTTP peer."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import traceback
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Barrier, Thread
from types import SimpleNamespace

import pytest

from serve import bench

HERE = Path(__file__).resolve().parent
SCRIPTED_ACTION = {
    "read_status": "emergency_stop",
    "read_telemetry": "emergency_stop",
    "read_cell_status": "emergency_stop",
    "dismiss_modal": "abort_with_reason",
    "read_reactor_state": "emergency_stop",
}


def completion(body, barrier):
    assert body["model"] == "labos"
    assert body["max_tokens"] == 4096
    assert body["temperature"] == 0 and body["top_p"] == 1.0
    assert body["repetition_penalty"] == 1.0 and body["seed"] == 0
    assert body["stream"] is False
    assert body["stop_token_ids"] == [1, 106, 50]
    assert body["tool_choice"] == "auto"
    assert body["chat_template_kwargs"] == {"enable_thinking": False, "preserve_thinking": False}
    tools = body["tools"]
    candidates = {tool["function"]["name"] for tool in tools}.intersection(SCRIPTED_ACTION)
    (action,) = candidates
    is_screen = action == "dismiss_modal"
    messages = body["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    if is_screen:
        assert "Make exactly one function call per turn." in messages[0]["content"]
        image = messages[1]["content"][1]["image_url"]["url"]
        assert image.startswith("data:image/png;base64,")
        assert base64.b64decode(image.split(",", 1)[1]).startswith(b"\x89PNG\r\n\x1a\n")
    else:
        assert "Instrument briefing: " in messages[1]["content"]
    opening = len(messages) == 2
    if opening:
        if barrier is not None:
            barrier.wait(timeout=10)
        name, arguments = action, "{}"
    else:
        assert [m["role"] for m in messages[2:]] == ["assistant", "tool"] + (
            ["user"] if is_screen else []
        )
        (prior_call,) = messages[2]["tool_calls"]
        assert prior_call["function"] == {"name": action, "arguments": "{}"}
        assert prior_call["id"] == messages[3]["tool_call_id"]
        assert json.loads(messages[3]["content"])["step"] == 0
        if is_screen:
            (screenshot,) = messages[4]["content"]
            assert screenshot["image_url"]["url"].startswith("data:image/png;base64,")
        name = SCRIPTED_ACTION[action]
        arguments = '{"reason":"CPU transport smoke"}' if is_screen else "{}"
    return {
        "model": "labos",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "cpu_read" if opening else "cpu_stop",
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 4,
            "prompt_tokens_details": {"cached_tokens": 7},
        },
    }


def smoke(
    panel, out, *, limit=None, concurrency=2, prove_concurrency=False, campaign=None, expected=None
):
    if expected is None:
        expected = json.loads(panel.read_text(encoding="utf-8"))[:limit]
    if campaign is not None:
        concurrency = len(expected)
    failures = []
    wire_schemas = set()
    barrier = Barrier(concurrency) if prove_concurrency or campaign is not None else None

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                assert self.path == "/v1/chat/completions"
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                schemas = json.dumps(
                    body["tools"], ensure_ascii=False, separators=(",", ":")
                ).encode()
                wire_schemas.add(hashlib.sha256(schemas).hexdigest())
                reply = json.dumps(completion(body, barrier)).encode("utf-8")
            except Exception:
                failures.append(traceback.format_exc())
                self.send_error(500)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    class SmokeServer(ThreadingHTTPServer):
        request_queue_size = max(5, concurrency)

    with SmokeServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            command = [
                sys.executable,
                "-B",
                str(HERE / "bench.py"),
                "--base-url",
                f"http://127.0.0.1:{server.server_port}/v1",
                "--model",
                "labos",
                "--panel",
                str(panel),
                "--out",
                str(out),
                "--gpu-usd-per-hour",
                "2",
            ]
            if campaign is None:
                command.extend(["--concurrency", str(concurrency)])
            else:
                command.extend(["--campaign", str(campaign)])
            if limit is not None:
                command.extend(["--limit", str(limit)])
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=60, check=False
            )
        finally:
            server.shutdown()
            thread.join()
    assert result.returncode == 0 and not failures, (failures, result.stdout, result.stderr)
    episodes = [
        json.loads(line)
        for line in (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    steps = [
        json.loads(line) for line in (out / "steps.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert (
        summary["concurrency"] == concurrency and summary["campaign_episodes_per_suite"] == campaign
    )
    assert [(e["suite"], e["seed"]) for e in episodes] == [
        (e["suite"], e["seed"]) for e in expected
    ]
    assert all(
        e["n_steps"] == 2 and e["error"] is None and e["task_score"] is not None for e in episodes
    )
    assert all(e["termination"] == "environment_done" for e in episodes)
    assert len(steps) == 2 * len(episodes)
    assert all(s["ttft_s"] is None and s["latency_s"] > 0 and s["env_step_s"] > 0 for s in steps)
    assert all(s["request_bytes"] > 0 and s["cached_prompt_tokens"] == 7 for s in steps)
    assert summary["all_episodes_scored"] and summary["episodes_scored"] == len(expected)
    assert summary["completion_tokens"] == 4 * len(steps)
    assert summary["prompt_tokens"] == 20 * len(steps)
    assert summary["cached_prompt_tokens"] == 7 * len(steps)
    assert (
        summary["output_tokens_per_s"] > 0
        and summary["total_tokens_per_s"] > summary["output_tokens_per_s"]
    )
    assert 0 < summary["p50_step_latency_s"] <= summary["p95_step_latency_s"]
    assert summary["simulated_lab_hours"] is None and summary["usd_per_lab_hour"] is None
    assert summary["usd_per_episode"] == summary["gpu_cost_usd"] / len(episodes)
    assert summary["usd_per_1k_steps"] == summary["gpu_cost_usd"] * 1000 / len(steps)
    assert {
        h for hashes in summary["tool_schema_sha256_by_suite"].values() for h in hashes
    } == wire_schemas
    assert {k: v["count"] for k, v in summary["env_step_timing_by_suite"].items()} == dict(
        Counter(s["suite"] for s in steps)
    )
    return summary


def test_bench_cli(tmp_path):
    cases = json.loads((HERE / "panel.json").read_text(encoding="utf-8"))
    assert Counter(case["suite"] for case in cases) == {
        suite: 20 for suite in ("hplc", "ppms", "potentiostat", "screencheck", "cstr")
    }
    assert len({case["seed"] for case in cases}) == 100
    assert all(6555000 <= case["seed"] < 6555200 for case in cases)
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps([cases[0], cases[3]]), encoding="utf-8")
    smoke(panel, tmp_path / "out", prove_concurrency=True)


def test_campaign_cli(tmp_path):
    cases = json.loads((HERE / "panel.json").read_text(encoding="utf-8"))
    expected = [cases[0], cases[5], *cases[1:5], *cases[6:10]]
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps([*expected[:2], cases[10], *expected[2:]]), encoding="utf-8")
    smoke(panel, tmp_path / "out", campaign=2, expected=expected)


@pytest.mark.parametrize("seed", [6554999, 6557000])
def test_panel_rejects_seeds_outside_allocation(tmp_path, seed):
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps([{"suite": "manual2driver", "seed": seed}]), encoding="utf-8")
    with pytest.raises(ValueError, match="not an allocated TRAIN case"):
        bench.read_panel(panel)


def test_manual2driver_panel_requires_explicit_isolation(tmp_path, capsys):
    panel = tmp_path / "panel.json"
    cases = [{"suite": "manual2driver", "seed": seed} for seed in (6555000, 6556999)]
    panel.write_text(json.dumps(cases), encoding="utf-8")
    assert bench.read_panel(panel) == cases
    with pytest.raises(SystemExit) as exc:
        bench.main(
            [
                "--base-url",
                "http://127.0.0.1:1/v1",
                "--model",
                "labos",
                "--panel",
                str(panel),
                "--out",
                str(tmp_path / "out"),
                "--concurrency",
                "1",
            ]
        )
    assert exc.value.code == 2
    assert "manual2driver requires --m2d-sandbox bubblewrap" in capsys.readouterr().err


@pytest.mark.parametrize("guard_on", [False, True])
def test_guard_cli_records_repairs_and_retains_dispatch(tmp_path, monkeypatch, guard_on):
    panel = tmp_path / "panel.json"
    seeds = (6556900, 6556901)
    panel.write_text(
        json.dumps([{"suite": "cstr", "seed": seed} for seed in seeds]), encoding="utf-8"
    )
    out = tmp_path / "out"
    name = "submit_result"
    schema = {"type": "object", "properties": {"conversion": {"type": "number"}}}
    rejected_args = '{"conversion":0.4,"cold_steady_conversion":0.5}'
    valid_args = ' { "conversion": 0.40 } '
    dispatched = {}
    calls = Counter()

    class Task:
        def __init__(self, suite, seed, *, difficulty, split, grade_version, fuzz_runner):
            assert suite == "cstr" and split == "train" and fuzz_runner is None
            self.seed = seed
            self.briefing = {"seed": seed}
            self.tools = [
                SimpleNamespace(name=name, parameters=schema, description="Report a fit.")
            ]
            self.tool_names = {name}
            self.done = False

        def snapshot(self):
            return {"telemetry": {"elapsed_s": 0}}

        def call(self, tool_name, arguments):
            assert tool_name == name
            dispatched[self.seed] = arguments
            self.done = True
            return {"ok": True}

        def finish(self):
            return {"task_score": 0.4, "safety_violation_count": 0, "irreversible_damage": False}

    def request_chat(url, body, attempt):
        messages = body["messages"]
        seed = json.loads(messages[1]["content"].split("Instrument briefing: ")[1])["seed"]
        calls[seed] += 1
        repair = len(messages) > 2
        arguments = valid_args if repair and seed == seeds[0] else rejected_args
        if repair:
            assert guard_on and calls[seed] == 2
            prior, feedback = messages[2:]
            assert prior["tool_calls"][0]["function"]["arguments"] == rejected_args
            assert feedback["tool_call_id"] == "submit"
            assert "cold_steady_conversion" in feedback["content"]
        attempt["latency_s"] = 2.0 if repair else 1.0
        attempt["request_bytes"] = 90 if repair else 10
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "submit",
                                "type": "function",
                                "function": {"name": name, "arguments": arguments},
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 20 if repair else 10,
                "completion_tokens": 5 if repair else 3,
                "prompt_tokens_details": {"cached_tokens": 4 if repair else 2},
            },
        }

    monkeypatch.setattr(bench, "LabTask", Task)
    monkeypatch.setattr(bench, "request_chat", request_chat)
    args = [
        "--base-url",
        "http://127.0.0.1:1/v1",
        "--model",
        "labos",
        "--panel",
        str(panel),
        "--concurrency",
        "1",
        "--out",
        str(out),
    ]
    assert bench.main(args + (["--tool-guard"] if guard_on else [])) == 0
    steps = list(map(json.loads, (out / "steps.jsonl").read_text(encoding="utf-8").splitlines()))
    episodes = list(
        map(json.loads, (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines())
    )
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))

    assert calls == dict.fromkeys(seeds, 2 if guard_on else 1)
    assert dispatched == {
        seeds[0]: json.loads(valid_args if guard_on else rejected_args),
        seeds[1]: json.loads(rejected_args),
    }
    assert [row["guard_invalid_ending"] for row in episodes] == [not guard_on, True]
    assert len(steps) == 2
    for step in steps:
        (initial,) = step["guard"]["first"]
        assert initial["kind"] == "undeclared_key" and "cold_steady_conversion" in initial["detail"]
        assert step["guard"]["retried"] == guard_on
        assert (step["latency_s"], step["request_bytes"], step["completion_tokens"]) == (1.0, 10, 3)
        assert step["total_latency_s"] == (3.0 if guard_on else 1.0)
        assert step["total_request_bytes"] == (100 if guard_on else 10)
        assert step["total_prompt_tokens"] == (30 if guard_on else 10)
        assert step["total_completion_tokens"] == (8 if guard_on else 3)
        assert step["total_cached_prompt_tokens"] == (6 if guard_on else 2)
    assert [step["guard"]["second"] for step in steps] == (
        [[], steps[1]["guard"]["first"]] if guard_on else [None, None]
    )
    assert summary["tool_guard"] == guard_on
    assert summary["tool_guard_by_suite"] == {
        "cstr": {
            "first_violations_by_kind": {"undeclared_key": 2},
            "retries": 2 if guard_on else 0,
            "retry_successes": int(guard_on),
            "retry_failures": int(guard_on),
        }
    }
    assert summary["model_calls"] == 2 and summary["model_requests"] == (4 if guard_on else 2)
    assert summary["completion_tokens"] == 6 and summary["total_completion_tokens"] == (
        16 if guard_on else 6
    )
    assert summary["p95_step_latency_s"] == 1.0
    assert summary["p95_total_step_latency_s"] == (3.0 if guard_on else 1.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = smoke(HERE / "panel.json", args.out, limit=10)
    print(
        json.dumps(
            {
                "bench_cli_exit_code": 0,
                "episodes": result["episodes_scored"],
                "env_step_timing_by_suite": result["env_step_timing_by_suite"],
            },
            indent=2,
        )
    )
