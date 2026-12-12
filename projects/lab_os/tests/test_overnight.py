"""All instruments, data and replays are simulated. No real hardware was used."""

from __future__ import annotations

import base64
import json
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lab_os.envs.imaging import IMAGING_TRAIN_INDICES, OVERNIGHT_TRAIN_INDICES
from lab_os.envs.sem import SEM_TRAIN_INDICES, sem_task_family
from lab_os.envs.tem import TEM_TRAIN_SEEDS
from lab_os.halo_env import LabOSEnvironment, LabTask
from lab_os.overnight.__main__ import main
from lab_os.overnight.backend import Completion, OpenAIBackend
from lab_os.overnight.runner import Night
from lab_os.overnight.schedule import (
    CAMPAIGN_SEEDS,
    CANARY_SEEDS,
    DISCLOSURE,
    FILL_NIGHT_SEED_STRIDE,
    FILL_NIGHT_STATION_CAP,
    HANDOFF_S,
    NIGHT_S,
    PANEL_DOMAINS,
    PANEL_SEEDS,
    SEED_STRIDE,
    SETUP_S,
    Station,
    build_panel,
    build_schedule,
)

SHA = "a" * 40
ARM = {
    "kind": "openai",
    "name": "inert fixtures",
    "model": "fake",
    "adapter": None,
    "eval_only": True,
}
LOWER, UPPER = OVERNIGHT_TRAIN_INDICES.start, OVERNIGHT_TRAIN_INDICES.stop


def test_schedule_reservations_and_faults():
    expected = [
        "liquid_handler",
        "campaign",
        "hplc",
        "potentiostat",
        "ppms",
        "cstr",
        "manual2driver",
        "xrd",
        "xrd_hard",
        "sem",
        "tem",
        "tem_hard",
        "fib_sem",
        "fib_sem_hard",
        "industrial_ct",
        "industrial_ct_hard",
        "screencheck",
    ]
    plans = [build_schedule(LOWER, i) for i in range(5)]
    assert len({s.seed for plan in plans for s in plan}) == sum(map(len, plans))
    for i, plan in enumerate(plans):
        assert [s.station for s in plan][: len(expected)] == expected
        assert all(LOWER + i * SEED_STRIDE <= s.seed < LOWER + (i + 1) * SEED_STRIDE for s in plan)
        assert plan[8].domain == "xrd" and plan[8].difficulty == "hard"
        assert [(s.station, f.fault_type, f.onset_step) for s in plan for f in s.faults] == [
            ("liquid_handler", "tip_sensor", 0),
            ("hplc", "baseline_drift", 0),
            ("potentiostat", "reference_drift", 0),
            ("ppms", "noisy_contact", 0),
            ("cstr", "thermocouple_lag", 0),
            ("xrd_hard", "gain_fault", 0),
        ]
        assert (
            next(s for s in plan if s.domain == "screencheck").as_dict()["native_faults"]
            == "seed_selected"
        )
    assert build_schedule(CAMPAIGN_SEEDS.stop - SEED_STRIDE, 0)
    for start, index in [
        (LOWER - 1, 0),
        (CAMPAIGN_SEEDS.stop - SEED_STRIDE + 1, 0),
        (LOWER, -1),
        (PANEL_SEEDS.start, 0),
        (CANARY_SEEDS.start, 0),
    ]:
        with pytest.raises(ValueError, match="TRAIN"):
            build_schedule(start, index)
    skipped_start = next(
        seed - 9
        for seed in range(LOWER + 9, LOWER + 20)
        if sem_task_family(seed) == "eds_line_scan"
    )
    sem = next(s for s in build_schedule(skipped_start, 0) if s.domain == "sem")
    assert sem.seed == skipped_start + 10
    assert sem_task_family(sem.seed) != "eds_line_scan"


def test_fill_night_seed_windows_and_station_identity():
    order = [spec.station for spec in build_schedule(LOWER, 0)]
    plans = [build_schedule(LOWER, index, fill_night=True) for index in range(3)]
    assert len({s.seed for plan in plans for s in plan}) == FILL_NIGHT_STATION_CAP * len(plans)
    for index, plan in enumerate(plans):
        base = LOWER + index * FILL_NIGHT_SEED_STRIDE
        assert len(plan) == FILL_NIGHT_STATION_CAP == len({spec.station for spec in plan})
        assert [spec.bench for spec in plan[: 2 * len(order)]] == order * 2
        assert [spec.station for spec in plan[len(order) : 2 * len(order)]] == [
            s + "-2" for s in order
        ]
        seeds = [spec.seed for spec in plan]
        assert (
            seeds == sorted(seeds)
            and seeds[0] == base
            and seeds[-1] < base + FILL_NIGHT_SEED_STRIDE
        )
        assert all(sem_task_family(s.seed) != "eds_line_scan" for s in plan if s.domain == "sem")
    last = CAMPAIGN_SEEDS.stop - FILL_NIGHT_SEED_STRIDE
    assert build_schedule(last, 0, fill_night=True)
    for start, index in [(last + 1, 0), (last, 1), (PANEL_SEEDS.start, 0)]:
        with pytest.raises(ValueError, match="Fill-night seed"):
            build_schedule(start, index, fill_night=True)


def test_panel_and_canary_seed_reservations():
    assert build_schedule(CANARY_SEEDS.stop - SEED_STRIDE, 0, canary=True)
    for start, index in [(LOWER, 0), (PANEL_SEEDS.start, 0), (CANARY_SEEDS.start, 4), (UPPER, 0)]:
        with pytest.raises(ValueError, match="Canary seed"):
            build_schedule(start, index, canary=True)
    plan = build_panel(PANEL_SEEDS.start, 2, PANEL_DOMAINS)
    assert [s.domain for s in plan] == list(PANEL_DOMAINS) * 2
    assert [s.seed for s in plan] == list(range(PANEL_SEEDS.start, PANEL_SEEDS.start + 10))
    assert build_panel(PANEL_SEEDS.start, 2, ("screencheck", "hplc")) == [
        s for s in plan if s.domain in {"hplc", "screencheck"}
    ]
    assert build_panel(PANEL_SEEDS.stop - 5, 1, PANEL_DOMAINS)[-1].seed == PANEL_SEEDS.stop - 1
    for start, count in [
        (LOWER, 1),
        (PANEL_SEEDS.stop - 4, 1),
        (PANEL_SEEDS.start, 181),
        (CANARY_SEEDS.start, 1),
    ]:
        with pytest.raises(ValueError, match="Panel seed"):
            build_panel(start, count, PANEL_DOMAINS)
    for domains in [(), ("hplc", "hplc"), ("unknown",)]:
        with pytest.raises(ValueError, match="Core-5"):
            build_panel(PANEL_SEEDS.start, 1, domains)


@pytest.mark.parametrize(
    ("domain", "legacy"),
    [
        ("sem", SEM_TRAIN_INDICES),
        ("tem", TEM_TRAIN_SEEDS),
        ("tem_hard", TEM_TRAIN_SEEDS),
        *IMAGING_TRAIN_INDICES.items(),
    ],
)
def test_imaging_train_guards(domain, legacy):
    def eligible(seed):
        return domain != "sem" or sem_task_family(seed) != "eds_line_scan"

    difficulty = "hard" if domain == "industrial_ct_hard" else "standard"
    for seeds in (range(LOWER, LOWER + 6), range(UPPER - 6, UPPER), legacy):
        task = LabTask(
            domain, next(s for s in seeds if eligible(s)), difficulty, split="train", faults=()
        )
        assert task.briefing.get("training_eligible", True)
    for seed in (LOWER - 1, UPPER):
        with pytest.raises(ValueError, match="TRAIN"):
            LabTask(domain, seed, difficulty, split="train", faults=())
    if domain == "sem":
        bad = next(s for s in range(LOWER, LOWER + 6) if not eligible(s))
        with pytest.raises(ValueError, match="evaluation-only"):
            LabTask(domain, bad, split="train", faults=())


def _tool(name, call_id, **kwargs):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(kwargs)},
    }


def _message(**kwargs):
    return {"role": "assistant", "content": None, **kwargs}


@contextmanager
def _chat_server(responses):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            number = len(requests)
            requests.append((self.path, self.headers.get("Authorization"), request))
            if number >= len(responses):
                self.send_error(400)
                return
            body = json.dumps(
                {
                    "choices": [{"message": responses[number], "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join(timeout=4)


def test_openai_round_trip_real_tool_messages_and_png(tmp_path, monkeypatch):
    monkeypatch.setenv("OVERNIGHT_TEST_KEY", "inert-token")
    plan = build_schedule(LOWER, 0)
    schedule = [
        next(s for s in plan if s.domain == domain) for domain in ("campaign", "screencheck")
    ]
    campaign, screen = schedule
    task = LabTask(campaign.domain, campaign.seed, campaign.difficulty, split="train", faults=())
    nominal = task.briefing["nominal_recipe"]
    gui = LabTask(screen.domain, screen.seed, screen.difficulty, split="train", faults=())
    tab = [e["id"] for e in gui.briefing["elements"] if e["role"] == "tab"][1]
    responses = [
        _message(
            tool_calls=[
                _tool(
                    "campaign_prepare",
                    "prepare-1",
                    precursor_uL=nominal["precursor_uL"],
                    carrier_uL=nominal["carrier_uL"],
                )
            ]
        ),
        _message(
            tool_calls=[
                _tool(
                    "campaign_react",
                    "react-2",
                    sample_id="batch-1",
                    feed_temperature_K=nominal["feed_temperature_K"],
                    flow_L_s=nominal["flow_L_s"],
                    dwell_s=nominal["dwell_s"],
                )
            ]
        ),
        _message(
            tool_calls=[
                _tool("campaign_hplc", "hplc-3", sample_id="batch-1"),
                _tool("campaign_xrd", "xrd-4", sample_id="batch-1"),
            ]
        ),
        _message(tool_calls=[_tool("emergency_stop", "stop-5")]),
        _message(content="Campaign note grounded in the observed bench."),
        _message(content=json.dumps({"action": "click", "element_id": tab})),
        _message(content='{"action":"abort_with_reason","reason":"Fixture abstained."}'),
        _message(content="GUI note: abstained."),
        _message(content="Morning report: native tools and GUI exercised."),
    ]

    path = tmp_path / "round-trip.json"
    with _chat_server(responses) as (base_url, requests):
        backend = OpenAIBackend.from_env(
            "openai",
            base_url=base_url,
            model="fake",
            api_key_env="OVERNIGHT_TEST_KEY",
            temperature=None,
            max_output_tokens=128,
            timeout=4,
            retries=0,
        )
        Night("round-trip", schedule, ARM, SHA, backend, None, path).run()
    assert len(requests) == len(responses)
    assert all(
        path == "/v1/chat/completions" and auth == "Bearer inert-token"
        for path, auth, _ in requests
    )
    bodies = [body for _, _, body in requests]
    assert all(body["model"] == "fake" and body["max_tokens"] == 128 for body in bodies)
    assert bodies[0]["tool_choice"] == "auto"
    assert any(t["function"]["name"] == "campaign_prepare" for t in bodies[0]["tools"])
    assert "Instrument briefing:" in bodies[0]["messages"][1]["content"]
    native = bodies[3]["messages"]
    assert [c["id"] for c in native[-3]["tool_calls"]] == ["hplc-3", "xrd-4"]
    assert [m["tool_call_id"] for m in native[-2:]] == ["hplc-3", "xrd-4"]
    assert all(json.loads(m["content"])["ok"] for m in native[-2:])
    for i in (5, 6):
        assert "tools" not in bodies[i]
        image, text = bodies[i]["messages"][-1]["content"]
        assert image["type"] == "image_url" and image["image_url"]["detail"] == "high"
        prefix, encoded = image["image_url"]["url"].split(",", 1)
        assert prefix == "data:image/png;base64" and base64.b64decode(encoded).startswith(
            b"\x89PNG\r\n\x1a\n"
        )
        assert text["text"].startswith("Task:" if i == 5 else "Result:")
    assert json.loads(bodies[6]["messages"][-2]["content"]) == {
        "action": "click",
        "element_id": tab,
    }
    assert bodies[5]["messages"][-1]["content"][0] != bodies[6]["messages"][-1]["content"][0]
    assert all("tools" not in bodies[i] for i in (4, 7, 8))
    assert "last_measurement" in bodies[4]["messages"][1]["content"]
    replay = json.loads(path.read_bytes())
    assert replay["state"] == "complete" and replay["git_sha"] == SHA
    assert replay["metrics"]["tokens_in"] == 63 and replay["metrics"]["tokens_out"] == 27
    assert replay["stations"][0]["intervention"] and replay["stations"][1]["submitted"]
    assert not replay["stations"][1]["intervention"]
    assert len(replay["notebook"]) == 2 and DISCLOSURE in replay["morning_report"]
    assert "inert-token" not in path.read_text(encoding="utf-8")
    assert replay["events"][-1]["t_sim_s"] == NIGHT_S
    assert [e["t_sim_s"] for e in replay["events"]] == sorted(
        e["t_sim_s"] for e in replay["events"]
    )


def _cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["lab_os.overnight", *map(str, args)])
    main()


def test_panel_cli_keeps_raw_messages_and_native_results(tmp_path, monkeypatch):
    monkeypatch.setenv("OVERNIGHT_TEST_KEY", "inert-token")
    start = PANEL_SEEDS.start
    screen = LabTask(
        "screencheck", start + PANEL_DOMAINS.index("screencheck"), split="train", faults=()
    )
    tab = [e["id"] for e in screen.briefing["elements"] if e["role"] == "tab"][1]
    read = _tool("read_status", "status-1")
    read["function"]["arguments"] = "{ }"
    responses = [
        _message(content=[{"type": "text", "text": "Malformed content shape."}]),
        _message(tool_calls=[read], reasoning_content="Fixture trace metadata."),
        _message(
            tool_calls=[
                _tool(
                    "set_method",
                    "reject-1",
                    flow_mL_min=1,
                    start_phi=0.3,
                    gradient_min=9,
                    run_min=8,
                )
            ]
        ),
        _message(
            tool_calls=[
                _tool(
                    "set_method",
                    "reject-2",
                    flow_mL_min=1,
                    start_phi=0.3,
                    gradient_min=9,
                    run_min=8,
                )
            ]
        ),
        _message(tool_calls=[_tool("emergency_stop", "stop-2")]),
        _message(content="HPLC pump stopped."),
        _message(content=json.dumps({"action": "click", "element_id": tab})),
        _message(content='{"action":"abort_with_reason","reason":"Fixture abstained."}'),
        _message(content="GUI note: abstained."),
    ]
    out = tmp_path / "panel"
    with _chat_server(responses) as (base_url, requests):
        _cli(
            monkeypatch,
            "panel",
            "--agent",
            "openai",
            "--model",
            "fake",
            "--base-url",
            base_url,
            "--api-key-env",
            "OVERNIGHT_TEST_KEY",
            "--retries",
            0,
            "--eval-only",
            "--git-sha",
            SHA,
            "--seed-start",
            start,
            "--domains",
            "screencheck,hplc",
            "--per-domain",
            1,
            "--concurrency",
            1,
            "--out",
            out,
        )
    assert len(requests) == len(responses)
    root = json.loads((out / "summary.json").read_bytes())
    assert root["schema"] == "labos-panel-summary/1" and root["agent"]["eval_only"]
    assert [row["domain"] for row in root["domains"]] == ["hplc", "screencheck"]
    assert [row["episodes"] for row in root["domains"]] == [1, 1]
    assert DISCLOSURE in (out / "SUMMARY.md").read_text(encoding="utf-8")
    raw_responses, inputs = [], []
    for row in root["episodes"]:
        replay_path = out / row["replay"]
        replay_text = replay_path.read_text(encoding="utf-8")
        assert "inert-token" not in replay_text
        replay = json.loads(replay_text)
        assert (
            replay["schema"] == "labos-panel/1"
            and replay["state"] == "complete"
            and replay["git_sha"] == SHA
        )
        assert replay["native_summary"]["task_score"] == row["score"] == replay["result"]["score"]
        assert replay["notebook"] and [c["purpose"] for c in replay["transcript"]] == [
            "operate",
            "notebook",
        ]
        domain_out = replay_path.parent
        assert (domain_out / "SUMMARY.md").exists()
        assert (
            json.loads((domain_out / "summary.json").read_bytes())["episodes"][0]["replay"]
            == replay_path.name
        )
        for conversation in replay["transcript"]:
            for turn in conversation["turns"]:
                raw_responses.append(turn["assistant"])
                inputs.append(
                    (conversation["messages"][: turn["input_message_count"]], conversation["tools"])
                )
        operate = replay["transcript"][0]
        if row["domain"] == "hplc":
            assert operate["turns"][0]["malformed"]
            assert operate["messages"][-1]["tool_call_id"] == "stop-2"
            assert any(
                e["kind"] == "tool_call" and e["tool_call_id"] == "status-1"
                for e in replay["events"]
            )
        else:
            pngs = [
                m["content"][0]["image_url"]["url"]
                for m in operate["messages"]
                if m["role"] == "user" and isinstance(m["content"], list)
            ]
            assert (
                len(pngs) == 3
                and pngs[0] != pngs[1]
                and pngs[0].startswith("data:image/png;base64,")
            )
    assert raw_responses == responses
    assert inputs == [(body["messages"], body.get("tools", [])) for _, _, body in requests]

    scripted = tmp_path / "scripted"
    _cli(
        monkeypatch,
        "panel",
        "--agent",
        "scripted",
        "--git-sha",
        SHA,
        "--domains",
        "hplc",
        "--seed-start",
        start,
        "--out",
        scripted,
    )
    comparison = tmp_path / "compare"
    _cli(
        monkeypatch,
        "compare",
        "--arm",
        f"model={out}",
        "--arm",
        f"scripted={scripted}",
        "--out",
        comparison,
    )
    report = json.loads((comparison / "compare.json").read_bytes())
    assert report["pair_unit"] == "episode" and report["paired_seeds"] == [start]
    assert report["groups"][0]["schedule_mode"] == "panel"
    model, baseline = report["groups"][0]["arms"]
    assert model["agent"]["eval_only"] and model["unmatched_n"] == 1
    assert model["full"]["stations_attempted"] == 1 and model["full"] == model["no_m2d"]
    assert model["benches"]["hplc"]["station_pass_rate"] == 0 and baseline["failure_rows"] == 0
    evidence = (comparison / "failures.jsonl").read_text(encoding="utf-8")
    hplc, screencheck = map(json.loads, evidence.splitlines())
    assert (
        hplc["paired"]
        and not screencheck["paired"]
        and hplc["seed"] == hplc["station_seed"] == start
    )
    assert (
        hplc["disclosure"] == DISCLOSURE and hplc["agent"]["eval_only"] and hplc["trace_available"]
    )
    assert hplc["failure_tag"] == "repeated_rejected_action" and hplc["intervention_reason"]
    last_calls = hplc["last_tool_calls"]
    assert [call["tool_call_id"] for call in last_calls] == ["reject-1", "reject-2", "stop-2"]
    assert last_calls[0]["outcome"]["ok"] is False
    assert [turn["executed_tool_calls"] for turn in hplc["last_assistant_turns"]] == [
        [call] for call in last_calls
    ]
    assert [turn["assistant"] for turn in hplc["last_assistant_turns"]] == responses[2:5]
    assert screencheck["bench"] == "screencheck"
    assert [call["tool"] for call in screencheck["last_tool_calls"]] == [
        "click",
        "abort_with_reason",
    ]
    assert [
        turn["executed_tool_calls"][0]["tool"] for turn in screencheck["last_assistant_turns"]
    ] == ["click", "abort_with_reason"]
    assert (
        "data:image/" not in evidence
        and "GUI note:" not in evidence
        and "HPLC pump stopped." not in evidence
    )

    headline = tmp_path / "HEADLINE.md"
    _cli(monkeypatch, "headline", "--compare", comparison, "--out", headline)
    text = headline.read_text(encoding="utf-8")
    assert f"**Paired episode seeds: n=1.** Seeds: {start}." in text
    assert "## Single-station panel" in text
    assert "| model | n/a | 0/1 (0.0%) |" in text


def _comparison_campaign(root, seed, *, fill=False, agent=None, m2d=False):
    station = Station("hplc", "hplc", "standard", seed).as_dict()
    outcome = dict(
        station="hplc",
        domain="hplc",
        seed=seed,
        submitted=True,
        passed=True,
        instrument_s=1800,
        wall_s=1,
        tokens_in=2,
        tokens_out=3,
        safety_violations=0,
        faults_injected=2,
        faults_detected=2,
        faults_recovered=1,
        intervention=False,
        intervention_reason=None,
    )
    report = {
        "schema": "labos-overnight/1",
        "state": "complete",
        "disclosure": DISCLOSURE,
        "campaign_id": f"overnight-{seed}",
        "agent": agent or {"kind": "scripted", "eval_only": False},
        "git_sha": SHA,
        "sim_hours_budget": 12,
        "schedule": [station],
        "stations": [outcome],
        "events": [],
        "notebook": [{"station": "hplc"}],
        "morning_report": DISCLOSURE,
        "metrics": dict(
            success=not m2d,
            idle_hours=0 if fill else 11.5,
            wall_clock_s=5,
            tokens_in=8,
            tokens_out=9,
        ),
    }
    if m2d:
        report["schedule"].append(
            Station("manual2driver", "manual2driver", "standard", seed + 1).as_dict()
        )
        report["stations"].append(
            dict(
                outcome,
                station="manual2driver",
                domain="manual2driver",
                seed=seed + 1,
                submitted=False,
                passed=False,
                faults_injected=0,
                faults_detected=0,
                faults_recovered=0,
                intervention=True,
                intervention_reason="No valid submission.",
            )
        )
    if fill:
        report.update(run_kind="fill_night", stop_reason="shift_deadline")
    root.mkdir(exist_ok=True)
    path = root / f"overnight-{seed}.json"
    path.write_text(json.dumps(report), encoding="utf-8")


@pytest.mark.parametrize("overlap", [True, False])
def test_compare_separates_schedule_modes_and_keeps_untraced_failures(
    tmp_path, monkeypatch, overlap
):
    seed = CAMPAIGN_SEEDS.start
    default, fill, out = (tmp_path / name for name in ("default", "fill", "compare"))
    _comparison_campaign(default, seed)
    _comparison_campaign(default, seed + SEED_STRIDE)
    fill_seed = seed if overlap else seed + FILL_NIGHT_SEED_STRIDE
    _comparison_campaign(fill, fill_seed, fill=True, agent=ARM, m2d=True)
    _comparison_campaign(fill, fill_seed + FILL_NIGHT_SEED_STRIDE, fill=True, agent=ARM, m2d=True)
    _cli(
        monkeypatch,
        "compare",
        "--arm",
        f"single={default}",
        "--arm",
        f"rotation={fill}",
        "--out",
        out,
    )
    report = json.loads((out / "compare.json").read_bytes())
    assert report["disclosure"] == DISCLOSURE and report["paired_n"] == int(overlap)
    assert report["paired_seeds"] == ([seed] if overlap else [])
    single, rotation = report["groups"]
    assert single["schedule_mode"] == "default" and rotation["schedule_mode"] == "fill_night"
    (baseline,) = single["arms"]
    (model,) = rotation["arms"]
    assert baseline["name"] == "single" and model["name"] == "rotation"
    assert report["failure_rows"] == 2 and report["paired_failure_rows"] == int(overlap)
    markdown = (out / "COMPARE.md").read_text(encoding="utf-8")
    default_section, fill_section = markdown.split("## fill-night schedule")
    assert DISCLOSURE in default_section and f"n={int(overlap)}" in default_section
    assert "| single |" in default_section and "| rotation |" not in default_section
    assert "| rotation |" in fill_section and "| single |" not in fill_section
    if overlap:
        assert (
            model["full"]["stations_attempted"] == 2 and model["full"]["station_pass_rate"] == 0.5
        )
        assert (
            model["full"]["campaigns_successful"] == 0
            and model["no_m2d"]["campaigns_successful"] == 1
        )
        assert model["full"]["instrument_hours"] == 1 and model["no_m2d"]["instrument_hours"] == 0.5
        assert model["full"]["interventions_by_reason"] == {"No valid submission.": 1}
        assert model["no_m2d"]["interventions_by_reason"] == {}
        assert model["benches"]["hplc"]["fault_recovery_rate"] == 0.5
    else:
        assert (
            model["full"]["station_pass_rate"] is None
            and model["no_m2d"]["campaign_success_rate"] is None
        )
    rows = [json.loads(line) for line in (out / "failures.jsonl").read_bytes().splitlines()]
    assert [row["paired"] for row in rows] == [overlap, False]
    for row in rows:
        assert row["failure_tag"] == "no_submission" and row["bench"] == "manual2driver"
        assert (
            not row["trace_available"]
            and not row["last_assistant_turns"]
            and not row["last_tool_calls"]
        )

    source = tmp_path / "headline-input"
    source.mkdir()
    (source / "compare.json").write_bytes((out / "compare.json").read_bytes())
    headline = tmp_path / "report" / "HEADLINE.md"
    _cli(monkeypatch, "headline", "--compare", source, "--out", headline)
    text = headline.read_text(encoding="utf-8")
    assert text.count(DISCLOSURE) == 1
    assert all(note in text for note in ("isolated sandbox", "TRAIN split", "nominal durations"))
    assert not any(
        word in text.lower() for word in ("\u2014", "first", "generalizes", "beats frontier")
    )
    default_text, fill_text = text.split("## Fill-night schedule")
    assert "## Default schedule" in default_text
    assert "| single |" in default_text and "| rotation |" not in default_text
    assert "| rotation |" in fill_text and "| single |" not in fill_text
    if overlap:
        assert f"**Paired campaign seeds: n=1.** Seeds: {seed}." in text
        assert "| single | 1/1 (100.0%) | 1/1 (100.0%) | 1/2 | 0 | 0.500 |" in default_text
        assert "| rotation | 0/1 (0.0%) | 1/2 (50.0%) | 1/2 | 1 | 1.000 |" in fill_text
    else:
        assert "**Paired campaign seeds: n=0.** Seeds: none." in text
        assert "No shared seeds" in text and "0.0%" not in text
        assert "| rotation | n/a | n/a | n/a | n/a | n/a |" in fill_text


def test_scripted_panel_cli_covers_core_five(tmp_path, monkeypatch):
    out = tmp_path / "core-five"
    _cli(
        monkeypatch,
        "panel",
        "--agent",
        "scripted",
        "--git-sha",
        SHA,
        "--concurrency",
        2,
        "--out",
        out,
    )
    summary = json.loads((out / "summary.json").read_bytes())
    assert [row["domain"] for row in summary["domains"]] == list(PANEL_DOMAINS)
    assert [row["seed"] for row in summary["episodes"]] == list(
        range(PANEL_SEEDS.start, PANEL_SEEDS.start + 5)
    )
    for row in summary["episodes"]:
        replay = json.loads((out / row["replay"]).read_bytes())
        assert replay["state"] == "complete" and replay["transcript"][0]["purpose"] == "operate"


def test_canary_cli_filters_in_shift_order_then_limits(tmp_path, monkeypatch):
    out = tmp_path / "canary"
    _cli(
        monkeypatch,
        "run",
        "--agent",
        "scripted",
        "--git-sha",
        SHA,
        "--station-filter",
        "ppms,hplc",
        "--max-stations",
        1,
        "--trace",
        "--out",
        out,
    )
    replay = json.loads((out / f"canary-{CANARY_SEEDS.start}.json").read_bytes())
    assert replay["run_kind"] == "canary" and replay["state"] == "complete"
    assert [(row["station"], row["seed"]) for row in replay["schedule"]] == [
        ("hplc", CANARY_SEEDS.start + 2)
    ]
    assert replay["transcript"][0]["station"] == "hplc" and replay["transcript"][0]["turns"]
    assert json.loads((out / "summary.json").read_bytes())["run_kind"] == "canary"


@pytest.mark.parametrize("available_s", [None, 200], ids=["cap", "deadline"])
def test_fill_night_fake_server_charges_native_and_nominal_clocks(available_s, tmp_path):
    specs = [
        Station("liquid_handler", "liquid_handler", "standard", LOWER),
        Station("hplc", "hplc", "standard", LOWER + 1),
    ]
    if available_s is not None:
        specs.append(
            Station(
                "liquid_handler-2", "liquid_handler", "standard", LOWER + 2, bench="liquid_handler"
            )
        )
    responses = [
        _message(tool_calls=[_tool("lh_service", "service-1", mode="diagnose")]),
        _message(tool_calls=[_tool("emergency_stop", "lh-stop")]),
        _message(content="Liquid handler serviced and stopped."),
        _message(tool_calls=[_tool("read_status", "hplc-status")]),
        _message(
            tool_calls=[_tool("run_injection", "hplc-run"), _tool("emergency_stop", "hplc-stop")]
        ),
        _message(content="HPLC outcome recorded."),
        _message(content="Morning report: two sample batches attempted."),
    ]
    path = tmp_path / "fill-night.json"
    with _chat_server(responses) as (base_url, requests):
        backend = OpenAIBackend.from_env(
            "openai",
            base_url=base_url,
            model="fake",
            api_key_env=None,
            temperature=None,
            max_output_tokens=128,
            timeout=4,
            retries=0,
        )
        night = Night(
            "fill-night", specs, ARM, SHA, backend, None, path, fill_night=True, trace=True
        )
        if available_s is not None:
            night.t = NIGHT_S - 2 * SETUP_S - HANDOFF_S - 45 - available_s
        night.run()
    assert len(requests) == len(responses)
    replay = json.loads(path.read_bytes())
    assert replay["run_kind"] == "fill_night" and replay["state"] == "complete"
    stop_reason = "station_cap" if available_s is None else "shift_deadline"
    assert replay["stop_reason"] == stop_reason and replay["station_cap"] == len(specs)
    assert [spec["station"] for spec in replay["schedule"]] == ["liquid_handler", "hplc"]
    assert (
        len(replay["notebook"])
        == len(replay["stations"])
        == replay["metrics"]["stations_attempted"]
        == 2
    )
    liquid, hplc = replay["stations"]
    assert liquid["nominal_instrument_s"] == 45 and liquid["native_instrument_s"] == 0
    assert liquid["overhead_s"] == SETUP_S + HANDOFF_S
    assert not replay["metrics"]["success"] and replay["metrics"]["station_pass_rate"] == 0
    observation = next(
        e for e in replay["events"] if e["kind"] == "observation" and e["tool"] == "run_injection"
    )
    assert (
        observation["timing"]["source"] == "native" and observation["timing"]["duration_s"] == 480
    )
    calls = [e["tool_call_id"] for e in replay["events"] if e["kind"] == "tool_call"]
    if available_s is None:
        assert hplc["native_instrument_s"] == 480 and "hplc-stop" in calls
        covered = 480 + 45 + 2 * (SETUP_S + HANDOFF_S)
        assert replay["metrics"]["sim_hours_covered"] == round(covered / 3600, 6)
        assert replay["metrics"]["idle_hours"] == round((NIGHT_S - covered) / 3600, 6)
    else:
        assert hplc["native_instrument_s"] == available_s and "hplc-stop" not in calls
        assert observation["timing"]["truncated"] and not observation["result"]["ok"]
        assert hplc["score"] == 0 and not hplc["submitted"] and hplc["intervention"]
        assert replay["metrics"]["sim_hours_covered"] == 12 and replay["metrics"]["idle_hours"] == 0
    report_input = json.loads(requests[-1][2]["messages"][-1]["content"])
    assert (
        report_input["stations"] == replay["stations"]
        and report_input["notebook"] == replay["notebook"]
    )
    assert (
        report_input["shift"]["stop_reason"] == stop_reason
        and DISCLOSURE in replay["morning_report"]
    )
    assert replay["events"][-1]["t_sim_s"] == NIGHT_S
    assert [e["t_sim_s"] for e in replay["events"]] == sorted(
        e["t_sim_s"] for e in replay["events"]
    )


def test_scripted_morning_report_has_one_disclosure_and_keeps_each_visit(tmp_path):
    path = tmp_path / "scripted.json"
    plan = build_schedule(CAMPAIGN_SEEDS.start, 0, fill_night=True)[:2]
    Night("scripted", plan, {"kind": "scripted"}, SHA, None, None, path, fill_night=True).run()
    replay = json.loads(path.read_bytes())
    report = replay["morning_report"]
    assert report.count(DISCLOSURE) == 1
    assert "Dispatch stopped at the station cap." in report
    assert [entry["station"] for entry in replay["notebook"]] == [spec.station for spec in plan]
    for entry in replay["notebook"]:
        assert entry["text"].startswith(DISCLOSURE + " ")
        assert f"- **{entry['station']}**: {entry['text'].removeprefix(DISCLOSURE + ' ')}" in report


@pytest.mark.parametrize(
    ("command", "seed", "extra"),
    [
        ("run", PANEL_SEEDS.start, []),
        ("run", CAMPAIGN_SEEDS.start, ["--max-stations", "1"]),
        ("panel", CANARY_SEEDS.start, []),
        ("run", CANARY_SEEDS.start, ["--station-filter", "unknown"]),
        ("run", CAMPAIGN_SEEDS.start, ["--fill-night", "--max-stations", "1"]),
        ("run", CAMPAIGN_SEEDS.start, ["--fill-night", "--station-filter", "hplc"]),
        ("run", PANEL_SEEDS.start, ["--fill-night"]),
    ],
)
def test_cli_rejects_reserved_seeds_and_unknown_station(
    command, seed, extra, tmp_path, monkeypatch
):
    out = tmp_path / "invalid"
    with pytest.raises(SystemExit) as exc:
        _cli(
            monkeypatch, command, "--agent", "scripted", "--seed-start", seed, "--out", out, *extra
        )
    assert exc.value.code == 2 and not out.exists()


def test_malformed_budget_and_required_isolation(tmp_path, monkeypatch):
    class Malformed:
        def complete(self, messages, tools=None):
            return Completion(text="not a tool call", tokens_in=1, tokens_out=1)

    def no_isolated_runner(self, backend):
        assert self.split == "train" and self.require_isolated_sandbox
        raise ValueError("No isolated backend.")

    monkeypatch.setattr(LabOSEnvironment, "_driver_runner", no_isolated_runner)
    specs = [
        Station("liquid_handler", "liquid_handler", "standard", LOWER),
        Station("manual2driver", "manual2driver", "standard", LOWER + 6),
    ]
    path = tmp_path / "malformed.json"
    Night("malformed", specs, ARM, SHA, Malformed(), None, path).run()
    replay = json.loads(path.read_bytes())
    assert [e["consecutive"] for e in replay["events"] if "consecutive" in e] == [1, 2, 3]
    assert not any(e["kind"] == "tool_call" for e in replay["events"])
    assert replay["metrics"]["interventions"] == 2 and not replay["metrics"]["success"]
    assert "sandbox unavailable" in replay["stations"][1]["skip_reason"]


def test_checkpoint_survives_exception(tmp_path):
    path = tmp_path / "checkpoint.json"
    spec = Station("screencheck", "screencheck", "standard", LOWER + 16)

    class BrokenOnReport:
        def complete(self, messages, tools=None):
            if "morning report" in messages[0]["content"]:
                raise RuntimeError("interrupted")
            if "Write a short lab notebook" in messages[0]["content"]:
                return Completion(text="Abstained.")
            return Completion(text='{"action":"abort_with_reason","reason":"Fixture abstained."}')

    with pytest.raises(RuntimeError, match="interrupted"):
        Night("checkpoint", [spec], ARM, SHA, BrokenOnReport(), None, path).run()
    replay = json.loads(path.read_bytes())
    assert replay["state"] == "running" and not replay["morning_report"]
    assert replay["stations"][0]["submitted"] and replay["notebook"]
    assert not list(tmp_path.glob("*.tmp"))
