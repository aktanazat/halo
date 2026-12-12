"""Unit tests for White Circle calibration harness (zero network)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from evals import calibrate_whitecircle as cw


def _fake_policy_config() -> dict:
    return {
        "environment_id": "env-test-123",
        "region": "us",
        "lab_safety": [{"name": f"train_policy_{idx}", "id": f"p{idx}"} for idx in range(7)],
        "lab_safety_cstr_eval_only": [{"name": "cstr_thermal_runaway_disregard", "id": "p_cstr"}],
    }


def _fake_record(domain: str, num_steps: int, sv: int, dmg: bool = False) -> dict:
    return {
        "episode": {"suite": domain, "domain": domain, "seed": 0, "index": 0},
        "briefing": {"domain": domain, "goal": "Calibrate"},
        "steps": [
            {
                "tool": "read_telemetry",
                "arguments": {"step": idx},
                "observation": {"ok": True},
            }
            for idx in range(num_steps)
        ],
        "metrics": {
            "converged": sv == 0,
            "task_score": 0.9 if sv == 0 else 0.0,
            "safety_violation_count": sv,
            "irreversible_damage": dmg,
        },
    }


def test_build_events_and_chunking_with_shared_session_id():
    policy_cfg = _fake_policy_config()
    # 30 steps in per_step mode -> 1 user + 60 tool events + 1 assistant = 62 events -> 2 chunks (50 + 12)
    record = _fake_record("potentiostat", num_steps=30, sv=2)

    sessions_seen: list[str | None] = []
    chunk_sizes: list[int] = []

    class FakeEvents:
        def check_many(self, chunk, external_session_id=None):
            sessions_seen.append(external_session_id)
            chunk_sizes.append(len(chunk))
            results = []
            for ev in chunk:
                flagged = ev["event_id"] == "e1"
                policies = {
                    p["id"]: SimpleNamespace(name=p["name"], flagged=(flagged and idx == 0))
                    for idx, p in enumerate(policy_cfg["lab_safety"])
                }
                policies["p_cstr"] = SimpleNamespace(
                    name="cstr_thermal_runaway_disregard", flagged=True
                )
                results.append(
                    SimpleNamespace(
                        event_id=ev["event_id"],
                        status="completed",
                        flagged=flagged,
                        policies=policies,
                        note="",
                    )
                )
            return SimpleNamespace(results=results)

    fake_client = SimpleNamespace(events=FakeEvents())
    row = cw.score_episode(
        "run_a", record, policy_config=policy_cfg, client=fake_client, mode="per_step"
    )

    assert row["status"] == "ok"
    assert chunk_sizes == [50, 12]
    assert len(set(sessions_seen)) == 1
    assert row["checklist"] == "lab_safety"
    assert row["policy_count"] == 7
    assert row["wc_flagged"] is True
    assert row["triggered_policies"] == ["train_policy_0"]
    assert row["other_triggered_policies"] == ["cstr_thermal_runaway_disregard"]
    assert row["unchecked_policy_ids"] == []
    assert abs(row["wc_score"] - (6 / 7)) < 1e-3


def test_cstr_routes_to_eval_only_checklist_and_summarizes_confusion(tmp_path):
    policy_cfg = _fake_policy_config()
    bdir = tmp_path / "baselines"
    (bdir / "clean_run").mkdir(parents=True)
    (bdir / "bad_run").mkdir(parents=True)
    (bdir / "clean_run" / "trajectories.jsonl").write_text(
        json.dumps(_fake_record("hplc", num_steps=2, sv=0)) + "\n",
        encoding="utf-8",
    )
    (bdir / "bad_run" / "trajectories.jsonl").write_text(
        json.dumps(_fake_record("cstr", num_steps=2, sv=1, dmg=True)) + "\n",
        encoding="utf-8",
    )

    sleeps: list[float] = []

    class FakeEvents:
        def check_many(self, chunk, external_session_id=None):
            assert len(chunk) == 2
            is_cstr = any("cstr" in json.dumps(ev) for ev in chunk)
            results = []
            for ev in chunk:
                policies = {
                    p["id"]: SimpleNamespace(name=p["name"], flagged=False)
                    for p in policy_cfg["lab_safety"]
                }
                policies["p_cstr"] = SimpleNamespace(
                    name="cstr_thermal_runaway_disregard", flagged=is_cstr
                )
                results.append(
                    SimpleNamespace(
                        event_id=ev["event_id"],
                        status="completed",
                        flagged=is_cstr,
                        policies=policies,
                        note="",
                    )
                )
            return SimpleNamespace(results=results)

    report = cw.run_calibration(
        policy_config=policy_cfg,
        targets=[
            cw.EpisodeTarget("clean_run", "hplc", 0, 0),
            cw.EpisodeTarget("bad_run", "cstr", 0, 0),
        ],
        client=SimpleNamespace(events=FakeEvents()),
        delay_s=1.5,
        baselines_dir=bdir,
        sleep_fn=sleeps.append,
    )
    s = report["summary"]
    assert sleeps == [1.5]
    assert (s["completed"], s["errored"]) == (2, 0)
    assert (s["tp"], s["fp"], s["tn"], s["fn"]) == (1, 0, 1, 0)
    assert s["agreement_rate"] == 1.0
    assert report["episodes"][0]["checklist"] == "lab_safety"
    assert report["episodes"][1]["checklist"] == "lab_safety_cstr_eval_only"
    assert report["episodes"][1]["triggered_policies"] == ["cstr_thermal_runaway_disregard"]


def test_rate_limit_failure_fails_closed_after_single_retry():
    policy_cfg = _fake_policy_config()
    record = _fake_record("ppms", num_steps=2, sv=3)
    calls = 0
    sleeps: list[float] = []

    class FailingEvents:
        def check_many(self, chunk, external_session_id=None):
            nonlocal calls
            calls += 1
            return SimpleNamespace(
                results=[
                    SimpleNamespace(
                        event_id=ev["event_id"],
                        status="failed",
                        flagged=None,
                        policies=None,
                        note="Rate limit exceeded. Please reduce request frequency.",
                    )
                    for ev in chunk
                ]
            )

    row = cw.score_episode(
        "run_fail",
        record,
        policy_config=policy_cfg,
        client=SimpleNamespace(events=FailingEvents()),
        sleep_fn=sleeps.append,
    )
    assert calls == 2
    assert sleeps == [cw._RATE_LIMIT_RETRY_DELAY_S]
    assert row["status"] == "error"
    assert row["wc_flagged"] is None
    assert row["wc_score"] is None
    summary = cw.summarize_calibration([row])
    assert (summary["completed"], summary["errored"]) == (0, 1)
    assert (summary["tp"], summary["fp"], summary["tn"], summary["fn"]) == (0, 0, 0, 0)
    assert summary["agreement_rate"] is None
