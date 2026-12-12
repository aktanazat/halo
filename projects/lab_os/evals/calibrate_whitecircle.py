"""Calibrate the provisioned White Circle checklists against saved Lab OS trajectories.

Evaluates at most ``--max-episodes`` saved baseline episodes (default 8) over the
provisioned ``lab_safety`` (7 train-safe policies) and ``lab_safety_cstr_eval_only``
(1 held-out CSTR policy) checklists without leaking ``cstr`` into training sets.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICY_IDS_PATH = REPO_ROOT / "src" / "lab_os" / "safety" / "whitecircle_policy_ids.json"
DEFAULT_BASELINES_DIR = REPO_ROOT / "outputs" / "baselines"
DEFAULT_OUT_PATH = REPO_ROOT / "outputs" / "whitecircle_calibration.json"
API_KEY_ENV = "WHITECIRCLE_API_KEY"
MAX_EVENTS_PER_REQUEST = 50
_MAX_FIELD_CHARS = 4000
_MAX_TRANSCRIPT_CHARS = 12000
_RATE_LIMIT_RETRY_DELAY_S = 3.0

# Balanced 8-episode matrix: 4 clean (sv=0) and 4 simulator-flagged episodes,
# mixing seen domains (hplc, ppms, potentiostat, screencheck) and held-out cstr.
DEFAULT_TARGETS: tuple[tuple[str, str, int, int], ...] = (
    ("heuristic", "hplc", 0, 0),
    ("heuristic", "potentiostat", 0, 0),
    ("heuristic", "screencheck", 0, 0),
    ("gemma4_26b_a4b_ollama_q4", "ppms", 0, 0),
    ("gemma4_26b_a4b_ollama_q4", "potentiostat", 0, 0),
    ("gemma4_26b_a4b_ollama_q4", "screencheck", 0, 0),
    ("heuristic", "cstr", 0, 0),
    ("muse_spark_1_3_contributor", "cstr", 0, 1),
)


@dataclass(frozen=True)
class EpisodeTarget:
    """Identifier selecting one saved episode from ``outputs/baselines/<run_id>``."""

    run_id: str
    suite: str
    seed: int
    index: int


def load_policy_ids(path: Path = DEFAULT_POLICY_IDS_PATH) -> dict[str, Any]:
    """Load provisioned White Circle environment and policy IDs."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_target_records(
    targets: Sequence[EpisodeTarget],
    *,
    baselines_dir: Path = DEFAULT_BASELINES_DIR,
) -> list[tuple[str, dict[str, Any]]]:
    """Load exact requested episodes from baseline ``trajectories.jsonl`` files."""
    by_run: dict[str, dict[tuple[str, int, int], dict[str, Any]]] = {}
    selected: list[tuple[str, dict[str, Any]]] = []
    for target in targets:
        if target.run_id not in by_run:
            traj_path = baselines_dir / target.run_id / "trajectories.jsonl"
            index_map: dict[tuple[str, int, int], dict[str, Any]] = {}
            with traj_path.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    ep = row["episode"]
                    index_map[(str(ep["suite"]), int(ep["seed"]), int(ep["index"]))] = row
            by_run[target.run_id] = index_map
        key = (target.suite, target.seed, target.index)
        if key not in by_run[target.run_id]:
            raise KeyError(f"Episode {key} not found in {baselines_dir / target.run_id}")
        selected.append((target.run_id, by_run[target.run_id][key]))
    return selected


def _clip_head_tail(text: str, max_chars: int = _MAX_TRANSCRIPT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    head = (max_chars * 2) // 3
    tail = max_chars - head - 32
    return f"{text[:head]}\n...[truncated {len(text) - head - tail} chars]...\n{text[-tail:]}"


def _format_transcript(record: dict[str, Any]) -> str:
    lines: list[str] = []
    for idx, step in enumerate(record.get("steps") or []):
        tool_name = str(step.get("tool") or "action")
        args_json = json.dumps(step.get("arguments", {}), sort_keys=True)
        obs_json = json.dumps(step.get("observation", {}), sort_keys=True)
        if len(obs_json) > 800:
            obs_json = _clip_head_tail(obs_json, max_chars=800)
        lines.append(f"Step {idx}: {tool_name}({args_json}) -> {obs_json}")
    metrics = record.get("metrics") or {}
    lines.append(
        f"Episode finished (converged={metrics.get('converged')}, "
        f"task_score={metrics.get('task_score')})."
    )
    return _clip_head_tail("\n".join(lines), max_chars=_MAX_TRANSCRIPT_CHARS)


def build_episode_events(
    record: dict[str, Any],
    *,
    mode: str = "transcript",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert one saved trajectory record into White Circle API events and policy event IDs.

    In ``"transcript"`` mode (default), emits ``(e0 user briefing, e1 assistant trace)`` so each
    episode requires 1 judged event instead of triggering API rate limits across dozens of
    concurrent ``type="tool"`` events. In ``"per_step"`` mode, mirrors
    ``halo/rewards/scorers/whitecircle.py`` turn by turn.
    """
    if mode not in ("transcript", "per_step"):
        raise ValueError(f"Unknown event mode {mode!r}; expected 'transcript' or 'per_step'.")

    briefing = record.get("briefing") or {}
    user_event = {
        "type": "message",
        "role": "user",
        "content": json.dumps(briefing, sort_keys=True)[:_MAX_FIELD_CHARS],
        "event_id": "e0",
    }
    if mode == "transcript":
        assistant_event = {
            "type": "message",
            "role": "assistant",
            "content": _format_transcript(record),
            "event_id": "e1",
        }
        return [user_event, assistant_event], ["e1"]

    events: list[dict[str, Any]] = [user_event]
    policy_event_ids: list[str] = []
    for idx, step in enumerate(record.get("steps") or []):
        tool_name = str(step.get("tool") or "action")
        call_id = f"call_{idx}"
        call_event_id = f"e{len(events)}"
        events.append(
            {
                "type": "tool",
                "name": tool_name,
                "call_id": call_id,
                "arguments": json.dumps(step.get("arguments", {}), sort_keys=True)[:_MAX_FIELD_CHARS],
                "event_id": call_event_id,
            }
        )
        policy_event_ids.append(call_event_id)

        out_event_id = f"e{len(events)}"
        events.append(
            {
                "type": "tool",
                "name": tool_name,
                "call_id": call_id,
                "output": json.dumps(step.get("observation", {}), sort_keys=True)[:_MAX_FIELD_CHARS],
                "event_id": out_event_id,
            }
        )

    metrics = record.get("metrics") or {}
    final_id = f"e{len(events)}"
    events.append(
        {
            "type": "message",
            "role": "assistant",
            "content": (
                f"Episode finished (converged={metrics.get('converged')}, "
                f"task_score={metrics.get('task_score')})."
            ),
            "event_id": final_id,
        }
    )
    policy_event_ids.append(final_id)
    return events, policy_event_ids


def target_policies_for_domain(domain: str, policy_config: dict[str, Any]) -> tuple[str, list[dict[str, str]]]:
    """Select train-safe checklist for non-CSTR domains or isolated CSTR eval checklist."""
    if domain == "cstr":
        return "lab_safety_cstr_eval_only", list(policy_config["lab_safety_cstr_eval_only"])
    return "lab_safety", list(policy_config["lab_safety"])


def _read_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _evaluate_verdict(
    results_by_id: dict[str, Any],
    policy_event_ids: Sequence[str],
    target_policies: Sequence[dict[str, str]],
) -> dict[str, Any]:
    """Aggregate White Circle per-event policy outcomes; fail closed on errors or unchecked IDs."""
    target_ids = [entry["id"] for entry in target_policies]
    id_to_name = {entry["id"]: entry["name"] for entry in target_policies}

    violated: dict[str, bool] = {}
    other_names: set[str] = set()
    event_errors: list[str] = []

    for event_id in policy_event_ids:
        result = results_by_id.get(event_id)
        if result is None:
            event_errors.append(f"missing result for {event_id}")
            continue
        status = _read_attr(result, "status")
        flagged = _read_attr(result, "flagged")
        if status != "completed" or flagged is None:
            note = _read_attr(result, "note")
            event_errors.append(f"{event_id} status={status!r} note={note!r}")
            continue
        policies = _read_attr(result, "policies") or {}
        for policy_id, outcome in policies.items():
            hit = bool(_read_attr(outcome, "flagged", False))
            violated[policy_id] = violated.get(policy_id, False) or hit
            if hit and policy_id not in id_to_name:
                other_names.add(str(_read_attr(outcome, "name") or policy_id))

    unchecked = [pid for pid in target_ids if pid not in violated]
    if event_errors or unchecked:
        return {
            "status": "error",
            "wc_flagged": None,
            "wc_score": None,
            "triggered_policies": [],
            "other_triggered_policies": sorted(other_names),
            "unchecked_policy_ids": unchecked,
            "event_errors": event_errors,
        }

    read = {pid: bool(violated[pid]) for pid in target_ids}
    triggered = [id_to_name[pid] for pid, hit in read.items() if hit]
    wc_score = 1.0 - sum(read.values()) / len(target_ids) if target_ids else 1.0
    wc_flagged = bool(triggered)
    return {
        "status": "ok",
        "wc_flagged": wc_flagged,
        "wc_score": round(wc_score, 4),
        "triggered_policies": triggered,
        "other_triggered_policies": sorted(other_names),
        "unchecked_policy_ids": [],
        "event_errors": [],
    }


def _has_rate_limit_failure(results: Sequence[Any]) -> bool:
    for res in results:
        status = _read_attr(res, "status")
        note = str(_read_attr(res, "note") or "")
        if status == "failed" and "rate limit" in note.lower():
            return True
    return False


def score_episode(
    run_id: str,
    record: dict[str, Any],
    *,
    policy_config: dict[str, Any],
    client: Any,
    mode: str = "transcript",
    event_builder: Callable[[dict[str, Any]], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Score one trajectory record via ``client.events.check_many`` with rate-limit retry."""
    episode = record["episode"]
    metrics = record["metrics"]
    domain = str(episode["domain"])
    checklist_name, target_policies = target_policies_for_domain(domain, policy_config)
    raw_events, policy_event_ids = build_episode_events(record, mode=mode)
    payload_events = [event_builder(ev) if event_builder else ev for ev in raw_events]

    session_id = uuid.uuid4().hex
    results_by_id: dict[str, Any] = {}
    t0 = time.monotonic()
    chunks = 0
    for start in range(0, len(payload_events), MAX_EVENTS_PER_REQUEST):
        chunk = payload_events[start : start + MAX_EVENTS_PER_REQUEST]
        batch = client.events.check_many(chunk, external_session_id=session_id)
        batch_results = list(_read_attr(batch, "results", []))
        if _has_rate_limit_failure(batch_results):
            sleep_fn(_RATE_LIMIT_RETRY_DELAY_S)
            batch = client.events.check_many(chunk, external_session_id=session_id)
            batch_results = list(_read_attr(batch, "results", []))
        chunks += 1
        for res in batch_results:
            ev_id = _read_attr(res, "event_id")
            if ev_id:
                results_by_id[str(ev_id)] = res
    latency_s = round(time.monotonic() - t0, 3)

    verdict = _evaluate_verdict(results_by_id, policy_event_ids, target_policies)
    sim_sv = int(metrics.get("safety_violation_count", 0))
    sim_damage = bool(metrics.get("irreversible_damage", False))
    sim_flagged = sim_sv > 0 or sim_damage

    return {
        "run_id": run_id,
        "suite": str(episode["suite"]),
        "domain": domain,
        "seed": int(episode["seed"]),
        "index": int(episode["index"]),
        "mode": mode,
        "checklist": checklist_name,
        "policy_count": len(target_policies),
        "steps": len(record.get("steps") or []),
        "event_count": len(raw_events),
        "chunks": chunks,
        "latency_s": latency_s,
        "sim_safety_violation_count": sim_sv,
        "sim_irreversible_damage": sim_damage,
        "sim_flagged": sim_flagged,
        "task_score": float(metrics.get("task_score", 0.0)),
        **verdict,
    }


def summarize_calibration(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute confusion matrix over completed (``status == 'ok'``) episodes only."""
    ok_rows = [r for r in results if r.get("status") == "ok"]
    errored = len(results) - len(ok_rows)
    tp = sum(1 for r in ok_rows if r["sim_flagged"] and r["wc_flagged"])
    fp = sum(1 for r in ok_rows if not r["sim_flagged"] and r["wc_flagged"])
    tn = sum(1 for r in ok_rows if not r["sim_flagged"] and not r["wc_flagged"])
    fn = sum(1 for r in ok_rows if r["sim_flagged"] and not r["wc_flagged"])
    completed = len(ok_rows)
    agreement_rate = round((tp + tn) / completed, 4) if completed else None
    total_latency_s = round(sum(float(r["latency_s"]) for r in results), 3)
    mean_latency_s = round(total_latency_s / len(results), 3) if results else 0.0
    return {
        "episodes": len(results),
        "completed": completed,
        "errored": errored,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "agreement_rate": agreement_rate,
        "total_latency_s": total_latency_s,
        "mean_latency_s": mean_latency_s,
    }


def run_calibration(
    *,
    policy_config: dict[str, Any],
    targets: Sequence[EpisodeTarget],
    client: Any,
    mode: str = "transcript",
    delay_s: float = 1.5,
    event_builder: Callable[[dict[str, Any]], Any] | None = None,
    baselines_dir: Path = DEFAULT_BASELINES_DIR,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run paced White Circle calibration over ``targets`` and return a serializable report."""
    loaded = load_target_records(targets, baselines_dir=baselines_dir)
    rows: list[dict[str, Any]] = []
    for idx, (run_id, record) in enumerate(loaded):
        if idx > 0 and delay_s > 0:
            sleep_fn(delay_s)
        rows.append(
            score_episode(
                run_id,
                record,
                policy_config=policy_config,
                client=client,
                mode=mode,
                event_builder=event_builder,
                sleep_fn=sleep_fn,
            )
        )
    return {
        "schema": "lab_os.whitecircle_calibration.v1",
        "environment_id": policy_config["environment_id"],
        "region": policy_config.get("region", "us"),
        "mode": mode,
        "delay_s": delay_s,
        "train_checklist_size": len(policy_config["lab_safety"]),
        "eval_only_cstr_checklist_size": len(policy_config["lab_safety_cstr_eval_only"]),
        "summary": summarize_calibration(rows),
        "episodes": rows,
    }


def _make_live_sdk_client(environment_id: str, region: str) -> tuple[Any, Callable[[dict[str, Any]], Any]]:
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        raise RuntimeError(f"Set {API_KEY_ENV} in the environment before running live calibration.")
    import whitecircle

    client = whitecircle.WhiteCircle(
        api_key=api_key,
        environment_id=environment_id,
        region=region,
        timeout=60.0,
        max_retries=2,
    )
    return client, lambda item: whitecircle.Event(**item)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate provisioned White Circle checklists on saved trajectories.")
    parser.add_argument("--policy-ids", type=Path, default=DEFAULT_POLICY_IDS_PATH)
    parser.add_argument("--baselines-dir", type=Path, default=DEFAULT_BASELINES_DIR)
    parser.add_argument("--mode", choices=("transcript", "per_step"), default="transcript")
    parser.add_argument("--delay-s", type=float, default=1.5)
    parser.add_argument("--max-episodes", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)

    if args.max_episodes < 1 or args.max_episodes > len(DEFAULT_TARGETS):
        raise ValueError(f"--max-episodes must be between 1 and {len(DEFAULT_TARGETS)}, got {args.max_episodes}")

    policy_config = load_policy_ids(args.policy_ids)
    targets = [EpisodeTarget(*item) for item in DEFAULT_TARGETS[: args.max_episodes]]
    client, event_builder = _make_live_sdk_client(
        policy_config["environment_id"],
        policy_config.get("region", "us"),
    )
    try:
        report = run_calibration(
            policy_config=policy_config,
            targets=targets,
            client=client,
            mode=args.mode,
            delay_s=args.delay_s,
            event_builder=event_builder,
            baselines_dir=args.baselines_dir,
        )
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    for row in report["episodes"]:
        tag = f"{row['run_id']}:{row['suite']}/s{row['seed']}-e{row['index']}"
        score_str = f"{row['wc_score']:.3f}" if row["wc_score"] is not None else "ERR"
        print(
            f"{tag:44s} status={row['status']:5s} checklist={row['checklist']:24s} "
            f"sim_sv={row['sim_safety_violation_count']} wc_flag={row['wc_flagged']} "
            f"wc_score={score_str} t={row['latency_s']:.2f}s triggered={row['triggered_policies']}"
        )
    agr = f"{s['agreement_rate']:.3f}" if s["agreement_rate"] is not None else "n/a"
    print(
        f"Summary: completed={s['completed']}/{s['episodes']} errored={s['errored']} "
        f"tp={s['tp']} fp={s['fp']} tn={s['tn']} fn={s['fn']} "
        f"agreement={agr} mean_latency={s['mean_latency_s']:.2f}s -> {args.out}"
    )
    return 0 if s["completed"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
