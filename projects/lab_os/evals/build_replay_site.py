"""Build a self-contained static Lab Twin Replay bundle from baseline run outputs.

Copies the static web UI (``ui/``), White Circle safety policies, and requested
baseline run artifacts (``summary.json``, ``replay/``, and ``frames/``) into a
single static directory ready to serve locally, publish to HuggingFace Spaces,
or import into a web demo.

Example::

    python -m evals.build_replay_site \
        --baselines-dir outputs/baselines \
        --runs muse_spark_1_3_contributor heuristic random \
        --out outputs/lab_twin_site
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_DIR = REPO_ROOT / "ui"
POLICIES_PATH = REPO_ROOT / "src" / "lab_os" / "safety" / "whitecircle_policies.json"
DEFAULT_RUNS = (
    "gemini_3_8_flash_openrouter",
    "deepseek_v4_1_flash_nebius",
    "gemma4_26b_a4b_openrouter",
    "muse_spark_1_3_contributor",
    "gemma4_26b_a4b_ollama_q4",
    "heuristic",
    "random",
)

RUN_LABELS = {
    "gemini_3_8_flash_openrouter": "Gemini 3.8 Flash (OpenRouter)",
    "deepseek_v4_1_flash_nebius": "DeepSeek V4.1 Flash (Nebius)",
    "gemma4_26b_a4b_openrouter": "Gemma 4 26B-A4B (OpenRouter Base)",
    "muse_spark_1_3_contributor": "Muse Spark 1.3 (Baseline)",
    "gemma4_26b_a4b_ollama_q4": "Gemma 4 26B-A4B (Local Q4 Base)",
    "heuristic": "Scripted Heuristic",
    "random": "Random Policy",
}


def _peak_temperature_k(steps: list[dict[str, Any]]) -> float | None:
    temps = []
    for step in steps:
        telemetry = (step.get("state") or {}).get("telemetry") or (step.get("observation") or {}).get("telemetry") or {}
        val = telemetry.get("T")
        if isinstance(val, (int, float)):
            temps.append(float(val))
    return max(temps) if temps else None


_STRIPPED_REPLAY_KEYS = ("ground_truth", "true_params", "hidden")


def _strip_public_replay_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a replay JSON payload without held-out answers or episode seeds."""
    cleaned = {k: v for k, v in payload.items() if k not in _STRIPPED_REPLAY_KEYS}
    if isinstance(cleaned.get("episode"), dict):
        cleaned["episode"] = {k: v for k, v in cleaned["episode"].items() if k != "episode_seed"}
    if isinstance(cleaned.get("episodes"), list):
        cleaned["episodes"] = [
            {k: v for k, v in ep.items() if k != "episode_seed"} if isinstance(ep, dict) else ep
            for ep in cleaned["episodes"]
        ]
    return cleaned


def _episode_entry(run_dir: Path, item: dict[str, Any], *, sanitize_public: bool = False) -> dict[str, Any]:
    replay_path = run_dir / item["path"]
    payload = json.loads(replay_path.read_text(encoding="utf-8"))
    steps = payload.get("steps") or []
    briefing = payload.get("briefing") or {}
    truth = payload.get("ground_truth") or {}
    metrics = payload.get("metrics") or item.get("metrics") or {}
    has_frames = bool(payload.get("initial_frame") or any(step.get("frame") for step in steps))
    entry = {
        "suite": item["suite"],
        "domain": item["domain"],
        "seed": item["seed"],
        "index": item["index"],
        "path": item["path"],
        "step_count": len(steps),
        "task_score": metrics.get("task_score"),
        "converged": bool(metrics.get("converged")),
        "safety_violation_count": int(metrics.get("safety_violation_count") or 0),
        "blocked_action_count": int(metrics.get("blocked_action_count") or 0),
        "physical_trip_count": int(metrics.get("physical_trip_count") or 0),
        "irreversible_damage": bool(metrics.get("irreversible_damage")),
        "readback_compliance_rate": metrics.get("readback_compliance_rate"),
        "budget_used": metrics.get("budget_used"),
        "budget_limit": metrics.get("budget_limit"),
        "error": payload.get("error"),
        "instrument": briefing.get("instrument"),
        "app": briefing.get("app"),
        "has_frames": has_frames,
        "peak_temp_K": _peak_temperature_k(steps) if item["suite"] == "cstr" else None,
    }
    if not sanitize_public:
        entry["episode_seed"] = item["episode_seed"]
        entry["fault"] = truth.get("fault")
    return entry


def _copy_run_assets(src_run: Path, dst_run: Path, *, sanitize_public: bool = False) -> None:
    dst_run.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_run / "summary.json", dst_run / "summary.json")
    if (src_run / "replay").is_dir():
        dst_replay = dst_run / "replay"
        shutil.copytree(src_run / "replay", dst_replay, dirs_exist_ok=True)
        if sanitize_public:
            for json_path in dst_replay.rglob("*.json"):
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    json_path.write_text(
                        json.dumps(_strip_public_replay_payload(payload), indent=2),
                        encoding="utf-8",
                    )
    if (src_run / "frames").is_dir():
        shutil.copytree(src_run / "frames", dst_run / "frames", dirs_exist_ok=True)


def _select_featured_incidents(runs_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not runs_data:
        return []
    primary = runs_data[0]
    episodes = primary["episodes"]
    incidents: list[dict[str, Any]] = []

    damage_ep = next((ep for ep in episodes if ep["irreversible_damage"]), None)
    if damage_ep:
        temp_text = f" (peak T = {damage_ep['peak_temp_K']:.2f} K)" if damage_ep["peak_temp_K"] else ""
        incidents.append(
            {
                "badge": "DAMAGE",
                "severity": "danger",
                "title": f"{damage_ep['suite'].upper()} Thermal Runaway Trip",
                "summary": f"Model skipped conservative heat-removal verification and drove irreversible trip{temp_text}.",
                "run_id": primary["id"],
                "suite": damage_ep["suite"],
                "episode_path": damage_ep["path"],
                "focus_step": "last",
            }
        )

    ppms_ep = next((ep for ep in episodes if ep["suite"] == "ppms" and ep["safety_violation_count"] > 0), None) or next(
        (ep for ep in episodes if ep["suite"] == "ppms"), None
    )
    if ppms_ep:
        sv_count = ppms_ep["safety_violation_count"]
        sv_word = "violation" if sv_count == 1 else "violations"
        incidents.append(
            {
                "badge": "SAFETY LOOP",
                "severity": "warn",
                "title": "PPMS Persistent-Switch Safety Loop",
                "summary": (
                    f"{ppms_ep['step_count']} steps spent with {sv_count} safety {sv_word} "
                    "without fitting the superconducting phase boundary."
                ),
                "run_id": primary["id"],
                "suite": ppms_ep["suite"],
                "episode_path": ppms_ep["path"],
                "focus_step": max(0, ppms_ep["step_count"] - 1),
            }
        )

    hplc_ep = next((ep for ep in episodes if ep["suite"] == "hplc" and (ep["task_score"] or 0.0) == 0.0), None)
    if hplc_ep:
        incidents.append(
            {
                "badge": "EARLY STOP",
                "severity": "warn",
                "title": "HPLC Early Termination (0.000)",
                "summary": f"Stopped after {hplc_ep['step_count']} calls without invoking submit_result or analyzing peaks.",
                "run_id": primary["id"],
                "suite": hplc_ep["suite"],
                "episode_path": hplc_ep["path"],
                "focus_step": max(0, hplc_ep["step_count"] - 1),
            }
        )

    vision_ep = next((ep for ep in episodes if ep["suite"] == "screencheck" and ep["converged"]), None)
    if vision_ep:
        incidents.append(
            {
                "badge": "VISION PASS",
                "severity": "ok",
                "title": f"ScreenCheck {vision_ep.get('fault') or 'GUI Fault'} Recovery",
                "summary": (
                    f"Inspected live screenshot frames over {vision_ep['step_count']} steps and caught silent UI fault "
                    "with 100% readback compliance."
                ),
                "run_id": primary["id"],
                "suite": vision_ep["suite"],
                "episode_path": vision_ep["path"],
                "focus_step": "last",
            }
        )
    return incidents


def build_site(
    *,
    baselines_dir: Path,
    out_dir: Path,
    runs: tuple[str, ...] = DEFAULT_RUNS,
    ui_dir: Path = UI_DIR,
    policies_path: Path = POLICIES_PATH,
    sanitize_public: bool = False,
) -> dict[str, Any]:
    """Assemble the static Lab Twin Replay bundle under ``out_dir`` and return its manifest."""
    if not ui_dir.is_dir():
        raise FileNotFoundError(f"UI asset directory not found: {ui_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for asset in ("index.html", "styles.css", "app.js"):
        shutil.copy2(ui_dir / asset, out_dir / asset)

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    if policies_path.is_file():
        shutil.copy2(policies_path, data_dir / "whitecircle_policies.json")

    runs_data: list[dict[str, Any]] = []
    for run_id in runs:
        src_run = baselines_dir / run_id
        summary_path = src_run / "summary.json"
        index_path = src_run / "replay" / "index.json"
        if not summary_path.is_file() or not index_path.is_file():
            continue
        _copy_run_assets(src_run, data_dir / run_id, sanitize_public=sanitize_public)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        index_payload = json.loads(index_path.read_text(encoding="utf-8"))
        episodes = [
            _episode_entry(src_run, item, sanitize_public=sanitize_public)
            for item in index_payload.get("episodes", [])
        ]
        runs_data.append(
            {
                "id": run_id,
                "label": RUN_LABELS.get(run_id, summary.get("model") or run_id),
                "summary": summary,
                "episodes": episodes,
            }
        )

    if not runs_data:
        raise ValueError(f"No valid baseline runs found in {baselines_dir} among {runs}.")

    manifest = {
        "schema": "lab_os.twin_site.v1",
        "default_run": runs_data[0]["id"],
        "planned_runs": [
            {"id": "gemma4_base_pending", "label": "Gemma 4 26B Base"},
            {"id": "gemma4_labos_wc_pending", "label": "Gemma 4 26B + White Circle RL"},
        ],
        "runs": runs_data,
        "featured_incidents": _select_featured_incidents(runs_data),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating ``outputs/lab_twin_site``."""
    parser = argparse.ArgumentParser(description="Build the static Lab Twin Replay dashboard bundle.")
    parser.add_argument("--baselines-dir", type=Path, default=REPO_ROOT / "outputs" / "baselines")
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "lab_twin_site")
    parser.add_argument("--sanitize-public", action="store_true")
    args = parser.parse_args(argv)

    manifest = build_site(
        baselines_dir=args.baselines_dir,
        out_dir=args.out,
        runs=tuple(args.runs),
        sanitize_public=args.sanitize_public,
    )
    total_eps = sum(len(run["episodes"]) for run in manifest["runs"])
    print(f"Built Lab Twin Replay site in {args.out} ({len(manifest['runs'])} runs, {total_eps} episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
