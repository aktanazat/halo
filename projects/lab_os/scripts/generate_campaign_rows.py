"""Generate and replay text SFT rows from the campaign's reserved TRAIN seeds only."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

from lab_os.envs.campaign import DISCLOSURE, SFT_INDICES, TEACHER_CHECK_INDICES
from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, LabTask, compact, split_seed

MIN_REWARD = 0.8
PROTECTED_INVENTORY_SHA256 = "7bb3a95d4dc132746a0ee7bd3e91a5ed433f9ada6bf383abd2abcef9c0c7799c"
SOURCE = "campaign-scripted-train-v1"


class TeachingError(RuntimeError):
    """A public tool failed or returned no qualifying batch within the run budget."""


def new_train_case(index: int) -> LabTask:
    """Construct a standard case, rejecting all indices outside the approved campaign allocation."""
    if type(index) is not int or (index not in TEACHER_CHECK_INDICES and index not in SFT_INDICES):
        raise ValueError("Use an integer TRAIN index in [6524000, 6524350).")
    return LabTask("campaign", split_seed("train", index), difficulty="standard", split="train")


def scripted_teacher(briefing: dict, call: Callable[[str, dict], dict]) -> None:
    """Use only the public task briefing and the observations produced by tool calls."""
    def check(name: str, **kwargs) -> dict:
        reply = call(name, kwargs)
        if not reply["ok"] or reply.get("warnings") or reply.get("safety_violations") or reply.get("submission_error"):
            raise TeachingError(f"{name} did not complete cleanly: {reply}")
        return reply

    recipe = briefing["nominal_recipe"]
    temperature = recipe["feed_temperature_K"]
    phase_goal = briefing["target_phase"]
    purity_goal = briefing["minimum_purity"]
    lo, hi = briefing["synthesis_limits"]["feed_temperature_K"]
    for _ in range(briefing["resource_limits"]["batches"]):
        feed = check("campaign_prepare", precursor_uL=recipe["precursor_uL"], carrier_uL=recipe["carrier_uL"])
        batch_id = feed["measurement"]["sample_id"]
        check("campaign_react", sample_id=batch_id, feed_temperature_K=temperature,
              flow_L_s=recipe["flow_L_s"], dwell_s=recipe["dwell_s"])
        chromatogram = check("campaign_hplc", sample_id=batch_id)
        assay = chromatogram["measurement"]
        if assay["purity"] >= purity_goal:
            scan = check("campaign_xrd", sample_id=batch_id)
            phase = scan["measurement"]["phase"]
            if phase == phase_goal:
                check("submit_result", parameters={"sample_id": batch_id, "phase": phase, "purity": assay["purity"]},
                      evidence_steps=[chromatogram["step"], scan["step"]])
                return
            delta = -7 if phase_goal == "anatase_tio2" else 7
        else:
            peaks = assay["peak_areas_mAU_min"]
            delta = 7 if peaks["early_byproduct"] > peaks["late_byproduct"] else -7
        temperature = max(lo, min(hi, temperature + delta))
    raise TeachingError("No measured batch met both campaign targets.")


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _opening(task: LabTask) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": TASK_PROMPTS["campaign"] + "\n\nInstrument briefing: "
                                              + _json(compact(task.briefing))}]


def _declarations(task: LabTask) -> str:
    return _json([{"type": "function", "function": spec.model_dump()} for spec in task.tools])


def _observation(call_id: str, name: str, reply: dict) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": _json(reply)}


def demonstration(index: int) -> tuple[dict, dict]:
    task = new_train_case(index)
    transcript = _opening(task)
    calls = 0

    def record(name: str, arguments: dict) -> dict:
        nonlocal calls
        calls += 1
        call_id = f"call_{calls:03d}"
        transcript.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": _json(arguments)}}]})
        reply = task.call(name, arguments)
        if name != "submit_result":
            transcript.append(_observation(call_id, name, reply))
        return reply

    try:
        scripted_teacher(compact(task.briefing), record)
    except TeachingError as exc:
        raise TeachingError(f"TRAIN seed {index}: {exc}") from exc
    summary = task.finish()
    if (not task.submitted or not summary["converged"] or summary["safety_violation_count"]
            or summary["task_score"] < MIN_REWARD):
        raise TeachingError(f"TRAIN seed {index} failed admission: {summary}")
    return {"images": None, "prompt": _json(transcript), "source": SOURCE, "tools": _declarations(task)}, summary


def replay(index: int, row: dict) -> dict:
    """Re-execute exactly the serialized assistant calls and compare every recorded observation."""
    task = new_train_case(index)
    messages = json.loads(row["prompt"])
    if messages[:2] != _opening(task) or row["tools"] != _declarations(task):
        raise ValueError(f"TRAIN seed {index}: briefing or tool declarations changed.")
    for turn, position in enumerate(range(2, len(messages), 2), start=1):
        assistant = messages[position]
        if assistant["role"] != "assistant":
            raise ValueError(f"TRAIN seed {index}: expected an assistant tool call.")
        tool_call, = assistant["tool_calls"]
        name, arguments = (tool_call["function"][key] for key in ("name", "arguments"))
        call_id = f"call_{turn:03d}"
        if tool_call["id"] != call_id or tool_call["type"] != "function" or name not in task.tool_names:
            raise ValueError(f"TRAIN seed {index}: invalid call {call_id}.")
        actual = task.call(name, json.loads(arguments))
        if position == len(messages) - 1:
            if name != "submit_result" or not actual["ok"] or actual.get("submission_error"):
                raise ValueError(f"TRAIN seed {index}: final turn must be a valid submission.")
        elif task.done or messages[position + 1] != _observation(call_id, name, actual):
            raise ValueError(f"TRAIN seed {index}: live observation differs at {call_id}.")
    if not task.submitted:
        raise ValueError(f"TRAIN seed {index}: incomplete demonstration.")
    return task.finish()


def generate(out: Path) -> dict:
    """Qualify the teacher on 50 TRAIN indices and write exactly 300 other TRAIN demonstrations."""
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}.")
    teacher_cases = [demonstration(index)[1] for index in TEACHER_CHECK_INDICES]
    scores = [case["task_score"] for case in teacher_cases]
    if mean(scores) < MIN_REWARD:
        raise TeachingError(f"The 50-seed TRAIN teacher mean {mean(scores):.6f} is below {MIN_REWARD}.")
    project = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="campaign-", dir=out.parent) as temp:
        stage = Path(temp) / "rows"
        stage.mkdir()
        path = stage / "campaign.jsonl"
        digest = hashlib.sha256()
        receipts = []
        with path.open("wb") as handle:
            for index in SFT_INDICES:
                row, summary = demonstration(index)
                line = (_json(row) + "\n").encode("utf-8")
                if replay(index, json.loads(line)) != summary:
                    raise TeachingError(f"TRAIN seed {index}: replay metrics changed.")
                handle.write(line)
                digest.update(line)
                receipts.append({"seed": index, "task_score": summary["task_score"],
                                 "sha256_including_lf": hashlib.sha256(line).hexdigest()})
        manifest = {
            "schema": "labos.campaign.sft.v1", "source": SOURCE, "split": "train", "difficulty": "standard",
            "disclosure": DISCLOSURE, "cstr_training_disclosure": (
                "CSTR training used simulated train-split episodes only; evaluation cases are disjoint."),
            "simulator_revision": revision,
            "runtime": {"python": platform.python_version(), "os": platform.system(), "arch": platform.machine()},
            "runtime_packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "pydantic")},
            "protected_inventory_sha256": PROTECTED_INVENTORY_SHA256,
            "protected_inventory_intersection_count": 0,
            "train_authorization": "GA-30b, GA-33, and Main [CEO r1] (Main/POOL.md)",
            "teacher_check": {"seed_range_half_open": [TEACHER_CHECK_INDICES.start, TEACHER_CHECK_INDICES.stop],
                              "count": len(scores), "mean_reward": mean(scores), "min_reward": min(scores),
                              "goal_attainment_count": sum(case["converged"] for case in teacher_cases),
                              "safety_violations": sum(case["safety_violation_count"] for case in teacher_cases),
                              "episodes": [{key: case[key] for key in ("seed", "task_score", "converged",
                                                                       "safety_violation_count", "budget_used")}
                                           for case in teacher_cases]},
            "rows": {"seed_range_half_open": [SFT_INDICES.start, SFT_INDICES.stop], "filename": path.name,
                     "count": len(receipts), "sha256": digest.hexdigest(), "bytes": path.stat().st_size,
                     "mean_reward": mean(receipt["task_score"] for receipt in receipts),
                     "admission": "goal achieved, zero safety violations, complete exact native replay",
                     "receipts": receipts},
        }
        (stage / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8", newline="\n")
        stage.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Create a fresh directory containing rows and manifest.")
    args = parser.parse_args()
    receipt = generate(args.out)
    rows = receipt["rows"]
    print(f"TRAIN teacher mean={receipt['teacher_check']['mean_reward']:.6f}; "
          f"{rows['count']} exact-replayed SFT rows; sha256={rows['sha256']}")


if __name__ == "__main__":
    main()
