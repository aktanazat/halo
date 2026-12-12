"""Generate Lab OS SEM/EDS SFT rows and independently replay every admitted trace."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from collections import Counter
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import TemporaryDirectory

from lab_os.envs.sem import SEM_TRAIN_INDICES, TASK_FAMILIES, sem_task_family
from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, LabTask, compact, split_seed

TRAIN_FAMILIES = TASK_FAMILIES[:-1]
MIN_SCORE = .8
SOURCE = "sem-scripted-train-v1"
BASE = "557f6dbc37b58b064e0543dadb03422c55022d68"


class PolicyError(RuntimeError):
    """Observed feedback did not support a clean report."""


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def scripted_sem(briefing, call):
    """Operate solely from the public briefing and observations."""
    family = briefing["task_family"]
    if not briefing["training_eligible"] or family not in TRAIN_FAMILIES:
        raise ValueError("This teacher does not run the evaluation-only family.")

    def checked(name, **args):
        reply = call(name, args)
        if not reply.get("ok") or reply.get("submission_error") or reply.get("safety_violations"):
            raise PolicyError(f"{name}: {reply}")
        return reply

    mode = "low" if family == "insulator" else "high"
    checked("sem_set_chamber", closed=True)
    checked("sem_set_vacuum", mode=mode)
    checked("sem_wait", seconds=22)
    chemistry = family in ("eds_point", "workflow")
    if chemistry:
        checked("sem_configure", kv=7, current_na=.20, dwell_us=8, frames=3, fov_um=96, detector="bse")
    elif family == "particle_size":
        checked("sem_configure", kv=4, current_na=.18, dwell_us=6, frames=5, fov_um=24, detector="bse")
    else:
        checked("sem_configure", kv=1.8 if family == "insulator" else 5, current_na=.11,
                dwell_us=5, frames=5, fov_um=20, detector="se")
    status = checked("sem_status")
    if status.get("warnings"):
        diagnoses = checked("sem_service", mode="diagnose")["measurement"]["diagnoses"]
        for diagnosis in diagnoses:
            checked("sem_service", mode={"vacuum_fault": "repair_vacuum", "detector_fault": "calibrate_detector"}[diagnosis])
            if diagnosis == "vacuum_fault":
                checked("sem_set_vacuum", mode=mode)
                checked("sem_wait", seconds=22)
        status = checked("sem_status")
    if not status["telemetry"]["vacuum_ready"] or status.get("warnings"):
        raise PolicyError("The verified chamber is not ready after service.")
    checked("sem_set_beam", enabled=True)
    checked("sem_status")
    steps = []
    target = None
    if chemistry:
        survey = checked("sem_acquire_image")
        target = survey["measurement"]["feature_xy_um"]
        if target is None:
            raise PolicyError("The wide BSE survey did not resolve an isolated feature.")
        steps.append(survey["step"])
        checked("sem_move_stage", **target)
        if family == "workflow":
            checked("sem_configure", kv=5, current_na=.12, dwell_us=5, frames=5, fov_um=23, detector="se")
            checked("sem_status")
    if family != "eds_point":
        sweep = checked("sem_focus_series")["measurement"]
        q, d = sweep["optical_rms_um"], sweep["delta"]
        # Squared RMS rises quadratically along one dial with other dials fixed.
        # A baseline and one offset give the vertex for the calibrated curvature.
        corrections = {}
        for key in ("focus", "stig_x", "stig_y"):
            scale = sweep[f"{'focus' if key == 'focus' else 'stig'}_scale_um_per_dial"]
            corrections[key] = round((d*d - (q[key]**2 - q["baseline"]**2) / scale**2) / (2*d), 4)
        if family == "particle_size":
            corrections["fov_um"] = 38
        checked("sem_configure", **corrections)
        checked("sem_status")
        image = checked("sem_acquire_image")
        measured = image["measurement"]
        steps.append(image["step"])
        if family == "particle_size":
            sizes = measured["particle_diameters_um"]
            if isinstance(sizes, dict):
                sizes = [sizes["start"] + i*sizes["step"] for i in range(sizes["count"])]
            if not sizes:
                raise PolicyError("No particles were resolved in the measured field.")
            report = {"count": len(sizes), "mean_um": round(fmean(sizes), 5), "std_um": round(pstdev(sizes), 5)}
        else:
            position = measured["feature_xy_um"]
            if position is None:
                raise PolicyError("No localized feature in the detailed image.")
            report = position
    if chemistry:
        # Resolve the possible Pb L alpha line above 2× its edge while using
        # Mo L and not requiring the inaccessible 2× Mo K edge.
        checked("sem_configure", kv=26.5, current_na=.22)
        checked("sem_status")
        spectrum = checked("sem_eds_point", **target, seconds=8)
        if spectrum["measurement"]["dead_time_fraction"] > .32 or spectrum.get("warnings"):
            raise PolicyError("The point spectrum did not meet the dead-time or charge limits.")
        analysis = checked("sem_eds_analyze", acquisition_step=spectrum["step"])["measurement"]
        composition = analysis["composition"]
        if not composition or any(row["element"] not in analysis["adequate_overvoltage"] for row in composition):
            raise PolicyError("The measured composition contains unsupported line identifications.")
        report = {**(target if family == "eds_point" else report), "composition": composition}
        steps.append(spectrum["step"])
    return checked("submit_result", parameters=report, evidence_steps=steps)


def _train_task(index):
    if index not in SEM_TRAIN_INDICES or sem_task_family(index) not in TRAIN_FAMILIES:
        raise ValueError("Only eligible SEM families from the reserved TRAIN block can be used.")
    return LabTask("sem", split_seed("train", index), "standard", split="train")


def _opening(task):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": TASK_PROMPTS["sem"] + "\n\nInstrument briefing: " + _json(compact(task.briefing))}]


def _declarations(task):
    return [{"type": "function", "function": spec.model_dump()} for spec in task.tools]


def _tool_turn(name, call_id, reply):
    return {"role": "tool", "name": name, "tool_call_id": call_id, "content": _json(reply)}


def rollout(index):
    task = _train_task(index)
    transcript = _opening(task)
    calls = 0

    def call(name, args):
        nonlocal calls
        calls += 1
        call_id = f"call_{calls:03d}"
        transcript.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": _json(args)}}]})
        reply = task.call(name, args)
        if name != "submit_result":
            transcript.append(_tool_turn(name, call_id, reply))
        return reply

    try:
        terminal = scripted_sem(compact(task.briefing), call)
    except PolicyError:
        return None, task.finish(), None
    summary = task.finish()
    if (not task.submitted or calls > 32 or not summary["converged"]
            or summary["safety_violation_count"] or summary["task_score"] < MIN_SCORE):
        return None, summary, terminal
    return {"images": None, "prompt": _json(transcript), "source": SOURCE,
            "tools": _json(_declarations(task))}, summary, terminal


def native_replay(index, row):
    task = _train_task(index)
    messages = json.loads(row["prompt"])
    if (row.keys() != {"images", "prompt", "source", "tools"} or row["images"] is not None or row["source"] != SOURCE
            or len(messages) < 5 or len(messages) % 2 != 1
            or messages[:2] != _opening(task) or json.loads(row["tools"]) != _declarations(task)):
        raise ValueError("Invalid serialized row, briefing, or tool declarations.")
    for i in range(2, len(messages), 2):
        message = messages[i]
        if message["role"] != "assistant":
            raise ValueError("Expected an assistant call.")
        call, = message["tool_calls"]
        name = call["function"]["name"]
        if call["id"] != f"call_{i // 2:03d}" or call["type"] != "function" or name not in task.tool_names:
            raise ValueError("Unknown tool or malformed call ID.")
        reply = task.call(name, json.loads(call["function"]["arguments"]))
        if not reply.get("ok") or reply.get("safety_violations") or reply.get("submission_error"):
            raise ValueError(f"Unclean replay at TRAIN index {index}, call {call['id']}.")
        if i == len(messages) - 1:
            if name != "submit_result" or not task.submitted:
                raise ValueError("The last target must be submit_result.")
            return task.finish(), reply
        if name == "submit_result" or messages[i+1] != _tool_turn(name, call["id"], reply):
            raise ValueError(f"Replay observation mismatch at TRAIN index {index}, call {call['id']}.")
    raise ValueError("Missing final submission.")


def _runtime_pin():
    project = Path(__file__).resolve().parents[1]
    paths = ("src/lab_os/protocol.py", "src/lab_os/halo_env.py", "src/lab_os/envs/registry.py", "src/lab_os/envs/sem.py",
             "src/lab_os/envs/sem_imaging.py", "src/lab_os/envs/sem_eds.py", "scripts/generate_sem_rows.py")
    return {"base_commit": BASE, "source_sha256": {path: hashlib.sha256((project / path).read_bytes()).hexdigest() for path in paths},
            "python": platform.python_version(),
            "packages": {package: importlib.metadata.version(package) for package in ("numpy", "scipy", "pydantic")}}


def generate(out, per_family):
    if not 1 <= per_family <= len(SEM_TRAIN_INDICES) // len(TASK_FAMILIES):
        raise ValueError("Requested admitted count exceeds the reserved per-family TRAIN capacity.")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "labos.sem.train_rows.v1", "format": "B100 text SFT transcript", "split": "train",
                "difficulty": "standard", "minimum_native_score": MIN_SCORE, "held_out_family": TASK_FAMILIES[-1],
                "certified_train_interval_half_open": [SEM_TRAIN_INDICES.start, SEM_TRAIN_INDICES.stop],
                "seed_reservation": "GA-30b; labos-Main/POOL.md, SEMEnv [CEO r1/r2]",
                "notice": "All instruments, data and replays are simulated. No real hardware was used.",
                "runtime_pin": _runtime_pin(), "native_replay": "fresh task, exact serialized observations, terminal reply and metrics"}
    with TemporaryDirectory(prefix="sem-", dir=out.parent) as temporary:
        stage = Path(temporary) / "rows"
        stage.mkdir()
        digest, admitted, rejected, counts = hashlib.sha256(), [], [], Counter()
        path = stage / "sem.jsonl"
        with path.open("wb") as handle:
            for index in SEM_TRAIN_INDICES:
                family = sem_task_family(index)
                if family not in TRAIN_FAMILIES or counts[family] >= per_family:
                    continue
                row, summary, terminal = rollout(index)
                if row is None:
                    rejected.append({"index": index, "family": family, "task_score": summary["task_score"],
                                     "converged": summary["converged"], "safety_violations": summary["safety_violation_count"]})
                    continue
                if native_replay(index, row) != (summary, terminal):
                    raise ValueError(f"Independent replay terminal or metrics mismatch at TRAIN index {index}.")
                line = (_json(row) + "\n").encode("utf-8")
                handle.write(line)
                digest.update(line)
                admitted.append({"index": index, "seed": summary["seed"], "family": family, "task_score": summary["task_score"],
                                 "row_sha256_including_lf": hashlib.sha256(line).hexdigest(),
                                 "terminal_sha256": hashlib.sha256(_json(terminal).encode("utf-8")).hexdigest(),
                                 "metrics_sha256": hashlib.sha256(_json(summary).encode("utf-8")).hexdigest()})
                counts[family] += 1
                if len(admitted) % 25 == 0:
                    print(f"Heartbeat: {len(admitted)} clean replay-verified rows at TRAIN index {index}", flush=True)
                if len(admitted) == per_family * len(TRAIN_FAMILIES):
                    break
        if len(admitted) != per_family * len(TRAIN_FAMILIES):
            raise RuntimeError(f"Insufficient clean rows, requested {per_family} per family, admitted {dict(counts)}.")
        families = {}
        for family in TRAIN_FAMILIES:
            scores = [record["task_score"] for record in admitted if record["family"] == family]
            families[family] = {"row_count": len(scores), "mean_task_score": fmean(scores), "min_task_score": min(scores)}
        manifest["suites"] = {"sem": {"path": path.name, "row_count": len(admitted), "sha256": digest.hexdigest(),
                                     "bytes": path.stat().st_size, "min_task_score": min(r["task_score"] for r in admitted),
                                     "families": families, "admitted": admitted, "rejected": rejected}}
        (stage / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8", newline="\n")
        stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-family", type=int, default=60)
    args = parser.parse_args()
    result = generate(args.out, args.per_family)["suites"]["sem"]
    print(_json({key: result[key] for key in ("path", "sha256", "bytes", "row_count", "families")}))


if __name__ == "__main__":
    main()
