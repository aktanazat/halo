"""Make B100-format text SFT trajectories for the opt-in diagnostic suites."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, LabTask, compact, split_seed

# The enclosing block [6501000, 6525000) cleared the pinned protected inventory in GA-30b.
# The smaller roster windows leave [6501000, 6501050) for the standard-policy check.
TRAIN_BLOCK = range(6501000, 6525000)
ROSTER = {"xrd": range(6501100, 6502100), "liquid_handler": range(6502100, 6503100)}
PROTECTED_INVENTORY_SHA256 = "7bb3a95d4dc132746a0ee7bd3e91a5ed433f9ada6bf383abd2abcef9c0c7799c"
MIN_SCORE = 0.8


class PolicyError(RuntimeError):
    """The scripted policy could not finish without unexpected instrument feedback."""


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _checked(call, name, **args):
    reply = call(name, args)
    if not reply.get("ok") or reply.get("submission_error") or reply.get("safety_violations"):
        raise PolicyError(f"{name} failed: {reply}")
    return reply


def _analysis_input(measured):
    counts = measured["counts"]
    if isinstance(counts, dict):  # compact() can encode an arithmetic progression as an axis
        counts = [counts["start"] + counts["step"] * i for i in range(counts["count"])]
    # Retain alternating paired bins to keep the analysis call short; the scan itself is unchanged.
    stride = 2 if measured["step_deg"] <= 0.125 else 1
    return {"two_theta": [round(measured["start_deg"] + i * measured["step_deg"], 5)
                          for i in range(0, len(counts), stride)], "intensity": counts[::stride]}


def scripted_xrd(briefing, call):
    _checked(call, "xrd_set_door", closed=True)
    _checked(call, "xrd_set_tube", enabled=True)
    _checked(call, "xrd_wait", seconds=160)
    _checked(call, "xrd_configure_scan", **briefing["recommended_scan"])
    status = _checked(call, "xrd_status")
    if status.get("warnings"):
        diagnoses = _checked(call, "xrd_service", mode="diagnose")["measurement"]["diagnoses"]
        for diagnosis in diagnoses:
            _checked(call, "xrd_service", mode={"latch_fault": "repair_latch",
                                               "gain_fault": "calibrate_gain"}[diagnosis])
            if diagnosis == "latch_fault":
                _checked(call, "xrd_set_door", closed=True)
        status = _checked(call, "xrd_status")
    if not status["telemetry"]["tube_ready"] or status.get("warnings"):
        raise PolicyError("Diffractometer is not ready after warm-up and service.")
    _checked(call, "xrd_set_shutter", opened=True)
    _checked(call, "xrd_status")
    scan = _checked(call, "xrd_acquire_scan")
    _checked(call, "xrd_set_shutter", opened=False)
    match = _checked(call, "identify_phases", **_analysis_input(scan["measurement"]))["measurement"]
    phases = sorted(match["phases"][:briefing["phase_count"]])
    if len(phases) != briefing["phase_count"]:
        raise PolicyError("Phase analysis did not identify enough distinct phases.")
    return _checked(call, "submit_result", evidence_steps=[scan["step"]],
                    parameters={"phases": phases})


def scripted_liquid_handler(briefing, call):
    _checked(call, "lh_read_deck")
    sources = {reagent: slot for slot, reagent in briefing["source_reagents_by_well"].items()}

    def drop_tip():
        reply = _checked(call, "lh_drop_tip")
        if reply.get("warnings"):
            diagnoses = _checked(call, "lh_service", mode="diagnose")["measurement"]["diagnoses"]
            for diagnosis in diagnoses:
                _checked(call, "lh_service", mode={"tip_sensor": "calibrate_tip_sensor",
                                                   "deck_alignment": "home_deck"}[diagnosis])
            _checked(call, "lh_read_deck")

    for dest, recipe in sorted(briefing["recipe_uL_by_well"].items()):
        for reagent in sorted(recipe, key=lambda name: (name == "buffer", name)):
            amount = recipe[reagent]
            _checked(call, "lh_pick_up_tip", pipette="p20" if amount <= 20 else "p300")
            _checked(call, "lh_aspirate", well=sources[reagent], volume_uL=amount)
            _checked(call, "lh_dispense", well=dest, volume_uL=amount)
            if reagent == "buffer":
                _checked(call, "lh_mix", well=dest, volume_uL=round(0.7 * sum(recipe.values())), cycles=4)
            drop_tip()
    inspection = _checked(call, "lh_inspect_output")
    rows = [{key: row[key] for key in ("well", "volume_uL", "dye_fraction")}
            for row in inspection["measurement"]["wells"]]
    return _checked(call, "submit_result", evidence_steps=[inspection["step"]], parameters={"wells": rows})


POLICIES = {"xrd": scripted_xrd, "liquid_handler": scripted_liquid_handler}


def _new_task(suite, index):
    if suite not in POLICIES or index not in TRAIN_BLOCK:
        raise ValueError("Only diagnostic TRAIN indices within the cleared interval can be sampled.")
    return LabTask(suite, split_seed("train", index), "standard", split="train")


def _declarations(task):
    return [{"type": "function", "function": tool.model_dump()} for tool in task.tools]


def _opening(suite, briefing):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": TASK_PROMPTS[suite] + "\n\nInstrument briefing: " + _json(briefing)}]


def rollout(suite, index):
    task = _new_task(suite, index)
    briefing = compact(task.briefing)
    transcript = _opening(suite, briefing)
    calls = 0

    def call(name, args):
        nonlocal calls
        calls += 1
        call_id = f"call_{calls:03d}"
        transcript.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": _json(args)}}]})
        result = task.call(name, args)
        # The trainer target is the final assistant call, not its tool reply.
        if name != "submit_result":
            transcript.append({"role": "tool", "name": name, "tool_call_id": call_id, "content": _json(result)})
        return result

    try:
        POLICIES[suite](briefing, call)
    except PolicyError:
        return None, task.finish()
    summary = task.finish()
    if not task.submitted or calls > 32 or summary["task_score"] < MIN_SCORE or summary["safety_violation_count"]:
        return None, summary
    row = {"images": None, "prompt": _json(transcript),
           "source": f"labexpand-scripted-{suite}-train-v1", "tools": _json(_declarations(task))}
    return row, summary


def native_replay(suite, index, row):
    """Replay serialized calls and compare their observations on a fresh simulator."""
    task = _new_task(suite, index)
    messages = json.loads(row["prompt"])
    if (messages[:2] != _opening(suite, compact(task.briefing))
            or json.loads(row["tools"]) != _declarations(task)):
        raise ValueError("Serialized briefing or tool declarations differ from the replay simulator.")
    seen = set()
    for i in range(2, len(messages), 2):
        message = messages[i]
        if message["role"] != "assistant":
            raise ValueError("Malformed assistant turn in training trajectory.")
        call, = message["tool_calls"]
        call_id = call["id"]
        name = call["function"]["name"]
        if call_id in seen or call["type"] != "function" or name not in task.tool_names:
            raise ValueError("Duplicate ID or invalid tool declaration in replay.")
        seen.add(call_id)
        result = task.call(name, json.loads(call["function"]["arguments"]))
        if i == len(messages) - 1:
            if name != "submit_result" or result.get("submission_error"):
                raise ValueError("The final assistant target must be a valid submission.")
        elif messages[i + 1] != {"role": "tool", "name": name, "tool_call_id": call_id, "content": _json(result)}:
            raise ValueError(f"Replay observation differs for {suite} TRAIN index {index}, {call_id}.")
    if not task.submitted:
        raise ValueError("Training trace did not submit a result.")
    return task.finish()


def _simulator_pin():
    project = Path(__file__).resolve().parents[1]
    paths = ("src/lab_os/protocol.py", "src/lab_os/halo_env.py", "src/lab_os/envs/registry.py",
             "src/lab_os/envs/xrd.py", "src/lab_os/envs/xrd_analysis.py", "src/lab_os/envs/liquid_handler.py",
             "scripts/generate_labexpand_rows.py")
    return {"source_sha256": {path: hashlib.sha256((project / path).read_bytes()).hexdigest() for path in paths},
            "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "pydantic")}}


def generate(out, count):
    if not 1 <= count <= min(map(len, ROSTER.values())):
        raise ValueError("Requested count is outside the TRAIN roster capacity.")
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"schema": "labos.labexpand.train_rows.v1", "format": "B100 text SFT transcript",
                "split": "train", "difficulty": "standard", "minimum_native_score": MIN_SCORE,
                "protected_inventory_sha256": PROTECTED_INVENTORY_SHA256,
                "protected_intersection_receipt": "GOLDEN-AMENDMENTS GA-30b; RFTEngine SEED-PROOF.md",
                "certified_train_interval_half_open": [TRAIN_BLOCK.start, TRAIN_BLOCK.stop],
                "runtime_pin": _simulator_pin(), "native_replay": "fresh task, exact serialized observations and metrics",
                "suites": {}}
    with TemporaryDirectory(prefix="labexpand-", dir=out.parent) as temporary:
        stage = Path(temporary) / "rows"
        stage.mkdir()
        for suite, indices in ROSTER.items():
            filename = f"{suite}.jsonl"
            digest = hashlib.sha256()
            admitted = []
            rejected = []
            with (stage / filename).open("wb") as handle:
                for index in indices:
                    row, summary = rollout(suite, index)
                    if row is None:
                        rejected.append({"index": index, "task_score": summary["task_score"],
                                         "safety_violations": summary["safety_violation_count"]})
                        continue
                    if native_replay(suite, index, row) != summary:
                        raise ValueError(f"Independent replay metric mismatch for {suite} TRAIN index {index}.")
                    line = (_json(row) + "\n").encode("utf-8")
                    handle.write(line)
                    digest.update(line)
                    admitted.append({"index": index, "seed": summary["seed"], "task_score": summary["task_score"],
                                     "row_sha256_including_lf": hashlib.sha256(line).hexdigest()})
                    if len(admitted) == count:
                        break
            if len(admitted) != count:
                raise RuntimeError(f"{suite}: {len(admitted)} of {count} trajectories cleared admission.")
            manifest["suites"][suite] = {"path": filename, "row_count": count, "sha256": digest.hexdigest(),
                                          "bytes": (stage / filename).stat().st_size,
                                          "min_task_score": min(item["task_score"] for item in admitted),
                                          "admitted": admitted, "rejected": rejected}
        (stage / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8", newline="\n")
        stage.rename(out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=300, help="Number of admitted trajectories per suite.")
    args = parser.parse_args()
    manifest = generate(args.out, args.count)
    for suite, info in manifest["suites"].items():
        print(f"{suite}: {info['row_count']} rows, {len(info['rejected'])} rejected, "
              f"minimum native score {info['min_task_score']:.6f}, {info['bytes']} bytes, sha256 {info['sha256']}")


if __name__ == "__main__":
    main()
