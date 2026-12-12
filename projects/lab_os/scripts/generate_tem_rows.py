"""Generate DataForge-format TEM TRAIN rows with a public scripted teacher."""

from __future__ import annotations

import argparse
import json
import platform
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from math import pi, sqrt, tan
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from lab_os.envs.tem import TEM_TRAIN_SEEDS
from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, LabTask, compact, split_seed

START, STOP = TEM_TRAIN_SEEDS.start, 6521400
SOURCE = "tem-scripted-train-v2"
ROWS_PER_FAMILY = 50
MIN_REWARD = 0.85
BASE_REVISION = "557f6dbc37b58b064e0543dadb03422c55022d68"
FAMILIES = ("hrtem_alignment", "saed_rings", "lattice_fft", "low_dose")


class TeachingError(RuntimeError):
    """A public action did not produce a usable observation."""


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _task(seed):
    if type(seed) is not int or not START <= seed < STOP:
        raise ValueError("Seed is outside the authorized TEM TRAIN block.")
    task = LabTask("tem", split_seed("train", seed), "standard", split="train")
    if task.briefing.get("training_eligible") is not True or task.briefing.get("task_family") not in FAMILIES:
        raise ValueError("Refusing an ineligible TEM episode.")
    return task


def _opening(task):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": TASK_PROMPTS["tem"] + "\n\nInstrument briefing: " + encode(compact(task.briefing))}]


def _declarations(task):
    return encode([{"type": "function", "function": spec.model_dump()} for spec in task.tools])


def _observation(call_id, name, reply):
    return {"role": "tool", "name": name, "tool_call_id": call_id, "content": encode(reply)}


def _ring_assignment(reference, pattern):
    radii = pattern["ring_radii_px"][:4]
    if len(radii) != 4:
        raise TeachingError("Fewer than four resolved rings.")
    measured = [pattern["camera_constant_mm_nm"] / (radius*pattern["detector_mm_per_px"]) for radius in radii]
    choices = []
    for name, cell in reference.items():
        shells = {}
        for h, k, l in product(range(4), repeat=3):
            n = h*h + k*k + l*l
            if not n or (cell["lattice"] == "BCC" and (h+k+l) % 2):
                continue
            if cell["lattice"] == "FCC" and not h % 2 == k % 2 == l % 2:
                continue
            shells.setdefault(n, "".join(str(i) for i in sorted((h, k, l), reverse=True)))
        first = sorted(shells)[:4]
        discrepancy = sum((d*sqrt(n)/cell["a_nm"]-1)**2 for d, n in zip(measured, first, strict=True))
        choices.append((discrepancy, name, [shells[n] for n in first]))
    _, phase, indices = min(choices)
    return {"phase_id": phase, "ring_indices": indices, "d_spacings_nm": measured}


def teach(briefing, call):
    """Operate using only the briefing and serialized public tool observations."""
    def invoke(name, **parameters):
        return call(name, parameters)

    family = briefing["task_family"]
    if briefing["training_eligible"] is not True or family not in FAMILIES:
        raise TeachingError("The TRAIN policy does not touch held-out TEM families.")
    initial = invoke("tem_probe_alignment")["measurement"]
    trims = briefing["telemetry"]["alignment"]
    invoke("tem_set_alignment", gun_tilt_mrad=trims["gun_tilt_mrad"] - initial["gun_tilt_error_mrad"],
           gun_shift_um=trims["gun_shift_um"] - initial["gun_shift_error_um"],
           condenser_shift_um=trims["condenser_shift_um"] - initial["condenser_shift_error_um"],
           height_um=trims["height_um"] - initial["wobble_um"]/(2*tan(initial["wobble_tilt_deg"]*pi/180)))
    invoke("tem_status")
    residual = invoke("tem_probe_alignment")["measurement"]
    status = invoke("tem_status")
    if status.get("warnings"):
        diagnoses = invoke("tem_service", mode="diagnose")["measurement"]["diagnoses"]
        for kind in diagnoses:
            repair = {"vacuum_drift": "recover_vacuum", "camera_drift": "calibrate_camera"}[kind]
            if not invoke("tem_service", mode=repair)["measurement"]["recovered"]:
                raise TeachingError(f"TEM service did not recover {kind}.")
            invoke("tem_status")
    scherzer = -1.2 * sqrt(briefing["Cs_mm"]*1e6*briefing["wavelength_nm"])
    objective = briefing["telemetry"]["optics"]["objective_nm"] + scherzer - residual["defocus_nm"]
    current = 2 if family == "low_dose" else 10
    invoke("tem_configure", current_pa=current, objective_nm=objective, aperture_mrad=15, camera_length_mm=640)
    invoke("tem_status")
    transfer = invoke("tem_ctf")["measurement"]
    zeros = transfer["zero_crossings_inv_nm"]
    if not zeros or not zeros[0] < transfer["aperture_cutoff_inv_nm"]:
        raise TeachingError("First CTF zero was clipped by the aperture.")
    evidence = []
    if family == "low_dose":
        # Program ~1 e/A², then verify the hardware preview against both constraints.
        seconds = 1.602176634e-19 * briefing["illuminated_area_A2"] / (current * 1e-12)
        preview = invoke("tem_plan_dose", exposure_s=seconds)
        if preview["measurement"]["predicted_snr"] < 4 or preview["measurement"]["limit_fraction"] > 0.55:
            raise TeachingError("No qualifying low-dose preview at the proposed setting.")
        evidence.append(preview["step"])
    else:
        seconds = 0.70
    invoke("tem_set_beam", blanked=False)
    invoke("tem_status")
    acquired = invoke("tem_acquire", mode="rings" if family == "saed_rings" else "bright_field", exposure_s=seconds)
    evidence.append(acquired["step"])
    invoke("tem_set_beam", blanked=True)
    invoke("tem_status")
    measured = acquired["measurement"]
    if family == "saed_rings":
        params = _ring_assignment(briefing["phase_reference"], measured)
    elif family == "lattice_fft":
        params = {"fringe_spacing_nm": 1 / measured["fft_peak_inv_nm"]}
    elif family == "low_dose":
        params = {"exposure_s": seconds, "cumulative_dose_e_per_A2": measured["cumulative_dose_e_per_A2"]}
    else:
        params = {"defocus_nm": transfer["defocus_nm"], "first_ctf_zero_inv_nm": zeros[0]}
    return invoke("submit_result", parameters=params, evidence_steps=evidence)


def rollout(seed):
    task = _task(seed)
    messages = _opening(task)
    calls = 0

    def record(name, arguments):
        nonlocal calls
        calls += 1
        if calls > 32 or task.done or name not in task.tool_names:
            raise TeachingError(f"Illegal, post-terminal or over-budget call: {name}.")
        call_id = f"call_{calls:03d}"
        args = encode(arguments)
        messages.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": name, "arguments": args}}]})
        reply = task.call(name, json.loads(args))
        if not reply["ok"] or reply.get("safety_violations"):
            raise TeachingError(f"{name}: {reply.get('error', reply.get('safety_violations'))}")
        if name != "submit_result":
            messages.append(_observation(call_id, name, reply))
        return reply

    final = teach(compact(task.briefing), record)
    row = {"images": None, "prompt": encode(messages), "source": SOURCE, "tools": _declarations(task)}
    return row, task.finish(), final


def native_replay(seed, row, terminal):
    task = _task(seed)
    messages = json.loads(row["prompt"])
    if (messages[:2] != _opening(task) or row["tools"] != _declarations(task)
            or row["images"] is not None or row["source"] != SOURCE):
        raise ValueError(f"TEM/{seed}: briefing or tool declarations changed.")
    for turn, position in enumerate(range(2, len(messages), 2), 1):
        assistant = messages[position]
        entry, = assistant["tool_calls"]
        name = entry["function"]["name"]
        call_id = f"call_{turn:03d}"
        if (assistant["role"] != "assistant" or task.done or entry["type"] != "function"
                or entry["id"] != call_id or name not in task.tool_names):
            raise ValueError(f"TEM/{seed}: invalid tool turn {turn}.")
        actual = task.call(name, json.loads(entry["function"]["arguments"]))
        if position == len(messages)-1:
            if name != "submit_result" or not actual["ok"] or actual.get("submission_error") or actual != terminal:
                raise ValueError(f"TEM/{seed}: invalid or changed terminal reply.")
        elif task.done or messages[position+1] != _observation(call_id, name, actual):
            raise ValueError(f"TEM/{seed}: changed observation {call_id}.")
    if not task.submitted:
        raise ValueError(f"TEM/{seed}: no submission.")
    return task.finish()


def generate(out):
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    project = Path(__file__).resolve().parents[1]
    source_files = ("src/lab_os/protocol.py", "src/lab_os/halo_env.py", "src/lab_os/envs/registry.py",
                    "src/lab_os/envs/tem.py", "src/lab_os/envs/tem_raster.py", "scripts/generate_tem_rows.py")
    attempts, scores = defaultdict(list), defaultdict(list)
    receipts, rejected = [], Counter()
    faults = Counter()
    digest = sha256()
    with TemporaryDirectory(prefix="tem-", dir=out.parent) as temp:
        stage = Path(temp) / "rows"
        stage.mkdir()
        target = stage / "tem.jsonl"
        with target.open("wb") as stream:
            for seed in range(START, STOP):
                family = FAMILIES[seed % len(FAMILIES)]
                if len(scores[family]) == ROWS_PER_FAMILY:
                    continue
                try:
                    row, metrics, final = rollout(seed)
                except TeachingError as exc:
                    attempts[family].append(0.0)
                    rejected[f"{family}: {exc}"] += 1
                    continue
                score = metrics["task_score"]
                attempts[family].append(score)
                if (not metrics["converged"] or metrics["safety_violation_count"] or score < MIN_REWARD
                        or final.get("submission_error")):
                    rejected[f"{family}: not clean, converged and above threshold"] += 1
                    continue
                line = (encode(row) + "\n").encode("utf-8")
                if native_replay(seed, json.loads(line), final) != metrics:
                    raise ValueError(f"TEM/{seed}: native replay metrics differ.")
                stream.write(line)
                digest.update(line)
                scores[family].append(score)
                for key in ("faults_injected", "faults_detected", "faults_recovered"):
                    faults[key] += metrics[key]
                receipts.append({"seed": seed, "task_family": family, "task_score": score,
                                 "budget_used": metrics["budget_used"], "sha256_including_lf": sha256(line).hexdigest()})
                if len(receipts) % 20 == 0:
                    print(f"TEM replayed {len(receipts)} clean rows", flush=True)
                if all(len(scores[f]) == ROWS_PER_FAMILY for f in FAMILIES):
                    break
        if any(len(scores[f]) != ROWS_PER_FAMILY for f in FAMILIES):
            counts = {f: len(scores[f]) for f in FAMILIES}
            raise TeachingError(f"Exhausted authorized seeds: {counts}; rejection counts: {dict(rejected)}")
        manifest = {
            "schema": "labos.dataforge.sft.v1", "domain": "tem", "difficulty": "standard", "split": "train",
            "disclosure": "All instruments, data and replays are simulated. No real hardware was used.",
            "training_eligible": True, "held_out_families": ["zone_axis"], "xrd_backend": None,
            "authorized_indices_half_open": [START, STOP], "minimum_reward": MIN_REWARD,
            "simulator_revision": BASE_REVISION,
            "source_sha256": {p: sha256((project/p).read_bytes()).hexdigest() for p in source_files},
            "runtime": {"python": platform.python_version(), "os": platform.system(), "arch": platform.machine(),
                        **{p: version(p) for p in ("numpy", "scipy", "pydantic", "pillow")}},
            "requested_count": ROWS_PER_FAMILY * len(FAMILIES), "count": len(receipts),
            "exact_replays": len(receipts), "attempted_count": sum(map(len, attempts.values())),
            "teacher_mean_native_reward": mean(value for xs in attempts.values() for value in xs),
            "admitted_mean_native_reward": mean(value for xs in scores.values() for value in xs),
            "admitted_min_native_reward": min(min(xs) for xs in scores.values()),
            "families": {f: {"admitted": len(scores[f]), "attempted": len(attempts[f]),
                             "teacher_mean_native_reward": mean(attempts[f]),
                             "admitted_mean_native_reward": mean(scores[f]), "admitted_min_native_reward": min(scores[f])}
                         for f in FAMILIES},
            "fault_totals_in_admitted_rows": faults, "rejected": rejected,
            "filename": target.name, "sha256": digest.hexdigest(), "bytes": target.stat().st_size, "receipts": receipts,
        }
        (stage / "tem.manifest.json").write_bytes((encode(manifest) + "\n").encode("utf-8"))
        stage.rename(out)
    print(encode({k: v for k, v in manifest.items() if k != "receipts"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    generate(parser.parse_args().out)
