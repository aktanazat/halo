"""Generate DataForge TEM rows with ScreenCheck-style PNG placeholders and exact native replays."""
from __future__ import annotations

import argparse
import json
import platform
from base64 import b64encode
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations, product
from math import asin, atan, hypot, pi, sin, sqrt, tan
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from generate_tem_rows import (
    BASE_REVISION,
    FAMILIES,
    MIN_REWARD,
    TeachingError,
    _declarations,
    _observation,
    encode,
    teach,
)
from generate_tem_rows import (
    STOP as NUMERIC_STOP,
)

from lab_os.envs.tem import TEM_TRAIN_SEEDS
from lab_os.envs.tem_hard import HARD_FAMILIES
from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, LabTask, compact, split_seed

START, HARD_START, STOP = NUMERIC_STOP, 6521500, TEM_TRAIN_SEEDS.stop
SOURCE = "tem-scripted-image-train-v3"
PNG_PREFIX = "data:image/png;base64,"
EXPECTED = (*FAMILIES, *HARD_FAMILIES)
SOURCE_FILES = ("src/lab_os/protocol.py", "src/lab_os/halo_env.py", "src/lab_os/envs/registry.py", "src/lab_os/envs/tem.py",
                "src/lab_os/envs/tem_hard.py", "src/lab_os/envs/tem_raster.py", "scripts/generate_tem_rows.py",
                "scripts/generate_tem_image_rows.py")


def make_task(seed):
    if type(seed) is not int or not START <= seed < STOP:
        raise ValueError("Seed is outside the authorized TEM image TRAIN slice.")
    domain = "tem" if seed < HARD_START else "tem_hard"
    task = LabTask(domain, split_seed("train", seed), split="train", tem_images=True)
    if task.briefing.get("training_eligible") is not True or task.briefing.get("task_family") not in EXPECTED:
        raise ValueError("Refusing an ineligible TEM episode.")
    return task


def opening(task):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": TASK_PROMPTS[task.domain]
            + "\n\nInstrument briefing: " + encode(compact(task.briefing))}]


def image_message(call_id, frames):
    return {"role": "user", "content": [{"type": "image"} for _ in frames] + [{"type": "text",
            "text": f"Grayscale detector observations for {call_id}, in order: " + ", ".join(label for label, _ in frames)}]}


def uri(png):
    return PNG_PREFIX + b64encode(png).decode("ascii")


def _predict_shells(cell, count):
    norms = set()
    for h, k, l in product(range(5), repeat=3):
        n = h*h + k*k + l*l
        if n and (cell["lattice"] == "SC" or (cell["lattice"] == "BCC" and (h+k+l) % 2 == 0)
                  or (cell["lattice"] == "FCC" and h % 2 == k % 2 == l % 2)):
            norms.add(n)
    return [cell["a_nm"] / sqrt(n) for n in sorted(norms)[:count]]


def _mixed_fit(briefing, packet):
    length, wave = packet["camera_length_mm"], briefing["wavelength_nm"]
    found = [x*packet["detector_mm_per_px"] for x in packet["ring_radii_px"]]
    shells = {phase: _predict_shells(cell, packet["shells_per_phase"]) for phase, cell in briefing["phase_reference"].items()}
    candidates = []
    strain = briefing["max_abs_isotropic_lattice_strain"]
    for pair in combinations(shells, 2):
        nominal = [d for phase in pair for d in shells[phase]]
        for offset in range(-40, 41):
            scale = 1 + strain*offset/40
            radii = sorted(length*tan(2*asin(wave/(2*d*scale))) for d in nominal)
            groups = []
            for radius in radii:
                if radius >= packet["detector_radius_limit_mm"]:
                    break
                if not groups or radius - groups[-1][-1] >= packet["merge_resolution_mm"]:
                    groups.append([])
                groups[-1].append(radius)
            if len(groups) == len(found):
                candidates.append((sum((mean(group)-radius)**2 for group, radius in zip(groups, found, strict=True)), pair))
    if not candidates:
        raise TeachingError("No mixed phase pair explains the resolved detector centroids.")
    pair = list(min(candidates)[1])
    return {"phase_ids": pair, "mixed_ring_spacings_nm": [wave / (2*sin(atan(r/length)/2)) for r in found]}


def _components(packet):
    f0, f45, f90, f135 = packet["thon_fit_defocus_nm"]
    return (f0-f90)/2, (f45-f135)/2


def teach_hard(briefing, call):
    def invoke(name, **params):
        return call(name, params)

    family = briefing["task_family"]
    initial = invoke("tem_probe_alignment")["measurement"]
    trims = briefing["telemetry"]["alignment"]
    invoke("tem_set_alignment", gun_tilt_mrad=trims["gun_tilt_mrad"] - initial["gun_tilt_error_mrad"],
           gun_shift_um=trims["gun_shift_um"] - initial["gun_shift_error_um"],
           condenser_shift_um=trims["condenser_shift_um"] - initial["condenser_shift_error_um"],
           height_um=trims["height_um"] - initial["wobble_um"] / (2*tan(initial["wobble_tilt_deg"]*pi/180)))
    invoke("tem_status")
    residual = invoke("tem_probe_alignment")["measurement"]
    status = invoke("tem_status")
    if status.get("warnings"):
        for kind in invoke("tem_service", mode="diagnose")["measurement"]["diagnoses"]:
            repair = {"vacuum_drift": "recover_vacuum", "camera_drift": "calibrate_camera"}[kind]
            if not invoke("tem_service", mode=repair)["measurement"]["recovered"]:
                raise TeachingError(f"Could not recover {kind}.")
            invoke("tem_status")
    objective = briefing["telemetry"]["optics"]["objective_nm"] - residual["defocus_nm"]
    objective -= 1.2 * sqrt(briefing["Cs_mm"]*1e6*briefing["wavelength_nm"])
    invoke("tem_configure", current_pa=2 if family == "dose_budget" else 10,
           objective_nm=objective, aperture_mrad=19, camera_length_mm=640)
    status = invoke("tem_status")["telemetry"]
    evidence = []
    seconds = 0.75
    if family == "astigmatic_thon":
        x, y = _components(invoke("tem_ctf")["measurement"])
        sx, sy = status["stigmator_nm"]
        invoke("tem_set_stigmator", stigmator_x_nm=sx-x, stigmator_y_nm=sy-y)
        invoke("tem_status")
        corrected = invoke("tem_ctf")
        evidence.append(corrected["step"])
    elif family == "thickness_limited_fft":
        survey = invoke("tem_survey_thickness")
        evidence.append(survey["step"])
        sites = survey["measurement"]["sites_t_over_lambda"]
        selected = min(sites, key=sites.get)
        invoke("tem_select_site", site=selected)
        if invoke("tem_status")["telemetry"]["site"] != selected:
            raise TeachingError("Lamella selection was not verified.")
    elif family == "dose_budget":
        predicted = invoke("tem_plan_dose", exposure_s=0.5)["measurement"]
        seconds = 0.5 * (1.02*briefing["target_detector_snr"] / predicted["predicted_snr"])**2
        plan = invoke("tem_plan_dose", exposure_s=seconds)
        if (plan["measurement"]["limit_fraction"] > briefing["target_dose_limit_fraction"]
                or plan["measurement"]["predicted_snr"] < briefing["target_detector_snr"]):
            raise TeachingError("Proposed exposure does not meet both dose and SNR targets.")
        evidence.append(plan["step"])
    invoke("tem_set_beam", blanked=False)
    invoke("tem_status")
    acquired = invoke("tem_acquire", mode="rings" if family == "mixed_saed" else "bright_field", exposure_s=seconds)
    evidence.append(acquired["step"])
    invoke("tem_set_beam", blanked=True)
    invoke("tem_status")
    measured = acquired["measurement"]
    if family == "mixed_saed":
        params = _mixed_fit(briefing, measured)
    elif family == "thickness_limited_fft":
        params = {"fringe_spacing_nm": 1 / measured["fft_peak_inv_nm"]}
    elif family == "astigmatic_thon":
        params = {"defocus_nm": corrected["measurement"]["defocus_nm"],
                  "residual_astigmatism_nm": hypot(*_components(corrected["measurement"]))}
    else:
        params = {"exposure_s": seconds, "cumulative_dose_e_per_A2": measured["cumulative_dose_e_per_A2"]}
    return invoke("submit_result", parameters=params, evidence_steps=evidence)


def rollout(seed):
    task = make_task(seed)
    messages, images, calls = opening(task), [], 0

    def record(name, arguments):
        nonlocal calls
        calls += 1
        if calls > 32 or task.done or name not in task.tool_names:
            raise TeachingError(f"Illegal, post-terminal or over-budget tool call: {name}.")
        call_id = f"call_{calls:03d}"
        args = encode(arguments)
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}]})
        reply = task.call(name, json.loads(args))
        if not reply["ok"] or reply.get("safety_violations"):
            raise TeachingError(f"{name}: {reply.get('error', reply.get('safety_violations'))}")
        if name != "submit_result":
            messages.append(_observation(call_id, name, reply))
            if frames := task.images:
                messages.append(image_message(call_id, frames))
                images.extend(uri(png) for _, png in frames)
        return reply

    policy = teach_hard if task.domain == "tem_hard" else teach
    terminal = policy(compact(task.briefing), record)
    row = {"images": images, "prompt": encode(messages), "source": SOURCE, "tools": _declarations(task)}
    return row, task.finish(), terminal


def native_replay(seed, row, terminal):
    task = make_task(seed)
    messages = json.loads(row["prompt"])
    if (set(row) != {"images", "prompt", "source", "tools"} or row["source"] != SOURCE
            or messages[:2] != opening(task) or row["tools"] != _declarations(task)
            or not isinstance(row["images"], list) or not row["images"]):
        raise ValueError(f"TEM/{seed}: opening, tool declarations or attachments changed.")
    position, turn, image_index = 2, 0, 0
    while position < len(messages):
        assistant = messages[position]
        entry, = assistant["tool_calls"]
        turn += 1
        call_id = f"call_{turn:03d}"
        name = entry["function"]["name"]
        if (assistant["role"] != "assistant" or task.done or entry["type"] != "function"
                or entry["id"] != call_id or name not in task.tool_names):
            raise ValueError(f"TEM/{seed}: invalid tool turn {turn}.")
        reply = task.call(name, json.loads(entry["function"]["arguments"]))
        position += 1
        if name == "submit_result":
            if position != len(messages) or not reply["ok"] or reply.get("submission_error") or reply != terminal:
                raise ValueError(f"TEM/{seed}: invalid or changed terminal reply.")
            break
        if task.done or position == len(messages) or messages[position] != _observation(call_id, name, reply):
            raise ValueError(f"TEM/{seed}: observation mismatch at {call_id}.")
        position += 1
        if frames := task.images:
            next_index = image_index + len(frames)
            if (position == len(messages) or messages[position] != image_message(call_id, frames)
                    or row["images"][image_index:next_index] != [uri(png) for _, png in frames]):
                raise ValueError(f"TEM/{seed}: image attachment mismatch at {call_id}.")
            position += 1
            image_index = next_index
    if not task.submitted or image_index != len(row["images"]):
        raise ValueError(f"TEM/{seed}: no terminal submission or leftover image attachments.")
    return task.finish()


def generate(out):
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    project = Path(__file__).resolve().parents[1]
    receipts, scores, faults = [], defaultdict(list), Counter()
    digest = sha256()
    with TemporaryDirectory(prefix="tem-images-", dir=out.parent) as temp:
        stage = Path(temp) / "rows"
        stage.mkdir()
        target = stage / "tem-images.jsonl"
        with target.open("wb") as stream:
            for seed in range(START, STOP):
                row, metrics, terminal = rollout(seed)
                score = metrics["task_score"]
                if (score < MIN_REWARD or not metrics["converged"] or metrics["safety_violation_count"]
                        or not row["images"] or terminal.get("submission_error")):
                    raise TeachingError(f"TEM/{seed} not admitted: native metrics={metrics}, reply={terminal}.")
                line = (encode(row) + "\n").encode("utf-8")
                if native_replay(seed, json.loads(line), terminal) != metrics:
                    raise ValueError(f"TEM/{seed}: native replay metrics differ.")
                briefing = json.loads(json.loads(row["prompt"])[1]["content"].split("Instrument briefing: ", 1)[1])
                family = briefing["task_family"]
                scores[family].append(score)
                stream.write(line)
                digest.update(line)
                for key in ("faults_injected", "faults_detected", "faults_recovered"):
                    faults[key] += metrics[key]
                receipts.append({"seed": seed, "domain": briefing["domain"], "task_family": family, "task_score": score,
                                 "images": len(row["images"]), "sha256_including_lf": sha256(line).hexdigest()})
                if len(receipts) % 20 == 0:
                    print(f"TEM image exact replays: {len(receipts)} / {STOP - START}", flush=True)
        if set(scores) != set(EXPECTED) or any(len(values) != 25 for values in scores.values()):
            raise TeachingError("Unexpected TEM image task allocation.")
        manifest = {
            "schema": "labos.dataforge.sft.v1", "domains": ["tem", "tem_hard"], "split": "train",
            "disclosure": "All instruments, data and replays are simulated. No real hardware was used.",
            "held_out_families": ["zone_axis"], "authorized_indices_half_open": [START, STOP],
            "simulator_revision": BASE_REVISION, "minimum_reward": MIN_REWARD,
            "source_sha256": {name: sha256((project/name).read_bytes()).hexdigest() for name in SOURCE_FILES},
            "runtime": {"python": platform.python_version(), "os": platform.system(), "arch": platform.machine(),
                        **{name: version(name) for name in ("numpy", "scipy", "pydantic", "pillow")}},
            "count": len(receipts), "exact_replays": len(receipts), "attempted_count": STOP - START,
            "image_count": sum(rec["images"] for rec in receipts), "rejected": {}, "fault_totals_in_admitted_rows": faults,
            "families": {name: {"count": len(values), "teacher_mean_native_reward": mean(values),
                                 "minimum_native_reward": min(values)} for name, values in sorted(scores.items())},
            "filename": target.name, "bytes": target.stat().st_size, "sha256": digest.hexdigest(), "receipts": receipts,
        }
        (stage/"tem-images.manifest.json").write_bytes((encode(manifest) + "\n").encode("utf-8"))
        stage.rename(out)
    print(encode({key: value for key, value in manifest.items() if key != "receipts"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
