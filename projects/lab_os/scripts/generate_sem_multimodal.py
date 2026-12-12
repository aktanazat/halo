"""Generate and replay deterministic SEM trajectories with ordered tool-image observations."""

import argparse
import base64
import hashlib
import json
import platform
import zlib
from functools import partial
from itertools import permutations
from math import hypot
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from lab_os.envs.sem import SEM_IMAGE_INDICES, sem_task_family
from lab_os.envs.sem_hard import HARD_FAMILIES, SEM_HARD_INDICES, estimate_film, hard_task_family
from lab_os.halo_env import LabTask, compact, split_seed

from .generate_sem_rows import (
    MIN_SCORE,
    TRAIN_FAMILIES,
    PolicyError,
    _declarations,
    _json,
    _opening,
    _runtime_pin,
    _tool_turn,
    scripted_sem,
)

SOURCE = "sem-scripted-multimodal-v2"
_URI = "data:image/png;base64,"
_MIX = (("multimodal", SEM_IMAGE_INDICES, TRAIN_FAMILIES, sem_task_family, 48),
        ("hard", SEM_HARD_INDICES, HARD_FAMILIES[:-1], hard_task_family, 20))
_EXAMPLES = {"sharp_image": ("sem_acquire_image", "sharp-se.png"),
             "particle_size": ("sem_acquire_image", "particles-bse.png"),
             "polymer": ("sem_acquire_image", "polymer-se.png")}


def _checked(call, name, **args):
    reply = call(name, args)
    if not reply.get("ok") or reply.get("submission_error") or reply.get("safety_violations"):
        raise PolicyError(f"{name}: {reply}")
    return reply


def _prepare(c, mode):
    c("sem_set_chamber", closed=True)
    c("sem_set_vacuum", mode=mode)
    c("sem_wait", seconds=22)
    c("sem_status")
    # The blanked preflight read crosses the standard scheduled warning onset.
    status = c("sem_status")
    if status.get("warnings"):
        for fault in c("sem_service", mode="diagnose")["measurement"]["diagnoses"]:
            c("sem_service", mode={"vacuum_fault": "repair_vacuum", "detector_fault": "calibrate_detector"}[fault])
            if fault == "vacuum_fault":
                c("sem_set_vacuum", mode=mode)
                c("sem_wait", seconds=22)
        status = c("sem_status")
    if not status["telemetry"]["vacuum_ready"] or status.get("warnings"):
        raise PolicyError("Chamber is not ready after its observed preflight.")


def _beam(c, enabled=True):
    c("sem_set_beam", enabled=enabled)
    c("sem_status")


def _settings(c, **values):
    c("sem_configure", **values)
    c("sem_status")


def _focus(c):
    m = c("sem_focus_series")["measurement"]
    d, q = m["delta"], m["optical_rms_um"]
    _settings(c, **{key: round((d*d - (q[key]**2 - q["baseline"]**2) / m[f"{kind}_scale_um_per_dial"]**2) / (2*d), 4)
                    for key, kind in (("focus", "focus"), ("stig_x", "stig"), ("stig_y", "stig"))})


def _position(image):
    position = image["measurement"]["feature_xy_um"]
    if position is None:
        raise PolicyError("The measured image did not resolve a feature.")
    return position


def _spectrum(c, kv, current, seconds):
    _settings(c, kv=kv, current_na=current)
    point = c("sem_eds_point", x_um=0, y_um=0, seconds=seconds)
    if point.get("warnings") or point["measurement"]["dead_time_fraction"] > .32:
        raise PolicyError("Point EDS did not meet the observed dead-time or charge limit.")
    return point["step"], c("sem_eds_analyze", acquisition_step=point["step"])["measurement"]


def scripted_hard(briefing, call):
    family = briefing["task_family"]
    if family not in HARD_FAMILIES[:-1] or not briefing["training_eligible"]:
        raise ValueError("Hard teacher only operates on the eight training families.")
    c = partial(_checked, call)
    _prepare(c, "low" if family == "polymer" else "high")
    if family == "stage_campaign":
        sites = briefing["stage_sites"]

        def xy(site):
            return site["x_um"], site["y_um"]

        route = min(permutations(sites), key=lambda path: hypot(*xy(path[0])) + sum(
            hypot(a["x_um"]-b["x_um"], a["y_um"]-b["y_um"]) for a, b in zip(path, path[1:])))
        positions, evidence = [], []
        for i, site in enumerate(route):
            c("sem_move_stage", x_um=site["x_um"], y_um=site["y_um"])
            _settings(c, fov_um=19, kv=4.5, current_na=.17, dwell_us=6, frames=3, detector=site["detector"])
            _beam(c)
            if i == 0:
                _focus(c)
            image = c("sem_acquire_image")
            positions.append({"site": site["site"], **_position(image)})
            evidence.append(image["step"])
            _beam(c, False)
        report = {"sites": positions}
    elif family == "polymer":
        _settings(c, fov_um=16, kv=1.85, current_na=.09, dwell_us=4, frames=5, detector="se")
        _beam(c)
        _focus(c)
        _settings(c, dwell_us=6, frames=6)
        image = c("sem_acquire_image")
        report, evidence = _position(image), [image["step"]]
    elif family == "drift":
        _settings(c, fov_um=19, kv=5, current_na=.16, dwell_us=6, frames=3, detector="se")
        _beam(c)
        _focus(c)
        first = c("sem_acquire_image")
        c("sem_wait", seconds=8)
        c("sem_status")
        second = c("sem_acquire_image")
        references = [first["step"], second["step"]]
        report = c("sem_register_drift", first_step=references[0], second_step=references[1])["measurement"]
        _settings(c, dwell_us=68, frames=10)
        corrected = c("sem_acquire_image")
        evidence = [*references, corrected["step"]]
    else:
        _beam(c)
        if "diagnostic_kv_window" in briefing:
            lo = sum(briefing["diagnostic_kv_window"]) / 2
            hi = briefing["confirming_kv_min"]
            first, _ = _spectrum(c, lo, .12, 4.)
            last, fit = _spectrum(c, hi, .13, 6.) if family == "overlap_ti_v" else _spectrum(c, hi, .22, 8.)
            if not fit["composition"] or any(row["element"] not in fit["adequate_overvoltage"] for row in fit["composition"]):
                raise PolicyError("The confirming spectrum did not support the reported elements.")
            report, evidence = {"composition": fit["composition"]}, [first, last]
        elif family == "light_elements":
            low, high = briefing["analysis_band_kv"]
            step, fit = _spectrum(c, (low + high) / 2, .12, 7.)
            if not fit["composition"] or any(r["element"] == "N" for r in fit["composition"]):
                raise PolicyError("No quantified matrix, or nitrogen exceeded the quantitation limit.")
            report, evidence = {"composition": fit["composition"],
                                "nitrogen_limit_at_pct": fit["quantitation_limit_at_pct"]["N"]}, [step]
        else:
            evidence, observations = [], []
            for band, current, seconds in (("shallow_kv", .12, 4.), ("deep_kv", .19, 7.)):
                kv = sum(briefing[band]) / 2
                step, fit = _spectrum(c, kv, current, seconds)
                evidence.append(step)
                concentrations = {entry["element"]: entry["at_pct"]/100 for entry in fit["composition"]}
                if not concentrations or set(concentrations) - {briefing["film_element"], briefing["substrate_element"]}:
                    raise PolicyError("Unexpected or unobserved chemistry in the two-layer film fit.")
                observations.append((kv, concentrations.get(briefing["film_element"], 0.)))
            thickness = estimate_film(observations)
            report = {"thickness_um": round(thickness, 5), "film_class": "thin" if thickness < .35 else "thick"}
    return c("submit_result", parameters=report, evidence_steps=evidence)


def _task(index):
    if index in SEM_IMAGE_INDICES:
        difficulty = "multimodal"
    elif index in SEM_HARD_INDICES:
        difficulty = "hard"
    else:
        raise ValueError("Only the reserved multimodal SEM TRAIN intervals may be used.")
    return LabTask("sem", split_seed("train", index), difficulty, split="train")


def _turn(name, call_id, reply, pngs):
    msg = _tool_turn(name, call_id, reply)
    if pngs:
        msg["content"] = [{"type": "text", "text": msg["content"]}, *({"type": "image"} for _ in pngs)]
    return msg


def rollout(index):
    task = _task(index)
    transcript = _opening(task)
    images = []
    calls = 0

    def call(name, args):
        nonlocal calls
        calls += 1
        call_id = f"call_{calls:03d}"
        transcript.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": _json(args)}}]})
        reply = task.call(name, args)
        if name != "submit_result":
            pngs = task.observation_images
            transcript.append(_turn(name, call_id, reply, pngs))
            images.extend(_URI + base64.b64encode(png).decode("ascii") for png in pngs)
        return reply

    teacher = scripted_hard if task.briefing.get("tier") == "sem_hard" else scripted_sem
    try:
        terminal = teacher(compact(task.briefing), call)
    except PolicyError as exc:
        return None, task.finish(), None, str(exc)[:240]
    summary = task.finish()
    if (not task.submitted or calls > 40 or not images or not summary["converged"]
            or summary["safety_violation_count"] or summary["task_score"] < MIN_SCORE):
        return None, summary, terminal, "native quality threshold"
    return {"images": images, "prompt": _json(transcript), "source": SOURCE,
            "tools": _json(_declarations(task))}, summary, terminal, None


def native_replay(index, row):
    task = _task(index)
    messages = json.loads(row["prompt"])
    images = row["images"]
    if (row.keys() != {"images", "prompt", "source", "tools"} or row["source"] != SOURCE
            or not isinstance(images, list) or not images or len(messages) < 5 or len(messages) % 2 != 1
            or messages[:2] != _opening(task) or json.loads(row["tools"]) != _declarations(task)):
        raise ValueError("Invalid multimodal row, briefing, or tool declarations.")
    cursor = 0
    for i in range(2, len(messages), 2):
        msg = messages[i]
        call, = msg["tool_calls"]
        name = call["function"]["name"]
        if (msg["role"] != "assistant" or call["id"] != f"call_{i//2:03d}" or call["type"] != "function"
                or name not in task.tool_names):
            raise ValueError("Invalid assistant tool call.")
        reply = task.call(name, json.loads(call["function"]["arguments"]))
        if not reply.get("ok") or reply.get("safety_violations") or reply.get("submission_error"):
            raise ValueError(f"Unclean replay at TRAIN index {index}, call {call['id']}.")
        if i == len(messages) - 1:
            if name != "submit_result" or not task.submitted or cursor != len(images):
                raise ValueError("Missing terminal submit or extra images.")
            return task.finish(), reply
        pngs = task.observation_images
        if name == "submit_result" or messages[i+1] != _turn(name, call["id"], reply, pngs):
            raise ValueError(f"Replay observation or image placement mismatch at index {index}, call {call['id']}.")
        for png in pngs:
            if (cursor >= len(images) or not isinstance(images[cursor], str) or not images[cursor].startswith(_URI)
                    or base64.b64decode(images[cursor][len(_URI):], validate=True) != png):
                raise ValueError(f"Replay PNG bytes mismatch at index {index}, call {call['id']}.")
            cursor += 1
    raise ValueError("Missing final submission.")


def _capture_example(stage, row, family, record):
    name, filename = _EXAMPLES[family]
    cursor = 0
    chosen = None
    for msg in json.loads(row["prompt"]):
        if msg["role"] != "tool" or not isinstance(msg["content"], list):
            continue
        parts = msg["content"]
        for part in parts:
            if part["type"] == "image":
                if msg["name"] == name:
                    chosen = (base64.b64decode(row["images"][cursor][len(_URI):]),
                              json.loads(parts[0]["text"])["step"])
                cursor += 1
    if chosen is None:
        raise ValueError(f"No matching observation for {filename}.")
    png, step = chosen
    (stage / filename).write_bytes(png)
    return {"path": filename, "sha256": hashlib.sha256(png).hexdigest(), "index": record["index"], "step": step}


def generate(out):
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    runtime = _runtime_pin()
    root = Path(__file__).resolve().parents[1]
    for name in ("src/lab_os/envs/sem_hard.py", "scripts/generate_sem_multimodal.py"):
        runtime["source_sha256"][name] = hashlib.sha256((root/name).read_bytes()).hexdigest()
    runtime.update(platform=platform.system(), zlib=zlib.ZLIB_RUNTIME_VERSION)
    manifest = {"schema": "labos.sem.train_rows.v2", "format": "Halo VLM tool turns with ordered images column",
                "runtime_pin": runtime, "split": "train", "minimum_native_score": MIN_SCORE,
                "held_out_family": "eds_line_scan", "native_replay": "fresh episode exact numeric replies, PNG bytes and placement, terminal and metrics",
                "notice": "All instruments, data and replays are simulated. No real hardware was used.", "tiers": {}}
    admitted, rejected, examples = [], [], {}
    digest = hashlib.sha256()
    with TemporaryDirectory(prefix="sem-multimodal-", dir=out.parent) as temporary:
        stage = Path(temporary) / "rows"
        stage.mkdir()
        path = stage / "sem-multimodal.jsonl"
        with path.open("wb") as handle:
            for difficulty, indices, families, family_for, count in _MIX:
                stats = {family: [] for family in families}
                for index in indices:
                    family = family_for(index)
                    if family not in stats or len(stats[family]) >= count:
                        continue
                    row, summary, terminal, failure = rollout(index)
                    if row is None:
                        rejected.append({"index": index, "family": family, "tier": difficulty,
                                         "task_score": summary["task_score"], "safety_violations": summary["safety_violation_count"],
                                         "converged": summary["converged"], "reason": failure})
                        continue
                    if native_replay(index, row) != (summary, terminal):
                        raise ValueError(f"Independent replay terminal or metrics mismatch at TRAIN index {index}.")
                    line = (_json(row) + "\n").encode("utf-8")
                    handle.write(line)
                    digest.update(line)
                    score = summary["task_score"]
                    record = {"index": index, "family": family, "tier": difficulty, "seed": summary["seed"],
                              "task_score": score, "image_count": len(row["images"]),
                              "row_sha256_including_lf": hashlib.sha256(line).hexdigest(),
                              "terminal_sha256": hashlib.sha256(_json(terminal).encode()).hexdigest(),
                              "metrics_sha256": hashlib.sha256(_json(summary).encode()).hexdigest()}
                    admitted.append(record)
                    stats[family].append(score)
                    if family in _EXAMPLES and family not in examples:
                        examples[family] = _capture_example(stage, row, family, record)
                    if len(admitted) % 25 == 0:
                        print(f"Heartbeat: {len(admitted)} clean multimodal rows, through index {index}", flush=True)
                    if all(len(s) == count for s in stats.values()):
                        break
                if any(len(s) != count for s in stats.values()):
                    raise RuntimeError(f"Insufficient {difficulty} rows: {[(f, len(s)) for f,s in stats.items()]}; "
                                       f"recent rejects: {rejected[-12:]}")
                manifest["tiers"][difficulty] = {"reserved_half_open": [indices.start, indices.stop],
                    "families": {family: {"row_count": len(s), "mean_task_score": fmean(s), "min_task_score": min(s)}
                                 for family, s in stats.items()}}
        manifest.update(path=path.name, row_count=len(admitted), bytes=path.stat().st_size,
                        sha256=digest.hexdigest(), admitted=admitted, rejected=rejected, examples=examples)
        (stage / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8", newline="\n")
        stage.rename(out)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.out)
