"""Generate strictly replayed DataForge-format FIB-SEM TRAIN rows."""

import argparse
import base64
import hashlib
import importlib.metadata
import json
import platform
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, LabTask, compact, task_rows

MIN_REWARD = 0.8
BASE_REVISION = "557f6dbc37b58b064e0543dadb03422c55022d68"
DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
FAMILIES = {"fib_sem": ("buried_cross_section", "slice_and_view"),
            "fib_sem_hard": ("mixed_material_curtaining", "long_slice_and_view")}


class TeachingError(RuntimeError):
    """The scripted operator could not complete a clean demonstration."""


def teach_fib(brief, call):
    family = brief["task_family"]
    goal = brief["goal"]
    lamella = family == "tem_lamella"
    mixed = family == "mixed_material_curtaining"
    long_stack = family == "long_slice_and_view"
    call("fib_set_chamber", {"closed": True})
    call("fib_pump", {"seconds": 64})
    call("fib_status", {})
    call("fib_set_stage", {"height_mm": 0, "tilt_deg": 52})
    status = call("fib_status", {})
    if status.get("warnings"):
        faults = call("fib_service", {"mode": "diagnose"})["measurement"]["diagnoses"]
        for fault in faults:
            if fault == "vacuum_leak":
                call("fib_service", {"mode": "reseal"})
                call("fib_pump", {"seconds": 32})
            elif fault == "stage_drift":
                call("fib_service", {"mode": "realign"})
        status = call("fib_status", {})
    rate_base = brief["milling_rate_um3_per_nC_at_30kV"][brief["material"]] / brief["pattern_area_um2"]
    if mixed:
        yield_table = brief["milling_rate_um3_per_nC_at_30kV"]
        rate_base = (0.7 * yield_table[brief["material"]] + 0.3 * yield_table[brief["secondary_material"]]) / brief["pattern_area_um2"]
    calibration = 1.0

    def beam(kv, na):
        call("fib_set_beam", {"voltage_kV": kv, "current_nA": na})
        return call("fib_status", {})["telemetry"]

    beam(22, 0.25)
    call("fib_deposit_pt", {"thickness_nm": 500 if mixed else 320 if brief["material"] == "copper" else 250})
    call("fib_status", {})

    def foil_thickness():
        beam(5, 0.1)
        return call("fib_inspect", {})["measurement"]["thickness_nm"] / 1000

    thickness = foil_thickness() if lamella else None

    def mill(mode, kv, na, target):
        nonlocal calibration, thickness
        telemetry = beam(kv, na)
        remove = (thickness - target) / 2 if lamella else target - telemetry["trench_depth_um"]
        nominal = rate_base * na * (kv / 30)**0.65
        duration = round(remove / (calibration * nominal), 4)
        if not 0.1 <= duration <= 320:
            raise TeachingError(f"Invalid {mode} duration from metrology: {duration}.")
        reply = call("fib_mill", {"mode": mode, "seconds": duration})
        if lamella:
            if mode != "clean":
                next_thickness = foil_thickness()
                calibration = (thickness - next_thickness) / (2 * nominal * duration)
                thickness = next_thickness
        else:
            calibration = reply["measurement"]["removed_um_per_face"] / (nominal * duration)
        call("fib_status", {})

    if lamella:
        mill("rough", 24, 2, 0.40)
        mill("fine", 12, 0.28, 0.15)
        mill("clean", 5, 0.15, 0.075)
    else:
        target_depth = goal["target_depth_um"]
        rough_current = 7 if brief["material"] == "copper" else 5
        mill("rough", 30, rough_current, target_depth - 0.5)
        mill("fine", 15, 0.45, target_depth - (0.19 if mixed else 0.08))
        mill("clean", 7, 0.20 if mixed else 0.18, target_depth)
    if call("fib_status", {})["telemetry"]["drift_nm"] > 30:
        call("fib_service", {"mode": "realign"})
        call("fib_status", {})
    if family == "slice_and_view" or long_stack:
        beam(10, 0.45)
        call("fib_set_slice_pitch", {"pitch_nm": goal["target_pitch_nm"]})
        call("fib_status", {})
        slices = []
        drift = 0
        for _ in range(goal["slice_count"]):
            if long_stack and drift > 36:
                call("fib_service", {"mode": "realign"})
                call("fib_status", {})
            reply = call("fib_slice_and_view", {})
            slices.append(reply)
            drift = reply["measurement"]["drift_nm"]
        images = [reply["measurement"] for reply in slices]
        volume = previous_area = 0.0
        for image in images:
            area = image["segmented_pore_area_um2"]
            volume += (previous_area + area) * image["pitch_nm"] / 2000
            previous_area = area
        fit = {"slice_count": len(images), "median_pitch_nm": median(m["pitch_nm"] for m in images),
               "volume_um3": round(volume, 7)}
        steps = [reply["step"] for reply in slices]
    else:
        reply = call("fib_inspect", {})
        m = reply["measurement"]
        fit = {k: m[k] for k in brief["parameter_keys"]}
        steps = [reply["step"]]
    return call("submit_result", {"parameters": fit, "evidence_steps": steps})


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)


def opening(task):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": TASK_PROMPTS[task.domain]
             + "\n\nInstrument briefing: " + encode(compact(task.briefing))}]


def declarations(task):
    return encode([{"type": "function", "function": spec.model_dump()} for spec in task.tools])


def observation(call_id, name, reply, frames, images):
    text = encode(reply)
    content = text
    if frames:
        for _, png in frames:
            images.append("data:image/png;base64," + base64.b64encode(png).decode("ascii"))
        content = [{"type": "image"} for _ in frames] + [{"type": "text", "text": text}]
    return {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}


def demonstration(task, policy=None):
    if task.briefing.get("training_eligible") is not True:
        raise TeachingError("Held-out episode is not eligible for TRAIN rows.")
    prompt = opening(task)
    images = []
    calls = 0
    final = None

    def call(name, args):
        nonlocal calls, final
        if task.done or name not in task.tool_names:
            raise TeachingError(f"Illegal or post-terminal call: {name}")
        calls += 1
        call_id, arguments = f"call_{calls:03d}", encode(args)
        prompt.append({"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function",
                        "function": {"name": name, "arguments": arguments}}]})
        reply = task.call(name, json.loads(arguments))
        if not reply["ok"] or reply.get("safety_violations"):
            raise TeachingError(f"{name}: {reply.get('error', reply.get('safety_violations'))}")
        if name == "submit_result":
            final = reply
        else:
            prompt.append(observation(call_id, name, reply, task.images, images))
        return reply

    (teach_fib if policy is None else policy)(compact(task.briefing), call)
    return {"images": images or None, "prompt": encode(prompt), "source": f"{task.domain}-scripted-train-v3",
            "tools": declarations(task)}, task.finish(), final


def replay(task, row, expected_final):
    messages = json.loads(row["prompt"])
    images = []
    if messages[:2] != opening(task) or row["tools"] != declarations(task):
        raise ValueError(f"{task.domain}/{task.seed}: different briefing or tool declarations.")
    for turn, index in enumerate(range(2, len(messages), 2), 1):
        msg = messages[index]
        entry, = msg["tool_calls"]
        call_id = f"call_{turn:03d}"
        name = entry["function"]["name"]
        if (msg["role"] != "assistant" or entry["id"] != call_id or entry["type"] != "function"
                or name not in task.tool_names or task.done):
            raise ValueError(f"{task.domain}/{task.seed}: malformed call {call_id}.")
        actual = task.call(name, json.loads(entry["function"]["arguments"]))
        if index == len(messages) - 1:
            if name != "submit_result" or actual != expected_final or actual.get("submission_error"):
                raise ValueError(f"{task.domain}/{task.seed}: different or invalid terminal reply.")
        elif task.done or messages[index + 1] != observation(call_id, name, actual, task.images, images):
            raise ValueError(f"{task.domain}/{task.seed}: different observation {call_id}.")
    if row["images"] != (images or None):
        raise ValueError(f"{task.domain}/{task.seed}: different image bytes or order.")
    if not task.submitted:
        raise ValueError(f"{task.domain}/{task.seed}: missing final submission.")
    return task.finish()


def _prior_rows(directory, domain, candidates, count):
    manifest = json.loads((directory / f"{domain}.manifest.json").read_bytes())
    if (manifest["domain"] != domain or manifest["count"] != count
            or len(manifest["receipts"]) != count):
        raise ValueError(f"{domain}: prior manifest does not match the requested export.")
    digest = hashlib.sha256()
    seen = set()
    with (directory / f"{domain}.jsonl").open("rb") as stream:
        for receipt, line in zip(manifest["receipts"], stream, strict=True):
            seed = receipt["seed"]
            if (seed not in candidates or seed in seen
                    or hashlib.sha256(line).hexdigest() != receipt["sha256_including_lf"]):
                raise ValueError(f"{domain}/{seed}: invalid prior seed or row digest.")
            seen.add(seed)
            digest.update(line)
            yield receipt, json.loads(line)
    if digest.hexdigest() != manifest["sha256"]:
        raise ValueError(f"{domain}: prior aggregate digest does not match.")


def _prior_actions(row):
    actions = []
    migration = None
    for message in json.loads(row["prompt"])[2::2]:
        entry, = message["tool_calls"]
        name = entry["function"]["name"]
        args = json.loads(entry["function"]["arguments"])
        if name == "submit_result":
            old, new = "defect_center_depth_um", "segmented_defect_depth_um"
            parameters = args["parameters"]
            if old in parameters:
                if new in parameters:
                    raise ValueError("Prior FIB report contains both depth field names.")
                parameters[new] = parameters.pop(old)
                migration = {"from": old, "to": new}
        actions.append((name, args))
    return actions, migration


def _prior_policy(actions):
    def policy(_, call):
        for name, args in actions:
            call(name, args)

    return policy


def _source_pins():
    project = Path(__file__).resolve().parents[1]
    paths = ["src/lab_os/protocol.py", "src/lab_os/envs/registry.py", "src/lab_os/halo_env.py",
             "src/lab_os/envs/imaging.py", "src/lab_os/envs/fib_sem.py", "scripts/generate_fib_rows.py"]
    return {path: hashlib.sha256((project / path).read_bytes()).hexdigest() for path in paths}


def generate(domain, out, count=150, *, prior=None):
    if not 1 <= count <= 150:
        raise ValueError("Request 1 to 150 rows per instrument.")
    candidates = [row["seed"] for row in task_rows("train", 150, domains=[domain])]
    eligible_families = FAMILIES[domain]
    quotas = {family: count // len(eligible_families) + (index < count % len(eligible_families))
              for index, family in enumerate(eligible_families)}
    out.mkdir(parents=True, exist_ok=True)
    target, metadata = out / f"{domain}.jsonl", out / f"{domain}.manifest.json"
    if target.exists() or metadata.exists():
        raise FileExistsError(f"Refusing to overwrite {target} or {metadata}.")
    digest, receipts, rejected, faults = hashlib.sha256(), [], Counter(), Counter()
    admitted, attempted = defaultdict(list), defaultdict(list)
    prior_scores = []
    prior_seeds, used_seeds = set(), set()

    def prior_attempts():
        if prior is not None:
            for receipt, row in _prior_rows(prior, domain, candidates, count):
                prior_seeds.add(receipt["seed"])
                yield receipt["seed"], receipt, row

    def fresh_attempts():
        # Prefer previously unused specimens, then re-teach a rejected specimen if needed.
        for seed in sorted(candidates, key=prior_seeds.__contains__):
            if seed not in used_seeds:
                yield seed, None, None

    with TemporaryDirectory(prefix=f"{domain}-", dir=out) as scratch:
        stage = Path(scratch) / target.name
        with stage.open("wb") as stream:
            for seed, prior_receipt, prior_row in chain(prior_attempts(), fresh_attempts()):
                if len(receipts) == count:
                    break
                task = LabTask(domain, seed)
                family = task.briefing["task_family"]
                if family not in quotas or task.briefing.get("training_eligible") is not True:
                    raise ValueError("Candidate seed yielded a non-TRAIN specimen family.")
                if prior_receipt is not None and prior_receipt["task_family"] != family:
                    raise ValueError(f"{domain}/{seed}: prior specimen family changed.")
                if prior_receipt is None and len(admitted[family]) >= quotas[family]:
                    continue
                try:
                    if prior_row is None:
                        policy = None
                    else:
                        actions, migration = _prior_actions(prior_row)
                        policy = _prior_policy(actions)
                    row, reward, final = demonstration(task, policy)
                    reason = final.get("submission_error") or (
                        None if reward["converged"] and not reward["safety_violation_count"]
                        and reward["task_score"] >= MIN_REWARD else "not clean, converged and >= 0.8")
                except TeachingError as error:
                    row, reward, final, reason = None, task.finish(), None, str(error)
                score = reward["task_score"]
                attempted[family].append(score)
                if prior_receipt is not None:
                    prior_scores.append({"seed": seed, "task_family": family, "task_score": score,
                                         "kept": reason is None, "unchanged_row": row == prior_row,
                                         "original_sha256_including_lf": prior_receipt["sha256_including_lf"],
                                         "submission_key_migration": migration,
                                         "rejection": reason})
                if reason is not None:
                    rejected[f"{family}: {reason}"] += 1
                    continue
                if len(admitted[family]) >= quotas[family]:
                    raise ValueError(f"{domain}: prior rows exceed the {family} quota.")
                line = (encode(row) + "\n").encode("utf-8")
                if replay(LabTask(domain, seed), json.loads(line), final) != reward:
                    raise ValueError(f"{domain}/{seed}: replay metrics differ.")
                stream.write(line)
                digest.update(line)
                used_seeds.add(seed)
                admitted[family].append(score)
                for key in ("faults_injected", "faults_detected", "faults_recovered"):
                    faults[key] += reward[key]
                receipts.append({"seed": seed, "task_family": family, "task_score": score,
                                 "budget_used": reward["budget_used"], "sha256_including_lf": hashlib.sha256(line).hexdigest()})
        rewards = [r["task_score"] for r in receipts]
        manifest = {
            "schema": "labos.dataforge.sft.v1", "domain": domain,
            "difficulty": "hard" if domain.endswith("_hard") else "standard", "disclosure": DISCLOSURE,
            "split": "train", "training_eligible": True, "xrd_backend": None,
            "authorized_indices_half_open": [candidates[0], candidates[-1] + 1], "minimum_reward": MIN_REWARD,
            "simulator_base_revision": BASE_REVISION, "source_sha256": _source_pins(),
            "runtime": {"python": platform.python_version(), "os": platform.system(), "arch": platform.machine(),
                        **{key: importlib.metadata.version(key) for key in ("numpy", "scipy", "pydantic", "Pillow")}},
            "requested_count": count, "count": len(receipts), "exact_replays": len(receipts),
            "attempted_count": sum(map(len, attempted.values())),
            "teacher_mean_native_reward": mean(s for scores in attempted.values() for s in scores),
            "admitted_mean_native_reward": mean(rewards) if rewards else None,
            "admitted_min_native_reward": min(rewards, default=None),
            "task_families": {family: {"attempted": len(attempted[family]), "admitted": len(admitted[family]),
                                      "teacher_mean_native_reward": mean(attempted[family]) if attempted[family] else None,
                                      "admitted_mean_native_reward": mean(admitted[family]) if admitted[family] else None,
                                      "admitted_min_native_reward": min(admitted[family], default=None)}
                              for family in eligible_families},
            "fault_totals_in_admitted_rows": faults, "rejected": rejected, "filename": stage.name,
            "sha256": digest.hexdigest(), "bytes": stage.stat().st_size, "receipts": receipts,
        }
        if prior is not None:
            if len(prior_scores) != count:
                raise TeachingError(f"{domain}: only {len(prior_scores)} of {count} prior rows were re-scored.")
            manifest["prior_row_rescore"] = prior_scores
        print(encode({key: val for key, val in manifest.items()
                      if key not in ("receipts", "prior_row_rescore")}), flush=True)
        if len(receipts) != count:
            raise TeachingError(f"{domain}: only {len(receipts)} of {count} admitted; no partial file exported.")
        note = Path(scratch) / metadata.name
        note.write_bytes((encode(manifest) + "\n").encode("utf-8"))
        stage.rename(target)
        note.rename(metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=FAMILIES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path, help="Directory with pinned prior JSONL and manifest pairs.")
    parser.add_argument("--count", type=int, default=150)
    args = parser.parse_args()
    generate(args.domain, args.out, args.count, prior=args.prior)


if __name__ == "__main__":
    main()
