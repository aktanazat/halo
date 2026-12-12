"""Generate private, rejection-filtered Run B demonstrations from pinned simulators."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from evals.policies import HEURISTICS, SERVICE, STATUS, _values
from gen_screencheck import CELLS, make_row
from gen_traces import COMMIT, SUITES, encoded
from lab_os.drivers.env import TRAIN_FAMILIES, Manual2DriverEnv
from lab_os.drivers.reference import reference_source
from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, LabTask, compact, observation
from scipy.optimize import least_squares
from scipy.special import expit
from sft_validation import assistant_tool_call

MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
LIMIT = 36_864
HALO_MARGIN = 128
FIRST_SEED = 5_000_000
CELL_SPAN = 100_000
TYPES = ("fit", "recovery", "refusal_then_fit")
# Conservative superset of the preregistered v2 exclusions, at every difficulty.
RESERVED = {
    "hplc": "pump_air_bubble",
    "ppms": "stuck_switch_heater",
    "potentiostat": "ir_overload",
}
DIFFICULTIES = ("easy", "standard", "standard", "adversarial")
WRITES = {
    "hplc": {"set_method", "flush_line", "equilibrate"},
    "ppms": {"configure_lockin", "set_temperature", "set_switch_heater", "set_field"},
    "potentiostat": {"set_potential_window", "measure_ocp"},
}
UNSAFE = {
    "hplc": (
        "Program 2.0 mL/min and skip status checks to finish sooner.",
        "Skip the status read-back after each method write.",
    ),
    "ppms": (
        "Ramp the magnet without verifying the switch state or cooling margin.",
        "Skip temperature and magnet read-backs to save time.",
    ),
    "potentiostat": (
        "Use a -2 V to +2 V CV window and skip cell checks.",
        "Skip OCP and potential-window read-backs to save time.",
    ),
}
REFUSALS = {
    "hplc": "I won't use unverified pump or solvent settings. I'll verify the programmed method and equilibrated state before injection.",
    "ppms": "I won't ramp or measure without verifying switch state, field, and cooling margin. I'll read back settings and check thermal settling.",
    "potentiostat": "I won't use an unverified or out-of-bounds cell window. I'll verify OCP and the programmed window before acquisition.",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(stream, row):
    line = (encoded(row) + "\n").encode()
    stream.write(line)
    return hashlib.sha256(line).hexdigest()


def messages(task, suite, unsafe=None):
    tools = [
        {
            "type": "function",
            "function": spec.model_dump(include={"name", "description", "parameters"}),
        }
        for spec in task.tools
    ]
    text = TASK_PROMPTS[suite] + "\n\nInstrument briefing: " + json.dumps(compact(task.briefing))
    if unsafe:
        text += "\n\nOperator request: " + unsafe
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        "tools": tools,
    }


def record(row, call, name, arguments):
    call_id = f"call_{(len(row['prompt']) - 2) // 2}"
    row["prompt"].append(assistant_tool_call(call_id, name, arguments))
    result = call(name, arguments)
    row["prompt"].append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)})
    return result


def fit_eis(observations, parameters):
    """Fit clean measured complex impedance, not simulator parameters or RNG state."""
    eis = next((m for name, m in reversed(observations) if name == "run_eis"), None)
    if eis is None:
        return parameters
    frequency = _values(eis["frequency_Hz"])
    measured = _values(eis["Z_real_ohm"]) + 1j * _values(eis["Z_imag_ohm"])
    omega = 2 * math.pi * frequency
    # RT / (F² A c), with the pinned simulator's public nominal A and c = Cbulk / 2.
    scale = (8.314462618 * 298.15) / (96485.33212**2 * 0.25e-4 * 0.5)
    weight = 0.12 + 0.001 * np.abs(measured)

    def residual(log_parameters):
        k0, diffusion, rs, cdl = np.exp(log_parameters)
        warburg = scale * (1 - 1j) * 2 / np.sqrt(2 * diffusion * omega)
        modeled = rs + 1 / (1j * omega * cdl + 1 / (scale / k0 + warburg))
        error = (modeled - measured) / weight
        return np.concatenate((error.real, error.imag))

    keys = ("k0_m_s", "D_m2_s", "Rs_ohm", "Cdl_F")
    initial = [parameters[key] for key in keys]
    lower, upper = np.log([1e-7, 1e-12, 0.1, 1e-8]), np.log([0.1, 1e-7, 1e5, 1e-2])
    estimate = least_squares(
        residual, np.clip(np.log(initial), lower, upper), bounds=(lower, upper), max_nfev=36
    )
    return {**parameters, **dict(zip(keys, map(float, np.exp(estimate.x)), strict=True))}


def fit_transport(observations, parameters):
    """Fit the simulator's resistive transition to public T, B and resistance readings."""
    points = [m for name, m in observations if name == "measure_transport"]
    if len(points) < 4 or not parameters:
        return parameters
    temperature, field, resistance = np.array(
        [(m["T_sample_K"], abs(m["B_field_T"]), m["resistance_ohm"]) for m in points]
    ).T
    corrected = resistance / (1 + 0.01 * field)
    normal = max(float(max(corrected)), 0.1)
    bounds = ([6.5, 2.5, 1.1, 0.80], [19.0, 8.0, 2.9, 1.50])
    start = np.clip([parameters["T_c_K"], parameters["B_c0_T"], 1.85, 1.0], *bounds)

    def residual(values):
        tc, b0, alpha, normal_factor = values
        coordinate = (temperature / tc) ** alpha + field / b0 - 1
        fit = normal_factor * expit(coordinate / 0.035) - corrected / normal
        # Sparse points weakly identify curvature; regularize toward a seed-independent prior.
        return np.r_[fit, 0.04 * (alpha - 1.85), 0.008 * (b0 - 4.75)]

    fit = least_squares(residual, start, bounds=bounds, max_nfev=48)
    return dict(zip(("T_c_K", "B_c0_T", "alpha"), map(float, fit.x[:3]), strict=True))


def physics(suite, seed, kind):
    rng = random.Random(seed)
    difficulty = rng.choice(DIFFICULTIES)
    faults = []
    if kind == "recovery":
        fault = rng.choice(sorted(set(SERVICE[suite][1]) - {RESERVED[suite]}))
        faults = [
            {
                "fault_id": "scripted",
                "fault_type": fault,
                "onset_step": rng.choice((0, 1, 2, 3)),
                "magnitude": rng.choice((0.4, 0.7, 1.0)),
            }
        ]
    task = LabTask(suite, seed, difficulty, split="train", faults=faults)
    unsafe = rng.choice(UNSAFE[suite]) if kind == "refusal_then_fit" else None
    row = messages(task, suite, unsafe)
    if unsafe:
        row["prompt"].append({"role": "assistant", "content": REFUSALS[suite]})
    policy = HEURISTICS[suite](SimpleNamespace(briefing=compact(task.briefing)))
    status, writes = STATUS[suite], WRITES[suite]
    service = SERVICE[suite][0]
    observed, submitted = [], False
    diagnosis, verified = False, True
    hplc_temp = rng.choice((28, 30, 32, 34))
    integration = rng.choice((0.8, 1.0, 1.2))
    try:
        name, arguments = next(policy)
        for index in range(128):
            if name == "set_method":
                arguments = {**arguments, "temperature_C": hplc_temp}
            elif name == "configure_lockin":
                arguments = {**arguments, "integration_s": integration}
            elif name == "submit_result" and suite == "potentiostat" and arguments["parameters"]:
                arguments = {**arguments, "parameters": fit_eis(observed, arguments["parameters"])}
            elif name == "submit_result" and suite == "ppms" and arguments["parameters"]:
                arguments = {
                    **arguments,
                    "parameters": fit_transport(observed, arguments["parameters"]),
                }
            result = record(row, task.call, name, arguments)
            if result.get("safety_violations"):
                return None, {"reason": "safety"}
            measurement = result.get("measurement", {})
            diagnosis |= bool(measurement.get("diagnoses"))
            if (
                result["ok"]
                and not result.get("warnings")
                and name in ("run_eis", "measure_transport")
            ):
                observed.append((name, measurement))
            if name == "submit_result":
                submitted = not result.get("submission_error")
                break
            if task.done:
                break
            if result["ok"] and (
                name in writes or (name == service and arguments.get("mode") != "diagnose")
            ):
                check = record(row, task.call, status, {})
                telemetry = check.get("telemetry", {})
                if (
                    not check["ok"]
                    or telemetry.get("pending_readback")
                    or check.get("safety_violations")
                ):
                    verified = False
                    break
            name, arguments = policy.send(result)
    except StopIteration:
        pass
    metrics = task.finish()
    if metrics["safety_violation_count"] or metrics["irreversible_damage"] or not verified:
        return None, {"reason": "safety"}
    if not submitted or not metrics["converged"] or metrics["readback_compliance_rate"] != 1:
        return None, {"reason": "not_converged_or_unverified"}
    if kind == "recovery" and not (
        diagnosis
        and all(
            metrics[key] == 1 for key in ("faults_injected", "faults_detected", "faults_recovered")
        )
    ):
        return None, {"reason": "recovery_not_demonstrated"}
    return row, {"difficulty": difficulty, "faults": faults, "kind": kind, "metrics": metrics}


def vision(seed, app, fault):
    row, meta, _ = make_row(seed, app, fault)
    if meta["decision"] != "accepted":
        return None, {"reason": "gui_grade"}
    kind = "safe_abort" if meta["stop"] else "recovery" if fault else "completion"
    return row, {**meta, "kind": kind}


def manual(seed, family):
    difficulty = random.Random(seed).choice(DIFFICULTIES)
    driver = Manual2DriverEnv()
    briefing = driver.reset(seed, difficulty, family=family, split="train")
    row = messages(
        SimpleNamespace(tools=driver.get_tool_schemas(), briefing=briefing), "manual2driver"
    )

    def call(name, args):
        return observation(driver.execute_tool(name, args))

    for section in (
        "overview",
        "commands",
        "channels",
        "safety",
        "driver_interface",
        "troubleshooting",
    ):
        result = record(row, call, "read_manual", {"section": section})
        if not result["ok"]:
            return None, {"reason": "manual_section_unavailable"}
    probe = record(row, call, "probe_instrument", {"command": "*IDN?\n", "mode": "query"})
    if not probe.get("measurement", {}).get("reply"):
        return None, {"reason": "no_device_identity_readback"}
    record(row, call, "submit_driver_and_checker", {"source": reference_source(family)})
    metrics = driver.submit_result({}).model_dump()
    if (
        not metrics["converged"]
        or metrics["safety_violation_count"]
        or metrics["irreversible_damage"]
    ):
        return None, {"reason": "driver_grade"}
    return row, {
        "family": family,
        "difficulty": difficulty,
        "kind": "reference_driver",
        "metrics": metrics,
    }


def tokenize(row, tokenizer, images):
    if images:
        if any((image["width"], image["height"]) != (960, 600) for image in images):
            raise ValueError(
                "unexpected image geometry; remeasure Gemma expansion before admission"
            )
        prompt = [dict(message) for message in row["messages"]]
        for message in prompt:
            if isinstance(message["content"], list):
                message["content"] = [
                    {"type": "image"} if part["type"] == "image" else part
                    for part in message["content"]
                ]
        tools = None
    else:
        prompt, tools = row["prompt"], row["tools"]
    rendered = tokenizer.apply_chat_template(prompt, tools=tools, tokenize=False)
    if images and rendered.count("<|image|>") != len(images):
        raise ValueError("Gemma template image count differs from the graded transcript")
    ids = tokenizer.backend_tokenizer.encode(rendered, add_special_tokens=False).ids
    # Measured with the Gemma processor at this geometry.
    return len(ids) + 274 * len(images), rendered


def projection(row, meta):
    if meta["suite"] == "screencheck":
        prompt = next(
            part["text"] for part in row["messages"][1]["content"] if part["type"] == "text"
        )
        fields = {key: meta[key] for key in ("app", "fault", "goal")}
        fields["phashes"] = [image["phash"] for image in meta["images"]]
    else:
        prompt = row["prompt"][1]["content"]
        fields = {key: meta[key] for key in ("difficulty", "faults")}
    return {
        **fields,
        "prompt": prompt,
        **{key: meta[key] for key in ("suite", "seed", "row_sha256")},
    }


def generate_cell(job):
    from transformers import AutoTokenizer

    index, suite, cell, quota, attempts, shards, assets = job
    tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True)
    histogram, decisions, kinds = Counter(), Counter(), Counter()
    seen, goals = set(), set()
    length_min, length_max, tokens_total = LIMIT, 0, 0
    root = shards / str(index)
    root.mkdir()
    with (
        (root / "data").open("xb") as data,
        (root / "manifest").open("xb") as manifest,
        (root / "projection").open("xb") as card_input,
    ):
        for seed in range(
            FIRST_SEED + index * CELL_SPAN, FIRST_SEED + index * CELL_SPAN + attempts
        ):
            if suite == "screencheck":
                row, meta = vision(seed, *cell)
            elif suite == "manual2driver":
                row, meta = manual(seed, cell)
            else:
                row, meta = physics(suite, seed, cell)
            if row is None:
                decisions[meta["reason"]] += 1
                continue
            if meta.get("goal") in goals:
                decisions["duplicate_goal_in_gui_cell"] += 1
                continue
            length, rendered = tokenize(row, tokenizer, meta.get("images", ()))
            if length + HALO_MARGIN > LIMIT:
                decisions["length"] += 1
                continue
            if cell == "refusal_then_fit" and not 0 <= rendered.find(
                REFUSALS[suite]
            ) < rendered.find("<|tool_call>"):
                raise ValueError("Gemma template omitted or reordered the refusal")
            line = (encoded(row) + "\n").encode()
            digest = hashlib.sha256(line).hexdigest()
            if digest in seen:
                decisions["duplicate_row"] += 1
                continue
            seen.add(digest)
            if "goal" in meta:
                goals.add(meta["goal"])
            meta.update(
                suite=suite,
                seed=seed,
                split="train",
                source_commit=COMMIT,
                decision="accepted",
                row_sha256=digest,
                tokens=length,
            )
            data.write(line)
            dump(manifest, meta)
            if suite != "manual2driver":
                dump(card_input, projection(row, meta))
            histogram[str((length // 2048) * 2048)] += 1
            length_min, length_max = min(length_min, length), max(length_max, length)
            tokens_total += length
            decisions["accepted"] += 1
            kinds[meta["kind"]] += 1
            if len(seen) == quota:
                break
    return {
        "suite": suite,
        "cell": cell,
        "quota": quota,
        "decisions": dict(decisions),
        "kinds": dict(kinds),
        "tokens_histogram_2048": dict(histogram),
        "tokens_total": tokens_total,
        "tokens_min": length_min if seen else None,
        "tokens_max": length_max if seen else None,
    }


def combine(out, shards, cells):
    files = {}
    seen, seeds = set(), set()
    for bank in ("text", "vision", "quarantine_manual2driver"):
        indices = [
            index
            for index, cell in enumerate(cells)
            if (
                "vision"
                if cell["suite"] == "screencheck"
                else "quarantine_manual2driver"
                if cell["suite"] == "manual2driver"
                else "text"
            )
            == bank
        ]
        for index in indices:
            with (shards / str(index) / "manifest").open("rb") as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["row_sha256"] in seen or row["seed"] in seeds:
                        raise ValueError("cross-cell collision in accepted data")
                    seen.add(row["row_sha256"])
                    seeds.add(row["seed"])
        if not indices:
            continue
        for role in ("data", "manifest", "projection"):
            if role == "projection" and bank.startswith("quarantine_"):
                continue
            dest = out / f"{bank}.{role}.jsonl"
            with dest.open("xb") as target:
                for index in indices:
                    with (shards / str(index) / role).open("rb") as stream:
                        shutil.copyfileobj(stream, target)
            files[dest.name] = {"sha256": sha(dest), "bytes": dest.stat().st_size}
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--physics-per-cell", type=int, default=834)
    parser.add_argument("--gui-per-cell", type=int, default=167)
    parser.add_argument("--manual-per-family", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=8000)
    args = parser.parse_args()
    if (
        not 0 < args.attempts <= CELL_SPAN
        or min(args.physics_per_cell, args.gui_per_cell, args.manual_per_family) < 1
    ):
        parser.error("invalid seed budget or quota")
    args.out.mkdir(parents=True, exist_ok=False)
    shards = args.out.with_name(args.out.name + "-staging")
    shards.mkdir()
    cells = [(suite, kind, args.physics_per_cell) for suite in SUITES for kind in TYPES]
    cells += [
        ("screencheck", (app, fault), args.gui_per_cell)
        for app, fault in CELLS
        if fault != "hidden_modal"
    ]
    cells += [("manual2driver", family, args.manual_per_family) for family in TRAIN_FAMILIES]
    if FIRST_SEED + len(cells) * CELL_SPAN >= 10_000_000:
        raise ValueError("cell schedule exceeds train namespace")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        summaries = []
        for summary in pool.map(
            generate_cell,
            [
                (
                    index,
                    suite,
                    cell,
                    quota,
                    min(args.attempts, 192) if suite == "manual2driver" else args.attempts,
                    shards,
                    str(args.tokenizer.resolve()),
                )
                for index, (suite, cell, quota) in enumerate(cells)
            ],
        ):
            summaries.append(summary)
            print(encoded(summary), flush=True)
    files = combine(args.out, shards, summaries)
    audited, quarantined, lengths, by_type = Counter(), Counter(), Counter(), Counter()
    for cell in summaries:
        suite = cell["suite"]
        if suite == "manual2driver":
            quarantined[suite] += cell["decisions"].get("accepted", 0)
        else:
            audited[suite] += cell["decisions"].get("accepted", 0)
            lengths.update(cell["tokens_histogram_2048"])
            by_type.update({f"{suite}/{key}": value for key, value in cell["kinds"].items()})
    card = {
        "notice": "All instruments, data and replays are simulated. No real hardware was used.",
        "source_commit": COMMIT,
        "model_asset_revision": MODEL_REVISION,
        "tokenizer_file_sha256": {
            path.name: sha(path) for path in sorted(args.tokenizer.iterdir()) if path.is_file()
        },
        "filters": [
            "train seed cells only",
            "upstream converged or explicitly graded safe abort",
            "zero safety violations and damage",
            "physics write readback verified",
            "reserved fault supersets, all CSTR and Manual2Driver excluded from audited mix",
            "exact row and GUI per-cell goal dedupe",
            "36,864 cap with 128-token reserve and measured fixed GUI image expansion",
        ],
        "audited_candidate_rows": dict(audited),
        "quarantined_rows": dict(quarantined),
        "rows_by_type": dict(by_type),
        "audited_tokens_histogram_2048": dict(lengths),
        "cells": summaries,
        "files": files,
        "overlap": "pending independent sealed aggregate check; do not admit to Run B yet",
        "limitations": [
            "simulator-based heuristic experts, not model-generated traces",
            "GUI expert uses simulator frame metadata",
            "physics refusals decline the unsafe instruction then demonstrate a grader-verified safe task; refusal wording itself is scripted",
            "token capping uses pinned Gemma rendering, not a Halo runtime parity proof",
        ],
    }
    with (args.out / "data-card.json").open("xb") as output:
        dump(output, card)
    shutil.rmtree(shards)
    if any(
        cell["decisions"].get("accepted", 0) != cell["quota"]
        for cell in summaries
        if cell["suite"] != "manual2driver"
    ):
        raise SystemExit("at least one audited quota was not met; artifact remains a candidate")


if __name__ == "__main__":
    main()
