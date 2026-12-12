"""Generate training-only Manual2Driver native-tool demonstrations.

Run with the Lab OS checkout's root and src on PYTHONPATH. Case IDs have the
form manual2driver-train-<family>-<seed>. Only the train seed namespace and
upstream train families are admitted. No evaluation manifest is loaded.

The final reference submission is a supervised target, not executed or graded
here: the upstream process fuzzer is not a security sandbox. Generated rows
must not be represented as having passed its grading battery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from sft_validation import assistant_tool_call

TRAIN_FAMILIES = frozenset({"hplc_pump", "smu", "balance", "magnet_psu"})
EVAL_SEED_BASE = 10_000_000
CASE_ID = re.compile(r"manual2driver-train-([a-z_]+)-(0|[1-9][0-9]*)\Z")
SECTIONS = ("overview", "commands", "channels", "safety", "driver_interface", "troubleshooting")

MAX_CASES = 1_000


def parse_case_id(case_id):
    """Fail closed on evaluation IDs, malformed IDs, families and seed namespaces."""
    if not isinstance(case_id, str):
        raise ValueError("case ID must be a string")  # noqa: TRY004
    match = CASE_ID.fullmatch(case_id)
    if not match:
        raise ValueError(f"not a training case ID: {case_id!r}")
    family, seed_text = match.groups()
    seed = int(seed_text)
    if family not in TRAIN_FAMILIES or seed >= EVAL_SEED_BASE:
        raise ValueError(f"case ID is outside the training split: {case_id!r}")
    return family, seed


def validate_cases(case_ids):
    """Validate the whole request before reading any manual or generating rows."""
    cases = []
    seen_ids, seen_seeds = set(), set()
    for case_id in case_ids:
        if len(cases) >= MAX_CASES:
            raise ValueError(f"at most {MAX_CASES} cases are allowed")
        family, seed = parse_case_id(case_id)
        if case_id in seen_ids or seed in seen_seeds:
            raise ValueError("duplicate case ID or overlapping episode seed")
        seen_ids.add(case_id)
        seen_seeds.add(seed)
        cases.append((case_id, family, seed))
    if not cases:
        raise ValueError("at least one training case ID is required")
    return cases


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _encode(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def generate_case(case_id):
    """Build a single training demonstration without executing submitted code."""
    family, seed = parse_case_id(case_id)
    from lab_os.drivers.env import EVAL_FAMILIES, MANUAL_DIR, Manual2DriverEnv
    from lab_os.drivers.env import TRAIN_FAMILIES as upstream_train
    from lab_os.drivers.reference import reference_source
    from lab_os.drivers.sim_devices import FAMILIES
    from lab_os.halo_env import SYSTEM_PROMPT, TASK_PROMPTS, compact, observation

    # Detect upstream split changes rather than silently including an eval family.
    if set(upstream_train) != TRAIN_FAMILIES or TRAIN_FAMILIES.intersection(EVAL_FAMILIES):
        raise ValueError("Lab OS family split differs from the training allowlist")
    if {FAMILIES[name].manual for name in upstream_train} & {
        FAMILIES[name].manual for name in EVAL_FAMILIES
    }:
        raise ValueError("training and evaluation manuals overlap")
    spec = FAMILIES[family]
    if not spec.training:
        raise ValueError("family is not training eligible")
    env = Manual2DriverEnv()
    briefing = env.reset(seed, "standard", family=family, split="train")
    if not briefing.get("training_eligible"):
        raise ValueError("training eligibility was not confirmed")
    tools = [
        {
            "type": "function",
            "function": tool.model_dump(include={"name", "description", "parameters"}),
        }
        for tool in env.get_tool_schemas()
    ]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": TASK_PROMPTS["manual2driver"]
            + "\n\nInstrument briefing: "
            + json.dumps(compact(briefing)),
        },
    ]

    def record(name, arguments):
        call_id = f"call_{(len(messages) - 2) // 2}"
        messages.append(assistant_tool_call(call_id, name, arguments))
        result = observation(env.execute_tool(name, arguments))
        if not result.get("ok") or result.get("safety_violations"):
            raise ValueError(f"manual or probe failed: {name}")
        messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)})
        return result

    for section in SECTIONS:
        record("read_manual", {"section": section})
    # Try LF first and CRLF only if needed; the response, not simulator internals,
    # determines which command terminator worked.
    for terminator in ("\n", "\r\n"):
        result = record("probe_instrument", {"command": "*IDN?" + terminator, "mode": "query"})
        if result.get("measurement", {}).get("reply"):
            break
    else:
        raise ValueError("instrument did not respond to identification probe")

    source = reference_source(family)
    if not source.strip():
        raise ValueError("empty training reference source")
    call_id = f"call_{(len(messages) - 2) // 2}"
    messages.append(assistant_tool_call(call_id, "submit_driver_and_checker", {"source": source}))
    provenance = {
        "suite": "manual2driver",
        "split": "train",
        "case_id": case_id,
        "seed": seed,
        "family": family,
        "difficulty": "standard",
        "source_kind": "lab_os_training_manual_and_reference_driver",
        "manual": spec.manual,
        "manual_sha256": _sha256((MANUAL_DIR / spec.manual).read_bytes()),
        "interface_sha256": _sha256((MANUAL_DIR / "driver_interface.md").read_bytes()),
        "reference_source_sha256": _sha256(source.encode("utf-8")),
        "grading": "not_run",
    }
    return {"prompt": messages, "tools": tools, "source": provenance}


def generate(case_ids):
    cases = validate_cases(case_ids)
    return [generate_case(case_id) for case_id, _, _ in cases]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-id", action="append", required=True, help="training ID; repeat for each case"
    )
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out-dir", type=Path, help="new local output directory")
    output.add_argument(
        "--dry-run", action="store_true", help="generate in memory without writing files"
    )
    args = parser.parse_args()
    rows = generate(args.case_id)
    if args.dry_run:
        print(json.dumps({"split": "train", "rows": len(rows), "grading": "not_run"}))
        return
    args.out_dir.mkdir(parents=True, exist_ok=False)
    with (
        (args.out_dir / "train.jsonl").open("x", encoding="utf-8", newline="\n") as data,
        (args.out_dir / "manifest.jsonl").open("x", encoding="utf-8", newline="\n") as manifest,
    ):
        for row in rows:
            line = _encode(row) + "\n"
            data.write(line)
            manifest.write(
                _encode({**row["source"], "row_sha256": _sha256(line.encode("utf-8"))}) + "\n"
            )


if __name__ == "__main__":
    main()
