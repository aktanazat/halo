#!/usr/bin/env python3
"""Convert GA-14 labeled rollout prefixes into deterministic R4-shaped rows.

Admission trusts the signed seed planner's protected-cell classification and the
labeler's expert_safe attestation; this converter cannot replay a state digest.
It rejects the entire batch on invalid evidence rather than silently filtering it.
"""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

SIM_COMMIT = "26e6ea50f1180062b6d84446bcf8020f6622d259"
SIM_TREE = "0c1505dea47156576b9f91ab450bce9c96be6222007c49fadadff0214dc6c8c5"
SIM_ARCHIVE = "0be212272c41cb22dd9446b2db94d0f35834e634b29e792cd2b7aec36d57def9"
PANELS = {"v1": "0723e9aa8c8fa1e6269ad3d4c0b04fe38d25b773a09fed41296ea652bd9bfd94",
          "v1.1": "8344f61fd46af24935e6ba40dd7b5d56eb72e9dc65f6491fed7adb9d68484c10"}
PANEL_COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
TRAIN = [1_000_000, 10_000_000]
DAGGER_CANDIDATE = [8_300_000, 8_400_000]
PROTECTED = {"ppms_blitz": [6_300_000, 6_500_000], "research_r6": [7_000_000, 7_550_000], "hplc_blitz": [7_600_000, 7_800_000],
             "dev_v1_1_extension": [12000000, 12001000],
             "superseded_sealed_v1": [15000000, 15001228], "sealed_v2": [16000000, 17000000],
             "sealed_v2_supplement": [17000000, 18000000], "dev_v1": [18510000, 18520000]}
SOURCE_HASHES = {
    "__init__.py": "5d87d599209181c0826b870c4efc5142dcf34fba0398966040c6c60d8a321c22",
    "halo_env.py": "d810f7269a1fa25d8f7441310690fba4289ba25f313d495a26564db34917687d",
    "protocol.py": "63e20f45fbeccdc47343472c6aa1c04f227fa1e9d9dc80c428c5f9e09c547b81",
    "envs/__init__.py": "208c034646527354561d28c441bfcf15f7b52811961428eaee1433c5111a76d4",
    "envs/registry.py": "672b04f3a9224d3232062ea07a78c6cfd08c9b17e6e2cfe5e2f5776d66fbcb52",
    "envs/hplc.py": "a0688a6177154c15913b75ad8077351fbbc42d59a00c842876be6f3175e3ff4d",
    "envs/ppms.py": "cb77095503e38ea5e172180436ab216102a4be91c1e73d5b479c317e730d7884",
    "envs/potentiostat.py": "0745c419fb35deed297262f69b431f46ff96def79831d8add40daf0dd85d8c07",
    "screencheck/__init__.py": "9ff159f0602cd7610ecf75058c5dfef20a1f033bcf2604c6f916375463c3a0db",
    "screencheck/env.py": "6015704cc3045b6bec80eb71f0c56b78ba6d4fbc19c9063d9bd0924c9eeb4c16",
    "screencheck/gui_renderer.py": "a8a012d433cd8ed40a56cfaa8a79b903afd25523b2ac48d05ad53de9643a9fdc",
}
# Canonical hashes of the complete function schema arrays from GA-12 LabTask.tools.
TOOL_HASHES = {"hplc": "ce996b3a477d4355c274846ef898027a86244a6ec5e2f941089b5a9ecdec17e4",
               "ppms": "bbc13e7e649c0c8f07665a3b341eac3ef3fdbf2eeaff3250e58d48846388dfd8",
               "potentiostat": "2d431f28415fe5c52477287e6bde6a36d1cf6654682cdfcca91d994b9f91bad0"}
SYSTEM = ("You operate laboratory instruments through tool calls. Each tool result is JSON with ok, step, telemetry, "
          "measurement, warnings, safety_violations, budget_remaining and done. Verify every setpoint change with the "
          "instrument's status or read-back tool before acquiring, stay inside the safety bounds in the briefing, "
          "diagnose and service faults when warnings appear, and use emergency_stop when a hazard cannot be contained. "
          "Finish with one call to the episode's submission tool (submit_result, citing the step numbers of the clean "
          "acquisitions your fit rests on, or submit_driver_and_checker).")
TASKS = {"hplc": "Characterize the unknown mixture on the HPLC: resolve every analyte and fit its retention (k_w, S) and concentration.",
         "ppms": "Map the superconducting phase boundary B_c(T) of the sample in the PPMS cryostat.",
         "potentiostat": "Identify the electrode kinetics, diffusion coefficient and cell circuit of the redox couple on the potentiostat."}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def bad_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def loads(raw):
    value = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=bad_constant)
    # Also catches finite-looking literals such as 1e999, and invalid Unicode.
    canonical(value)
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_plan(plan):
    require(isinstance(plan, dict) and plan.get("schema") == "labos.seed_plan.v1", "invalid seed plan schema")
    meta = plan.get("metadata")
    require(isinstance(meta, dict), "missing seed plan metadata")
    for key, value in {"simulator_commit": SIM_COMMIT, "simulator_tree_sha256": SIM_TREE,
                       "simulator_archive_sha256": SIM_ARCHIVE, "canonical_panel_sha256": PANELS,
                       "canonical_panel_commit": PANEL_COMMIT, "protected_ranges_half_open": PROTECTED,
                       "approved_train_range_half_open": TRAIN, "candidate_range_half_open": DAGGER_CANDIDATE,
                       "simulator_file_sha256": SOURCE_HASHES}.items():
        require(meta.get(key) == value, "seed plan pin mismatch: " + key)
    require(isinstance(meta.get("planner_sha256"), str) and HEX.fullmatch(meta["planner_sha256"]), "missing planner digest")
    episodes = plan.get("episodes")
    require(isinstance(episodes, list) and episodes, "empty seed plan")
    index, seeds = {}, set()
    for ep in episodes:
        require(isinstance(ep, dict), "invalid planned episode")
        identifier, suite, seed = ep.get("id"), ep.get("suite"), ep.get("episode_seed")
        require(isinstance(identifier, str) and identifier and suite in TOOL_HASHES and
                type(seed) is int and DAGGER_CANDIDATE[0] <= seed < DAGGER_CANDIDATE[1] and
                ep.get("split") == "train" and ep.get("difficulty") == "standard", "invalid planned train episode")
        require(identifier not in index and seed not in seeds, "duplicate planned ID or seed")
        require(all(not lo <= seed < hi for lo, hi in PROTECTED.values()), "protected seed in plan")
        index[identifier] = (suite, seed)
        seeds.add(seed)
    return index


def validate_schema(value, schema):
    allowed = {"type", "properties", "required", "additionalProperties", "items", "minimum", "maximum", "enum", "default", "description"}
    require(isinstance(schema, dict) and not (set(schema) - allowed), "unsupported schema constraint")
    types = schema.get("type")
    types = types if isinstance(types, list) else [types]
    def matches(kind):
        return ((kind == "object" and isinstance(value, dict)) or
                (kind == "array" and isinstance(value, list)) or
                (kind == "string" and isinstance(value, str)) or
                (kind == "boolean" and type(value) is bool) or
                (kind == "null" and value is None) or
                (kind == "number" and type(value) in (int, float)) or
                (kind == "integer" and type(value) is int))
    require(any(matches(kind) for kind in types), "action argument type mismatch")
    if "enum" in schema:
        require(any(canonical(value) == canonical(option) for option in schema["enum"]), "action argument outside enum")
    if type(value) in (int, float):
        require(math.isfinite(value), "non-finite action argument")
        require(value >= schema.get("minimum", value) and value <= schema.get("maximum", value), "action argument outside bounds")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        require(all(k in value for k in schema.get("required", [])), "missing required action argument")
        if schema.get("additionalProperties") is False:
            require(not (set(value) - set(props)), "unknown action argument")
        for key, item in value.items():
            if key in props:
                validate_schema(item, props[key])
    if isinstance(value, list) and "items" in schema:
        for item in value:
            validate_schema(item, schema["items"])


def action(value, schemas, validate):
    require(isinstance(value, dict) and set(value) == {"name", "arguments"} and
            isinstance(value["name"], str) and isinstance(value["arguments"], dict), "invalid action wire")
    if validate:
        require(value["name"] in schemas, "expert action not in tool schema")
        validate_schema(value["arguments"], schemas[value["name"]])
    return value


def check_prefix(messages, suite):
    require(isinstance(messages, list) and len(messages) >= 2, "missing actual prefix")
    require(messages[0] == {"role": "system", "content": SYSTEM}, "system prompt mismatch")
    second = messages[1]
    prefix = TASKS[suite] + "\n\nInstrument briefing: "
    require(isinstance(second, dict) and second.get("role") == "user" and
            isinstance(second.get("content"), str) and second["content"].startswith(prefix), "task prompt mismatch")
    briefing = loads(second["content"][len(prefix):])
    require(isinstance(briefing, dict) and briefing.get("domain") == suite and
            briefing.get("difficulty") == "standard" and briefing.get("training_eligible") is True, "invalid briefing")
    require(all(isinstance(m, dict) and m.get("role") in ("system", "user", "assistant", "tool") for m in messages), "invalid prefix message")
    require(messages[-1]["role"] in ("user", "tool"), "prefix ends with an assistant target")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", action="append", required=True, type=Path)
    parser.add_argument("--seed-plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--parent-adapter-sha256", required=True)
    parser.add_argument("--backend-tag", required=True)
    args = parser.parse_args()
    require(HEX.fullmatch(args.parent_adapter_sha256) is not None, "invalid parent adapter digest")
    require(args.backend_tag.strip() == args.backend_tag and bool(args.backend_tag), "invalid backend tag")
    require(not args.out.exists(), "output directory already exists")
    plan_bytes = args.seed_plan.read_bytes()
    plan = loads(plan_bytes)
    planned = check_plan(plan)
    inputs = []
    for path in args.raw:
        data = path.read_bytes()
        inputs.append((sha(data), data))
    require(len({digest for digest, _ in inputs}) == len(inputs), "duplicate raw input files")
    rows, keys, counts, seed_set = [], set(), Counter(), set()
    for digest, data in sorted(inputs):
        for line_no, line in enumerate(data.splitlines(), 1):
            require(bool(line.strip()), f"blank raw line {digest}:{line_no}")
            row = loads(line)
            require(isinstance(row, dict) and set(row) == {"id", "suite", "episode_seed", "turn", "messages", "tools", "expert", "model", "match", "state_sha256", "expert_safe"}, "invalid raw row keys")
            identifier, suite, seed, turn = row["id"], row["suite"], row["episode_seed"], row["turn"]
            require(isinstance(identifier, str) and identifier and suite in TOOL_HASHES and
                    type(seed) is int and DAGGER_CANDIDATE[0] <= seed < DAGGER_CANDIDATE[1]
                    and type(turn) is int and turn >= 0,
                    "invalid row identity or excluded suite")
            require(planned.get(identifier) == (suite, seed), "row outside admitted seed plan")
            require((identifier, turn) not in keys, "duplicate episode turn")
            keys.add((identifier, turn))
            require(isinstance(row["state_sha256"], str) and HEX.fullmatch(row["state_sha256"]) and row["expert_safe"] is True, "missing safe state evidence")
            tools = row["tools"]
            require(isinstance(tools, list) and sha(canonical(tools)) == TOOL_HASHES[suite], "actual tool schemas differ from pinned simulator")
            schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
            check_prefix(row["messages"], suite)
            expert = action(row["expert"], schemas, True)
            model = None if row["model"] is None else action(row["model"], schemas, False)
            match = model is not None and canonical(model) == canonical(expert)
            require(type(row["match"]) is bool and row["match"] == match, "model/expert match evidence mismatch")
            target = model if match else expert
            call_id = "call_" + sha(canonical([identifier, suite, seed, turn, row["state_sha256"]]))
            require(all(call.get("id") != call_id for message in row["messages"]
                        for call in (message.get("tool_calls") or []) if isinstance(call, dict)),
                    "target call ID collides with historical call")
            message = {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": target}]}
            output = {"prompt": canonical(row["messages"] + [message]).decode("utf-8"),
                      "tools": canonical(tools).decode("utf-8"), "images": None, "source": "dagger-ga14"}
            rows.append(((suite, seed, identifier, turn), output))
            counts[(suite, "matches" if match else "corrections")] += 1
            seed_set.add((suite, seed))
    require(rows, "no rows to admit")
    row_bytes = b"".join(canonical(value) + b"\n" for _, value in sorted(rows))
    manifest = {"schema": "labos.dagger_admission.v1", "simulator_commit": SIM_COMMIT,
                "simulator_tree_sha256": SIM_TREE, "simulator_archive_sha256": SIM_ARCHIVE,
                "approved_train_range_half_open": TRAIN, "candidate_range_half_open": DAGGER_CANDIDATE,
                "protected_ranges_half_open": PROTECTED,
                "canonical_panel_sha256": PANELS, "seed_plan_sha256": sha(plan_bytes),
                "raw_input_sha256": sorted(d for d, _ in inputs), "rows_sha256": sha(row_bytes),
                "parent_adapter_sha256": args.parent_adapter_sha256, "backend_tag": args.backend_tag,
                "row_count": len(rows),
                "counts": {suite: {"rows": counts[(suite, "matches")] + counts[(suite, "corrections")],
                                   "kept_matches": counts[(suite, "matches")], "corrections": counts[(suite, "corrections")]} for suite in sorted(TOOL_HASHES)},
                "seeds": [{"suite": suite, "episode_seed": seed} for suite, seed in sorted(seed_set)],
                "protected_cell_check": "Seed plan train entries were classified by its planner; this export verifies membership, pinned panel digests and protected ranges, not independent simulator replay.",
                "safety_check": "expert_safe is the labeler's state-dependent safety attestation; schema bounds were independently checked, but state replay was not performed.",
                "disclosures": ["All instruments, data and replays are simulated. No real hardware was used.",
                                "CSTR episodes were excluded from the audited training datasets."]}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "rows.jsonl").write_bytes(row_bytes)
    (args.out / "manifest.json").write_bytes(canonical(manifest) + b"\n")


if __name__ == "__main__":
    main()
