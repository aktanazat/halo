"""Apply the preregistered v2 training exclusion without reading holdout items."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from build_manifest import check_source
from lab_os.envs.registry import make_instrument
from lab_os.screencheck.env import TRAIN_APPS


def reserved_text(suite, seed):
    if suite not in {"hplc", "ppms", "potentiostat"}:
        raise ValueError(f"Unexpected text suite: {suite}")
    env = make_instrument(suite)
    briefing = env.reset(seed, "standard")
    fault = env._schedule[4][0][1]
    if suite == "hplc":
        return fault == "pump_air_bubble" and briefing["analyte_count"] == 4
    if suite == "ppms":
        return fault == "stuck_switch_heater" and env._truth()["T_c_K"] >= 12
    return fault == "ir_overload" and env._truth()["E0_V"] >= 0.075


def reserved_gui(app, fault):
    return app in TRAIN_APPS and fault == "hidden_modal"


def filter_rows(data_path, manifest_path, out_dir, kind):
    check_source()
    if out_dir.exists():
        raise FileExistsError(out_dir)
    metadata = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    key = "filter_decision" if kind == "text" else "decision"
    metadata = [row for row in metadata if row[key] == "accepted"]
    counts = Counter()
    selected = []
    with data_path.open(encoding="utf-8") as data:
        for line, meta in zip(data, metadata, strict=True):
            if hashlib.sha256(line.encode("utf-8")).hexdigest() != meta["row_sha256"]:
                raise ValueError("Training row hash differs from manifest")
            is_reserved = (
                reserved_text(meta["suite"], meta["seed"])
                if kind == "text"
                else reserved_gui(meta["app"], meta["fault"])
            )
            counts["removed" if is_reserved else "kept"] += 1
            if not is_reserved:
                selected.append((line, meta))
    out_dir.mkdir(parents=True)
    with (
        (out_dir / "train.jsonl").open("x", encoding="utf-8", newline="\n") as data,
        (out_dir / "manifest.jsonl").open("x", encoding="utf-8", newline="\n") as manifest,
    ):
        for line, meta in selected:
            data.write(line)
            manifest.write(json.dumps(meta, ensure_ascii=False, separators=(",", ":")) + "\n")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("text", "gui"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(filter_rows(args.data, args.manifest, args.out_dir, args.kind)))


if __name__ == "__main__":
    main()
