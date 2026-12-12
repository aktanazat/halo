"""Audit TRAIN text, seed allocation, and provenance pins without loading model code.

All instruments, data and replays are simulated. No real hardware was used.
"""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import sys
import unicodedata

DISCLOSURE = "All instruments, data and replays are simulated. No real hardware was used."
COMPASS_BAND = (6539000, 6540000)
COMPASS_ENVS = {"cstr", "hplc", "m2d", "potentiostat", "ppms", "screencheck"}
WRITERS = {"deterministic", "stock-gemma", "qwen", "gemma-adapter"}
TEXT_FIELDS = (
    "prompt",
    "messages",
    "response",
    "completion",
    "chosen",
    "rejected",
    "text",
    "input",
    "output",
    "instruction",
    "answer",
    "conversations",
    "actions",
)
TOKEN = re.compile(r"\w+|[^\w\s]")
HANDOFF_START = re.compile(r"(?<!\w)the ")
# Normalized lengths and hashes from TRAIN fixture SHA 331977c5bcebeaff36e758c59fefc920ed2f5fc6c7b924ed828093c267b00c3b.
HANDOFF_SIGNATURES = (
    (261, "feb19735dd2a2edcb658ab6bb999b4de56bbf504a76fc231e8ed747a28fa37b3"),
    (229, "76e397050b9c07348ecfef2fb4680056843ca21e3f5b19637367974199a40573"),
    (232, "518a90a46cd266ebd86ebb4f4cec87d674cd0dd791ee2f11469c2e6137fd05dc"),
)


def has_banned_handoff(value):
    if isinstance(value, dict):
        return any(has_banned_handoff(part) for part in value.values())
    if isinstance(value, (list, tuple)):
        return any(has_banned_handoff(part) for part in value)
    if not isinstance(value, str):
        return False
    if value.lstrip().startswith(("[", "{", '"')):
        try:
            nested = json.loads(value)
        except json.JSONDecodeError:
            pass
        else:
            return has_banned_handoff(nested)
    text = " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    for match in HANDOFF_START.finditer(text):
        start = match.start()
        for size, signature in HANDOFF_SIGNATURES:
            if (
                start + size <= len(text)
                and sha256(text[start : start + size].encode()).hexdigest() == signature
            ):
                return True
    return False


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def records(path):
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        for batch in ParquetFile(path).iter_batches(batch_size=128):
            yield from batch.to_pylist()
        return
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        if path.name.removesuffix(".gz").endswith(".json"):
            rows = json.load(stream)
            if not isinstance(rows, list):
                raise ValueError(f"{path}: expected a JSON array")
            yield from rows
        else:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def seed_list(path, key="seeds"):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return [int(row["seed"]) for row in csv.DictReader(stream)]
    suffix = Path(path.stem).suffix if path.suffix == ".gz" else path.suffix
    if suffix == ".jsonl":
        values = list(records(path))
    elif suffix == ".txt":
        values = [int(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    else:
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(values, dict):
            values = values[key]
    if not isinstance(values, list):
        raise ValueError(f"{path}: expected a seed list")
    seeds = [item["seed"] if isinstance(item, dict) else item for item in values]
    if any(type(seed) is not int for seed in seeds):
        raise ValueError(f"{path}: seeds must be integers")
    return seeds


def canonical_env(label):
    if not isinstance(label, str) or not label.strip():
        raise ValueError("expected a canonical instrument environment")
    instrument = re.sub(r"[\s_-]+(?:standard|hard)$", "", label.strip().casefold())
    key = re.sub(r"[\s_-]+", "", instrument)
    if not key:
        raise ValueError("expected a canonical instrument environment")
    return {"pot": "potentiostat", "sc": "screencheck", "manual2driver": "m2d"}.get(key, key)


def reserve_roster(path, by_env):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                env = row.get("env") or row.get("suite")
                if not env:
                    raise ValueError(f"{path}: every held-out seed needs an environment")
                by_env[canonical_env(env)].add(int(row["seed"]))
    else:
        for row in records(path):
            if not row.get("env") or type(row.get("seed")) is not int:
                raise ValueError(f"{path}: held-out records need an env and integer seed")
            by_env[canonical_env(row["env"])].add(row["seed"])


def decoded(value):
    if isinstance(value, str) and value.lstrip().startswith(("[", "{")):
        try:
            return decoded(json.loads(value))
        except json.JSONDecodeError:
            pass
    if isinstance(value, list):
        return [decoded(item) for item in value]
    if isinstance(value, dict):
        return {
            key: decoded(item) for key, item in value.items() if key not in {"id", "tool_call_id"}
        }
    return value


def text_tokens(row, fields):
    values = [decoded(row[field]) for field in fields if row.get(field) not in (None, "")]
    if not values:
        raise ValueError("no selected text field")
    text = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


class Duplicates:
    """Exact 5-token shingle Jaccard with a 9/10 inclusive threshold."""

    def __init__(self):
        self.exact = {}
        self.shingle_ids = {}
        self.features = []
        self.counts = Counter()
        self.examples = defaultdict(list)

    def note(self, kind, left, right, count, ratio):
        key = (kind, min(left[0], right[0]), max(left[0], right[0]))
        self.counts[key] += count
        if len(self.examples[key]) < 3:
            self.examples[key].append({"left": left, "right": right, "jaccard": ratio})

    def add(self, tokens, location):
        fingerprint = sha256("\0".join(tokens).encode()).digest()
        if fingerprint in self.exact:
            locations = self.features[self.exact[fingerprint]][1]
            for representative, count in locations.values():
                self.note("exact", representative, location, count, 1)
        else:
            self.exact[fingerprint] = len(self.features)
            width = min(5, len(tokens))
            features = {
                self.shingle_ids.setdefault(tuple(tokens[i : i + width]), len(self.shingle_ids))
                for i in range(len(tokens) - width + 1)
            }
            locations = {}
            self.features.append((features, locations))
        representative, count = locations.get(location[0], (location, 0))
        locations[location[0]] = (representative, count + 1)

    def finish(self):
        frequency = Counter(shingle for features, _ in self.features for shingle in features)
        prefix_index = defaultdict(list)

        def order(shingle):
            return frequency[shingle], shingle

        for i, (features, locations) in enumerate(self.features):
            size = len(features)
            prefix = sorted(features, key=order)[: size // 10 + 1]
            # A qualifying pair shares a prefix token in this global order.
            candidates = {j for shingle in prefix for j in prefix_index[shingle]}
            for j in candidates:
                other, other_locations = self.features[j]
                if 10 * min(size, len(other)) < 9 * max(size, len(other)):
                    continue
                common = len(features & other)
                union = size + len(other) - common
                if 10 * common >= 9 * union:
                    for left, lcount in locations.values():
                        for right, rcount in other_locations.values():
                            self.note("near", left, right, lcount * rcount, common / union)
            for shingle in prefix:
                prefix_index[shingle].append(i)
        return [
            {"kind": key[0], "files": key[1:], "pairs": count, "examples": self.examples[key]}
            for key, count in sorted(self.counts.items())
        ]


def audit(spec_path, reserved_paths, reserved_bands=()):
    root = spec_path.parent
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    reserved = defaultdict(set)
    reserved_pins = []
    for path in reserved_paths:
        reserve_roster(path, reserved)
        reserved_pins.append({"path": str(path), "sha256": digest(path)})
    bands = defaultdict(list, {env: [COMPASS_BAND] for env in COMPASS_ENVS})
    bands["cstr"].append((6557000, 6560000))
    for env, lower, upper in reserved_bands:
        lo, hi = int(lower), int(upper)
        if not 0 <= lo < hi <= 10_000_000:
            raise ValueError(f"{env}: invalid held-out band")
        bands[canonical_env(env)].append((lo, hi))
    if not isinstance(spec, list) or not spec:
        raise ValueError("spec must be a nonempty list of file entries")
    sources = []
    seed_owners = defaultdict(dict)
    allocations = defaultdict(list)
    seen = set()
    dupes = Duplicates()
    for entry in spec:
        name = entry["path"]
        path = (root / name).resolve()
        if path in seen:
            raise ValueError(f"{name}: same input supplied twice")
        seen.add(path)
        problems = []
        if entry.get("split") not in {"train", "local-synthetic-train"} or not entry.get(
            "split_evidence"
        ):
            sources.append(
                {"path": name, "problems": ["missing TRAIN split attestation and evidence"]}
            )
            continue
        actual_sha = digest(path)
        if actual_sha != entry.get("sha256"):
            problems.append("missing or mismatched row SHA-256")
        writers = entry.get("writers", [])
        if (
            not isinstance(writers, list)
            or not writers
            or not set(writers) <= WRITERS
            or not entry.get("writer_evidence")
        ):
            problems.append("missing or unapproved writer attestation or evidence")
        elif set(writers) & {"stock-gemma", "qwen", "gemma-adapter"} and not entry.get("model_pin"):
            problems.append("missing model pin")
        if "gemma-adapter" in writers and not re.fullmatch(
            r"[0-9a-f]{64}", str(entry.get("adapter_sha256", ""))
        ):
            problems.append("missing or invalid adapter SHA-256 pin")
        env = canonical_env(entry.get("env"))
        listed = []
        if entry.get("seed_list"):
            path_seeds = root / entry["seed_list"]
            if digest(path_seeds) != entry.get("seed_list_sha256"):
                problems.append("missing or mismatched seed-list SHA-256")
            listed = seed_list(path_seeds, entry.get("seed_list_key", "seeds"))
            if not listed:
                problems.append("empty seed list")
        else:
            problems.append("missing pinned seed list")
        seeds = set(listed)
        embedded = set()
        rows = seed_rows = 0
        embedded_order = []
        handoff_count = 0
        handoff_examples = []
        fields = entry.get("text_fields", TEXT_FIELDS)
        for rows, row in enumerate(records(path), 1):
            if not isinstance(row, dict):
                raise ValueError(f"{name}:{rows}: expected a row object")
            if has_banned_handoff(row):
                handoff_count += 1
                if len(handoff_examples) < 8:
                    handoff_examples.append(rows)
            seed = row.get(entry.get("seed_field", "seed"))
            if seed is not None:
                if type(seed) is not int:
                    raise ValueError(f"{name}:{rows}: expected an integer seed")
                embedded.add(seed)
                embedded_order.append(seed)
                seed_rows += 1
            try:
                dupes.add(text_tokens(row, fields), (name, rows))
            except ValueError as exc:
                raise ValueError(f"{name}:{rows}: {exc}") from exc
        if handoff_count:
            problems.append(
                f"{handoff_count} rows contain known banned handoff text; ordinals {handoff_examples}"
            )
        if not rows:
            problems.append("empty row file")
        if seed_rows:
            if seed_rows != rows or seeds != embedded:
                problems.append("embedded seeds do not match the pinned roster")
            elif entry.get("ordered_seeds") and listed != embedded_order:
                problems.append("embedded seed order differs from the pinned row roster")
        elif not entry.get("seed_binding_evidence") or len(listed) != rows:
            problems.append("rows lack seeds and a cited one-seed-per-row positional binding")
        if rows > len(seeds) and not entry.get("seed_reuse_evidence"):
            problems.append("repeated seed windows lack lineage evidence")
        if entry.get("rows", rows) != rows:
            problems.append("row count mismatch")
        bad = sorted(
            seed
            for seed in seeds | embedded
            if not 0 <= seed < 10_000_000
            or seed in reserved[env]
            or any(lo <= seed < hi for lo, hi in bands[env])
        )
        if bad:
            problems.append(f"{len(bad)} out-of-range or held-out seeds; examples {bad[:8]}")
        if "seed_band" in entry:
            lo, hi = entry["seed_band"]
            if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi <= 10_000_000:
                raise ValueError(f"{name}: invalid seed band")
            outside = sorted(seed for seed in seeds | embedded if not lo <= seed < hi)
            if outside:
                problems.append(
                    f"{len(outside)} seeds outside declared band; examples {outside[:8]}"
                )
            for held_lo, held_hi in bands[env]:
                if max(lo, held_lo) < min(hi, held_hi):
                    problems.append(f"declared seed band overlaps holdout [{held_lo}, {held_hi})")
            held = sorted(seed for seed in reserved[env] if lo <= seed < hi)
            if held:
                problems.append(
                    f"declared seed band covers {len(held)} held-out seeds; examples {held[:8]}"
                )
            group = entry.get("allocation_id")
            if group is not None and (
                not isinstance(group, str) or not group or not entry.get("allocation_evidence")
            ):
                raise ValueError(f"{name}: allocation_id requires an evidence citation")
            for old_lo, old_hi, old_name, old_group in allocations[env]:
                if max(lo, old_lo) < min(hi, old_hi) and (group is None or group != old_group):
                    problems.append(
                        f"declared seed band overlaps independent allocation {old_name} [{old_lo}, {old_hi})"
                    )
            allocations[env].append((lo, hi, name, group))
        owners = seed_owners[env]
        overlaps = defaultdict(list)
        for seed in sorted(seeds | embedded):
            prior_paths = owners.setdefault(seed, [])
            for prior in prior_paths:
                overlaps[prior].append(seed)
            prior_paths.append(name)
        for prior, shared in overlaps.items():
            problems.append(f"{len(shared)} seeds shared with {prior}; examples {shared[:8]}")
        sources.append(
            {
                "path": name,
                "sha256": actual_sha,
                "rows": rows,
                "seeds": len(seeds),
                "seed_min": min(seeds, default=None),
                "seed_max": max(seeds, default=None),
                "problems": problems,
            }
        )
    duplicates = dupes.finish()
    for finding in duplicates:
        finding["severity"] = "WARN" if finding["kind"] == "near" else "FAIL"
    return {
        "disclosure": DISCLOSURE,
        "files": sources,
        "duplicates": duplicates,
        "reserved_seed_rosters": reserved_pins,
        "reserved_bands": dict(bands),
        "pass": not (
            any(source["problems"] for source in sources)
            or any(finding["severity"] == "FAIL" for finding in duplicates)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="JSON list of input pins and reviewed provenance")
    parser.add_argument(
        "--reserved-seeds",
        type=Path,
        action="append",
        default=[],
        help="CSV (env or suite and seed) or JSON/JSONL (env and seed)",
    )
    parser.add_argument(
        "--reserved-band",
        action="append",
        nargs=3,
        default=[],
        metavar=("ENV", "LOW", "HIGH"),
        help="add one half-open holdout band",
    )
    args = parser.parse_args()
    try:
        report = audit(args.spec, args.reserved_seeds, args.reserved_band)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    json.dump(report, sys.stdout, indent=2)
    print()
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
