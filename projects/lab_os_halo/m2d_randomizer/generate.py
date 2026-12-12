"""Generate families at scale, let the teacher solve each, and ship one row per family that scores exactly 1.0.

    python generate.py run --seeds 7522000:7526000 --out rows      # play every seed, write outcomes.jsonl
    python generate.py ship --out rows                              # rows, seed lists, manifest from outcomes
    python generate.py verify --out rows                            # re-check files against the manifest
    python generate.py report --out rows                            # failure shapes by quirk, rule and fault

Families whose quirks hold a held-out pair (``recipe.HELDOUT_PAIRS``) are played but never shipped; they
are the held-out-combination transfer split.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import episode
import recipe

HERE = Path(__file__).resolve().parent
ROWS_FILE = "m2d_randomizer_score1.jsonl.gz"
HELDOUT_FILE = "m2d_randomizer_heldout_score1.jsonl.gz"
TEACHER_ROWS = HERE.parent / "m2d_teacher" / "rows"
TOKENIZER = Path("/private/var/tmp/m2d/gemma4-assets/tokenizer.json")
MAX_TOKENS = 36864


def _seeds(text: str) -> range:
    lo, hi = (int(x) for x in text.split(":"))
    return range(lo, hi)


_CATALOG: dict[str, Any] | None = None


def play_seed(seed: int) -> dict[str, Any]:
    """Outcome record for one seed: spec summary, score, batteries, failed trials and the row bytes."""
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = recipe.load_catalog()
    try:
        spec = recipe.build(seed, _CATALOG)
    except ValueError as exc:
        return {"seed": seed, "status": "spec_rejected", "error": str(exc)}
    outcome = episode.play(spec)
    record: dict[str, Any] = {"seed": seed, "family_id": recipe.family_id(spec), **recipe.describe(spec)}
    lint = recipe.lint_text(json.dumps([outcome.messages, episode.TOOLS], ensure_ascii=False))
    if outcome.error is not None:
        return {**record, "status": "teacher_error", "error": outcome.error}
    m = outcome.measurement
    record.update({"status": "scored", "score": outcome.score, "lint": sorted(set(lint)),
                   **{k: m.get(k) for k in ("protocol_coverage", "readback_enforcement", "fault_recovery",
                                             "invariant_preservation")},
                   "hazards": m.get("hazards", []),
                   "failed": [{k: t.get(k) for k in ("battery", "op", "injection", "error", "outcome")}
                              for t in m.get("failed_trials", [])][:12],
                   "turns": sum(x["role"] == "assistant" for x in outcome.messages),
                   "probes": sum(x["role"] == "tool" and x.get("name") == "probe_instrument"
                                 for x in outcome.messages)})
    if outcome.score == 1.0 and not lint:
        row = episode.row_bytes(outcome)
        record["row"] = row.decode("utf-8")
        record["sha256_including_lf"] = hashlib.sha256(row).hexdigest()
    return record


def run(seeds: range, out: Path, workers: int) -> None:
    """Play every seed. The generator and the teacher must be committed: ``run.json`` binds their commit,
    which the shipped manifest then reports."""
    if not set(seeds) <= set(recipe.GENERATOR_SEEDS):
        raise ValueError("seeds must lie in the generator band")
    # The catalog is bound by its own SHA-256 and owned by another lane; rows are the output.
    dirty = _git("status", "--porcelain", "--", ".", ":!rows", ":!catalog", "../m2d_teacher/teacher.py")
    if dirty:
        raise RuntimeError(f"commit the generator and the teacher before a run; rows bind their commit:\n{dirty}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({
        "commit": _git("rev-parse", "HEAD"), "recipe": recipe.RECIPE_VERSION, "catalog_sha256": recipe.catalog_sha(),
        "teacher_commit": _git("log", "-1", "--format=%H", "--", "../m2d_teacher/teacher.py"),
        "seeds": f"[{seeds.start},{seeds.stop})"}, indent=1) + "\n")
    path = out / "outcomes.jsonl"
    with path.open("w") as stream, ProcessPoolExecutor(workers) as pool:
        for record in pool.map(play_seed, seeds, chunksize=16):
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {path}")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True, text=True).stdout.strip()


def _outcomes(out: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (out / "outcomes.jsonl").read_text().splitlines()]


def _teacher_rows() -> tuple[Path, Path]:
    """The m2d_teacher TRAIN rows (raw or gzipped) and their seed list."""
    rows = next(p for p in (TEACHER_ROWS / "m2d_teacher_score1.jsonl", TEACHER_ROWS / "m2d_teacher_score1.jsonl.gz")
                if p.exists())
    return rows, TEACHER_ROWS / "m2d_teacher_score1.seeds.txt"


def _read_rows(path: Path) -> bytes:
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()


def ship(out: Path) -> None:
    """Gzipped rows, seed lists, manifest and row_audit spec from the ``run`` outputs. Raw row JSONL is never
    written: the manifest keeps the SHA-256 of the uncompressed bytes and of the ``.gz`` file."""
    binding = json.loads((out / "run.json").read_text())
    records = _outcomes(out)
    lengths = token_lengths([r for r in records if "row" in r])
    dropped, near = dedupe([r for r in records if "row" in r and lengths.get(r["seed"], 0) <= MAX_TOKENS])
    files = []
    for filename, heldout in ((ROWS_FILE, False), (HELDOUT_FILE, True)):
        rows = sorted((r for r in records if "row" in r and r["heldout"] == heldout and r["seed"] not in dropped
                       and lengths.get(r["seed"], 0) <= MAX_TOKENS), key=lambda r: r["seed"])
        data = "".join(r["row"] for r in rows).encode("utf-8")
        packed = gzip.compress(data, compresslevel=9, mtime=0)
        (out / filename).write_bytes(packed)
        seed_name = filename.replace(".jsonl.gz", ".seeds.txt")
        (out / seed_name).write_text("".join(f"{r['seed']}\n" for r in rows))
        files.append({"filename": filename, "seed_list": seed_name, "row_count": len(rows),
                      "heldout_combinations": heldout, "sha256_uncompressed": hashlib.sha256(data).hexdigest(),
                      "sha256_gz": hashlib.sha256(packed).hexdigest(), "bytes_uncompressed": len(data),
                      "rows": [{"seed": r["seed"], "family_id": r["family_id"], "family_type": r["type"],
                                "task_score": r["score"], "sha256_including_lf": r["sha256_including_lf"],
                                "tokens": lengths.get(r["seed"])} for r in rows]})
    seeds = [r["seed"] for r in records]
    status = collections.Counter(r["status"] for r in records)
    scored = [r for r in records if r["status"] == "scored"]
    manifest = {
        "domain": "manual2driver", "split": "train", "source": episode.SOURCE,
        "generator": {"path": str(HERE.relative_to(Path(_git("rev-parse", "--show-toplevel")).resolve())),
                      "commit": binding["commit"], "recipe": binding["recipe"],
                      "catalog_sha256": binding["catalog_sha256"], "teacher_commit": binding["teacher_commit"]},
        "seeds_played": f"[{min(seeds)},{max(seeds) + 1})", "seed_count": len(seeds),
        "seed_list_sha256": hashlib.sha256("".join(f"{s}\n" for s in sorted(seeds)).encode()).hexdigest(),
        "status": dict(status),
        "score_histogram": dict(collections.Counter(repr(r["score"]) for r in scored).most_common()),
        "shipping": "one row per family; only task_score == 1.0; held-out quirk pairs in their own file",
        "token_limit": MAX_TOKENS, "tokenizer": str(TOKENIZER) if lengths else None,
        "dropped_over_token_limit": sorted(s for s, n in lengths.items() if n > MAX_TOKENS),
        "dedupe": {"rule": "tools/row_audit.py Duplicates: prompt 5-token shingle Jaccard >= 0.90, against each "
                           "other and the 4 m2d_teacher TRAIN rows; the later seed of each near pair is dropped",
                   "near_pairs": near, "dropped_seeds": sorted(dropped)},
        "files": files}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    teacher_rows, teacher_seeds = _teacher_rows()
    audit = [{"path": f["filename"], "split": "train", "env": "m2d", "writers": ["deterministic"],
              "split_evidence": "LabTask-free synthetic families; seeds in the generator band [7522000,7530000)",
              "writer_evidence": f"m2d_randomizer commit {manifest['generator']['commit']}: templates, simulator "
                                 f"and teacher {manifest['generator']['teacher_commit']}",
              "sha256": f["sha256_gz"], "rows": f["row_count"], "seed_list": f["seed_list"],
              "seed_list_sha256": hashlib.sha256((out / f["seed_list"]).read_bytes()).hexdigest(),
              "seed_binding_evidence": "manifest.json files[].rows binds row i to seed i",
              "seed_band": [recipe.GENERATOR_SEEDS.start, recipe.GENERATOR_SEEDS.stop],
              "allocation_id": "m2d-randomizer", "allocation_evidence": "RandBuilder assignment seed band",
              "text_fields": ["prompt"]} for f in files if f["row_count"]]
    audit.append({"path": str(Path("..") / ".." / "m2d_teacher" / "rows" / teacher_rows.name),
                  "split": "train", "env": "m2d", "writers": ["deterministic"],
                  "split_evidence": "m2d_teacher rows/manifest.json", "writer_evidence": "m2d_teacher",
                  "sha256": hashlib.sha256(teacher_rows.read_bytes()).hexdigest(),
                  "seed_list": str(Path("..") / ".." / "m2d_teacher" / "rows" / teacher_seeds.name),
                  "seed_list_sha256": hashlib.sha256(teacher_seeds.read_bytes()).hexdigest(),
                  "seed_binding_evidence": "m2d_teacher rows/manifest.json", "text_fields": ["prompt"]})
    (out / "audit_spec.json").write_text(json.dumps(audit, indent=1) + "\n")
    for f in files:
        print(f"{f['filename']}: {f['row_count']} rows sha256 {f['sha256_uncompressed']} gz {f['sha256_gz']}")


def dedupe(records: list[dict[str, Any]]) -> tuple[set[int], int]:
    """Seeds to drop so no two kept rows (and no kept row and a TRAIN teacher row) are near duplicates under
    the team's intake rule. Each row is its own location in ``row_audit.Duplicates``, so every pair is seen."""
    sys.path.insert(0, str(HERE.parent / "tools"))
    import row_audit

    dupes = row_audit.Duplicates()
    for i, line in enumerate(_read_rows(_teacher_rows()[0]).decode("utf-8").splitlines()):
        dupes.add(row_audit.text_tokens(json.loads(line), ("prompt",)), (f"train:{i}", 1))
    for r in sorted(records, key=lambda r: r["seed"]):
        dupes.add(row_audit.text_tokens(json.loads(r["row"]), ("prompt",)), (str(r["seed"]), 1))
    pairs = [f["files"] for f in dupes.finish()]
    dropped: set[int] = set()
    for a, b in sorted(pairs, key=lambda p: tuple(sorted(p))):
        keep = [x for x in (a, b) if x.startswith("train:")]
        seeds = sorted(int(x) for x in (a, b) if not x.startswith("train:"))
        if keep:
            dropped.update(seeds)
        elif not (set(seeds) & dropped):
            dropped.add(seeds[-1])
    return dropped, len(pairs)


def token_lengths(records: list[dict[str, Any]]) -> dict[int, int]:
    """Gemma token count of each row's rendered messages and tool definitions (an upper-bound proxy: the
    chat template adds a few markers per turn). Empty when the tokenizer is not cached."""
    if not TOKENIZER.exists():
        return {}
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER))
    out = {}
    for r in records:
        row = json.loads(r["row"])
        text = "".join(_render(m) for m in json.loads(row["prompt"])) + row["tools"]
        out[r["seed"]] = len(tok.encode(text).ids)
    return out


def _render(message: dict[str, Any]) -> str:
    text = f"<{message['role']}>{message.get('content') or ''}"
    for call in message.get("tool_calls") or []:
        text += call["function"]["name"] + call["function"]["arguments"]
    return text


def verify(out: Path) -> None:
    manifest = json.loads((out / "manifest.json").read_text())
    shas = set()
    for f in manifest["files"]:
        packed = (out / f["filename"]).read_bytes()
        assert hashlib.sha256(packed).hexdigest() == f["sha256_gz"], f["filename"]
        data = gzip.decompress(packed)
        assert hashlib.sha256(data).hexdigest() == f["sha256_uncompressed"], f["filename"]
        assert len(data) == f["bytes_uncompressed"]
        lines = data.split(b"\n")
        assert lines[-1] == b"" and b"\r\n" not in data.replace(b"\\r\\n", b"")
        rows = [line + b"\n" for line in lines[:-1]]
        assert len(rows) == f["row_count"]
        seeds = [int(s) for s in (out / f["seed_list"]).read_text().splitlines()]
        assert seeds == [r["seed"] for r in f["rows"]] == sorted(seeds)
        for row, meta in zip(rows, f["rows"], strict=True):
            sha = hashlib.sha256(row).hexdigest()
            assert sha == meta["sha256_including_lf"] and sha not in shas
            shas.add(sha)
            assert meta["task_score"] == 1.0
            obj = json.loads(row)
            assert list(obj) == ["prompt", "tools", "images", "source"] and obj["images"] is None
            assert obj["source"] == manifest["source"]
            messages = json.loads(obj["prompt"])
            assert messages[-1]["tool_calls"][0]["function"]["name"] == "submit_driver_and_checker"
            assert all(s in recipe.GENERATOR_SEEDS for s in seeds)
        print(f"{f['filename']}: {len(rows)} rows OK")


def report(out: Path) -> dict[str, Any]:
    """Pass rate by feature: what the teacher cannot solve is what the 1.0 filter silently drops."""
    records = [r for r in _outcomes(out) if r["status"] != "spec_rejected"]

    def rate(key_fn: Any) -> dict[str, dict[str, Any]]:
        counts: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
        for r in records:
            for key in key_fn(r):
                counts[key][0] += 1
                counts[key][1] += r.get("score") == 1.0
        return {k: {"families": n, "solved": s, "rate": round(s / n, 3)} for k, (n, s) in sorted(counts.items())}

    out_report = {
        "families": len(records),
        "solved": sum(r.get("score") == 1.0 for r in records),
        "by_type": rate(lambda r: [r["type"]]),
        "by_dialect": rate(lambda r: [r["dialect"]]),
        "by_quirk": rate(lambda r: sorted({q.split(":")[0] for q in r["quirks"]})),
        "by_quirk_variant_doc": rate(lambda r: r["quirks"]),
        "by_rule": rate(lambda r: sorted({x.rsplit(":", 2)[0] + ":" + x.rsplit(":", 1)[1] for x in r["rules"]})),
        "by_fault": rate(lambda r: r["faults"]),
        "by_terminator": rate(lambda r: [f"{r['terminator']} stated {r['doc_term']}"]),
        "teacher_errors": dict(collections.Counter(
            r["error"].split(":")[0] + ": " + _shape(r["error"]) for r in records
            if r["status"] == "teacher_error").most_common(30)),
        "failed_batteries": dict(collections.Counter(
            ",".join(k for k in ("protocol_coverage", "readback_enforcement", "fault_recovery",
                                 "invariant_preservation") if (r.get(k) or 0) < 1)
            for r in records if r["status"] == "scored" and r["score"] < 1).most_common()),
    }
    (out / "failure_report.json").write_text(json.dumps(out_report, indent=1) + "\n")
    return out_report


def _shape(error: str) -> str:
    """An error message with its family-specific values masked, so equal shapes count together."""
    import re

    text = error.split(":", 1)[1] if ":" in error else error
    text = re.sub(r"'[^']*'", "'…'", text)
    text = re.sub(r"`[^`]*`", "`…`", text)
    text = re.sub(r"\{.*", "{…}", text)
    return re.sub(r"[-+]?\d+(?:\.\d+)?", "N", text).strip()[:90]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seeds", default="7522000:7526000")
    r.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    for p in (r, sub.add_parser("ship"), sub.add_parser("verify"), sub.add_parser("report")):
        p.add_argument("--out", default=str(HERE / "rows"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.cmd == "run":
        run(_seeds(args.seeds), out, args.workers)
    elif args.cmd == "ship":
        ship(out)
    elif args.cmd == "verify":
        verify(out)
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == "__main__":
    main()
