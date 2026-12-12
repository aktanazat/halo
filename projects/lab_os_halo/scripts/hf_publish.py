"""Inventory and guard local Hugging Face publication bundles.

All instruments, data and replays are simulated. No real hardware was used.
"""

import argparse
import contextlib
import filecmp
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))
from scripts.hf import archive_input
from submission import check_public

SCRATCH = Path("D:/dev/scratch/labos-HFExport")
# https://huggingface.co/docs/hub/storage-limits recommends files below 200 GB;
# it specifies no per-repository limit for models and datasets.
MAX_FILE = 199_999_999_999
MAX_TOTAL = None
SMALL_FILE_LIMIT = 64 * 1024 * 1024
PINNED_TEXT_SHA256 = "5c4d1e4ad5a4052d67ca14bf2b80522db1d01b682d4a7f5e1e0470e1c19222ac"
DATASET_SHA256 = PINNED_TEXT_SHA256
DATASET_ROWS = 627
TRAIN_SHARD = re.compile(r"data/train-\d{5}\.jsonl")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
BASE_MODEL = "google/gemma-4-26B-A4B-it"
BASE_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
GIT_ENV = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
GIT_ENV["GIT_NO_REPLACE_OBJECTS"] = "1"
EXHIBIT_TREE = "projects/lab_os_halo/exhibit"
REPOS = {
    "model": "davrens101/REPLACE_MODEL_REPO",
    "dataset": "davrens101/REPLACE_DATASET_REPO",
    "space": "davrens101/REPLACE_SPACE_REPO",
}
MODEL_GENERATED_FILES = {
    "README.md",
    "provenance.json",
    "checksums.sha256",
    "merge_receipt.json",
    ".gitattributes",
}
MODEL_FILES = MODEL_GENERATED_FILES | {
    "config.json",
    "generation_config.json",
    "adapter_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "chat_template.jinja",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
}
SPACE_FILES = {
    ".gitattributes",
    "LOVABLE-IMPORT.md",
    "README.md",
    "app.js",
    "console/README.md",
    "console/app.js",
    "console/data.js",
    "console/f3-data.js",
    "console/frames.js",
    "console/hero.png",
    "console/index.html",
    "console/styles.css",
    "ct-scan-a.png",
    "ct-scan-b.png",
    "driver-transcript.js",
    "fib-sem-section.png",
    "floor.js",
    "index.html",
    "mark.svg",
    "night-data.js",
    "night.css",
    "night.js",
    "optic.svg",
    "overnight-data.js",
    "overnight.js",
    "results.json",
    "sem-bokeh.png",
    "sem-particles.png",
    "style.css",
    "tem-thickness-fft.png",
    "tools/build_f3_replays.py",
    "tools/build_overnight.py",
    "tools/build_transcripts.py",
    "transcripts.js",
}
SPACE_REPLAY = re.compile(r"overnight-replays/replay-[0-9a-f]{24}\.js")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _strict_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def strict_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_strict_json_object)


def allowed_file(kind, name):
    if kind == "model":
        return name in MODEL_FILES or re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name)
    if kind == "dataset":
        return name in {"README.md", "checksums.sha256"} or TRAIN_SHARD.fullmatch(name)
    return name in SPACE_FILES or SPACE_REPLAY.fullmatch(name)


def bundle_digest(files):
    """SHA-256 of compact ASCII JSON [[relative path, file SHA-256], ...]."""
    pairs = sorted((item["path"], item["sha256"]) for item in files)
    payload = json.dumps(pairs, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def stage_bundles(paths, root):
    staged = {kind: root / kind for kind in paths}
    errors = []
    for kind, source in paths.items():
        if not source.is_dir():
            errors.append(f"{kind}: bundle directory missing")
            continue
        if unsafe_link(source):
            errors.append(f"{kind}: bundle directory unsafe")
            continue
        try:
            entries = list_entries(source)
            if any(unsafe_link(p) for p in entries):
                errors.append(f"{kind}: symlinks are forbidden")
                continue
            if any(not p.is_file() and not p.is_dir() for p in entries):
                errors.append(f"{kind}: special files are forbidden")
                continue
            shutil.copytree(source, staged[kind], symlinks=True)
        except OSError:
            errors.append(f"{kind}: staging failed")
    return staged, errors


def verify_staged(paths, bundles):
    errors = []
    for kind, path in paths.items():
        try:
            if unsafe_link(path) or not path.is_dir():
                raise ValueError("unsafe staging directory")
            entries = list_entries(path)
            if any(unsafe_link(p) or (not p.is_file() and not p.is_dir()) for p in entries):
                raise ValueError("unsafe staged entry")
            files = sorted(
                (p.relative_to(path).as_posix(), sha256(p)) for p in entries if p.is_file()
            )
            expected = sorted((f["path"], f["sha256"]) for f in bundles[kind]["files"])
            if files != expected:
                raise ValueError("staged files changed")
        except (OSError, ValueError):
            errors.append(f"{kind}: staged bundle changed after inspection")
    return errors


def archived_model_files(path):
    """Capture the extracted checkpoint bytes before staging any local bundle."""
    entries = list_entries(path)
    if any(unsafe_link(p) or (not p.is_file() and not p.is_dir()) for p in entries):
        raise ValueError("archive model contains unsafe entries")
    return {
        p.relative_to(path).as_posix(): (p.stat().st_size, sha256(p))
        for p in entries
        if p.is_file()
    }


def verify_archive_model_binding(files, archived, model_dir, raw_checkpoint):
    excluded = MODEL_GENERATED_FILES - {"merge_receipt.json"}
    model_files = {
        item["path"]: (item["bytes"], item["sha256"])
        for item in files
        if item["path"] not in excluded
    }
    archived_files = {name: value for name, value in archived.items() if name not in excluded}
    if raw_checkpoint:
        try:
            provenance = strict_json(model_dir / "provenance.json")
            if not isinstance(provenance, dict):
                raise TypeError("invalid provenance")
            text = provenance.get("checkpoint_training_metadata_utf8")
            metadata = archived_files.pop("training_metadata.json", None)
            if metadata is not None:
                if not isinstance(text, str):
                    raise ValueError("missing training metadata provenance")
                encoded = text.encode("utf-8")
                if metadata != (len(encoded), hashlib.sha256(encoded).hexdigest()):
                    raise ValueError("training metadata differs")
                tree_items = {
                    name: value
                    for name, value in archived_files.items()
                    if name != "merge_receipt.json"
                }
                tree_items["training_metadata.json"] = metadata
                lines = "".join(
                    f"{digest}  {name}\n" for name, (_, digest) in sorted(tree_items.items())
                )
                if hashlib.sha256(lines.encode("utf-8")).hexdigest() != provenance.get(
                    "checkpoint_tree_sha256"
                ):
                    raise ValueError("checkpoint tree digest differs")
            elif text is not None:
                raise ValueError("training metadata missing from archive")
        except (OSError, UnicodeError, ValueError, TypeError):
            return ["model: staged model bytes do not match verified archive"]
    if not model_files or archived_files != model_files:
        return ["model: staged model bytes do not match verified archive"]
    return []


def successful_runner_receipt(record):
    return (
        isinstance(record, dict)
        and record.get("status") == "finished"
        and type(record.get("exit_code")) is int
        and record["exit_code"] == 0
        and record.get("collection_status") == "uploaded_blob"
    )


def approval_refusals(manifest, bundles):
    if not isinstance(manifest, dict) or set(manifest) != set(REPOS):
        return ["approval manifest invalid"]
    errors = []
    for kind, bundle in bundles.items():
        expected = {"repo_id": bundle["repo_id"], "bundle_sha256": bundle["bundle_sha256"]}
        if manifest[kind] != expected:
            errors.append(f"{kind}: approval does not match repository and bundle digest")
    return errors


def check_model_structure(path, files):
    names = {item["path"] for item in files}
    errors = []
    for name in sorted(names):
        if Path(name).suffix.lower() in {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt"}:
            errors.append(f"model: pickle weights forbidden: {name}")
    if any(item["path"].endswith(".safetensors") and item["bytes"] == 0 for item in files):
        errors.append("model: safetensors weights empty")
    if not {"tokenizer.json", "tokenizer.model"} & names:
        errors.append("model: tokenizer missing")

    adapter = bool({"adapter_config.json", "adapter_model.safetensors"} & names)
    shards = {name for name in names if re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name)}
    if adapter:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if name not in names:
                errors.append(f"model: {name} missing")
        if shards or {"model.safetensors", "model.safetensors.index.json"} & names:
            errors.append("model: adapter contains full model weights")
        return errors

    if "config.json" not in names:
        errors.append("model: config.json missing")
    if "model.safetensors.index.json" not in names:
        if "model.safetensors" not in names or shards:
            errors.append("model: safetensors index missing")
        return errors
    try:
        index = json.loads((path / "model.safetensors.index.json").read_text(encoding="utf-8"))
        weights = index["weight_map"]
        if not isinstance(weights, dict) or not weights:
            raise ValueError("empty weight map")
        mapped = set()
        for name in weights.values():
            if not isinstance(name, str) or not re.fullmatch(
                r"model-\d{5}-of-\d{5}\.safetensors", name
            ):
                raise ValueError("unsafe shard path")
            mapped.add(name)
        if not shards or mapped != shards or "model.safetensors" in names:
            raise ValueError("missing or unreferenced shard")
    except (OSError, UnicodeError, ValueError, KeyError, TypeError):
        errors.append("model: invalid safetensors index or missing/unreferenced shards")
    return errors


def verify_merge_code(receipt):
    sources = (
        (ROOT, receipt["labos_commit"], receipt["wrapper_path"], receipt["wrapper_sha256"]),
        (
            Path(os.environ.get("HALO_REPO", ROOT.parent / "halo-private")),
            receipt["halo_commit"],
            receipt["merge_script_path"],
            receipt["merge_code_sha256"],
        ),
    )
    for repository, commit, path, expected in sources:
        subprocess.run(
            ["git", "-C", str(repository), "cat-file", "-e", f"{commit}^{{commit}}"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=GIT_ENV,
        )
        content = subprocess.check_output(
            ["git", "-C", str(repository), "show", f"{commit}:{path}"],
            env=GIT_ENV,
            stderr=subprocess.DEVNULL,
        )
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("merge source hash mismatch")


def check_merge_receipt(path, files):
    """Check receipt consistency; this does not authenticate its origin."""
    receipt_path = path / "merge_receipt.json"
    if unsafe_link(receipt_path) or not receipt_path.is_file():
        return ["model: merge receipt missing or unsafe"]
    try:
        receipt = strict_json(receipt_path)
        fields = {
            "schema",
            "files",
            "merged_tree_sha256",
            "base_model",
            "base_revision",
            "adapter_sha256",
            "merge_code_sha256",
            "labos_commit",
            "wrapper_path",
            "wrapper_sha256",
            "halo_commit",
            "merge_script_path",
            "image",
            "output_manifest_sha256",
            "torch_version",
            "transformers_version",
            "peft_version",
            "dtype",
        }
        if not isinstance(receipt, dict) or set(receipt) != fields:
            raise ValueError("unexpected receipt fields")
        if receipt["schema"] != "merge_receipt.v1" or receipt["dtype"] != "bf16":
            raise ValueError("receipt must describe a bf16 merge")
        if receipt["base_model"] != BASE_MODEL or receipt["base_revision"] != BASE_REVISION:
            raise ValueError("receipt base pin mismatch")
        for field in (
            "merged_tree_sha256",
            "adapter_sha256",
            "merge_code_sha256",
            "wrapper_sha256",
            "output_manifest_sha256",
        ):
            if not isinstance(receipt[field], str) or not re.fullmatch(
                r"[0-9a-f]{64}", receipt[field]
            ):
                raise ValueError("invalid receipt hash")
        if not isinstance(receipt["labos_commit"], str) or not re.fullmatch(
            r"[0-9a-f]{40}", receipt["labos_commit"]
        ):
            raise ValueError("invalid LabOS commit")
        if (
            receipt["wrapper_path"] != "train/halo/merge_export.py"
            or receipt["merge_script_path"] != "scripts/after_training/merge_peft_adapters.py"
            or receipt["halo_commit"] != "14a6ce3199ce22005bd683e8f60c67391637b4bc"
            or receipt["merge_code_sha256"]
            != "12d02f984a12645bae049f7ee38713fe173239386600d5c5631afed631c868ba"
            or not isinstance(receipt["image"], str)
            or not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", receipt["image"])
        ):
            raise ValueError("invalid merge source pins")
        verify_merge_code(receipt)
        for field in ("torch_version", "transformers_version", "peft_version"):
            if not isinstance(receipt[field], str) or not re.fullmatch(
                r"[0-9]+(?:\.[0-9]+){1,3}(?:(?:a|b|rc|\.post|\.dev)[0-9]+)?"
                r"(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?",
                receipt[field],
            ):
                raise ValueError("invalid software version")
        if not isinstance(receipt["files"], list) or not receipt["files"]:
            raise ValueError("empty receipt")
        actual = {
            item["path"]: (item["bytes"], item["sha256"])
            for item in files
            if item["path"]
            not in {
                "README.md",
                "provenance.json",
                "checksums.sha256",
                ".gitattributes",
                "merge_receipt.json",
            }
        }
        entries = {}
        for item in receipt["files"]:
            if not isinstance(item, dict) or set(item) != {"path", "size", "file_sha256"}:
                raise ValueError("invalid receipt file")
            name, size, digest = item["path"], item["size"], item["file_sha256"]
            if (
                not isinstance(name, str)
                or "/" in name
                or "\\" in name
                or ":" in name
                or name in {"", ".", ".."}
                or name in entries
                or any(ord(char) < 32 or ord(char) == 127 for char in name)
                or not isinstance(size, int)
                or isinstance(size, bool)
                or size < 0
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
            ):
                raise ValueError("unsafe receipt file")
            entries[name] = (size, digest)
        if entries != actual:
            raise ValueError("receipt files differ from merged bundle")
        lines = "".join(f"{entries[name][1]}  {name}\n" for name in sorted(entries))
        if (
            hashlib.sha256(lines.encode("utf-8")).hexdigest() != receipt["merged_tree_sha256"]
            or receipt["output_manifest_sha256"] != receipt["merged_tree_sha256"]
        ):
            raise ValueError("receipt tree hash mismatch")
        provenance = strict_json(path / "provenance.json")
        if (
            provenance.get("merged_tree_sha256") != receipt["merged_tree_sha256"]
            or provenance.get("merge_receipt_sha256") != sha256(receipt_path)
            or provenance.get("expected_adapter_sha256") != receipt["adapter_sha256"]
            or provenance.get("expected_labos_commit") != receipt["labos_commit"]
            or provenance.get("expected_halo_commit") != receipt["halo_commit"]
            or provenance.get("merge_receipt_matches_files") is not True
        ):
            raise ValueError("provenance does not bind receipt")
    except (
        OSError,
        UnicodeError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        subprocess.SubprocessError,
    ):
        return ["model: merge receipt invalid or does not match merged tree"]
    return []


def check_model_manifest(path, files, *, judge_manifest_sha256=None):
    errors = []
    provenance = path / "provenance.json"
    if not provenance.is_file() or unsafe_link(provenance):
        errors.append("model: provenance.json missing or unsafe")
    else:
        try:
            data = strict_json(provenance)
            if (
                not isinstance(data, dict)
                or data.get("base_model") != BASE_MODEL
                or data.get("base_revision") != BASE_REVISION
                or not isinstance(data.get("checkpoint_tree_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", data["checkpoint_tree_sha256"])
                or "trainer_commit" not in data
                or (
                    data["trainer_commit"] is not None
                    and (
                        not isinstance(data["trainer_commit"], str)
                        or not re.fullmatch(r"[0-9a-f]{40}", data["trainer_commit"])
                    )
                )
            ):
                raise ValueError("missing or invalid pinned provenance")
            if judge_manifest_sha256 is None:
                if (
                    data.get("expected_text_data_sha256") != PINNED_TEXT_SHA256
                    or data.get("training_data_sha256") not in (None, PINNED_TEXT_SHA256)
                ):
                    raise ValueError("invalid Run A provenance pin")
            elif (
                data.get("judge_dataset_manifest_sha256") != judge_manifest_sha256
                or {"expected_text_data_sha256", "training_data_sha256"} & data.keys()
            ):
                raise ValueError("provenance does not bind the judge dataset manifest")
        except (OSError, UnicodeError, ValueError):
            errors.append("model: provenance.json invalid")

    manifest = path / "checksums.sha256"
    if not manifest.is_file() or unsafe_link(manifest):
        return errors + ["model: checksums.sha256 missing or unsafe"]
    expected = {f["path"]: f["sha256"] for f in files if f["path"] != "checksums.sha256"}
    try:
        text = manifest.read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        entries = {}
        names = []
        for line in lines:
            match = re.fullmatch(r"([0-9a-f]{64}) [ *]([^\r\n]+)\n", line)
            if not match:
                raise ValueError("invalid checksum line")
            digest, name = match.groups()
            parts = name.split("/")
            if (
                name.startswith("/")
                or "\\" in name
                or any(part in ("", ".", "..") for part in parts)
                or any(ord(c) < 32 or ord(c) == 127 for c in name)
                or ":" in name
                or name == "checksums.sha256"
                or name in entries
            ):
                raise ValueError("unsafe or duplicate checksum path")
            entries[name] = digest
            names.append(name)
        if names != sorted(names) or entries != expected:
            raise ValueError("checksums do not cover the bundle")
    except (OSError, UnicodeError, ValueError):
        errors.append("model: checksums.sha256 invalid")
    return errors


def unsafe_link(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def list_entries(root):
    """List entries without descending through symlinks or junctions."""
    pending, entries = [root], []
    while pending:
        for path in pending.pop().iterdir():
            entries.append(path)
            if not unsafe_link(path) and path.is_dir():
                pending.append(path)
    return entries


def extract_exhibit_archive(commit, destination):
    """Extract only the static exhibit from the pinned Git commit."""
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", f"{commit}^{{commit}}:{EXHIBIT_TREE}"],
            stdout=archive,
            stderr=subprocess.PIPE,
            env=GIT_ENV,
            check=True,
        )
        archive.seek(0)
        seen = set()
        with tarfile.open(fileobj=archive, mode="r:") as tar:
            for member in tar:
                name = member.name.rstrip("/")
                parts = name.split("/")
                if (
                    not name
                    or name in seen
                    or any(part in {"", ".", ".."} for part in parts)
                    or "\\" in name
                    or ":" in name
                    or not (member.isfile() or member.isdir())
                ):
                    raise ValueError("unsafe git archive entry")
                seen.add(name)
                target = destination.joinpath(*parts)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)


def check_space_freshness(path, source_commit):
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", source_commit or ""):
        return ["space: a full lowercase exhibit commit ID is required"]
    stale = ["space bundle differs from the pinned exhibit archive"]
    try:
        if not path.is_dir() or unsafe_link(path):
            return stale
        actual = list_entries(path)
        if any(unsafe_link(p) or (not p.is_file() and not p.is_dir()) for p in actual):
            return stale
        with tempfile.TemporaryDirectory(prefix="space-") as temp:
            canonical = Path(temp)
            extract_exhibit_archive(source_commit, canonical)
            expected = list_entries(canonical)
            actual_names = sorted((p.relative_to(path).as_posix(), p.is_dir()) for p in actual)
            expected_names = sorted((p.relative_to(canonical).as_posix(), p.is_dir()) for p in expected)
            if actual_names != expected_names or any(
                not filecmp.cmp(path / p.relative_to(canonical), p, shallow=False)
                for p in expected
                if p.is_file()
            ):
                return stale
    except (OSError, ValueError, tarfile.TarError, subprocess.SubprocessError):
        return ["space: cannot read the pinned exhibit archive"]
    return []


def check_dataset_content(path, files):
    shards = sorted(f["path"] for f in files if TRAIN_SHARD.fullmatch(f["path"]))
    if not shards:
        return ["dataset: training shards missing"]
    digest = hashlib.sha256()
    rows = 0
    try:
        for name in shards:
            with (path / name).open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    rows += 1
    except OSError:
        return ["dataset: training shards unreadable"]
    if digest.hexdigest() != DATASET_SHA256 or rows != DATASET_ROWS:
        return ["dataset: training text hash or row count does not match Run A"]
    return []


def _load_judge_dataset_manifest(path, pin, sources):
    """Load reviewed pins, never a manifest supplied as a file in the export bundle.

    judge-dataset/1 has an ordered `stages` list. Each stage has a unique
    `name`, positive `rows`, the `sha256` of its concatenated JSONL bytes, and
    ordered `shards` with `path` and `sha256` for each file. The full shard
    sequence must agree with the order of the numbered shard filenames.
    """
    # Check the independent pin before interpreting any manifest fields.
    if path is None or not SHA256_HEX.fullmatch(pin or ""):
        raise ValueError("judge route requires --judge-dataset-manifest and a lowercase SHA-256 pin")
    try:
        resolved = path.resolve()
        if unsafe_link(path) or not path.is_file() or any(
            resolved.is_relative_to(source.resolve()) for source in sources
        ):
            raise ValueError("manifest must be outside all bundles")
        with path.open("rb") as stream:
            payload = stream.read(min(os.fstat(stream.fileno()).st_size, SMALL_FILE_LIMIT) + 1)
        if len(payload) > SMALL_FILE_LIMIT or hashlib.sha256(payload).hexdigest() != pin:
            raise ValueError("manifest pin mismatch")
        manifest = json.loads(payload.decode("utf-8"), object_pairs_hook=_strict_json_object)
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"schema", "stages"}
            or manifest["schema"] != "judge-dataset/1"
            or not isinstance(manifest["stages"], list)
            or not manifest["stages"]
        ):
            raise ValueError("invalid manifest schema")
        stages = set()
        previous = ""
        for stage in manifest["stages"]:
            if (
                not isinstance(stage, dict)
                or set(stage) != {"name", "rows", "sha256", "shards"}
                or not isinstance(stage["name"], str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", stage["name"])
                or stage["name"] in stages
                or type(stage["rows"]) is not int
                or stage["rows"] < 1
                or not isinstance(stage["sha256"], str)
                or not SHA256_HEX.fullmatch(stage["sha256"])
                or not isinstance(stage["shards"], list)
                or not stage["shards"]
            ):
                raise ValueError("invalid stage schema")
            stages.add(stage["name"])
            for shard in stage["shards"]:
                if (
                    not isinstance(shard, dict)
                    or set(shard) != {"path", "sha256"}
                    or not isinstance(shard["path"], str)
                    or not TRAIN_SHARD.fullmatch(shard["path"])
                    or shard["path"] <= previous
                    or not isinstance(shard["sha256"], str)
                    or not SHA256_HEX.fullmatch(shard["sha256"])
                ):
                    raise ValueError("invalid, duplicate or unordered stage shard")
                previous = shard["path"]
    except (OSError, ValueError, RecursionError) as exc:
        raise ValueError("judge dataset manifest invalid or does not match its reviewed SHA-256") from exc
    return pin, manifest["stages"]


def _check_judge_dataset(path, files, stages):
    actual = {f["path"]: f["sha256"] for f in files if TRAIN_SHARD.fullmatch(f["path"])}
    expected = {shard["path"]: shard["sha256"] for stage in stages for shard in stage["shards"]}
    if actual != expected:
        return ["dataset: training shard set or file hashes do not match the judge manifest"]
    try:
        for index, stage in enumerate(stages, 1):
            digest = hashlib.sha256()
            rows = 0
            last_line = b""
            for shard in stage["shards"]:
                if last_line and not last_line.endswith(b"\n"):
                    return ["dataset: judge stage shards split a JSONL row boundary"]
                with (path / shard["path"]).open("rb") as stream:
                    for last_line in stream:
                        if not last_line.strip():
                            return ["dataset: judge stage contains a blank JSONL row"]
                        digest.update(last_line)
                        rows += 1
            if rows != stage["rows"] or digest.hexdigest() != stage["sha256"]:
                return [f"dataset: judge stage {index} hash or row count does not match the manifest"]
    except OSError:
        return ["dataset: training shards unreadable"]
    return []


def inspect_bundle(kind, path, model_role="primary", *, judge_manifest=None):
    result = {
        "repo_id": REPOS[kind],
        "public": False,
        "path": str(path),
        "files": [],
        "bundle_sha256": bundle_digest([]),
    }
    errors = []
    if not path.is_dir():
        return result, [f"{kind}: bundle directory missing"]
    if unsafe_link(path):
        return result, [f"{kind}: bundle directory unsafe"]
    entries = sorted(list_entries(path))
    if any(unsafe_link(p) for p in entries):
        errors.append(f"{kind}: symlinks are forbidden")
    if any(not p.is_file() and not p.is_dir() and not unsafe_link(p) for p in entries):
        errors.append(f"{kind}: special files are forbidden")
    files = [p for p in entries if p.is_file() and not unsafe_link(p)]
    names = [p.relative_to(path).as_posix() for p in files]
    for name in names:
        if not allowed_file(kind, name):
            errors.append(f"{kind}: file not in reviewed schema: {name}")
    for name, file in zip(names, files, strict=True):
        result["files"].append({"path": name, "bytes": file.stat().st_size, "sha256": sha256(file)})
    result["bundle_sha256"] = bundle_digest(result["files"])
    if kind == "model":
        pin = judge_manifest[0] if judge_manifest is not None else None
        errors.extend(check_model_manifest(path, result["files"], judge_manifest_sha256=pin))
        errors.extend(check_model_structure(path, result["files"]))
        names_set = set(names)
        adapter = bool({"adapter_config.json", "adapter_model.safetensors"} & names_set)
        if model_role == "primary":
            if adapter:
                errors.append("model: primary judge model must be merged, not an adapter")
            errors.extend(check_merge_receipt(path, result["files"]))
        elif model_role == "supplementary-adapter":
            if not adapter or "merge_receipt.json" in names_set:
                errors.append(
                    "model: supplementary bundle must be an adapter without a merge receipt"
                )
        else:
            errors.append("model: invalid model role")
    if kind == "dataset":
        if judge_manifest is None:
            errors.extend(check_dataset_content(path, result["files"]))
        else:
            pin, stages = judge_manifest
            result["judge_dataset_manifest_sha256"] = pin
            errors.extend(_check_judge_dataset(path, result["files"], stages))
    card = path / "README.md"
    if not card.is_file() or card.is_symlink():
        errors.append(f"{kind}: README.md card missing or unsafe")
    elif "TODO_OWNER" in card.read_text(encoding="utf-8"):
        errors.append(f"{kind}: card contains TODO_OWNER")
    if not {"max_file", "max_total"}.issubset(inspect.signature(check_public.check).parameters):
        result["check_public"] = "pending: HF limits API unavailable"
        errors.append(f"{kind}: check_public HF limits API pending")
    else:
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            failed = check_public.check(path, names, names, max_file=MAX_FILE, max_total=MAX_TOTAL)
        result["check_public"] = {"passed": not failed, "details": captured.getvalue().strip()}
        if failed:
            errors.append(f"{kind}: check_public failed")
    return result, errors


def plan(paths, approved, source_commit=None, model_role="primary", *, judge_manifest=None):
    bundles = {}
    errors = check_space_freshness(paths["space"], source_commit)
    for kind, path in paths.items():
        bundles[kind], failures = inspect_bundle(kind, path, model_role, judge_manifest=judge_manifest)
        errors.extend(failures)
    if not approved:
        errors.append("missing --i-have-davis-approval")
    return {"bundles": bundles, "refusals": errors}


def prepare_operations(path, files, operation_type):
    operations, metadata, large = [], [], []
    for item in files:
        source = path / item["path"]
        if unsafe_link(source) or not source.is_file():
            raise RuntimeError(f"staged file unsafe: {item['path']}")
        expected = dict(item)
        if item["bytes"] <= SMALL_FILE_LIMIT:
            with source.open("rb") as stream:
                content = stream.read(item["bytes"] + 1)
            if (
                len(content) != item["bytes"]
                or hashlib.sha256(content).hexdigest() != item["sha256"]
            ):
                raise RuntimeError(f"staged file changed: {item['path']}")
            blob = hashlib.sha1()
            blob.update(f"blob {len(content)}\0".encode("ascii"))
            blob.update(content)
            expected["git_blob_sha1"] = blob.hexdigest()
            payload = content
        else:
            if source.stat().st_size != item["bytes"] or sha256(source) != item["sha256"]:
                raise RuntimeError(f"staged file changed: {item['path']}")
            payload = str(source)
            large.append(item)
        metadata.append(expected)
        operations.append(operation_type(path_in_repo=item["path"], path_or_fileobj=payload))
    return operations, metadata, large


def verify_remote_metadata(api, repo, kind, commit_sha, files):
    expected = {item["path"]: item for item in files}
    try:
        tree = api.list_repo_tree(repo, repo_type=kind, revision=commit_sha, recursive=True)
        tree_files = [entry.path for entry in tree if getattr(entry, "size", None) is not None]
        if len(tree_files) != len(expected) or set(tree_files) != set(expected):
            raise ValueError("remote tree does not match bundle")
        info = api.get_paths_info(
            repo_id=repo, paths=list(expected), repo_type=kind, revision=commit_sha, expand=True
        )
        found = {}
        for entry in info:
            if entry.path in found:
                raise ValueError(f"duplicate remote metadata for {entry.path}")
            found[entry.path] = entry
        if set(found) != set(expected):
            raise ValueError("remote paths do not match")
        for name, item in expected.items():
            entry = found[name]
            lfs = getattr(entry, "lfs", None)
            if entry.size != item["bytes"] or (
                lfs.get("sha256") != item["sha256"]
                if lfs
                else getattr(entry, "blob_id", None) != item.get("git_blob_sha1")
                or "git_blob_sha1" not in item
            ):
                raise ValueError(f"remote metadata mismatch for {name}")
    except Exception as exc:
        raise RuntimeError(f"{repo}: verification failed at commit {commit_sha}: {exc}") from exc


def verify_large_after_upload(path, files, commit_sha):
    for item in files:
        source = path / item["path"]
        if (
            unsafe_link(source)
            or not source.is_file()
            or source.stat().st_size != item["bytes"]
            or sha256(source) != item["sha256"]
        ):
            raise RuntimeError(
                f"large staged file changed after upload at commit {commit_sha}: {item['path']}"
            )


def require_private(api, repo, kind):
    info = api.repo_info(repo, repo_type=kind)
    if getattr(info, "private", None) is not True:
        raise ValueError(f"{repo}: repository must be private before upload or publication")
    return info


def require_existing_repositories_private(api, repos):
    for kind, repo in repos.items():
        if api.repo_exists(repo, repo_type=kind):
            require_private(api, repo, kind)


def check_bootstrap_commit(api, repo, kind, initial, bootstrap):
    """Require the reviewed system initial commit and its exact regular Git blob."""
    if (
        getattr(initial, "title", None) != "initial commit"
        or getattr(initial, "message", None) != ""
        or getattr(initial, "authors", None) != ["system"]
        or not re.fullmatch(r"[0-9a-f]{40}", getattr(initial, "commit_id", "") or "")
    ):
        raise ValueError(f"{repo}: unreviewed initial commit")
    tree = list(
        api.list_repo_tree(repo, repo_type=kind, revision=initial.commit_id, recursive=True)
    )
    if len(tree) != 1 or getattr(tree[0], "path", None) != ".gitattributes":
        raise ValueError(f"{repo}: unreviewed initial tree")
    entries = api.get_paths_info(
        repo_id=repo,
        paths=[".gitattributes"],
        repo_type=kind,
        revision=initial.commit_id,
        expand=True,
    )
    if (
        len(entries) != 1
        or getattr(entries[0], "path", None) != ".gitattributes"
        or getattr(entries[0], "size", None) != bootstrap["bytes"]
        or getattr(entries[0], "blob_id", None) != bootstrap["git_blob_sha1"]
        or getattr(entries[0], "lfs", None) is not None
    ):
        raise ValueError(f"{repo}: remote metadata mismatch for bootstrap")


def require_reviewed_bootstrap(api, repo, kind, bootstrap):
    """Check the actual system initial commit before any target receives an upload."""
    head = require_private(api, repo, kind).sha
    commits = api.list_repo_commits(repo, repo_type=kind, revision=head)
    if not isinstance(commits, list) or not commits:
        raise ValueError(f"{repo}: initial history unavailable")
    check_bootstrap_commit(api, repo, kind, commits[-1], bootstrap)


def require_reviewed_history(api, repo, kind, commit_sha, metadata, bootstrap):
    """Reject other refs and any ancestor that could expose unreviewed bytes."""
    try:
        refs = api.list_repo_refs(repo, repo_type=kind, include_pull_requests=True)
        groups = [getattr(refs, name) for name in ("branches", "tags", "converts", "pull_requests")]
        if any(not isinstance(group, list) for group in groups) or not groups[0]:
            raise ValueError("incomplete repository refs")
        if any(
            getattr(ref, "target_commit", None) != commit_sha for group in groups for ref in group
        ):
            raise ValueError("repository has an unreviewed ref")
        commits = api.list_repo_commits(repo, repo_type=kind, revision=commit_sha)
        if not isinstance(commits, list) or not commits:
            raise ValueError("repository history unavailable")
        ids = [getattr(commit, "commit_id", None) for commit in commits]
        if (
            ids[0] != commit_sha
            or len(set(ids)) != len(ids)
            or any(
                not isinstance(oid, str) or not re.fullmatch(r"[0-9a-f]{40}", oid) for oid in ids
            )
        ):
            raise ValueError("invalid repository history")
        if len(commits) != 2:
            raise ValueError("unreviewed or missing initial ancestor")
        check_bootstrap_commit(api, repo, kind, commits[-1], bootstrap)
    except Exception as exc:
        raise ValueError(f"{repo}: cannot verify reviewed refs and history: {exc}") from exc


def flip_refusals(record, approval, bundles):
    if not isinstance(record, dict) or set(record) != set(REPOS) or record != approval:
        return ["public flip requires matching verification record and owner approval"]
    errors = []
    for kind, bundle in bundles.items():
        item = record.get(kind)
        if (
            not isinstance(item, dict)
            or set(item) != {"repo_id", "bundle_sha256", "commit_sha"}
            or item["repo_id"] != bundle["repo_id"]
            or item["bundle_sha256"] != bundle["bundle_sha256"]
            or not isinstance(item["commit_sha"], str)
            or not re.fullmatch(r"[0-9a-f]{40}", item["commit_sha"])
        ):
            errors.append(f"{kind}: public flip verification or approval does not match")
    return errors


def _main(argv=None, archive_evidence=None, raw_checkpoint=False):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="inventory only (default)")
    mode.add_argument(
        "--execute", action="store_true", help="upload privately after all guards pass"
    )
    mode.add_argument(
        "--publish-public", action="store_true", help="separately publish verified commits"
    )
    parser.add_argument("--i-have-davis-approval", action="store_true")
    parser.add_argument(
        "--approval-manifest",
        type=Path,
        help=(
            "JSON mapping each bundle kind to its repo_id and bundle_sha256; "
            "digest is SHA-256 of compact ASCII JSON [[path, file SHA-256], ...] "
            "sorted by path"
        ),
    )
    parser.add_argument(
        "--verification-record", type=Path, help="private-upload verification record"
    )
    parser.add_argument(
        "--flip-approval", type=Path, help="owner approval for exact public commit IDs"
    )
    parser.add_argument(
        "--bootstrap-gitattributes",
        type=Path,
        help="independently reviewed Hub system bootstrap .gitattributes bytes",
    )
    parser.add_argument(
        "--space-source-commit", help="full Git commit ID used to archive the static exhibit"
    )
    parser.add_argument(
        "--model-role", choices=("primary", "supplementary-adapter"), default="primary"
    )
    parser.add_argument(
        "--dataset-route",
        choices=("run-a", "judge"),
        default="run-a",
        help="validate legacy Run A bytes (default) or the independently pinned judge stages",
    )
    parser.add_argument(
        "--judge-dataset-manifest",
        type=Path,
        help="reviewed judge-dataset/1 JSON outside the bundles (required for judge route)",
    )
    parser.add_argument(
        "--judge-dataset-manifest-sha256",
        help="independently approved manifest SHA-256, also required in judge model provenance",
    )
    for kind, default_repo in REPOS.items():
        default = SCRATCH / ("dataset-v2" if kind == "dataset" else kind)
        parser.add_argument(f"--{kind}-dir", type=Path, default=default)
        parser.add_argument(f"--{kind}-repo", default=default_repo)
    args = parser.parse_args(argv)
    sources = {kind: getattr(args, f"{kind}_dir") for kind in REPOS}
    judge_manifest = None
    try:
        if args.dataset_route == "judge":
            judge_manifest = _load_judge_dataset_manifest(
                args.judge_dataset_manifest, args.judge_dataset_manifest_sha256, sources.values()
            )
        elif args.judge_dataset_manifest is not None or args.judge_dataset_manifest_sha256 is not None:
            raise ValueError("judge dataset manifest flags require --dataset-route judge")
    except ValueError as exc:
        print(json.dumps({"refusals": [f"dataset: {exc}"]}, indent=2))
        return 1
    actions = args.execute or args.publish_public
    early_errors = []
    bootstrap = None
    if actions:
        try:
            if args.bootstrap_gitattributes is None or unsafe_link(args.bootstrap_gitattributes):
                raise ValueError("missing reviewed bootstrap")
            data = args.bootstrap_gitattributes.read_bytes()
            if not data or len(data) > SMALL_FILE_LIMIT:
                raise ValueError("invalid reviewed bootstrap")
            bootstrap = {
                "path": ".gitattributes",
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "git_blob_sha1": hashlib.sha1(
                    f"blob {len(data)}\0".encode("ascii") + data
                ).hexdigest(),
            }
        except (OSError, ValueError):
            early_errors.append(
                "missing or invalid independently reviewed bootstrap .gitattributes"
            )
    if actions and archive_evidence is None:
        early_errors.append(
            "release requires a verified RunPod archive and successful runner receipt"
        )
    manifest = None
    if args.approval_manifest is None:
        early_errors.append("missing --approval-manifest")
    else:
        try:
            manifest = json.loads(args.approval_manifest.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict) or set(manifest) != set(REPOS):
                raise ValueError("invalid approval")
        except (OSError, UnicodeError, ValueError):
            early_errors.append("approval manifest invalid")
    if not args.i_have_davis_approval:
        early_errors.append("missing --i-have-davis-approval")
    for kind in REPOS:
        repo = getattr(args, f"{kind}_repo")
        if (
            not re.fullmatch(r"davrens101/[A-Za-z0-9][A-Za-z0-9._-]*", repo)
            or ".." in repo
            or "REPLACE_" in repo
        ):
            early_errors.append(f"{kind}: replace placeholder with a davrens101 repo ID")
    if actions and args.verification_record is None:
        early_errors.append("missing --verification-record")
    if (
        args.execute
        and args.verification_record is not None
        and (args.verification_record.exists() or unsafe_link(args.verification_record))
    ):
        early_errors.append("verification record output already exists")
    record = flip_approval = None
    if args.publish_public:
        try:
            if args.verification_record is None or args.flip_approval is None:
                raise ValueError("missing record or approval")
            record = strict_json(args.verification_record)
            flip_approval = strict_json(args.flip_approval)
        except (OSError, UnicodeError, ValueError):
            early_errors.append("public flip requires verification record and owner approval")
    if actions and early_errors:
        print(json.dumps({"refusals": early_errors}, indent=2))
        return 1
    with tempfile.TemporaryDirectory(prefix="hf-stage-") as temp:
        paths, staging_errors = stage_bundles(sources, Path(temp))
        if actions:
            preliminary = {}
            for kind, path in paths.items():
                preliminary[kind], failures = inspect_bundle(
                    kind, path, args.model_role, judge_manifest=judge_manifest
                )
                preliminary[kind]["repo_id"] = getattr(args, f"{kind}_repo")
                staging_errors.extend(failures)
            staging_errors.extend(
                verify_archive_model_binding(
                    preliminary["model"]["files"], archive_evidence, paths["model"], raw_checkpoint
                )
            )
            staging_errors.extend(approval_refusals(manifest, preliminary))
            if args.publish_public:
                staging_errors.extend(flip_refusals(record, flip_approval, preliminary))
            staging_errors.extend(verify_staged(paths, preliminary))
            if staging_errors:
                print(json.dumps({"refusals": staging_errors}, indent=2))
                return 1
        report = plan(
            paths,
            args.i_have_davis_approval,
            args.space_source_commit,
            args.model_role,
            judge_manifest=judge_manifest,
        )
        report["refusals"].extend(staging_errors)
        report["refusals"].extend(early_errors)
        for kind in REPOS:
            report["bundles"][kind]["repo_id"] = getattr(args, f"{kind}_repo")
            report["bundles"][kind]["path"] = str(sources[kind])
        if manifest is not None and isinstance(manifest, dict) and set(manifest) == set(REPOS):
            report["refusals"].extend(approval_refusals(manifest, report["bundles"]))
        if args.publish_public:
            report["refusals"].extend(flip_refusals(record, flip_approval, report["bundles"]))
        report["refusals"].extend(verify_staged(paths, report["bundles"]))
        report["refusals"] = list(dict.fromkeys(report["refusals"]))
        print(json.dumps(report, indent=2))
        if report["refusals"]:
            return 1
        if not actions:
            return 0
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

        api = HfApi()
        if args.publish_public:
            for kind, path in paths.items():
                item = record[kind]
                info = require_private(api, item["repo_id"], kind)
                if getattr(info, "sha", None) != item["commit_sha"]:
                    raise ValueError(f"{item['repo_id']}: verified commit is not the current head")
                _, metadata, large = prepare_operations(
                    path, report["bundles"][kind]["files"], CommitOperationAdd
                )
                verify_remote_metadata(api, item["repo_id"], kind, item["commit_sha"], metadata)
                require_reviewed_history(
                    api, item["repo_id"], kind, item["commit_sha"], metadata, bootstrap
                )
                verify_large_after_upload(path, large, item["commit_sha"])
            for kind, path in paths.items():
                item = record[kind]
                if (
                    getattr(require_private(api, item["repo_id"], kind), "sha", None)
                    != item["commit_sha"]
                ):
                    raise ValueError(f"{item['repo_id']}: head changed before public flip")
                _, metadata, _ = prepare_operations(
                    path, report["bundles"][kind]["files"], CommitOperationAdd
                )
                require_reviewed_history(
                    api, item["repo_id"], kind, item["commit_sha"], metadata, bootstrap
                )
                api.update_repo_settings(item["repo_id"], private=False, repo_type=kind)
            return 0

        require_existing_repositories_private(
            api, {kind: getattr(args, f"{kind}_repo") for kind in paths}
        )
        for kind in paths:
            repo = getattr(args, f"{kind}_repo")
            if not api.repo_exists(repo, repo_type=kind):
                options = {"space_sdk": "static"} if kind == "space" else {}
                api.create_repo(repo, repo_type=kind, private=True, **options)
        for kind in paths:
            require_reviewed_bootstrap(api, getattr(args, f"{kind}_repo"), kind, bootstrap)
        with args.verification_record.open("x", encoding="utf-8") as output:
            json.dump({}, output)
        verified = {}
        for kind, path in paths.items():
            repo = getattr(args, f"{kind}_repo")
            failures = verify_staged(paths, report["bundles"])
            if failures:
                raise RuntimeError("; ".join(failures))
            operations, metadata, large = prepare_operations(
                path, report["bundles"][kind]["files"], CommitOperationAdd
            )
            head = require_private(api, repo, kind).sha
            existing = api.get_paths_info(
                repo_id=repo,
                paths=[".gitattributes"],
                repo_type=kind,
                revision=head,
                expand=True,
            )
            if existing and ".gitattributes" not in {item["path"] for item in metadata}:
                if (
                    len(existing) != 1
                    or existing[0].path != ".gitattributes"
                    or existing[0].size != bootstrap["bytes"]
                    or getattr(existing[0], "blob_id", None) != bootstrap["git_blob_sha1"]
                    or getattr(existing[0], "lfs", None)
                ):
                    raise ValueError(f"{repo}: unreviewed bootstrap .gitattributes")
                operations.append(CommitOperationDelete(path_in_repo=".gitattributes"))
            require_private(api, repo, kind)
            commit = api.create_commit(
                repo_id=repo,
                repo_type=kind,
                operations=operations,
                commit_message="Upload reviewed Lab OS bundle privately",
            )
            try:
                verify_large_after_upload(path, large, commit.oid)
                verify_remote_metadata(api, repo, kind, commit.oid, metadata)
                verified[kind] = {
                    "repo_id": repo,
                    "bundle_sha256": report["bundles"][kind]["bundle_sha256"],
                    "commit_sha": commit.oid,
                }
                args.verification_record.write_text(
                    json.dumps(verified, indent=2) + "\n", encoding="utf-8"
                )
            except Exception as exc:
                raise RuntimeError(
                    f"{repo}: verification or record failed at commit {commit.oid}: {exc}"
                ) from exc
        return 0


def main(argv=None):
    archive_parser = argparse.ArgumentParser(add_help=False)
    archive_parser.add_argument("--outputs-archive", type=Path)
    archive_parser.add_argument("--receipt", type=Path)
    archive_parser.add_argument("--model-dir", type=Path)
    archive_parser.add_argument(
        "--archived-model-dir",
        type=Path,
        help="checkpoint directory in the archive when --model-dir is a local assembled bundle",
    )
    archive_parser.add_argument(
        "--archived-merge-receipt",
        type=Path,
        help="archive-relative external merge receipt for a raw archived checkpoint",
    )
    archive_parser.add_argument("--execute", action="store_true")
    archive_parser.add_argument("--publish-public", action="store_true")
    archive_args, remaining = archive_parser.parse_known_args(argv)
    if archive_args.execute:
        remaining.append("--execute")
    if archive_args.publish_public:
        remaining.append("--publish-public")
    actions = archive_args.execute or archive_args.publish_public
    if (archive_args.outputs_archive is None) != (archive_args.receipt is None):
        archive_parser.error("--outputs-archive and --receipt must be supplied together")
    if archive_args.archived_model_dir is not None and (
        archive_args.outputs_archive is None or archive_args.model_dir is None
    ):
        archive_parser.error(
            "--archived-model-dir requires archive evidence and a local --model-dir"
        )
    if archive_args.archived_merge_receipt is not None and archive_args.archived_model_dir is None:
        archive_parser.error("--archived-merge-receipt requires --archived-model-dir")
    if archive_args.outputs_archive is not None:
        if archive_args.model_dir is None:
            archive_parser.error("--model-dir must name a directory inside the archive")
        if not actions:
            with archive_input.verified_outputs(
                archive_args.outputs_archive, archive_args.receipt
            ) as root:
                checkpoint = archive_input.output_directory(
                    root, archive_args.archived_model_dir or archive_args.model_dir
                )
                if archive_args.archived_merge_receipt is not None:
                    archive_input.output_file(root, archive_args.archived_merge_receipt)
                model_dir = (
                    archive_args.model_dir if archive_args.archived_model_dir else checkpoint
                )
                return _main([*remaining, "--model-dir", str(model_dir)])
        # Use one parsed receipt for both completion and archive verification.
        record = strict_json(archive_args.receipt)
        if not successful_runner_receipt(record):
            raise ValueError("release requires a successful nonpartial RunPod runner receipt")
        with archive_input.verified_outputs(
            archive_args.outputs_archive, archive_args.receipt, record=record
        ) as root:
            selected = archive_args.archived_model_dir or archive_args.model_dir
            checkpoint = archive_input.output_directory(root, selected)
            model_dir = archive_args.model_dir if archive_args.archived_model_dir else checkpoint
            evidence = archived_model_files(checkpoint)
            if archive_args.archived_merge_receipt is not None:
                if "merge_receipt.json" in evidence:
                    raise ValueError("raw checkpoint contains an embedded merge receipt")
                receipt = archive_input.output_file(root, archive_args.archived_merge_receipt)
                evidence["merge_receipt.json"] = (receipt.stat().st_size, sha256(receipt))
            return _main(
                [*remaining, "--model-dir", str(model_dir)],
                evidence,
                archive_args.archived_merge_receipt is not None,
            )
    if archive_args.model_dir is not None:
        remaining.extend(["--model-dir", str(archive_args.model_dir)])
    return _main(remaining)


if __name__ == "__main__":
    raise SystemExit(main())
