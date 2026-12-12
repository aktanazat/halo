"""Validate manifest and simulator bytes before importing simulator code."""

import hashlib
import json
import shutil
from pathlib import Path

LAB_OS_COMMIT = "d5855c499ed4e601e1377a991d942e25f4689545"
LAB_OS_TREE_SHA256 = "32b834a60f7e6ed604b87fa6126e3f429e46f70614164fc861feeedcdf235ba3"
FINAL_LAB_OS_COMMIT = "7fbe2cc9d80c4d0b17606fb51d29178fd9126d38"
LAB_OS_TREE_PINS = {
    LAB_OS_COMMIT: LAB_OS_TREE_SHA256,
    FINAL_LAB_OS_COMMIT: "8a38975d3567e76273774cd4546fee1d68a0da91a418057e7da4dc6c4216e204",
}
SUITES = ("hplc", "ppms", "potentiostat", "cstr", "manual2driver", "screencheck")


def load_manifest(path, expected_sha256):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256.lower():
        raise ValueError("Manifest SHA-256 does not match the supplied pin")
    manifest = json.loads(raw)
    if manifest["grade_version"] != "upstream-v1":
        raise ValueError("Primary evaluator supports only grade_version upstream-v1")
    sampling = manifest["sampling"]
    if sampling["top_p"] is not None or sampling["temperature"] != 0:
        raise ValueError("Frozen comparison requires temperature 0 and no explicit top_p")
    ids = set()
    for episode in manifest["episodes"]:
        identifier = episode["id"]
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("Episode IDs must be nonempty and unique")
        ids.add(identifier)
        if episode["suite"] not in SUITES or type(episode["episode_seed"]) is not int:
            raise ValueError("Invalid suite or simulator seed")
        if not isinstance(episode["case"], dict):
            raise TypeError("Episode case must be an object")
        if episode["suite"] == "screencheck" and not {"app", "fault"} <= episode["case"].keys():
            raise ValueError("ScreenCheck case must name app and fault")
    if not ids:
        raise ValueError("Empty manifest")
    return manifest, digest


def source_files(root):
    root = Path(root).resolve()
    files = [root / p for p in ("evals/__init__.py", "evals/policies.py", "evals/run_baselines.py")]
    for directory in (root / "src/lab_os", root / "manuals"):
        if not directory.is_dir():
            raise ValueError(f"Missing vendored source directory: {directory}")
        files.extend(
            path
            for path in directory.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        )
    return root, files


def _source_hash(root, files, staged=False):
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        name = relative.as_posix().encode("utf-8")
        if staged and relative.parts[:2] == ("src", "lab_os"):
            path = root / "lab_os" / Path(*relative.parts[2:])
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid vendored source file: {path}")
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def check_vendored_source(root, expected):
    if expected not in LAB_OS_TREE_PINS:
        raise ValueError("No vendored source pin for the manifest Lab OS commit")
    root, files = source_files(root)
    digest = _source_hash(root, files)
    if digest != LAB_OS_TREE_PINS[expected]:
        raise ValueError("Vendored Lab OS tree SHA-256 does not match the recorded pin")
    return digest


def stage_vendored_source(root, destination, expected):
    if expected not in LAB_OS_TREE_PINS:
        raise ValueError("No vendored source pin for the manifest Lab OS commit")
    root, files = source_files(root)
    destination = Path(destination).resolve()
    logical = []
    for source in files:
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Invalid vendored source file: {source}")
        relative = source.relative_to(root)
        target = destination / relative
        if relative.parts[:2] == ("src", "lab_os"):
            target = destination / "lab_os" / Path(*relative.parts[2:])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        logical.append(destination / relative)
    digest = _source_hash(destination, logical, staged=True)
    if digest != LAB_OS_TREE_PINS[expected]:
        raise ValueError("Staged Lab OS tree SHA-256 does not match the recorded pin")
    return digest
