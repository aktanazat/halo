"""Consume a locally downloaded RunPod outputs archive after receipt verification."""

import hashlib
import json
import re
import shutil
import sys
import tarfile
import unicodedata
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory

_PLATFORM = sys.platform


def _object(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate RunPod JSON key")
            result[key] = value
        return result

    value = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise TypeError("invalid RunPod receipt or manifest")
    return value


def _safe_path(root, name):
    path = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or path.is_absolute()
        or not path.parts
        or any(
            part == ".." or ":" in part or PureWindowsPath(part).drive or part.rstrip(" .") != part
            for part in path.parts
        )
    ):
        raise ValueError("unsafe archive path")
    root = root.resolve()
    result = root.joinpath(*path.parts).resolve()
    if not result.is_relative_to(root):
        raise ValueError("unsafe archive path")
    return path, result


def output_directory(root, relative):
    """Resolve an explicitly named directory within the extracted outputs."""
    name = relative.as_posix() if isinstance(relative, Path) else str(relative)
    _, result = _safe_path(root, name)
    if not result.is_dir():
        raise ValueError("archive directory does not exist")
    return result


def output_file(root, relative):
    """Resolve an explicitly named regular file within the extracted outputs."""
    name = relative.as_posix() if isinstance(relative, Path) else str(relative)
    _, result = _safe_path(root, name)
    if not result.is_file() or result.is_symlink():
        raise ValueError("archive file does not exist or is not regular")
    return result


@contextmanager
def verified_outputs(archive, receipt, *, record=None):
    """Yield verified outputs, optionally using an already parsed runner receipt."""
    if _PLATFORM == "win32":
        raise RuntimeError(
            "RunPod archive extraction is not supported on Windows; use Linux or macOS"
        )
    receipt = Path(receipt)
    record = _object(receipt) if record is None else record
    if record.get("readback") != "verified":
        raise ValueError("RunPod receipt readback is not verified")
    manifest_name = record.get("blob_manifest")
    if not isinstance(manifest_name, str) or not manifest_name:
        raise ValueError("RunPod receipt lacks blob manifest")
    manifest_path = Path(manifest_name)
    if not manifest_path.is_absolute():
        manifest_path = receipt.parent / manifest_path
    manifest = _object(manifest_path)
    if (
        manifest.get("schema") != "runpod-blob-outputs/2"
        or manifest.get("readback") != "verified"
        or manifest.get("run_id") != record.get("run_id")
        or not isinstance(manifest.get("run_id"), str)
        or not re.fullmatch(r"[A-Za-z0-9_.][A-Za-z0-9_.-]{0,59}", manifest["run_id"])
        or manifest["run_id"] == "."
        or ".." in manifest["run_id"]
        or not isinstance(manifest.get("blob"), str)
        or not isinstance(manifest.get("uri"), str)
        or not isinstance(manifest.get("size"), int)
        or isinstance(manifest.get("size"), bool)
        or manifest["size"] < 0
        or not isinstance(manifest.get("sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", manifest["sha256"])
    ):
        raise ValueError("invalid or unverified RunPod blob manifest")
    with TemporaryDirectory(prefix="outputs-") as temp:
        temp = Path(temp)
        snapshot = temp / "snapshot.tar.gz"
        root = temp / "outputs"
        root.mkdir()
        digest = hashlib.sha256()
        size = 0
        with Path(archive).open("rb") as source, snapshot.open("xb") as copy:
            while block := source.read(min(1024 * 1024, manifest["size"] - size + 1)):
                size += len(block)
                if size > manifest["size"]:
                    raise ValueError("outputs archive size exceeds manifest")
                digest.update(block)
                copy.write(block)
        if size != manifest["size"] or digest.hexdigest() != manifest["sha256"]:
            raise ValueError("outputs archive size or SHA-256 mismatch")
        with tarfile.open(snapshot, mode="r:gz") as tar:
            seen = set()
            aliases = {}
            for member in tar:
                try:
                    posix, destination = _safe_path(root, member.name)
                except ValueError as exc:
                    raise ValueError("unsafe outputs archive member") from exc
                if not (member.isfile() or member.isdir()) or posix in seen:
                    raise ValueError("unsafe outputs archive member")
                seen.add(posix)
                for i in range(1, len(posix.parts) + 1):
                    parts = posix.parts[:i]
                    key = tuple(unicodedata.normalize("NFC", part).casefold() for part in parts)
                    previous = aliases.setdefault(key, parts)
                    if previous != parts:
                        raise ValueError("unsafe outputs archive member alias")
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    data = tar.extractfile(member)
                    if data is None:
                        raise ValueError("invalid outputs archive member")
                    with data, destination.open("xb") as output:
                        shutil.copyfileobj(data, output)
        yield root
