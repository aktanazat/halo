"""Stage and attest the exact image-label Halo source on RunPod's shadowing volume."""

import hashlib
import importlib
import os
import tarfile
from pathlib import Path

COMMIT = "14a6ce3199ce22005bd683e8f60c67391637b4bc"
ARCHIVE_SHA256 = "599994818438d6a84590a616b9e50661ef9de52b54273972ac63b4ed8f094fb4"
SOURCE_HASHES = {
    "scripts/training/sft.py": "22b192b0451d3c5f1e7ab726921b18398146df791138309a5cb014b233a57ec6",
    "halo/configs/parser.py": "e2f34fffda9a267cb2e08397311dac6870e559308b749b506178fcee8a0fe569",
    "scripts/after_training/merge_peft_adapters.py": (
        "12d02f984a12645bae049f7ee38713fe173239386600d5c5631afed631c868ba"
    ),
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_source(root: Path) -> dict[str, str]:
    root = root.resolve(strict=True)
    actual = {}
    for relative, expected in SOURCE_HASHES.items():
        path = root / relative
        if not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
            raise RuntimeError(f"Halo source path escapes staged root: {relative}")
        value = digest(path)
        if value != expected:
            raise RuntimeError(f"Halo source SHA-256 mismatch: {relative}")
        actual[str(path)] = value
    return actual


def verify_imports(root: Path) -> dict[str, object]:
    root = root.resolve(strict=True)
    halo = importlib.import_module("halo")
    scripts = importlib.import_module("scripts")
    cli = importlib.import_module("scripts.cli_arguments")
    halo_file = Path(halo.__file__).resolve(strict=True)
    cli_file = Path(cli.__file__).resolve(strict=True)
    portions = [Path(value).resolve(strict=True) for value in scripts.__path__]
    if not halo_file.is_relative_to(root):
        raise RuntimeError("halo import resolved outside staged source root")
    if not portions or any(path != root / "scripts" for path in portions):
        raise RuntimeError("scripts namespace contains an unexpected source path")
    if cli_file != root / "scripts/cli_arguments.py":
        raise RuntimeError("scripts.cli_arguments resolved outside staged source root")
    return {"halo": str(halo_file), "scripts_paths": list(map(str, portions)), "cli": str(cli_file)}


def prepare(archive: Path, root: Path, archive_sha256: str, commit: str) -> Path:
    if commit != COMMIT or archive_sha256 != ARCHIVE_SHA256:
        raise RuntimeError("Halo source spec pins do not match the approved image-label source")
    with archive.open("rb") as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
        if result.hexdigest() != ARCHIVE_SHA256:
            raise RuntimeError("Halo source archive SHA-256 mismatch")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:*") as bundle:
            if bundle.pax_headers.get("comment") != COMMIT:
                raise RuntimeError("Halo source archive commit metadata mismatch")
            root.mkdir(parents=True, exist_ok=False)
            bundle.extractall(root, filter="data")
    verify_source(root)
    return root.resolve(strict=True)


def main() -> None:
    root = Path(os.environ.get("HALO_SOURCE_ROOT", str(Path.cwd().parent / "halo-src")))
    archive = Path(os.environ["HALO_SOURCE_ARCHIVE"])
    root = prepare(
        archive, root, os.environ["HALO_SOURCE_ARCHIVE_SHA256"], os.environ["HALO_SOURCE_COMMIT"]
    )
    print(root)


if __name__ == "__main__":
    main()
