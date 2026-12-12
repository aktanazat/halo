"""Publish a completed Halo checkpoint's adapter with a checksum manifest last."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def publish_bytes(source: Path, destination: Path) -> str:
    """Copy and fsync to an exclusive partial, then atomically link without replacement."""
    if destination.exists():
        raise FileExistsError(destination)
    partial = destination.with_name(destination.name + ".partial")
    digest = hashlib.sha256()
    with source.open("rb") as reader, partial.open("xb") as writer:
        for chunk in iter(lambda: reader.read(1024 * 1024), b""):
            writer.write(chunk)
            digest.update(chunk)
        writer.flush()
        os.fsync(writer.fileno())
    os.link(partial, destination)
    partial.unlink()
    return digest.hexdigest()


def publish(checkpoint: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
        source = checkpoint / name
        if not source.is_file() or source.is_symlink():
            raise FileNotFoundError(f"Required Halo checkpoint file missing: {source}")
        files[name] = publish_bytes(source, output / name)
    manifest = json.dumps({"sha256": files}, indent=2, sort_keys=True).encode() + b"\n"
    partial = output / "sha256-manifest.json.partial"
    with partial.open("xb") as writer:
        writer.write(manifest)
        writer.flush()
        os.fsync(writer.fileno())
    os.link(partial, output / "sha256-manifest.json")
    partial.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    publish(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
