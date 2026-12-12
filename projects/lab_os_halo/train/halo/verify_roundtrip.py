"""Verify a downloaded RunPod output archive and the adapter inside it."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

PREFIX = "src/runpod-output/adapter/"
EXPECTED = {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json"}


def digest_stream(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def verify(archive: Path, expected_archive_sha256: str) -> dict:
    with archive.open("rb") as archive_stream:
        actual = digest_stream(archive_stream)
        if actual != expected_archive_sha256:
            raise ValueError("Downloaded Blob archive SHA-256 mismatch")
        archive_stream.seek(0)
        with tarfile.open(fileobj=archive_stream, mode="r:gz") as tar:
            members = {}
            for member in tar:
                if member.name.startswith(PREFIX):
                    name = member.name[len(PREFIX) :]
                    if "/" in name or not member.isfile() or name in members:
                        raise ValueError("Invalid or duplicate adapter archive member")
                    members[name] = member
            if set(members) != EXPECTED | {"sha256-manifest.json"}:
                raise ValueError("Adapter archive has missing or unexpected files")
            with tar.extractfile(members["sha256-manifest.json"]) as stream:
                manifest = json.load(stream)["sha256"]
            if set(manifest) != EXPECTED:
                raise ValueError("Invalid adapter manifest")
            for name in sorted(EXPECTED):
                with tar.extractfile(members[name]) as stream:
                    if digest_stream(stream) != manifest[name]:
                        raise ValueError(f"Adapter Blob roundtrip SHA-256 mismatch: {name}")
    return {"archive_sha256": actual, "adapter_sha256": manifest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--archive-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, args.archive_sha256), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
