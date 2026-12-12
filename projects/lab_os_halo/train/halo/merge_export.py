"""Run the pinned Halo merge and record the exact evaluated output tree.

The training archive digest and independent adapter digest must come from the
trusted runner receipt/run packet, not from the adapter being merged.
The image pin is supplied by the job's trusted run specification.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
from pathlib import Path

BASE = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
HALO_COMMIT = "14a6ce3199ce22005bd683e8f60c67391637b4bc"
MERGE_PATH = "scripts/after_training/merge_peft_adapters.py"
MERGE_SHA256 = "12d02f984a12645bae049f7ee38713fe173239386600d5c5631afed631c868ba"
WRAPPER_PATH = "train/halo/merge_export.py"
ADAPTER_FILES = {"adapter_config.json", "adapter_model.safetensors", "trainer_state.json"}
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
VERSION = re.compile(
    r"[0-9]+(?:\.[0-9]+){1,3}(?:(?:a|b|rc|\.post|\.dev)[0-9]+)?"
    r"(?:\+[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*)?\Z"
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def verify_adapter(
    adapter: Path,
    archive: Path,
    archive_sha256: str,
    expected_sha256: str,
    checkpoint_step: int | None = None,
) -> str:
    if not HEX64.fullmatch(expected_sha256) or not HEX64.fullmatch(archive_sha256):
        raise ValueError("archive and expected adapter SHA-256 must be lowercase hex")
    if checkpoint_step is not None and (type(checkpoint_step) is not int or checkpoint_step < 1):
        raise ValueError("checkpoint step must be a positive integer")
    if (
        adapter.is_symlink()
        or not adapter.is_dir()
        or archive.is_symlink()
        or not archive.is_file()
    ):
        raise ValueError("adapter and training archive must not be symlinks")
    expected_files = ADAPTER_FILES | {"sha256-manifest.json"}
    if checkpoint_step is not None:
        expected_files |= {"COMPLETE"}
    entries = list(adapter.iterdir())
    if {path.name for path in entries} != expected_files or any(
        path.is_symlink() or not path.is_file() for path in entries
    ):
        raise ValueError("adapter directory has missing, unexpected or unsafe files")
    prefix = (
        f"src/runpod-output/checkpoint-exports/checkpoint-{checkpoint_step}/"
        if checkpoint_step is not None
        else "src/runpod-output/adapter/"
    )
    with archive.open("rb") as archive_stream:
        archive_digest = hashlib.sha256()
        for block in iter(lambda: archive_stream.read(1024 * 1024), b""):
            archive_digest.update(block)
        if archive_digest.hexdigest() != archive_sha256:
            raise ValueError("training archive SHA-256 mismatch")
        archive_stream.seek(0)
        with tarfile.open(fileobj=archive_stream, mode="r:gz") as tar:
            members = set()
            archive_hashes = {}
            manifest_bytes = None
            complete_bytes = None
            for member in tar:
                if member.name.startswith(prefix):
                    name = member.name[len(prefix) :]
                    if "/" in name or not member.isfile() or name in members:
                        raise ValueError("invalid or duplicate training archive member")
                    members.add(name)
                    with tar.extractfile(member) as stream:
                        if name == "sha256-manifest.json":
                            manifest_bytes = stream.read()
                        elif name == "COMPLETE":
                            complete_bytes = stream.read()
                        else:
                            h = hashlib.sha256()
                            for block in iter(lambda: stream.read(1024 * 1024), b""):
                                h.update(block)
                            archive_hashes[name] = h.hexdigest()
            if members != expected_files:
                raise ValueError("training archive adapter files are missing or unexpected")
    if (adapter / "sha256-manifest.json").read_bytes() != manifest_bytes:
        raise ValueError("extracted adapter manifest differs from training archive")
    manifest = json.loads(manifest_bytes, object_pairs_hook=unique_object)
    expected_keys = {"sha256"} if checkpoint_step is None else {"sha256", "step"}
    if not isinstance(manifest, dict) or set(manifest) != expected_keys:
        raise ValueError("invalid training adapter manifest")
    if checkpoint_step is not None:
        if (adapter / "COMPLETE").read_bytes() != complete_bytes:
            raise ValueError("extracted checkpoint completion marker differs from training archive")
        if complete_bytes.strip() != hashlib.sha256(manifest_bytes).hexdigest().encode("ascii"):
            raise ValueError("checkpoint completion marker mismatch")
        if type(manifest["step"]) is not int or manifest["step"] != checkpoint_step:
            raise ValueError("checkpoint manifest step mismatch")
    hashes = manifest["sha256"]
    if not isinstance(hashes, dict) or set(hashes) != ADAPTER_FILES:
        raise ValueError("invalid training adapter manifest entries")
    if any(not isinstance(value, str) or not HEX64.fullmatch(value) for value in hashes.values()):
        raise ValueError("invalid training adapter manifest digest")
    if hashes["adapter_model.safetensors"] != expected_sha256:
        raise ValueError("training receipt and independent adapter SHA-256 disagree")
    for name in sorted(ADAPTER_FILES):
        if archive_hashes[name] != hashes[name]:
            raise ValueError(f"training archive adapter SHA-256 mismatch: {name}")
        path = adapter / name
        if path.is_symlink() or not path.is_file() or digest(path) != hashes[name]:
            raise ValueError(f"training adapter SHA-256 mismatch: {name}")
    if checkpoint_step is not None:
        state = json.loads(
            (adapter / "trainer_state.json").read_text(encoding="utf-8"),
            object_pairs_hook=unique_object,
        )
        if (
            not isinstance(state, dict)
            or type(state.get("global_step")) is not int
            or state["global_step"] != checkpoint_step
        ):
            raise ValueError("checkpoint trainer step mismatch")
    config = json.loads(
        (adapter / "adapter_config.json").read_text(encoding="utf-8"),
        object_pairs_hook=unique_object,
    )
    base_ref = config.get("base_model_name_or_path") if isinstance(config, dict) else None
    pinned_snapshot = "/models--" + BASE.replace("/", "--") + "/snapshots/" + REVISION
    if not isinstance(base_ref, str) or (
        base_ref != BASE and not base_ref.replace("\\", "/").endswith(pinned_snapshot)
    ):
        raise ValueError("adapter base model mismatch")
    return expected_sha256


def committed_wrapper(commit: str, expected_sha256: str) -> tuple[str, str]:
    """Check the independently supplied run-spec pins without requiring a .git directory."""
    wrapper = Path(__file__).resolve()
    root = wrapper.parents[2]
    if not HEX40.fullmatch(commit) or wrapper != root / WRAPPER_PATH:
        raise ValueError("invalid Lab OS commit or wrapper path")
    if not HEX64.fullmatch(expected_sha256) or digest(wrapper) != expected_sha256:
        raise ValueError("running merge wrapper differs from pinned source")
    return commit, expected_sha256


def run_merge(command: list[str], timeout: float, kill_after: float) -> None:
    # GNU timeout sends TERM then KILL to its process group. Keep that group in
    # the runner's session, so controller cleanup can also reach its children.
    bounded = ["timeout", "--signal=TERM", f"--kill-after={kill_after}s", f"{timeout}s", *command]
    child = subprocess.Popen(bounded, process_group=0)
    try:
        try:
            code = child.wait(timeout=timeout + kill_after + 2)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError("Halo merge exceeded its deadline") from exc
        if code in (124, 137, -signal.SIGKILL):
            raise TimeoutError("Halo merge exceeded its deadline")
        if code:
            raise subprocess.CalledProcessError(code, bounded)
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


def tree_manifest(output: Path) -> tuple[list[dict], str]:
    if output.is_symlink() or not output.is_dir():
        raise ValueError("merged output must be a real directory")
    entries = []
    for path in sorted(output.iterdir(), key=lambda item: item.name):
        if path.is_symlink() or not path.is_file() or any(c in path.name for c in "\n\r\\"):
            raise ValueError(f"invalid merged output entry: {path.name}")
        entries.append(
            {"path": path.name, "size": path.stat().st_size, "file_sha256": digest(path)}
        )
    if not entries:
        raise ValueError("merged output is empty")
    lines = "".join(f"{entry['file_sha256']}  {entry['path']}\n" for entry in entries)
    return entries, hashlib.sha256(lines.encode("utf-8")).hexdigest()


def verify_bf16(output: Path) -> None:
    # Streaming preserves source dtypes, so the command-line dtype alone is not proof.
    from safetensors import safe_open

    floating = 0
    allowed = {"BOOL", "U8", "U16", "U32", "U64", "I8", "I16", "I32", "I64"}
    for path in output.glob("*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():  # noqa: SIM118 - safe_open is not a mapping
                dtype = tensors.get_slice(name).get_dtype()
                if dtype == "BF16":
                    floating += 1
                elif dtype not in allowed:
                    raise ValueError(f"merged tensor is not bf16: {path.name}:{name} ({dtype})")
    if not floating:
        raise ValueError("merged output contains no bf16 tensors")


def merge(
    adapter: Path,
    training_archive: Path,
    training_archive_sha256: str,
    expected_adapter_sha256: str,
    output: Path,
    receipt_path: Path,
    image: str,
    timeout: int,
    kill_after: int,
    labos_commit: str,
    expected_wrapper_sha256: str,
    checkpoint_step: int | None = None,
) -> None:
    source_root = os.environ.get("HALO_SOURCE_ROOT")
    if not source_root:
        raise ValueError("HALO_SOURCE_ROOT is required")
    script = Path(source_root) / MERGE_PATH
    if script.is_symlink() or not script.is_file() or digest(script) != MERGE_SHA256:
        raise ValueError("pinned Halo merge script SHA-256 mismatch")
    if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", image):
        raise ValueError("image must be digest-qualified")
    if timeout <= 0 or kill_after <= 0:
        raise ValueError("timeout and kill-after must be positive")
    if output.exists() or output.is_symlink() or receipt_path.exists() or receipt_path.is_symlink():
        raise ValueError("merged output and receipt must not already exist")
    if receipt_path.resolve().is_relative_to(output.resolve()):
        raise ValueError("receipt must be outside the merged output tree")
    adapter_sha256 = verify_adapter(
        adapter, training_archive, training_archive_sha256, expected_adapter_sha256, checkpoint_step
    )
    commit, wrapper_sha256 = committed_wrapper(labos_commit, expected_wrapper_sha256)
    versions = {
        f"{name}_version": importlib.metadata.version(name)
        for name in ("torch", "transformers", "peft")
    }
    if any(not VERSION.fullmatch(value) for value in versions.values()):
        raise ValueError("unsupported package version string")
    run_merge(
        [
            sys.executable,
            str(script),
            "--adapter_dir",
            str(adapter),
            "--output_dir",
            str(output),
            "--base_revision",
            REVISION,
            "--dtype",
            "bfloat16",
            "--streaming",
        ],
        timeout,
        kill_after,
    )
    files, tree_hash = tree_manifest(output)
    verify_bf16(output)
    receipt = {
        "schema": "merge_receipt.v1",
        "files": files,
        "merged_tree_sha256": tree_hash,
        "output_manifest_sha256": tree_hash,
        "base_model": BASE,
        "base_revision": REVISION,
        "adapter_sha256": adapter_sha256,
        "labos_commit": commit,
        "wrapper_path": WRAPPER_PATH,
        "wrapper_sha256": wrapper_sha256,
        "halo_commit": HALO_COMMIT,
        "merge_script_path": MERGE_PATH,
        "merge_code_sha256": MERGE_SHA256,
        "image": image,
        **versions,
        "dtype": "bf16",
    }
    with receipt_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument(
        "--training-archive", type=Path, required=True, help="downloaded training output archive"
    )
    parser.add_argument(
        "--training-archive-sha256",
        required=True,
        help="archive SHA-256 from the trusted training runner receipt",
    )
    parser.add_argument(
        "--expected-adapter-sha256",
        required=True,
        help="independent expected digest from the trusted run packet",
    )
    parser.add_argument(
        "--checkpoint-step",
        type=int,
        help="select checkpoint-exports/checkpoint-N instead of the smoke adapter",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument(
        "--image", required=True, help="digest-qualified image from the run specification"
    )
    parser.add_argument(
        "--labos-commit", required=True, help="full Lab OS commit from the trusted run spec"
    )
    parser.add_argument(
        "--wrapper-sha256", required=True, help="wrapper blob SHA-256 pinned in the run spec"
    )
    parser.add_argument("--timeout", type=int, required=True, help="merge deadline in seconds")
    parser.add_argument(
        "--kill-after", type=int, default=10, help="seconds between SIGTERM and SIGKILL"
    )
    args = parser.parse_args()
    merge(
        args.adapter,
        args.training_archive,
        args.training_archive_sha256,
        args.expected_adapter_sha256,
        args.output,
        args.receipt,
        args.image,
        args.timeout,
        args.kill_after,
        args.labos_commit,
        args.wrapper_sha256,
        args.checkpoint_step,
    )


if __name__ == "__main__":
    main()
