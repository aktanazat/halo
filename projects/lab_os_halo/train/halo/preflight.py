"""Fail before downloads if the pinned Halo merge/training dependencies are unavailable."""

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import halo_source
from packaging.version import Version

# Halo uv.lock at the audited source revision; GPU image may not silently drift.
LOCKED = {
    "accelerate": "1.11.0",
    "causal-conv1d": "1.6.2.post1",
    "datasets": "5.0.1",
    "fla-core": "0.6.0",
    "flash-linear-attention": "0.6.0",
    "huggingface-hub": "1.33.0",
    "peft": "0.22.0",
    "safetensors": "0.8.0",
    "torch": "2.11.0+cu130",
    "transformers": "5.24.1",
    "triton": "3.6.0",
}


def configure_cuda_headers(candidates=None) -> Path:
    """Configure the compiler include path before importing Triton or FLA."""
    if candidates is None:
        cuda_roots = sorted(Path("/usr/local").glob("cuda*"))
        found_headers = sorted({path for root in cuda_roots for path in root.rglob("cuda.h")})
        triton_spec = importlib.util.find_spec("triton")
        triton_include = (
            Path(triton_spec.origin).parent / "backends/nvidia/include"
            if triton_spec and triton_spec.origin
            else None
        )
        print(
            json.dumps(
                {
                    "cuda_headers_under_usr_local": [str(path) for path in found_headers],
                    "triton_nvidia_include": str(triton_include) if triton_include else None,
                    "triton_nvidia_cuda_h": (
                        str(triton_include / "cuda.h")
                        if triton_include and (triton_include / "cuda.h").is_file()
                        else None
                    ),
                    "cpath_before": os.environ.get("CPATH"),
                }
            ),
            flush=True,
        )
        home = os.environ.get("CUDA_HOME")
        candidates = ([Path(home) / "include"] if home else []) + [
            Path(p) for p in os.environ.get("CPATH", "").split(os.pathsep) if p
        ]
        candidates += [Path("/usr/local/cuda/include")]
        candidates += sorted(
            Path("/usr/local").glob("cuda*/targets/x86_64-linux/include"), reverse=True
        )
        candidates += sorted(Path("/usr/local").glob("cuda-*/include"), reverse=True)
        candidates += [path.parent for path in found_headers]
        if triton_include:
            candidates.append(triton_include)
        candidates += [
            Path(sysconfig.get_path("purelib")) / "nvidia/cuda_runtime/include",
            Path("/usr/include"),
        ]
    include = next((path for path in candidates if (path / "cuda.h").is_file()), None)
    print(
        json.dumps(
            {
                "cuda_home_before": os.environ.get("CUDA_HOME"),
                "cuda_header_candidates": [str(path) for path in candidates],
                "cuda_header_include": str(include) if include else None,
            }
        ),
        flush=True,
    )
    if include is None:
        raise RuntimeError("CUDA header cuda.h not found in any configured or known include path")
    old_cpath = os.environ.get("CPATH")
    os.environ["CPATH"] = os.pathsep.join(filter(None, [str(include), old_cpath]))
    if include.parent.parent == Path("/usr/local") and include.parent.name.startswith("cuda"):
        os.environ["CUDA_HOME"] = str(include.parent)
    print(
        json.dumps({"cuda_home": os.environ.get("CUDA_HOME"), "cpath": os.environ["CPATH"]}),
        flush=True,
    )
    return include


def require_cuda_backend(target) -> None:
    if target.backend != "cuda":
        raise RuntimeError(f"Triton target is not CUDA: {target!r}")


def require_fla_cuda(hardware) -> None:
    if hardware.device_platform != "cuda" or not hardware.IS_NVIDIA:
        raise RuntimeError(f"FLA did not select NVIDIA CUDA: {hardware.device_platform}")


def configure_ptxas(triton_file: str, candidates=None) -> dict:
    """Select an existing image compiler before the first Triton kernel launch."""
    triton_path = Path(triton_file).resolve()
    configured = os.environ.get("TRITON_PTXAS_PATH")
    if candidates is None:
        candidates = [
            triton_path.parent / "backends/nvidia/bin/ptxas",
            Path("/usr/local/cuda/bin/ptxas"),
        ]
    if configured is not None:
        candidates = [Path(configured)]
    for candidate in candidates:
        candidate = Path(candidate)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            candidate = candidate.resolve()
            os.environ["TRITON_PTXAS_PATH"] = str(candidate)
            with candidate.open("rb") as compiler:
                digest = hashlib.file_digest(compiler, "sha256").hexdigest()
            version = subprocess.run(
                [str(candidate), "--version"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            return {
                "triton_file": str(triton_path),
                "ptxas_path": str(candidate),
                "ptxas_sha256": digest,
                "ptxas_version": version,
            }
    raise RuntimeError("No executable image ptxas found in configured or standard locations")


def verify_gpu() -> str:
    configure_cuda_headers()
    import torch

    available = torch.cuda.is_available()
    print(json.dumps({"torch_cuda_available": available}), flush=True)
    if not available:
        raise RuntimeError("CUDA unavailable")
    try:
        import triton
        import triton.language as tl

        print(
            json.dumps(
                {
                    "triton_file": str(Path(triton.__file__).resolve()),
                    "triton_version": importlib.metadata.version("triton"),
                }
            ),
            flush=True,
        )
        print(json.dumps({"triton_compiler": configure_ptxas(triton.__file__)}), flush=True)

        target = triton.runtime.driver.active.get_current_target()
        print(
            json.dumps({"triton_target": str(target), "triton_backend": target.backend}), flush=True
        )
        require_cuda_backend(target)

        @triton.jit
        def add_one(input_ptr, output_ptr, BLOCK: tl.constexpr):
            offsets = tl.arange(0, BLOCK)
            values = tl.load(input_ptr + offsets)
            tl.store(output_ptr + offsets, values + 1)

        values = torch.arange(4, device="cuda", dtype=torch.float32)
        output = torch.empty_like(values)
        add_one[(1,)](values, output, BLOCK=4)
        torch.cuda.synchronize()
        if not torch.equal(output, values + 1):
            raise RuntimeError("Triton add kernel returned incorrect output")
        print(json.dumps({"triton_kernel": "passed"}), flush=True)
    except Exception as exc:
        raise RuntimeError(f"Triton CUDA target or kernel check failed: {exc}") from exc

    from fla.utils import hardware

    print(
        json.dumps(
            {"fla_device_platform": hardware.device_platform, "fla_is_nvidia": hardware.IS_NVIDIA}
        ),
        flush=True,
    )
    require_fla_cuda(hardware)
    return torch.cuda.get_device_name(0)


def runtime_attestation(workspace: Path, image_ref: str, transformers_version: str) -> dict:
    """Attest the staged source, not the image tree hidden by the RunPod volume."""
    return {
        "image_ref_configured": image_ref,
        "transformers_version": transformers_version,
        "source_mode": f"pinned archive of image-label commit {halo_source.COMMIT}",
        "source_archive_sha256": halo_source.ARCHIVE_SHA256,
        "source_sha256": halo_source.verify_source(workspace),
        "source_imports": halo_source.verify_imports(workspace),
        "source_volume_reference": "14a6ce:agent-docs/infrastructure/runpod.md:59-61",
    }


def main() -> None:
    for package, expected in LOCKED.items():
        actual = importlib.metadata.version(package)
        expected_version = Version(expected)
        actual_version = Version(actual)
        if actual_version.public != expected_version.public or (
            expected_version.local is not None and actual_version != expected_version
        ):
            raise RuntimeError(f"{package}: expected {expected}, found {actual}")
    # Import origin checks can load Transformers; expose CUDA headers before any
    # transitive Triton or FLA import, even though the GPU test runs afterward.
    configure_cuda_headers()
    print(
        json.dumps(
            {
                "runtime_attestation": runtime_attestation(
                    Path(os.environ["HALO_SOURCE_ROOT"]),
                    os.environ.get("HALO_IMAGE_REF", "not supplied"),
                    importlib.metadata.version("transformers"),
                )
            }
        ),
        flush=True,
    )
    gpu = verify_gpu()
    for module in (
        "causal_conv1d",
        "peft",
        "transformers",
        "halo.checkpoint.tools.adapter_merge",
        "scripts.cli_arguments",
    ):
        importlib.import_module(module)
    print(json.dumps({"locked_dependencies": LOCKED, "gpu": gpu}), flush=True)


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1:
        if sys.argv[1] != "--" or len(sys.argv) < 3:
            raise SystemExit("usage: preflight.py [-- command [args...]]")
        os.execvp(sys.argv[2], sys.argv[2:])
