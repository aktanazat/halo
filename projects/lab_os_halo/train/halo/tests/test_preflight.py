"""Preflight allows local build metadata without weakening pinned local builds."""

import hashlib
import importlib.util
import io
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "halo_preflight", Path(__file__).resolve().parents[1] / "preflight.py"
)
preflight = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    spec.loader.exec_module(preflight)
    import image_env
finally:
    sys.path.pop(0)


@pytest.mark.parametrize(
    ("expected", "actual", "accepted"),
    [
        ("3.6.0", "3.6.0+git5d72932fc5.nv26.3", True),
        ("3.6.0", "3.6.1+git5d72932fc5.nv26.3", False),
        ("3.6.0", "3.6.0rc1", False),
        ("2.11.0+cu130", "2.11.0+cu130", True),
        ("2.11.0+cu130", "2.11.0+cu128", False),
    ],
)
def test_public_version_and_explicit_local_pin(monkeypatch, expected, actual, accepted):
    fake_importlib = SimpleNamespace(
        metadata=SimpleNamespace(version=lambda _package: actual),
        import_module=lambda _module: None,
    )
    monkeypatch.setattr(preflight, "importlib", fake_importlib)
    monkeypatch.setattr(preflight, "LOCKED", {"test-package": expected})
    monkeypatch.setenv("HALO_SOURCE_ROOT", "/test/halo-src")
    monkeypatch.setattr(preflight, "configure_cuda_headers", lambda: None)
    monkeypatch.setattr(preflight, "runtime_attestation", lambda *_args: {})
    monkeypatch.setattr(preflight, "verify_gpu", lambda: "test GPU")
    if accepted:
        preflight.main()
    else:
        with pytest.raises(RuntimeError, match="expected"):
            preflight.main()


def test_header_configuration_preserves_cpath(tmp_path, monkeypatch):
    include = tmp_path / "cuda/include"
    include.mkdir(parents=True)
    (include / "cuda.h").write_text("header")
    monkeypatch.setenv("CPATH", "/existing/include")
    assert preflight.configure_cuda_headers([tmp_path / "missing", include]) == include
    assert preflight.os.environ["CPATH"] == f"{include}{preflight.os.pathsep}/existing/include"


def test_missing_header_is_fatal(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_HOME", raising=False)
    with pytest.raises(RuntimeError, match="cuda.h not found"):
        preflight.configure_cuda_headers([tmp_path])


def test_non_cuda_triton_or_fla_is_fatal():
    preflight.require_cuda_backend(SimpleNamespace(backend="cuda"))
    preflight.require_fla_cuda(SimpleNamespace(device_platform="cuda", IS_NVIDIA=True))
    with pytest.raises(RuntimeError, match="not CUDA"):
        preflight.require_cuda_backend(SimpleNamespace(backend="cpu"))
    with pytest.raises(RuntimeError, match="did not select"):
        preflight.require_fla_cuda(SimpleNamespace(device_platform="cpu", IS_NVIDIA=False))


def test_image_environment_restores_only_listed_unset_names():
    environ = {"TRITON_PTXAS_PATH": "/caller/ptxas", "HOME": "/caller"}
    process = (
        b"EP_SUPPRESS_NCCL_CHECK=1\0NCCL_P2P_LEVEL=NVL\0TORCH_CUDA_ARCH_LIST=9.0\0"
        b"TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas\0HOME=/image\0"
        b"PYTHONPATH=/workspace\0ENV=/etc/shinit_v2\0BASH_ENV=/etc/bash.bashrc\0SHELL=/bin/bash\0"
        b"RUNPOD_API_KEY=private\0HF_TOKEN=private\0PUBLIC_KEY=private\0SECRET=private\0"
        b"EP_SUPPRESS_NCCL_CHECK_EXTRA=1\0not-an-entry\0"
    )
    assert image_env.restore_image_env(environ, process) == [
        "EP_SUPPRESS_NCCL_CHECK",
        "NCCL_P2P_LEVEL",
        "TORCH_CUDA_ARCH_LIST",
    ]
    assert environ == {
        "TRITON_PTXAS_PATH": "/caller/ptxas",
        "HOME": "/caller",
        "EP_SUPPRESS_NCCL_CHECK": "1",
        "NCCL_P2P_LEVEL": "NVL",
        "TORCH_CUDA_ARCH_LIST": "9.0",
    }


def test_image_environment_permission_denied_still_executes(monkeypatch, capsys):
    def denied():
        raise PermissionError("access denied")

    monkeypatch.setattr(image_env, "Path", lambda _path: SimpleNamespace(read_bytes=denied))
    monkeypatch.setattr(image_env.sys, "platform", "linux")
    monkeypatch.setattr(image_env.sys, "argv", ["image_env.py", "command", "arg"])
    monkeypatch.setattr(image_env.os, "environ", {})
    executed = []
    monkeypatch.setattr(image_env.os, "execvp", lambda *args: executed.append(args))

    image_env.main()

    assert executed == [("command", ["command", "arg"])]
    captured = capsys.readouterr()
    assert '"image_environment_restored_names": []' in captured.out
    assert "Image environment unavailable: /proc/1/environ is unreadable" in captured.err


@pytest.mark.parametrize("process_env", [b"EP_SUPPRESS_NCCL_CHECK=1\0", b"OTHER=value\0"])
def test_image_environment_readable_pod_validation(monkeypatch, process_env):
    monkeypatch.setattr(
        image_env, "Path", lambda _path: SimpleNamespace(read_bytes=lambda: process_env)
    )
    monkeypatch.setattr(image_env.sys, "platform", "linux")
    monkeypatch.setattr(image_env.sys, "argv", ["image_env.py", "command"])
    monkeypatch.setattr(image_env.os, "environ", {})
    executed = []
    monkeypatch.setattr(image_env.os, "execvp", lambda *args: executed.append(args))

    if process_env.startswith(b"EP_SUPPRESS_NCCL_CHECK"):
        image_env.main()
        assert image_env.os.environ["EP_SUPPRESS_NCCL_CHECK"] == "1"
        assert executed == [("command", ["command"])]
    else:
        with pytest.raises(SystemExit, match="EP_SUPPRESS_NCCL_CHECK=1 is missing"):
            image_env.main()
        assert not executed


def test_image_environment_names_cover_deepep_nccl_and_triton_settings():
    required = {
        "EP_SUPPRESS_NCCL_CHECK",
        "NCCL_DEBUG",
        "NCCL_IB_DISABLE",
        "NCCL_IB_HCA",
        "NCCL_NET_GDR_LEVEL",
        "NCCL_P2P_LEVEL",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
        "TORCH_NCCL_USE_COMM_NONBLOCKING",
        "TRITON_PTXAS_PATH",
    }
    assert required <= image_env.IMAGE_ENV_NAMES
    excluded = {"PYTHONPATH", "ENV", "BASH_ENV", "SHELL", "HOME", "HF_TOKEN"}
    assert not excluded & image_env.IMAGE_ENV_NAMES
    runner_restored = ("RUNPOD_", "CUDA_", "NVIDIA_")
    assert not any(name.startswith(runner_restored) for name in image_env.IMAGE_ENV_NAMES)


def test_ptxas_selection_attests_and_exports_compiler(tmp_path, monkeypatch):
    monkeypatch.delenv("TRITON_PTXAS_PATH", raising=False)
    compiler = tmp_path / "ptxas"
    compiler.write_bytes(b"compiler")
    monkeypatch.setattr(
        preflight.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="ptxas test\n")
    )
    compiler.chmod(0o755)
    triton_file = tmp_path / "triton" / "__init__.py"
    actual = preflight.configure_ptxas(str(triton_file), [tmp_path / "missing", compiler])
    assert actual == {
        "triton_file": str(triton_file.resolve()),
        "ptxas_path": str(compiler.resolve()),
        "ptxas_sha256": hashlib.sha256(b"compiler").hexdigest(),
        "ptxas_version": "ptxas test",
    }
    assert preflight.os.environ["TRITON_PTXAS_PATH"] == str(compiler.resolve())


def test_ptxas_invalid_explicit_path_fails_without_fallback(tmp_path, monkeypatch):
    compiler = tmp_path / "ptxas"
    compiler.write_bytes(b"compiler")
    compiler.chmod(0o755)
    monkeypatch.setenv("TRITON_PTXAS_PATH", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="No executable image ptxas"):
        preflight.configure_ptxas(str(tmp_path / "triton.py"), [compiler])
    monkeypatch.setenv("TRITON_PTXAS_PATH", "")
    with pytest.raises(RuntimeError, match="No executable image ptxas"):
        preflight.configure_ptxas(str(tmp_path / "triton.py"), [compiler])


def test_runtime_attestation_records_source_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight.halo_source, "verify_source", lambda root: {"path": "hash"})
    monkeypatch.setattr(preflight.halo_source, "verify_imports", lambda root: {"cli": "path"})
    actual = preflight.runtime_attestation(tmp_path, "image@sha256:abc", "5.24.1")
    assert actual == {
        "image_ref_configured": "image@sha256:abc",
        "transformers_version": "5.24.1",
        "source_mode": f"pinned archive of image-label commit {preflight.halo_source.COMMIT}",
        "source_archive_sha256": preflight.halo_source.ARCHIVE_SHA256,
        "source_sha256": {"path": "hash"},
        "source_imports": {"cli": "path"},
        "source_volume_reference": "14a6ce:agent-docs/infrastructure/runpod.md:59-61",
    }


def test_shadowed_workspace_uses_verified_archive_and_imports(tmp_path, monkeypatch):
    module = preflight.halo_source
    files = {
        "halo/__init__.py": b"",
        "halo/configs/parser.py": b"parser",
        "scripts/cli_arguments.py": b"",
        "scripts/training/sft.py": b"trainer",
        "scripts/after_training/merge_peft_adapters.py": b"merge",
    }
    archive = tmp_path / "halo.tar"
    with tarfile.open(archive, "w", pax_headers={"comment": module.COMMIT}) as bundle:
        for name, contents in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(contents)
            bundle.addfile(member, io.BytesIO(contents))
    pin = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(module, "ARCHIVE_SHA256", pin)
    monkeypatch.setattr(
        module,
        "SOURCE_HASHES",
        {name: hashlib.sha256(files[name]).hexdigest() for name in module.SOURCE_HASHES},
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    root = workspace / "job/halo-src"
    assert module.prepare(archive, root, pin, module.COMMIT) == root
    names = ("halo", "scripts", "scripts.cli_arguments")
    previous = {name: sys.modules.pop(name, None) for name in names}
    try:
        monkeypatch.setattr(sys, "path", [str(root)])
        attestation = preflight.runtime_attestation(root, "halo@sha256:abc", "5.24.1")
        assert attestation["source_imports"]["halo"] == str(root / "halo/__init__.py")
        assert attestation["source_imports"]["scripts_paths"] == [str(root / "scripts")]
        assert attestation["source_imports"]["cli"] == str(root / "scripts/cli_arguments.py")
        assert not (workspace / "scripts").exists()
        (root / "scripts/training/sft.py").write_bytes(b"traineR")
        with pytest.raises(RuntimeError, match="source SHA-256 mismatch"):
            preflight.runtime_attestation(root, "halo@sha256:abc", "5.24.1")
    finally:
        for name in names:
            sys.modules.pop(name, None)
            if previous[name] is not None:
                sys.modules[name] = previous[name]


def test_corrupt_source_archive_fails_before_extraction(tmp_path, monkeypatch):
    archive = tmp_path / "halo.tar"
    archive.write_bytes(b"original")
    pin = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(preflight.halo_source, "ARCHIVE_SHA256", pin)
    archive.write_bytes(b"originaL")
    root = tmp_path / "halo-src"
    with pytest.raises(RuntimeError, match="archive SHA-256 mismatch"):
        preflight.halo_source.prepare(archive, root, pin, preflight.halo_source.COMMIT)
    assert not root.exists()


def test_archive_wrong_commit_fails_before_extraction(tmp_path, monkeypatch):
    archive = tmp_path / "halo.tar"
    with tarfile.open(archive, "w", pax_headers={"comment": "0" * 40}) as bundle:
        bundle.addfile(tarfile.TarInfo("placeholder"))
    pin = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(preflight.halo_source, "ARCHIVE_SHA256", pin)
    root = tmp_path / "halo-src"
    with pytest.raises(RuntimeError, match="commit metadata mismatch"):
        preflight.halo_source.prepare(archive, root, pin, preflight.halo_source.COMMIT)
    assert not root.exists()
