"""The launcher refuses options that would change its audited effective config."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

posix_image_process = pytest.mark.skipif(
    sys.platform == "win32", reason="Halo image launcher requires POSIX process exit propagation"
)


@pytest.fixture(autouse=True)
def image_settings(monkeypatch):
    monkeypatch.setenv("EP_SUPPRESS_NCCL_CHECK", "1")
    monkeypatch.delenv("TRITON_PTXAS_PATH", raising=False)


@posix_image_process
def test_dataset_cli_override_is_rejected():
    launch = Path(__file__).parents[1] / "launch.sh"
    result = subprocess.run(
        ["sh", str(launch), "--dataset", "other.jsonl"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "overrides are forbidden" in result.stderr


@posix_image_process
def test_dataset_bytes_must_match_pinned_hash(tmp_path):
    halo_dir = Path(__file__).resolve().parents[1]
    config = halo_dir / "sft_labos.yaml"
    input_dir = tmp_path / "runpod-input"
    input_dir.mkdir()
    (input_dir / "train.jsonl").write_text('{"wrong": true}\n')
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "HALO_CONFIG": str(config),
        "HALO_CONFIG_SHA256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "HALO_WORLD_SIZE": "2",
        "HALO_RUN_KIND": "smoke",
    }
    result = subprocess.run(
        [
            "sh",
            str(halo_dir / "launch.sh"),
            "--train-sha256",
            "5c4d1e4ad5a4052d67ca14bf2b80522db1d01b682d4a7f5e1e0470e1c19222ac",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Effective dataset digest mismatch" in result.stderr


@posix_image_process
def test_noop_verifier_cannot_launch_trainer(tmp_path):
    marker = tmp_path / "launched"
    fake_python = tmp_path / "fake-python"
    fake_python.write_text("#!/bin/sh\nexit 0\n")
    fake_python.chmod(0o755)
    fake_torchrun = tmp_path / "torchrun"
    fake_torchrun.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    fake_torchrun.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}",
        "PYTHON": str(fake_python),
        "HALO_CONFIG": "unused",
        "HALO_CONFIG_SHA256": "unused",
        "HALO_WORLD_SIZE": "2",
        "HALO_RUN_KIND": "smoke",
    }
    result = subprocess.run(
        [
            "sh",
            str(Path(__file__).resolve().parents[1] / "launch.sh"),
            "--train-sha256",
            "5c4d1e4ad5a4052d67ca14bf2b80522db1d01b682d4a7f5e1e0470e1c19222ac",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "verifier did not confirm" in result.stderr
    assert not marker.exists()


def test_verified_inputs_reach_same_python_trainer(tmp_path):
    data = os.environ.get("HALO_FILTERED_DATA")
    if not data:
        pytest.skip("HALO_FILTERED_DATA must point to the pinned filtered dataset")
    input_dir = tmp_path / "runpod-input"
    input_dir.mkdir()
    (input_dir / "train.jsonl").symlink_to(Path(data).resolve())
    module = tmp_path / "torch" / "distributed"
    module.mkdir(parents=True)
    (module.parent / "__init__.py").write_text("")
    (module / "__init__.py").write_text("")
    (module / "run.py").write_text(
        "import os, pathlib, sys\n"
        "pathlib.Path(os.environ['HALO_TEST_MARKER']).write_text(sys.executable)\n"
    )
    marker = tmp_path / "launched"
    halo_dir = Path(__file__).resolve().parents[1]
    config = halo_dir / "sft_labos.yaml"
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "PYTHONPATH": str(tmp_path),
        "HALO_TEST_MARKER": str(marker),
        "HALO_CONFIG": str(config),
        "HALO_CONFIG_SHA256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "HALO_WORLD_SIZE": "2",
        "HALO_SOURCE_ROOT": str(tmp_path / "halo-src"),
        "HALO_RUN_KIND": "full",
    }
    result = subprocess.run(
        [
            "sh",
            str(halo_dir / "launch.sh"),
            "--train-sha256",
            "5c4d1e4ad5a4052d67ca14bf2b80522db1d01b682d4a7f5e1e0470e1c19222ac",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert Path(marker.read_text()).resolve() == Path(sys.executable).resolve()
    metadata = json.loads((tmp_path / "runpod-output" / "run-metadata.json").read_text())
    assert (
        metadata["data_sha256"]
        == "5c4d1e4ad5a4052d67ca14bf2b80522db1d01b682d4a7f5e1e0470e1c19222ac"
    )
