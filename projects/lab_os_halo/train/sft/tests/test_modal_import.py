"""Container imports must not inspect the launcher's repository paths."""

import runpy
import shutil
from pathlib import Path

import pytest


def test_shallow_container_import(tmp_path, monkeypatch):
    try:
        import modal
    except ModuleNotFoundError as exc:
        if exc.name != "modal":
            raise
        pytest.skip("optional modal integration is unavailable")

    shallow = tmp_path / "x" / "modal_lora_pilot.py"
    shallow.parent.mkdir()
    shutil.copyfile(Path(__file__).resolve().parents[1] / "modal_lora_pilot.py", shallow)
    monkeypatch.setattr(modal, "is_local", lambda: False)
    runpy.run_path(str(shallow), run_name="container_import_probe")
