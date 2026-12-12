"""Checks for local package requirements and the competition file-size bound."""

import runpy
from pathlib import Path


def test_file_size_limit(tmp_path, capsys):
    audit = runpy.run_path(str(Path(__file__).with_name("audit.py")))
    path = tmp_path / "large.bin"
    with path.open("wb") as stream:
        stream.truncate(audit["MAX_FILE_BYTES"])
    assert audit["scan"](path) == 1
    assert "at least 10 MB" in capsys.readouterr().out


def test_missing_required_package_files(tmp_path, capsys):
    source = Path(__file__).with_name("audit.py")
    copy = tmp_path / "audit.py"
    copy.write_bytes(source.read_bytes())
    (tmp_path / "MANIFEST.md").write_text("", encoding="utf-8")
    audit = runpy.run_path(str(copy))
    assert audit["check_manifest"](False) > 0
    assert "missing required package file: title.txt" in capsys.readouterr().out


def test_python_cache_is_ignored(tmp_path, capsys):
    audit = runpy.run_path(str(Path(__file__).with_name("audit.py")))
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "audit.pyc").write_bytes(("ground" + "_truth").encode())
    (tmp_path / "orphan.pyc").write_bytes(("ground" + "_truth").encode())
    assert audit["scan"](tmp_path) == 0
    assert "finding(s)" in capsys.readouterr().out


def test_checker_identifier_is_not_data(tmp_path, capsys):
    audit = runpy.run_path(str(Path(__file__).with_name("audit.py")))
    source = tmp_path / "check_public.py"
    source.write_text(("GROUND_" + "TRUTH_CODE_EXEMPT = {}\n"), encoding="utf-8")
    assert audit["scan"](source) == 0
    source.write_text('{"ground' + '_truth": 1}', encoding="utf-8")
    assert audit["scan"](source) == 1
    assert "ground-truth field" in capsys.readouterr().out
