"""Pin the integrated simulator source bytes, independent of Git."""

import hashlib
from pathlib import Path

# SHA-256 over sorted UTF-8 records: <file SHA-256 hex><two spaces><src-relative
# POSIX path><LF>. This source-only pin covers the integrated simulator,
# including industrial CT r14, the overnight scheduler and its station panel.
# It is separate from the evaluator's differently framed source/evals/manuals digest.
SOURCE_SHA256 = "131130158443084148fd0c3052b3757e241502034f4444ff122936b29c3f5b56"
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"


def test_judged_simulator_source_bytes():
    assert SOURCE_ROOT.is_dir() and not SOURCE_ROOT.is_symlink()
    files = []
    for path in SOURCE_ROOT.rglob("*"):
        assert not path.is_symlink(), f"Unexpected source symlink: {path}"
        if path.is_dir():
            continue
        assert path.is_file(), f"Unexpected source entry: {path}"
        # Python-generated files are ignored by the checkout, not source inputs.
        if path.suffix in (".pyc", ".pyo") or path.name.endswith("$py.class"):
            continue
        files.append(path)

    records = []
    for path in sorted(files, key=lambda p: p.relative_to(SOURCE_ROOT).as_posix()):
        relative = path.relative_to(SOURCE_ROOT).as_posix()
        file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(f"{file_digest}  {relative}\n".encode())
    actual = hashlib.sha256(b"".join(records)).hexdigest()
    assert actual == SOURCE_SHA256, f"Simulator source pin mismatch: {actual}"
