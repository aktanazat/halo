import hashlib
import tarfile
from io import BytesIO
from pathlib import Path

import pytest


@pytest.fixture
def extract_pinned_mixed(monkeypatch):
    builders = Path(__file__).resolve().parents[1] / "ft_gemma/dataset_code/mix"
    monkeypatch.syspath_prepend(str(builders))
    from build_r6c import extract_pinned_mixed

    return extract_pinned_mixed


def write_archive(path, files):
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_path_uses_verified_archive_not_stale_payload(tmp_path, extract_pinned_mixed):
    name = "src/admitted/mixed/train/data.arrow"
    stale = tmp_path / "r6c-payload" / name
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"stale data")
    archive = tmp_path / "r6c-mix.tar.gz"
    pin = write_archive(archive, {"./" + name: b"pinned data", "episodes.jsonl": b"[]"})

    with extract_pinned_mixed(archive, pin) as mixed:
        assert (mixed / "train/data.arrow").read_bytes() == b"pinned data"
        assert not (mixed.parents[2] / "episodes.jsonl").exists()

    assert not mixed.exists()
    assert stale.read_bytes() == b"stale data"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == pin


def test_changed_archive_is_rejected_before_load(tmp_path, extract_pinned_mixed):
    archive = tmp_path / "r6c-mix.tar.gz"
    name = "src/admitted/mixed/train/data.arrow"
    pin = write_archive(archive, {name: b"row a"})
    write_archive(archive, {name: b"row b"})

    with pytest.raises(ValueError, match="bad source digest"):
        with extract_pinned_mixed(archive, pin):
            pytest.fail("an unverified archive reached the load path")


def test_pinned_archive_without_mixed_dataset_is_rejected(tmp_path, extract_pinned_mixed):
    archive = tmp_path / "blitz-v1.tar.gz"
    pin = write_archive(archive, {"episodes.jsonl": b"[]"})

    with pytest.raises(ValueError, match="missing mixed dataset"):
        with extract_pinned_mixed(archive, pin):
            pytest.fail("an archive without dataset files reached the load path")
