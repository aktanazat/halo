import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import archive_input
import pytest


@pytest.fixture(autouse=True)
def simulate_supported_host(monkeypatch):
    # Windows exercises the portable verifier with host gating explicitly simulated.
    monkeypatch.setattr(archive_input, "_PLATFORM", "linux")


def test_refuses_windows_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(archive_input, "_PLATFORM", "win32")
    with (
        pytest.raises(RuntimeError, match="not supported on Windows"),
        archive_input.verified_outputs(tmp_path / "archive", tmp_path / "receipt"),
    ):
        pass


def test_snapshot_never_writes_beyond_manifest_size(tmp_path, monkeypatch):
    archive, receipt = make_input(tmp_path)
    manifest_path = tmp_path / "blob-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["size"] = 4
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    original_open = Path.open
    written = []

    class ObservedCopy:
        def __init__(self, wrapped):
            self.wrapped = wrapped

        def __enter__(self):
            self.wrapped.__enter__()
            return self

        def __exit__(self, *args):
            return self.wrapped.__exit__(*args)

        def write(self, data):
            written.append(len(data))
            return self.wrapped.write(data)

    def observe(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        return ObservedCopy(stream) if path.name == "snapshot.tar.gz" else stream

    monkeypatch.setattr(Path, "open", observe)
    with (
        pytest.raises(ValueError, match="exceeds manifest"),
        archive_input.verified_outputs(archive, receipt),
    ):
        pass
    assert sum(written) <= 4


def make_input(tmp_path, name="src/model/config.json", kind=tarfile.REGTYPE, state="verified"):
    archive = tmp_path / "outputs.tar.gz"
    with (
        archive.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as zipped,
        tarfile.open(fileobj=zipped, mode="w") as tar,
    ):
        data = b"model"
        info = tarfile.TarInfo(name)
        info.type = kind
        info.size = len(data) if kind == tarfile.REGTYPE else 0
        info.linkname = "target" if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE) else ""
        tar.addfile(info, io.BytesIO(data) if info.size else None)
    contents = archive.read_bytes()
    manifest = {
        "schema": "runpod-blob-outputs/2",
        "run_id": "test",
        "blob": "container/runpod/test/outputs.tar.gz",
        "uri": "https://example.invalid/outputs.tar.gz",
        "size": len(contents),
        "sha256": hashlib.sha256(contents).hexdigest(),
        "readback": state,
    }
    (tmp_path / "blob-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps({"run_id": "test", "readback": state, "blob_manifest": "blob-manifest.json"}),
        encoding="utf-8",
    )
    return archive, receipt


def test_verified_archive(tmp_path):
    archive, receipt = make_input(tmp_path)
    with archive_input.verified_outputs(archive, receipt) as root:
        assert (root / "src/model/config.json").read_bytes() == b"model"
    assert not root.exists()


def test_archive_hash_mismatch(tmp_path):
    archive, receipt = make_input(tmp_path)
    data = bytearray(archive.read_bytes())
    data[-1] ^= 1
    archive.write_bytes(data)
    with (
        pytest.raises(ValueError, match="mismatch"),
        archive_input.verified_outputs(archive, receipt),
    ):
        pass


@pytest.mark.parametrize("state", ["pending", "mismatch"])
def test_unverified_readback(tmp_path, state):
    archive, receipt = make_input(tmp_path, state=state)
    with (
        pytest.raises(ValueError, match="not verified"),
        archive_input.verified_outputs(archive, receipt),
    ):
        pass


@pytest.mark.parametrize(
    "name,kind",
    [
        ("../escape", tarfile.REGTYPE),
        ("/absolute", tarfile.REGTYPE),
        ("C:/escape", tarfile.REGTYPE),
        ("C:foo", tarfile.REGTYPE),
        ("c:/x", tarfile.REGTYPE),
        ("\\\\srv\\x", tarfile.REGTYPE),
        ("a/C:/b", tarfile.REGTYPE),
        ("link", tarfile.SYMTYPE),
        ("link", tarfile.LNKTYPE),
    ],
)
def test_unsafe_members(tmp_path, name, kind):
    archive, receipt = make_input(tmp_path, name=name, kind=kind)
    with (
        pytest.raises(ValueError, match="unsafe"),
        archive_input.verified_outputs(archive, receipt),
    ):
        pass


@pytest.mark.parametrize("name", ["C:foo", "c:/x", "\\\\srv\\x", "a/C:/b"])
def test_unsafe_output_directories(tmp_path, name):
    with pytest.raises(ValueError, match="unsafe"):
        archive_input.output_directory(tmp_path, name)


def test_mutated_source_after_verification_uses_snapshot(tmp_path, monkeypatch):
    archive, receipt = make_input(tmp_path)
    original_open = tarfile.open

    def mutate_then_open(*args, **kwargs):
        archive.write_bytes(b"mutated after snapshot")
        return original_open(*args, **kwargs)

    monkeypatch.setattr(archive_input.tarfile, "open", mutate_then_open)
    with archive_input.verified_outputs(archive, receipt) as root:
        assert (root / "src/model/config.json").read_bytes() == b"model"


@pytest.mark.parametrize(
    "names",
    [
        ("Run/A.json", "run/B.json"),
        ("Run/", "run/"),
        ("Run/", "Run/"),
    ],
)
def test_directory_alias_and_duplicates(tmp_path, names):
    archive, receipt = make_input(tmp_path)
    with (
        archive.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as zipped,
        tarfile.open(fileobj=zipped, mode="w") as tar,
    ):
        for name in names:
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE if name.endswith("/") else tarfile.REGTYPE
            tar.addfile(info, io.BytesIO(b"") if info.isfile() else None)
    manifest_path = tmp_path / "blob-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    data = archive.read_bytes()
    manifest.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with (
        pytest.raises(ValueError, match="unsafe"),
        archive_input.verified_outputs(archive, receipt),
    ):
        pass


@pytest.mark.parametrize("target", ["receipt", "manifest"])
@pytest.mark.parametrize("state", ["pending", "mismatch"])
def test_independent_readback(tmp_path, target, state):
    archive, receipt = make_input(tmp_path)
    path = receipt if target == "receipt" else tmp_path / "blob-manifest.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj["readback"] = state
    path.write_text(json.dumps(obj), encoding="utf-8")
    message = "receipt readback" if target == "receipt" else "blob manifest"
    with pytest.raises(ValueError, match=message), archive_input.verified_outputs(archive, receipt):
        pass


@pytest.mark.parametrize("target", ["receipt", "manifest"])
@pytest.mark.parametrize("run_id", ["", "other", "../escape"])
def test_invalid_or_mismatched_run_id(tmp_path, target, run_id):
    archive, receipt = make_input(tmp_path)
    path = receipt if target == "receipt" else tmp_path / "blob-manifest.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj["run_id"] = run_id
    path.write_text(json.dumps(obj), encoding="utf-8")
    with (
        pytest.raises(ValueError, match="blob manifest"),
        archive_input.verified_outputs(archive, receipt),
    ):
        pass


@pytest.mark.parametrize("run_id", ["a/b", "a" * 61, "-start", ".", ".."])
def test_invalid_run_id_on_both_objects(tmp_path, run_id):
    archive, receipt = make_input(tmp_path)
    for path in (receipt, tmp_path / "blob-manifest.json"):
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj["run_id"] = run_id
        path.write_text(json.dumps(obj), encoding="utf-8")
    with (
        pytest.raises(ValueError, match="blob manifest"),
        archive_input.verified_outputs(archive, receipt),
    ):
        pass


@pytest.mark.parametrize("target", ["receipt", "manifest"])
def test_duplicate_json_keys_rejected(tmp_path, target):
    archive, receipt = make_input(tmp_path)
    path = receipt if target == "receipt" else tmp_path / "blob-manifest.json"
    text = path.read_text(encoding="utf-8")
    path.write_text(text[:-1] + ', "readback": "verified"}', encoding="utf-8")
    with (
        pytest.raises(ValueError, match="duplicate"),
        archive_input.verified_outputs(archive, receipt),
    ):
        pass


def test_publisher_cli_uses_verified_directory(tmp_path, monkeypatch):
    from scripts import hf_publish

    monkeypatch.setattr(hf_publish.archive_input, "_PLATFORM", "linux")

    archive, receipt = make_input(tmp_path)
    seen = []

    def publish(args):
        model = Path(args[args.index("--model-dir") + 1])
        seen.append((model / "config.json").read_bytes())
        return 0

    monkeypatch.setattr(hf_publish, "_main", publish)
    assert (
        hf_publish.main(
            [
                "--outputs-archive",
                str(archive),
                "--receipt",
                str(receipt),
                "--model-dir",
                "src/model",
            ]
        )
        == 0
    )
    assert seen == [b"model"]
