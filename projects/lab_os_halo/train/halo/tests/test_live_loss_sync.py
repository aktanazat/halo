import hashlib
import importlib.util
import json
import types
from pathlib import Path

import pytest

HALO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "live_loss_sync_under_test", HALO / "live_loss_sync.py"
)
sync_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync_module)

TIME = "2026-12-02T18:30:01.123Z"


def csv_text(steps, *, loss="1.5", lr="5e-05"):
    return "step,loss,lr,time\n" + "".join(f"{s},{loss},{lr},{TIME}\n" for s in steps)


def test_parse_accepts_complete_ordered_rows_and_nan_loss():
    rows = sync_module.parse_loss_csv(csv_text([1, 1, 2], loss="nan"))
    assert [row[0] for row in rows] == [1, 1, 2]
    assert sync_module.parse_loss_csv(csv_text([])) == []


@pytest.mark.parametrize(
    "text",
    [
        csv_text([1]).rstrip("\n"),
        csv_text([1]).replace("step,loss,lr,time", "step,loss,time"),
        "step,loss,lr,time\n1,1.5,5e-05\n",
        csv_text([0]),
        csv_text([2, 1]),
        csv_text([1]).replace(TIME, "2026-12-02 18:30:01"),
        csv_text([1], lr="-1.0"),
        csv_text([1], lr="inf"),
        csv_text([1], loss="abc"),
    ],
)
def test_parse_rejects_partial_or_malformed_files(text):
    with pytest.raises(ValueError):
        sync_module.parse_loss_csv(text)


def test_pod_endpoint_reads_the_single_pinned_host(tmp_path):
    path = tmp_path / "known_hosts"
    path.write_text("[203.0.113.7]:40022 ssh-ed25519 AAAA\n", encoding="utf-8")
    assert sync_module.pod_endpoint(path) == ("203.0.113.7", 40022)
    path.write_text("203.0.113.7 ssh-ed25519 AAAA\n", encoding="utf-8")
    assert sync_module.pod_endpoint(path) == ("203.0.113.7", 22)
    path.write_text(
        "203.0.113.7 ssh-ed25519 AAAA\n203.0.113.8 ssh-ed25519 BBBB\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        sync_module.pod_endpoint(path)
    path.write_text("|1|hashed|entry ssh-ed25519 AAAA\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sync_module.pod_endpoint(path)


def make_sync(tmp_path):
    runner = types.SimpleNamespace(
        RUNS=tmp_path / "runs", REMOTE="/workspace/job", blob_name=lambda name: name
    )
    return sync_module.Sync(runner, "run-1", tmp_path / "mirror" / "loss.csv", 50, "runs")


def test_mirror_follows_every_valid_pull_and_never_goes_backwards(tmp_path):
    sync = make_sync(tmp_path)
    sync.accept(csv_text(range(1, 4)).encode(), "test")
    assert sync.mirror.read_text() == csv_text(range(1, 4))
    sync.accept(csv_text([1]).encode(), "test")
    sync.accept(b"step,loss,lr,time\n1,1.5,", "test")
    assert sync.mirror.read_text() == csv_text(range(1, 4))
    sync.accept(csv_text(range(1, 6)).encode(), "test")
    assert sync.step == 5 and sync.mirror.read_text() == csv_text(range(1, 6))


def test_uploads_every_fifty_steps_then_final_with_verified_readback(tmp_path, monkeypatch):
    sync = make_sync(tmp_path)
    uploads = []
    monkeypatch.setattr(sync, "put", uploads.append)
    monkeypatch.setattr(sync, "get", lambda: sync.data)
    sync.accept(csv_text(range(1, 50)).encode(), "test")
    sync.upload(final=False)
    assert uploads == []
    sync.accept(csv_text(range(1, 53)).encode(), "test")
    sync.upload(final=False)
    sync.accept(csv_text(range(1, 100)).encode(), "test")
    sync.upload(final=False)
    assert len(uploads) == 1 and sync.uploaded_step == 52
    sync.accept(csv_text(range(1, 142)).encode(), "test")
    sync.upload(final=True)
    assert len(uploads) == 2 and sync.complete()
    status = json.loads(sync.status_path.read_text())
    assert status["blob"] == "runs/runpod/run-1/live/loss.csv"
    assert status["readback"] == "verified" and status["uploaded_step"] == 141
    assert status["sha256"] == hashlib.sha256(csv_text(range(1, 142)).encode()).hexdigest()
    assert "http" not in sync.status_path.read_text().lower()


def test_readback_mismatch_is_not_reported_as_uploaded(tmp_path, monkeypatch):
    sync = make_sync(tmp_path)
    monkeypatch.setattr(sync, "put", lambda data: None)
    monkeypatch.setattr(sync, "get", lambda: b"different")
    sync.accept(csv_text(range(1, 60)).encode(), "test")
    sync.upload(final=True)
    assert not sync.complete() and not sync.status_path.exists()
