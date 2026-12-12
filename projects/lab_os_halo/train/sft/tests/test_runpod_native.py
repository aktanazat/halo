"""CPU contracts for the RunPod text split and corpus linkage."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runpod"))
from lengths import linked_rows
from native_train import split_rows
from project import project


def test_manifest_links_raw_bytes_and_rejects_tampering(tmp_path):
    data = tmp_path / "train.jsonl"
    manifest = tmp_path / "manifest.jsonl"
    line = b'{"prompt":[]}\n'
    data.write_bytes(line)
    metadata = {
        "filter_decision": "accepted",
        "seed": 4,
        "suite": "ppms",
        "split": "train",
        "row_sha256": hashlib.sha256(line).hexdigest(),
    }
    manifest.write_text(json.dumps(metadata) + "\n", encoding="utf-8")
    assert next(iter(linked_rows(data, manifest)))[1]["seed"] == 4
    data.write_bytes(b'{"prompt":[1]}\n')
    with pytest.raises(ValueError, match="linkage"):
        list(linked_rows(data, manifest))


def test_split_is_seeded_stratified_and_reserves_longest():
    lengths = [
        {"seed": i, "suite": ("hplc", "ppms", "potentiostat")[i % 3], "tokens": i + 1}
        for i in range(90)
    ]
    rows = [({}, {"seed": r["seed"], "suite": r["suite"]}) for r in lengths]
    train, val = split_rows(rows, lengths)
    train_seeds = {meta["seed"] for _, meta in train}
    val_seeds = {meta["seed"] for _, meta in val}
    assert len(val) == 9 and len(train) == 81
    assert not train_seeds & val_seeds
    assert set(range(82, 90)) <= train_seeds
    assert len({meta["suite"] for _, meta in val}) == 3
    assert split_rows(rows, lengths) == (train, val)


def test_split_rejects_overlength_and_mismatched_seeds():
    rows = [({}, {"seed": 0})]
    with pytest.raises(ValueError, match="sequence limit"):
        split_rows(rows, [{"seed": 0, "suite": "hplc", "tokens": 36865}])
    with pytest.raises(ValueError, match="seeds"):
        split_rows(rows, [{"seed": 1, "suite": "hplc", "tokens": 2}])


def test_projection_requires_completed_matching_probe():
    records = [{"seed": i, "tokens": i + 1000} for i in range(32)]
    ranked = sorted(records, key=lambda r: -r["tokens"])
    samples = [{**r, "seconds": 1, "steady_sample": i >= 12} for i, r in enumerate(ranked)]
    profile = {
        "records": records,
        "data_sha256": "a",
        "manifest_sha256": "b",
        "total_tokens": 19629623,
    }
    metrics = {
        "mode": "probe",
        "completed": True,
        "dataset_sha256": "a",
        "manifest_sha256": "b",
        "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        "gpu": "NVIDIA H200",
        "lora_rank": 16,
        "lora_alpha": 32,
        "gradient_accumulation": 8,
        "setup_seconds": 500,
        "attention_only": False,
        "micro_steps": samples,
        "steps": [{}, {}, {}, {}],
    }
    result = project(metrics, profile, 5.33, 2)
    assert result["tokens_per_second"] == sum(r["tokens"] for r in samples[12:]) / 20
    assert result["under_60_usd"]
    metrics["completed"] = False
    with pytest.raises(ValueError, match="completed"):
        project(metrics, profile, 5.33, 2)
