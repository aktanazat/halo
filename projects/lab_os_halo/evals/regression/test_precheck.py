"""CPU-only checks for the paired general-capability pre-check."""

import hashlib
import json
import sys

import precheck
import pytest


def rows():
    return [
        {"question": "Choose", "options": ["one", "two"], "answer_index": 0},
        {"question": "Again", "options": ["one", "two"], "answer_index": 1},
    ]


def test_fake_scorer_is_paired_and_bootstrap_is_reproducible():
    examples = rows()
    base = precheck.score_rows(examples, lambda row: 0)
    tuned = precheck.score_rows(examples, lambda row: row["answer_index"])
    result = precheck.summarize(base, tuned)
    assert result == precheck.summarize(base, tuned)
    assert result["base_accuracy"] == 0.5
    assert result["tuned_accuracy"] == 1.0
    assert result["tuned_minus_base"] == 0.5
    assert result["paired_bootstrap_95ci"] == [0.0, 1.0]
    assert result["status"] == "pass"


def test_regression_and_invalid_scores_fail_closed():
    assert precheck.summarize([True] * 20, [False] * 20)["status"] == "fail"
    with pytest.raises(ValueError, match="equally sized"):
        precheck.summarize([True], [])
    with pytest.raises(ValueError, match="booleans"):
        precheck.summarize([1], [True])
    with pytest.raises(ValueError, match="invalid option"):
        precheck.score_rows(rows(), lambda row: 2)


def test_tie_and_over_length_preserve_other_arm(monkeypatch):
    from types import SimpleNamespace

    examples = rows()
    monkeypatch.setattr(precheck, "load_rows", lambda *_: (examples, "data-hash"))
    monkeypatch.setattr(precheck, "checkpoint_hashes", lambda *_: {})
    answers = iter(["tie", 1, 0, "over_length"])

    class Scorer:
        def __init__(self, _):
            pass

        def __call__(self, _):
            return next(answers)

        def close(self):
            pass

    monkeypatch.setattr(precheck, "TransformersScorer", Scorer)
    result = precheck.run(
        SimpleNamespace(
            data_sha256="a" * 64, dataset_revision="b" * 40, data=None, base=None, tuned=None
        )
    )
    assert result["base_accuracy"] == result["tuned_accuracy"] == 0.5
    assert result["invalid_counts"] == {"base": 1, "tuned": 1}
    assert result["status"] == "fail"
    assert result["paired_exclusions"] == {
        "tie": {"base": 1, "tuned": 0, "either": 1},
        "over_length": {"base": 0, "tuned": 1, "either": 1},
    }


def test_all_tuned_ties_fail_even_when_base_also_scores_zero(monkeypatch):
    from types import SimpleNamespace

    examples = rows() * 100
    monkeypatch.setattr(precheck, "load_rows", lambda *_: (examples, "data-hash"))
    monkeypatch.setattr(precheck, "checkpoint_hashes", lambda *_: {})

    class Scorer:
        def __init__(self, arm):
            self.arm = arm

        def __call__(self, row):
            return "tie" if self.arm == "tuned" else 1 - row["answer_index"]

        def close(self):
            pass

    monkeypatch.setattr(precheck, "TransformersScorer", Scorer)
    result = precheck.run(
        SimpleNamespace(
            data_sha256="a" * 64,
            dataset_revision="b" * 40,
            data=None,
            base="base",
            tuned="tuned",
        )
    )
    assert result["paired_bootstrap_95ci"] == [0.0, 0.0]
    assert result["invalid_counts"] == {"base": 0, "tuned": 200}
    assert result["status"] == "fail"


def test_input_hash_count_and_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(precheck, "N_ITEMS", 2)
    data = tmp_path / "mmlu.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows()), encoding="utf-8")
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    loaded, actual = precheck.load_rows(data, digest)
    assert loaded == rows()
    assert actual == digest
    with pytest.raises(ValueError, match="sha256 mismatch"):
        precheck.load_rows(data, "0" * 64)
    monkeypatch.setattr(precheck, "N_ITEMS", 200)
    with pytest.raises(ValueError, match="exactly 200"):
        precheck.load_rows(data, digest)


def test_input_hash_and_rows_use_same_read(monkeypatch):
    monkeypatch.setattr(precheck, "N_ITEMS", 2)
    content = "".join(json.dumps(row) + "\n" for row in rows()).encode()

    class ChangingFile:
        def __init__(self):
            self.reads = 0

        def read_bytes(self):
            self.reads += 1
            return content if self.reads == 1 else b"changed"

        def read_text(self, **kwargs):
            return "changed"

    data = ChangingFile()
    loaded, actual = precheck.load_rows(data, hashlib.sha256(content).hexdigest())
    assert loaded == rows()
    assert actual == hashlib.sha256(content).hexdigest()
    assert data.reads == 1


def test_main_overwrites_stale_pass_on_error(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    out.write_text('{"status": "pass"}', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "precheck",
            "--base",
            str(tmp_path / "base"),
            "--tuned",
            str(tmp_path / "tuned"),
            "--data",
            str(tmp_path / "data.jsonl"),
            "--data-sha256",
            "bad",
            "--dataset-revision",
            "0" * 40,
            "--out",
            str(out),
        ],
    )
    with pytest.raises(ValueError, match="data-sha256"):
        precheck.main()
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "error"
