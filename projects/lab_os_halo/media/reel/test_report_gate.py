"""Synthetic inputs exercise the release gate, not measured outcomes."""

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_gate as gate


def save(tmp_path, report):
    path = tmp_path / "report.json"
    data = json.dumps(report).encode()
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def test_fixture_rejected(tmp_path, request):
    path = HERE / "fixtures/fixture_not_a_result.json"
    with pytest.raises(ValueError):
        gate.validate_report(path, hashlib.sha256(path.read_bytes()).hexdigest())
    request.getfixturevalue("sealed_holdout_path")
    report = json.loads(path.read_text(encoding="utf-8"))
    del report["fixture"]
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError):
        gate.validate_report(path, digest)


def test_report_pin_and_provenance(tmp_path, valid_production_report):
    report = valid_production_report
    path, digest = save(tmp_path, report)
    assert gate.validate_report(path, digest) == report
    with pytest.raises(ValueError):
        gate.validate_report(path, "0" * 64)
    report["source"]["manifest_sha256"] = "0" * 64
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError):
        gate.validate_report(path, digest)


@pytest.mark.parametrize(
    "case", ["missing", "reasons", "mismatch", "invalid", "partial", "sandbox"]
)
def test_primary_integrity_fails_closed(tmp_path, case, valid_production_report):
    report = valid_production_report
    source = report["source"]
    status = report["status"]["primary"]
    if case == "missing":
        del source["primary_eligible"]
    elif case == "reasons":
        source["primary_ineligibility_reasons"] = ["unexpected"]
    elif case == "mismatch":
        status["primary_eligible"] = False
    elif case == "invalid":
        source["primary_ineligibility_reasons"] = "invalid"
    elif case == "sandbox":
        source["driver_sandbox"]["evaluator_sha256"] = "invalid"
    else:
        source["partial"] = status["partial"] = True
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError):
        gate.validate_report(path, digest)


def test_ineligible_primary_is_valid_and_keeps_reasons(tmp_path, valid_production_report):
    report = valid_production_report
    del report["primary_task_score_ci"]
    for item in (report["source"], report["status"]["primary"]):
        item["primary_eligible"] = False
        item["primary_ineligibility_reasons"] = ["unapproved base identity"]
    path, digest = save(tmp_path, report)
    assert gate.validate_report(path, digest) == report
    assert not gate.validate_primary_eligibility(report)


def test_eligible_report_accepts_paired_t_interval(tmp_path, valid_production_report):
    report = valid_production_report
    path, digest = save(tmp_path, report)
    record = gate.validate_report(path, digest)["primary_task_score_ci"]
    assert record == {"method": "paired_t", "n": 92, "df": 91, "ci95": [0.04, 0.16]}
    # The descriptive bootstrap interval stays a separate, different estimate.
    assert report["overall"]["metrics"]["task_score"]["ci95"] != record["ci95"]


@pytest.mark.parametrize("bounds", [[-0.1, 0.1], [0.1, 0.1], [0, 1], [-0.2, -0.05]])
def test_primary_interval_accepts_any_finite_ordered_bounds(
    tmp_path, bounds, valid_production_report
):
    report = valid_production_report
    report["primary_task_score_ci"]["ci95"] = bounds
    path, digest = save(tmp_path, report)
    assert gate.validate_report(path, digest)["primary_task_score_ci"]["ci95"] == bounds


@pytest.mark.parametrize(
    "value", [None, {}, [], [0.04, 0.16], "paired_t", 0.1], ids=lambda value: repr(value)
)
def test_eligible_report_rejects_malformed_primary_record(tmp_path, value, valid_production_report):
    report = valid_production_report
    report["primary_task_score_ci"] = value
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError, match="primary task-score interval"):
        gate.validate_report(path, digest)


def test_eligible_report_without_primary_interval_never_falls_back_to_bootstrap(
    tmp_path, valid_production_report
):
    report = valid_production_report
    del report["primary_task_score_ci"]
    # The overall bootstrap interval is valid and excludes zero, yet it cannot stand in.
    assert report["overall"]["metrics"]["task_score"]["ci95"] == [0.05, 0.15]
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError, match="primary task-score interval"):
        gate.validate_report(path, digest)


@pytest.mark.parametrize("key", ["method", "n", "df", "ci95"])
def test_eligible_report_requires_every_primary_interval_field(
    tmp_path, key, valid_production_report
):
    report = valid_production_report
    del report["primary_task_score_ci"][key]
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError, match="primary task-score interval"):
        gate.validate_report(path, digest)


@pytest.mark.parametrize(
    "overrides",
    [
        {"method": "bootstrap"},
        {"method": "paired_bootstrap"},
        {"method": None},
        {"n": 91, "df": 90},
        {"n": 93, "df": 92},
        {"n": 0, "df": -1},
        {"n": 92.0},
        {"n": True},
        {"n": "92"},
        {"n": None},
        {"df": 90},
        {"df": 92},
        {"df": 91.0},
        {"df": "91"},
        {"df": None},
        {"ci95": "0.04,0.16"},
        {"ci95": None},
        {"ci95": {"lower": 0.04, "upper": 0.16}},
        {"ci95": []},
        {"ci95": [0.04]},
        {"ci95": [0.04, 0.1, 0.16]},
        {"ci95": [float("nan"), 0.16]},
        {"ci95": [0.04, float("nan")]},
        {"ci95": [float("-inf"), 0.16]},
        {"ci95": [0.04, float("inf")]},
        {"ci95": ["0.04", "0.16"]},
        {"ci95": [False, True]},
        {"ci95": [None, 0.16]},
        {"ci95": [0.16, 0.04]},
        {"alpha": 0.05},
    ],
    ids=lambda overrides: repr(overrides),
)
def test_eligible_report_rejects_invalid_paired_t_metadata(
    tmp_path, overrides, valid_production_report
):
    report = valid_production_report
    report["primary_task_score_ci"].update(overrides)
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError, match="primary task-score interval"):
        gate.validate_report(path, digest)


@pytest.mark.parametrize("state", ["ineligible", "partial"])
def test_only_eligible_complete_reports_carry_a_primary_interval(
    tmp_path, state, valid_production_report
):
    report = valid_production_report
    for item in (report["source"], report["status"]["primary"]):
        item["primary_eligible"] = False
        item["primary_ineligibility_reasons"] = ["unapproved base identity"]
        if state == "partial":
            item["partial"] = True
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError, match="Only eligible complete reports"):
        gate.validate_report(path, digest)
    del report["primary_task_score_ci"]
    path, digest = save(tmp_path, report)
    assert gate.validate_report(path, digest) == report


@pytest.mark.parametrize(
    ("bounds", "name"),
    [
        ([0.04, 0.16], "HEADLINE_HIGHER"),
        ([-0.16, -0.04], "HEADLINE_LOWER"),
        ([-0.04, 0.16], "HEADLINE_UNRESOLVED"),
        ([0.0, 0.2], "HEADLINE_UNRESOLVED"),
        ([-0.2, 0.0], "HEADLINE_UNRESOLVED"),
    ],
)
def test_gate_accepted_report_gets_its_decision_from_the_raw_primary_interval(
    tmp_path, monkeypatch, bounds, name, valid_production_report
):
    monkeypatch.syspath_prepend(str(gate.ROOT))
    from research.holdout import headline

    report = valid_production_report
    # A bootstrap interval that excludes zero must not decide the headline.
    report["overall"]["metrics"]["task_score"]["ci95"] = [0.05, 0.15]
    report["primary_task_score_ci"]["ci95"] = bounds
    path, digest = save(tmp_path, report)
    accepted = gate.validate_report(path, digest)
    assert headline.primary_headline(accepted) == getattr(headline, name)


@pytest.mark.parametrize("state", ["partial", "complete", "ineligible"])
def test_paired_figure_never_plots_pending_primary(tmp_path, monkeypatch, state):
    pytest.importorskip("matplotlib")
    sys.path.insert(0, str(HERE.parent / "figures"))
    import make_paired

    report = json.loads((HERE / "fixtures/fixture_not_a_result.json").read_text(encoding="utf-8"))
    if state != "partial":
        report["source"]["partial"] = False
        report["status"]["primary"]["partial"] = False
    if state == "ineligible":
        report["source"]["primary_eligible"] = False
        report["source"]["primary_ineligibility_reasons"] = ["sandbox not qualified"]
    captures = []

    def capture(fig, *_args, **_kwargs):
        ax = fig.axes[0]
        captures.append(
            (
                [label.get_text() for label in ax.get_yticklabels()],
                [line.get_color() for line in ax.lines if line.get_marker() == "o"],
                [text.get_text() for text in fig.texts],
            )
        )

    monkeypatch.setattr(make_paired.plt.Figure, "savefig", capture)
    make_paired.render(
        report, tmp_path / "figure", True, font_family="sans-serif", resolved_font="test"
    )
    labels, colors, texts = captures[0]
    assert any("FIXTURE, not a result" in text for text in texts)
    if state == "partial":
        assert labels[0] == "Overall: pending"
        assert len(colors) == 2
        assert set(colors) == {make_paired.configure_style(True)[1]}
    elif state == "ineligible":
        assert labels == ["Overall: not eligible"]
        assert not colors
        assert "sandbox not qualified" in texts
    else:
        assert labels[0].startswith("Overall (92 episodes")
        assert len(colors) == 3
        assert set(colors) == {make_paired.configure_style(True)[4]}


@pytest.mark.parametrize("kind", ["scripted", "same", "normalized"])
def test_reject_unpaired_model_identities(tmp_path, kind, valid_production_report):
    report = valid_production_report
    policies = report["source"]["policies"]
    if kind == "scripted":
        policies["base"] = {"policy": "heuristic", "model": "heuristic"}
    elif kind == "same":
        policies["tuned"] = policies["base"].copy()
    else:
        policies["base"] = {"policy": "openai", "url": "HTTP://BASE.TEST:80/v1/", "model": "m"}
        policies["tuned"] = {"policy": "openai", "url": "http://base.test/v1", "model": "m"}
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError):
        gate.validate_report(path, digest)


def test_review_requires_external_output(tmp_path):
    fixture = HERE / "fixtures/fixture_not_a_result.json"
    out = tmp_path / "preview"
    with pytest.raises(ValueError):
        gate.validate_review(fixture, HERE / "outputs", HERE / "outputs/work")
    with pytest.raises(ValueError):
        gate.validate_review(fixture, tmp_path, tmp_path / "work")
    assert gate.validate_review(fixture, out, out / "work")["fixture"] == "FIXTURE, not a result"


@pytest.mark.parametrize(
    "field", ["seeds", "observed", "overall", "stratum", "zero", "partial_runs", "duplicate_seeds"]
)
def test_reject_incomplete_or_inconsistent_counts(tmp_path, field, valid_production_report):
    report = valid_production_report
    if field == "seeds":
        report["source"]["seeds"] = [0, 1]
    elif field == "observed":
        report["source"]["observed_seeds"] = [0, 1]
    elif field == "overall":
        report["overall"]["metrics"]["task_score"]["paired_runs"] -= 1
    elif field == "stratum":
        report["strata"]["text"]["metrics"]["task_score"]["episodes"] -= 1
    elif field == "duplicate_seeds":
        report["source"]["partial"] = report["status"]["primary"]["partial"] = True
        report["source"]["observed_seeds"] = [0, 0]
    else:
        report["source"]["partial"] = report["status"]["primary"]["partial"] = True
        metric = report["overall"]["metrics"]["task_score"]
        if field == "zero":
            metric["episodes"] = metric["paired_runs"] = 0
        else:
            metric["episodes"], metric["paired_runs"] = 1, 999
    path, digest = save(tmp_path, report)
    with pytest.raises(ValueError):
        gate.validate_report(path, digest)


def test_review_rejects_linked_parent(tmp_path):
    fixture = HERE / "fixtures/fixture_not_a_result.json"
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("Creating symlinks requires privileges")
    with pytest.raises(ValueError):
        gate.validate_review(fixture, link / "preview", link / "preview/work")


def test_report_preserves_policies(tmp_path, monkeypatch, valid_production_report):
    fake = types.ModuleType("paired_eval")
    fake._metric = lambda metrics, name: metrics.get(name)
    fake._native_screencheck_path = lambda: pytest.fail("Unexpected native ScreenCheck lookup")
    fake.metric_summary = lambda rows, name, **kwargs: {
        "base": 0.2,
        "tuned": 0.3,
        "delta": 0.1,
        "ci95": [0.05, 0.15],
        "episodes": 1,
        "paired_runs": 1,
    }
    monkeypatch.setitem(sys.modules, "paired_eval", fake)
    monkeypatch.syspath_prepend(str(gate.HOLDOUT))
    spec = importlib.util.spec_from_file_location("holdout_report_test", gate.HOLDOUT / "report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = valid_production_report["source"]
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "summary.json").write_text(json.dumps(source), encoding="utf-8")
    metrics = {"task_score": 0.2, "safety_violation_rate": 0, "irreversible_damage": 0}
    row = {
        "id": "x",
        "seed": 0,
        "suite": "hplc",
        "base": {"metrics": metrics},
        "tuned": {"metrics": metrics},
    }
    (input_dir / "records.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    result = module.make_report(input_dir, tmp_path / "output")
    assert result["source"]["policies"] == source["policies"]


def test_fixture_never_reaches_canonical_render(tmp_path, monkeypatch):
    import build_reel

    fixture = HERE / "fixtures/fixture_not_a_result.json"
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    called = []
    monkeypatch.setattr(build_reel, "render", lambda *args, **kwargs: called.append(True))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_reel.py",
            "--work",
            str(tmp_path),
            "--report",
            str(fixture),
            "--approved-report-sha256",
            digest,
        ],
    )
    with pytest.raises(ValueError):
        build_reel.main()
    assert called == []
