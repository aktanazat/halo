"""The synthetic fixture exercises the reel card without rendering reel outputs."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("build_reel", HERE / "build_reel.py")
reel = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reel
spec.loader.exec_module(reel)


def test_results_card_fixture(tmp_path, monkeypatch):
    report = json.loads((HERE / "fixtures/fixture_not_a_result.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(reel.subprocess, "run", lambda *args, **kwargs: None)
    reel.results_card(report, tmp_path)
    page = (tmp_path / "results.html").read_text(encoding="utf-8")
    assert "FIXTURE, not a result" in page
    assert '<div class="number pending">partial</div>' in page
    assert "+0.150" not in page
    assert "[+0.050, +0.250]" not in page
    assert "92 (276)" not in page
    assert '<div class="number">+0.040</div>' in page
    assert '<div class="number">[-0.030, +0.110]</div>' in page
    assert '<div class="interval-note">bootstrap, CI includes zero</div>' in page
    assert '<div class="interval-note">bootstrap</div>' in page
    assert '<div class="interval-note">paired t' not in page
    assert '<div class="label">ScreenCheck A</div><div class="number pending">pending</div>' in page
    assert '<div class="label">Text supplement (secondary)</div>' in page
    assert '<div class="number pending">pending</div>' in page
    assert "Primary results are partial" in page


def complete_report(**record):
    """Return the fixture as an eligible complete report with a paired-t primary record."""
    report = json.loads((HERE / "fixtures/fixture_not_a_result.json").read_text(encoding="utf-8"))
    report.pop("fixture")
    report["source"].update(partial=False, primary_eligible=True)
    report["status"]["primary"]["partial"] = False
    report["primary_task_score_ci"] = {
        "method": "paired_t",
        "n": 92,
        "df": 91,
        "ci95": [0.04, 0.26],
    } | record
    return report


def test_complete_eligible_card_shows_overall(tmp_path, monkeypatch):
    report = complete_report()
    monkeypatch.setattr(reel.subprocess, "run", lambda *args, **kwargs: None)
    reel.results_card(report, tmp_path)
    page = (tmp_path / "results.html").read_text(encoding="utf-8")
    assert '<div class="number">+0.150</div>' in page
    assert '<div class="number">[+0.040, +0.260]</div>' in page
    assert "[+0.050, +0.250]" not in page
    assert '<div class="number">92 (276)</div>' in page
    assert '<div class="interval-note">paired t</div>' in page
    assert '<div class="interval-note">bootstrap, CI includes zero</div>' in page
    assert "paired t interval" in page
    assert "descriptive bootstrap interval" in page
    assert reel.HEADLINE_HIGHER in page


@pytest.mark.parametrize(
    ("bounds", "headline", "note"),
    [
        ([0.04, 0.26], reel.HEADLINE_HIGHER, "paired t"),
        ([-0.26, -0.04], reel.HEADLINE_LOWER, "paired t"),
        ([-0.04, 0.26], reel.HEADLINE_UNRESOLVED, "paired t, CI includes zero"),
        ([0.0, 0.26], reel.HEADLINE_UNRESOLVED, "paired t, CI includes zero"),
        ([-0.26, 0.0], reel.HEADLINE_UNRESOLVED, "paired t, CI includes zero"),
    ],
)
def test_headline_follows_raw_primary_interval(tmp_path, monkeypatch, bounds, headline, note):
    report = complete_report(ci95=bounds)
    # A bootstrap interval that excludes zero must not decide the headline.
    report["overall"]["metrics"]["task_score"]["ci95"] = [0.05, 0.25]
    monkeypatch.setattr(reel.subprocess, "run", lambda *args, **kwargs: None)
    reel.results_card(report, tmp_path)
    page = (tmp_path / "results.html").read_text(encoding="utf-8")
    assert f'<div class="subtitle">{headline}</div>' in page
    assert f'<div class="interval-note">{note}</div>' in page
    assert f'<div class="number">[{bounds[0]:+.3f}, {bounds[1]:+.3f}]</div>' in page
    assert "[+0.050, +0.250]" not in page


@pytest.mark.parametrize(
    "record",
    [
        None,
        {},
        {"method": "bootstrap", "n": 92, "df": 91, "ci95": [0.04, 0.26]},
        {"method": "paired_t", "n": 92, "df": 90, "ci95": [0.04, 0.26]},
        {"method": "paired_t", "n": "92", "df": 91, "ci95": [0.04, 0.26]},
        {"method": "paired_t", "n": 92, "df": 91, "ci95": [0.26, 0.04]},
        {"method": "paired_t", "n": 92, "df": 91, "ci95": [0.04, float("nan")]},
        {"method": "paired_t", "n": 92, "df": 91, "ci95": None},
        {"method": "paired_t", "n": 92, "df": 91, "ci95": [0.04, 0.26], "extra": 1},
    ],
    ids=repr,
)
def test_complete_eligible_card_requires_valid_paired_t_interval(tmp_path, monkeypatch, record):
    report = complete_report()
    # The overall bootstrap interval is valid and excludes zero, yet it cannot stand in.
    assert report["overall"]["metrics"]["task_score"]["ci95"] == [0.05, 0.25]
    if record is None:
        del report["primary_task_score_ci"]
    else:
        report["primary_task_score_ci"] = record
    monkeypatch.setattr(reel.subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="paired-t interval"):
        reel.results_card(report, tmp_path)
    assert not (tmp_path / "results.html").exists()


@pytest.mark.parametrize("eligibility", ["missing", "true"])
def test_complete_card_without_explicit_eligibility_is_refused(tmp_path, monkeypatch, eligibility):
    report = complete_report()
    if eligibility == "missing":
        del report["source"]["primary_eligible"]
    else:
        report["source"]["primary_eligible"] = "true"
    monkeypatch.setattr(reel.subprocess, "run", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="paired-t interval"):
        reel.results_card(report, tmp_path)


def test_partial_card_never_shows_primary_interval(tmp_path, monkeypatch):
    report = complete_report(ci95=[0.07, 0.29])
    report["source"]["partial"] = report["status"]["primary"]["partial"] = True
    monkeypatch.setattr(reel.subprocess, "run", lambda *args, **kwargs: None)
    reel.results_card(report, tmp_path)
    page = (tmp_path / "results.html").read_text(encoding="utf-8")
    assert '<div class="number pending">partial</div>' in page
    assert reel.HEADLINE_PARTIAL in page
    assert "[+0.070" not in page
    assert "+0.150" not in page


def test_ineligible_card_hides_primary(tmp_path, monkeypatch):
    report = json.loads((HERE / "fixtures/fixture_not_a_result.json").read_text(encoding="utf-8"))
    report["source"].update(
        partial=False,
        primary_eligible=False,
        primary_ineligibility_reasons=["Sandbox not qualified"],
    )
    report["status"]["primary"]["partial"] = False
    monkeypatch.setattr(reel.subprocess, "run", lambda *args, **kwargs: None)
    reel.results_card(report, tmp_path)
    page = (tmp_path / "results.html").read_text(encoding="utf-8")
    assert reel.HEADLINE_INELIGIBLE in page
    assert "Sandbox not qualified" in page
    assert "+0.150" not in page
    assert "+0.040" not in page


def test_secondary_is_not_pooled():
    report = json.loads((HERE / "fixtures/fixture_not_a_result.json").read_text(encoding="utf-8"))
    report["strata"]["text_supp"] = {
        "metrics": {
            "task_score": {"delta": -0.2, "ci95": [-0.3, -0.1], "episodes": 40, "paired_runs": 120}
        }
    }
    rows = dict(reel.results_text(report))
    # A partial report has no accepted primary interval, so the bootstrap one is never shown.
    assert rows["Overall primary"] == ("+0.150", "CI unavailable", "92 (276)", "")
    assert rows["Text supplement (secondary)"] == (
        "-0.200",
        "[-0.300, -0.100]",
        "40 (120)",
        "bootstrap",
    )


def test_overall_row_uses_only_the_primary_interval():
    rows = dict(reel.results_text(complete_report()))
    assert rows["Overall primary"] == ("+0.150", "[+0.040, +0.260]", "92 (276)", "paired t")
    assert rows["Text"] == ("+0.040", "[-0.030, +0.110]", "20 (60)", "bootstrap, CI includes zero")
    assert rows["ScreenCheck B"] == ("+0.200", "[+0.100, +0.300]", "36 (108)", "bootstrap")
