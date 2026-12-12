"""Test the results renderer with a synthetic fixture, never real holdout results."""

import copy
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parent.parent
SHA = "a" * 64
SUPPLEMENT_SHA = "b" * 64
UPDATER = SITE / "update_results.py"


@pytest.fixture
def report():
    return json.loads((SITE / "tests" / "fixture_report.json").read_text(encoding="utf-8"))


def test_site_discloses_simulation_and_has_no_em_dashes():
    text = (SITE / "index.html").read_text(encoding="utf-8")
    assert "All instruments, data and replays are simulated. No real hardware was used." in text
    assert "\u2014" not in text
    assert text.count("<!-- results:begin -->") == 1
    assert text.count("<!-- results:end -->") == 1


def test_frontier_grid_has_deepseek_and_descending_violation_rates():
    text = (SITE / "index.html").read_text(encoding="utf-8")
    rows = json.loads(text.split("data-dots='", 1)[1].split("'", 1)[0])
    assert any(row["label"] == "DeepSeek V4.1 Flash" for row in rows)
    rates = [row["hit"] / row["n"] for row in rows]
    assert rates == sorted(rates, reverse=True)


def test_complete_scopes_and_idempotence(tmp_path, report):
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    index = tmp_path / "index.html"
    shutil.copyfile(SITE / "index.html", index)
    before = index.read_bytes()
    update = runpy.run_path(str(UPDATER))["update"]
    first = tmp_path / "first"
    update(summary, SHA, index, SUPPLEMENT_SHA, test_mode=True, out_dir=first)
    rendered = first / "index.html"
    after = rendered.read_bytes()
    text = after.decode()
    for label in (
        "Overall (primary)",
        "Text suites",
        "ScreenCheck A",
        "ScreenCheck B",
        "Text supplement (secondary)",
    ):
        assert label in text
    for count in (92, 20, 36, 40):
        assert f">{count}</td>" in text
    assert "[0.020, 0.180] (paired t)" in text
    assert text.count("[0.010, 0.190] (bootstrap)") == 4
    assert text.count("(paired t)") == 1
    assert "paired Student-t interval on the 92 per-episode deltas (df = 91)" in text
    assert "descriptive 95% bootstrap interval" in text
    assert "it does not decide the headline" in text
    assert 'data-label="Paired delta">0.100' in text
    assert text.count("Fixture data, not a result") == 1
    assert "Text plus supplement" not in text
    assert before.split(b"<!-- results:begin -->")[0] == after.split(b"<!-- results:begin -->")[0]
    assert before.split(b"<!-- results:end -->")[1] == after.split(b"<!-- results:end -->")[1]
    second = tmp_path / "second"
    update(summary, SHA, rendered, SUPPLEMENT_SHA, test_mode=True, out_dir=second)
    assert (second / "index.html").read_bytes() == after


def test_pending_scopes_and_crossing_interval(report):
    render = runpy.run_path(str(UPDATER))["render"]
    report["status"]["primary"]["partial"] = True
    report["status"]["supplement"]["partial"] = True
    report["strata"]["screencheck_a"]["missing_pairs"] = 1
    html = render(report)
    for label in ("Overall (primary)", "ScreenCheck A", "Text supplement (secondary)"):
        assert f'{label}</th><td data-label="Status" colspan="6">Pending' in html
    assert 'Text suites</th><td data-label="Base">0.400' in html
    assert "Primary results are pending." in html
    report["status"]["primary"]["partial"] = False
    report["primary_task_score_ci"]["ci95"] = [-0.1, 0.2]
    assert "not resolved at this sample size" in render(report)


def test_partial_primary_needs_no_interval(report):
    render = runpy.run_path(str(UPDATER))["render"]
    report["status"]["primary"]["partial"] = True
    del report["primary_task_score_ci"]
    html = render(report)
    assert "Primary results are pending." in html
    assert "(paired t)" not in html


@pytest.mark.parametrize(
    ("interval", "bootstrap", "headline"),
    [
        ([0.01, 0.2], [-1.0, 1.0], "HEADLINE_HIGHER"),
        ([1e-9, 0.2], [-1.0, 1.0], "HEADLINE_HIGHER"),
        ([0.02, 0.2], [-0.3, -0.1], "HEADLINE_HIGHER"),
        ([-0.2, -0.01], [-1.0, 1.0], "HEADLINE_LOWER"),
        ([-0.2, -1e-9], [-1.0, 1.0], "HEADLINE_LOWER"),
        ([-0.2, -0.02], [0.1, 0.3], "HEADLINE_LOWER"),
        ([-0.1, 0.2], [0.05, 0.15], "HEADLINE_UNRESOLVED"),
        ([0.0, 0.2], [0.05, 0.15], "HEADLINE_UNRESOLVED"),
        ([-0.2, 0.0], [-0.15, -0.05], "HEADLINE_UNRESOLVED"),
    ],
)
def test_headline_follows_primary_paired_t_interval(report, interval, bootstrap, headline):
    updater = runpy.run_path(str(UPDATER))
    report["overall"]["metrics"]["task_score"]["ci95"] = bootstrap
    report["primary_task_score_ci"]["ci95"] = interval
    text = updater["render"](report)
    assert updater[headline] in text
    for other in ("HEADLINE_HIGHER", "HEADLINE_LOWER", "HEADLINE_UNRESOLVED"):
        assert other == headline or updater[other] not in text


def test_only_overall_row_uses_primary_interval(report):
    render = runpy.run_path(str(UPDATER))["render"]
    report["primary_task_score_ci"]["ci95"] = [0.03, 0.17]
    rows = [line for line in render(report).splitlines() if line.lstrip().startswith("<tr")]
    overall = next(row for row in rows if "Overall (primary)" in row)
    assert "[0.030, 0.170] (paired t)" in overall
    assert "[0.010" not in overall
    others = [row for row in rows if row is not overall]
    assert len(others) == 4
    assert all("[0.010, 0.190] (bootstrap)" in row and "paired t" not in row for row in others)


def test_tiny_primary_bounds_are_not_rounded_to_zero(report):
    updater = runpy.run_path(str(UPDATER))
    report["primary_task_score_ci"]["ci95"] = [1e-9, 0.2]
    text = updater["render"](report)
    assert "[1.0e-09, 0.200] (paired t)" in text
    assert updater["HEADLINE_HIGHER"] in text
    number = updater["number"]
    assert number(0) == "0.000"
    assert number(0.0004) == "4.0e-04"
    assert number(-0.0004) == "-4.0e-04"
    assert number(0.0006) == "0.001"
    assert number(None) == "not available"


@pytest.mark.parametrize(
    "record",
    [
        None,
        {},
        {"method": "bootstrap", "n": 92, "df": 91, "ci95": [0.02, 0.18]},
        {"method": "paired_t", "n": 92, "df": 90, "ci95": [0.02, 0.18]},
        {"method": "paired_t", "n": 91, "df": 90, "ci95": [0.02, 0.18]},
        {"method": "paired_t", "n": 92, "df": 91, "ci95": [0.18, 0.02]},
        {"method": "paired_t", "n": 92, "df": 91, "ci95": [0.02, float("nan")]},
        {"method": "paired_t", "n": 92, "df": 91, "ci95": None},
        {"method": "paired_t", "n": 92, "df": 91, "ci95": [0.02, 0.18], "extra": 1},
    ],
    ids=repr,
)
def test_eligible_report_without_valid_primary_interval_fails_closed(report, record):
    render = runpy.run_path(str(UPDATER))["render"]
    # The overall bootstrap interval stays valid and excludes zero, yet it cannot stand in.
    assert report["overall"]["metrics"]["task_score"]["ci95"] == [0.01, 0.19]
    if record is None:
        del report["primary_task_score_ci"]
    else:
        report["primary_task_score_ci"] = record
    with pytest.raises(ValueError, match="paired-t interval"):
        render(report)


@pytest.mark.parametrize("eligibility", [False, None, "true"])
def test_noneligible_primary_suppresses_directional_headline(report, eligibility):
    render = runpy.run_path(str(UPDATER))["render"]
    report["source"]["primary_eligible"] = eligibility
    report["source"]["primary_ineligibility_reasons"] = ["sandbox <missing>"]
    text = render(report)
    assert "No eligible primary result." in text
    assert "Not eligible: sandbox &lt;missing&gt;" in text
    assert 'data-label="Base"' not in text
    assert "Text supplement (secondary)" not in text
    assert "ScreenCheck A</th>" not in text


def test_missing_eligibility_fails_closed(report):
    render = runpy.run_path(str(UPDATER))["render"]
    report["source"].pop("primary_eligible")
    assert "Eligibility not established" in render(report)


def test_manifest_checks_and_no_report(tmp_path, report):
    index = tmp_path / "index.html"
    shutil.copyfile(SITE / "index.html", index)
    before = index.read_bytes()
    subprocess.run([sys.executable, str(UPDATER), "--index", str(index)], check=True)
    assert index.read_bytes() == before
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    update = runpy.run_path(str(UPDATER))["update"]
    approved = hashlib.sha256(summary.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="not allowed in production"):
        update(summary, SHA, index, SUPPLEMENT_SHA, approved_report_sha256=approved)
    with pytest.raises(ValueError, match="outside the repository"):
        update(
            summary,
            SHA,
            SITE.parent / "dist/space/index.html",
            SUPPLEMENT_SHA,
            test_mode=True,
            out_dir=tmp_path,
        )
    with pytest.raises(ValueError, match="outside the repository"):
        update(summary, SHA, index, SUPPLEMENT_SHA, test_mode=True, out_dir=SITE)
    assert index.read_bytes() == before
    for sealed, supplement in (("c" * 64, SUPPLEMENT_SHA), (SHA, "c" * 64), (SHA, None)):
        with pytest.raises(ValueError, match="manifest SHA-256"):
            update(summary, sealed, index, supplement, test_mode=True, out_dir=tmp_path)
        assert index.read_bytes() == before
    bad = copy.deepcopy(report)
    bad["source"].pop("manifest_sha256")
    summary.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        update(summary, SHA, index, SUPPLEMENT_SHA, test_mode=True, out_dir=tmp_path)
    assert index.read_bytes() == before


def test_approved_report_bytes(tmp_path, valid_production_report):
    report = valid_production_report
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    index = tmp_path / "index.html"
    shutil.copyfile(SITE / "index.html", index)
    before = index.read_bytes()
    update = runpy.run_path(str(UPDATER))["update"]
    with pytest.raises(ValueError, match="approved report SHA-256"):
        update(summary, SHA, index, SUPPLEMENT_SHA, approved_report_sha256="0" * 64)
    assert index.read_bytes() == before
    approved = hashlib.sha256(summary.read_bytes()).hexdigest()
    update(summary, report["source"]["manifest_sha256"], index, approved_report_sha256=approved)
    assert "Fixture data, not a result" not in index.read_text(encoding="utf-8")
    text = index.read_text(encoding="utf-8")
    assert "[0.040, 0.160] (paired t)" in text
    assert text.count("[0.050, 0.150] (bootstrap)") == 3
    assert index.read_bytes() != before


@pytest.mark.parametrize("marker", [False, 0, "", None])
@pytest.mark.parametrize("nested", [False, True])
def test_fixture_marker_presence_refused(tmp_path, report, marker, nested):
    report.pop("fixture")
    if nested:
        report["nested"] = [{"fixture": marker}]
    else:
        report["fixture"] = marker
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    approved = hashlib.sha256(summary.read_bytes()).hexdigest()
    index = tmp_path / "index.html"
    shutil.copyfile(SITE / "index.html", index)
    before = index.read_bytes()
    update = runpy.run_path(str(UPDATER))["update"]
    with pytest.raises(ValueError, match="not allowed in production"):
        update(summary, SHA, index, SUPPLEMENT_SHA, approved_report_sha256=approved)
    assert index.read_bytes() == before


def test_fixture_output_is_new_and_does_not_modify_hard_link(tmp_path, report):
    index = tmp_path / "index.html"
    os.link(SITE / "index.html", index)
    before = (SITE / "index.html").read_bytes()
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    update = runpy.run_path(str(UPDATER))["update"]
    with pytest.raises(FileExistsError):
        update(summary, SHA, index, SUPPLEMENT_SHA, test_mode=True, out_dir=tmp_path)
    out_dir = tmp_path / "new"
    update(summary, SHA, index, SUPPLEMENT_SHA, test_mode=True, out_dir=out_dir)
    assert (SITE / "index.html").read_bytes() == before
    assert index.read_bytes() == before
    assert (out_dir / "index.html").read_bytes() != before


def test_fixture_out_dir_rejects_symlink_component(tmp_path, report):
    index = tmp_path / "index.html"
    shutil.copyfile(SITE / "index.html", index)
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    update = runpy.run_path(str(UPDATER))["update"]
    with pytest.raises(ValueError, match="symlinks"):
        update(summary, SHA, index, SUPPLEMENT_SHA, test_mode=True, out_dir=link / "new")


def test_atomic_production_replacement_breaks_hard_link(tmp_path, valid_production_report):
    report = valid_production_report
    index = tmp_path / "index.html"
    os.link(SITE / "index.html", index)
    before = (SITE / "index.html").read_bytes()
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    approved = hashlib.sha256(summary.read_bytes()).hexdigest()
    update = runpy.run_path(str(UPDATER))["update"]
    update(summary, report["source"]["manifest_sha256"], index, approved_report_sha256=approved)
    assert (SITE / "index.html").read_bytes() == before
    assert index.read_bytes() != before


def test_ineligible_production_report_is_not_a_primary_result(tmp_path, valid_production_report):
    report = valid_production_report
    del report["primary_task_score_ci"]
    for scope in (report["source"], report["status"]["primary"]):
        scope["primary_eligible"] = False
        scope["primary_ineligibility_reasons"] = ["sandbox run was not attested"]
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    index = tmp_path / "index.html"
    shutil.copyfile(SITE / "index.html", index)
    update = runpy.run_path(str(UPDATER))["update"]
    approved = hashlib.sha256(summary.read_bytes()).hexdigest()
    update(summary, report["source"]["manifest_sha256"], index, approved_report_sha256=approved)
    result = index.read_text(encoding="utf-8").split("<!-- results:begin -->")[1]
    result = result.split("<!-- results:end -->")[0]
    assert "No eligible primary result." in result
    assert "Not eligible: sandbox run was not attested" in result
    assert 'data-label="Base"' not in result
    assert "ScreenCheck A</th>" not in result


@pytest.mark.parametrize("field", ["primary_eligible", "driver_sandbox", "seeds"])
def test_production_integrity_failure_does_not_write(tmp_path, valid_production_report, field):
    report = valid_production_report
    report["source"][field] = None
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    index = tmp_path / "index.html"
    shutil.copyfile(SITE / "index.html", index)
    before = index.read_bytes()
    update = runpy.run_path(str(UPDATER))["update"]
    approved = hashlib.sha256(summary.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        update(summary, report["source"]["manifest_sha256"], index, approved_report_sha256=approved)
    assert index.read_bytes() == before


def test_missing_primary_interval_is_not_written(tmp_path, valid_production_report):
    report = valid_production_report
    del report["primary_task_score_ci"]
    summary = tmp_path / "report.json"
    summary.write_text(json.dumps(report), encoding="utf-8")
    index = tmp_path / "index.html"
    shutil.copyfile(SITE / "index.html", index)
    before = index.read_bytes()
    update = runpy.run_path(str(UPDATER))["update"]
    approved = hashlib.sha256(summary.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="primary task-score interval"):
        update(summary, report["source"]["manifest_sha256"], index, approved_report_sha256=approved)
    assert index.read_bytes() == before
