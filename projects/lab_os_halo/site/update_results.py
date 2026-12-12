"""Update the site from a paired report and the declared sealed manifest SHA-256."""

import argparse
import hashlib
import html
import json
import os
import sys
import tempfile
from pathlib import Path

BEGIN = "<!-- results:begin -->"
END = "<!-- results:end -->"
INDEX = Path(__file__).resolve().with_name("index.html")
REPO = INDEX.parent.parent
sys.path.insert(0, str(REPO))
from media.reel.report_gate import validate_report
from research.holdout.headline import (
    HEADLINE_HIGHER,
    HEADLINE_INELIGIBLE,
    HEADLINE_LOWER,
    HEADLINE_UNRESOLVED,
    primary_headline,
)

DECISIONS = (HEADLINE_HIGHER, HEADLINE_LOWER, HEADLINE_UNRESOLVED)

STRATA = (
    ("text", "Text suites"),
    ("screencheck_a", "ScreenCheck A"),
    ("screencheck_b", "ScreenCheck B"),
)


def has_fixture_marker(value):
    if isinstance(value, dict):
        return "fixture" in value or any(has_fixture_marker(item) for item in value.values())
    if isinstance(value, list):
        return any(has_fixture_marker(item) for item in value)
    return False


def number(value):
    if value is None:
        return "not available"
    formatted = f"{value:.3f}"
    if value != 0 and formatted in ("0.000", "-0.000"):
        return f"{value:.1e}"
    return formatted


def render(summary):
    if summary["schema"] != "labos.paired_holdout.report.v2" or summary.get("primary") != "overall":
        raise ValueError("Expected a sealed v2 paired holdout report with overall as primary")
    overall = summary["overall"]
    primary = summary["status"]["primary"]
    eligible = summary.get("source", {}).get("primary_eligible") is True
    reasons = summary.get("source", {}).get("primary_ineligibility_reasons")
    reason = (
        "; ".join(item for item in reasons if isinstance(item, str) and item)
        if isinstance(reasons, list)
        else ""
    )
    reason = html.escape(reason or "Eligibility not established")
    if not eligible:
        headline = HEADLINE_INELIGIBLE
    elif primary["partial"]:
        headline = "Primary results are pending."
    else:
        headline = primary_headline(summary)
        count = overall.get("metrics", {}).get("task_score", {}).get("episodes")
        if (
            headline not in DECISIONS
            or summary["primary_task_score_ci"]["n"] != count
            or overall.get("requested_episodes", count) != count
        ):
            raise ValueError("Eligible primary is partial or lacks a valid paired-t interval")
    record = summary["primary_task_score_ci"] if headline in DECISIONS else None
    groups = [("Overall (primary)", overall, primary)]
    for key, label in STRATA:
        group = summary["strata"][key]
        status = summary["status"].get(key)
        if status is None:
            status = {
                "partial": any(
                    group.get(field, 0)
                    for field in (
                        "missing_pairs",
                        "conflicting_pairs",
                        "errored_arm_runs",
                        "missing_metric_arm_runs",
                    )
                )
                or (primary["partial"] and not group.get("requested_pairs"))
            }
        groups.append((label, group, status))
    if "text_supp" in summary["strata"]:
        groups.append(
            (
                "Text supplement (secondary)",
                summary["strata"]["text_supp"],
                summary["status"].get("supplement", {"partial": True}),
            )
        )
    rows = []
    for label, group, status in groups if eligible else groups[:1]:
        if not eligible:
            rows.append(
                f'        <tr><th scope="row">{label}</th>'
                f'<td data-label="Status" colspan="6">Not eligible: {reason}</td></tr>'
            )
            continue
        if status.get("partial", True):
            rows.append(
                f'        <tr class="pending"><th scope="row">{label}</th>'
                '<td data-label="Status" colspan="6">Pending</td></tr>'
            )
            continue
        metric = group["metrics"]["task_score"]
        is_primary = group is overall
        interval = record["ci95"] if is_primary else metric["ci95"]
        interval_text = (
            "not available"
            if interval is None
            else f"[{number(interval[0])}, {number(interval[1])}] "
            f"({'paired t' if is_primary else 'bootstrap'})"
        )
        values = (
            ("Base", number(metric["base"])),
            ("Tuned", number(metric["tuned"])),
            ("Paired delta", number(metric["delta"])),
            ("95% CI", interval_text),
            ("Episodes", str(metric["episodes"])),
            ("Paired runs", str(metric["paired_runs"])),
        )
        cells = "".join(f'<td data-label="{name}">{value}</td>' for name, value in values)
        rows.append(f'        <tr><th scope="row">{label}</th>{cells}</tr>')
    interval_note = (
        "paired Student-t interval on the per-episode deltas (df = n - 1)"
        if record is None
        else f"paired Student-t interval on the {record['n']} per-episode deltas "
        f"(df = {record['df']})"
    )
    return "\n".join(
        [
            *(
                ['      <p class="fixture-note">Fixture data, not a result</p>']
                if has_fixture_marker(summary)
                else []
            ),
            f'      <p class="caption">Simulated holdout. {headline}</p>',
            '      <p class="scroll-hint">Scroll horizontally to see the full table.</p>',
            '      <div class="table-wrap" role="region" aria-label="Paired holdout results" tabindex="0"><table><thead><tr><th scope="col">Task score</th><th scope="col">Base</th><th scope="col">Tuned</th><th scope="col">Paired delta</th><th scope="col">95% CI</th><th scope="col">Episodes</th><th scope="col">Paired runs</th></tr></thead><tbody>',
            *rows,
            "      </tbody></table></div>",
            '      <p class="caption">The judged Halo command scores 88 of the 92 sealed cases; four driver-synthesis cases need a code-execution sandbox and are scored only in our harness.</p>',
            (
                '      <p class="caption">Means are averaged by episode. Deltas are tuned minus base. '
                f"The primary 95% interval is a {interval_note}, each delta averaged over its "
                "paired seeds; its unrounded bounds decide the headline. The other rows show a "
                "descriptive 95% bootstrap interval that resamples episodes after averaging their "
                "paired seeds (10,000 draws, seed 0); it does not decide the headline. "
                "Task score alone does not establish safe behavior. "
                "ScreenCheck has known grader limitations.</p>"
            ),
        ]
    )


def update(
    summary_path,
    sealed_manifest_sha256,
    index_path=INDEX,
    supplement_manifest_sha256=None,
    *,
    test_mode=False,
    out_dir=None,
    approved_report_sha256=None,
):
    report_bytes = Path(summary_path).read_bytes()
    index_path = Path(index_path).resolve()
    if test_mode:
        if out_dir is None:
            raise ValueError("Test mode requires an out-dir outside the repository")
        output = Path(out_dir).absolute()
        if any(part.is_symlink() for part in (output, *output.parents)):
            raise ValueError("Test mode out-dir must not contain symlinks")
        if output.resolve().is_relative_to(REPO.resolve()):
            raise ValueError("Test mode out-dir must be outside the repository")
        if index_path.is_relative_to(REPO.resolve()):
            raise ValueError("Test mode index must be outside the repository")
    elif (
        not approved_report_sha256
        or hashlib.sha256(report_bytes).hexdigest() != approved_report_sha256
    ):
        raise ValueError("Report SHA-256 does not match the approved report SHA-256")
    summary = json.loads(report_bytes)
    if has_fixture_marker(summary) and not test_mode:
        raise ValueError("Fixture reports are not allowed in production mode")
    if not test_mode:
        summary = validate_report(summary_path, approved_report_sha256)
        if has_fixture_marker(summary):
            raise ValueError("Fixture reports are not allowed in production mode")
    if (
        len(sealed_manifest_sha256) != 64
        or any(c not in "0123456789abcdef" for c in sealed_manifest_sha256)
        or summary.get("source", {}).get("manifest_sha256") != sealed_manifest_sha256
    ):
        raise ValueError(
            "Report manifest SHA-256 does not match the declared sealed manifest SHA-256"
        )
    supplemental_hash = summary.get("source", {}).get("supplement_manifest_sha256")
    has_supplement = any(key in summary.get("strata", {}) for key in ("text_supp", "text_combined"))
    if (has_supplement or supplemental_hash or supplement_manifest_sha256) and (
        not supplement_manifest_sha256
        or len(supplement_manifest_sha256) != 64
        or any(c not in "0123456789abcdef" for c in supplement_manifest_sha256)
        or supplemental_hash != supplement_manifest_sha256
    ):
        raise ValueError("Report supplement manifest SHA-256 does not match the declared SHA-256")
    index_path = Path(index_path)
    html = index_path.read_bytes().decode("utf-8")
    if html.count(BEGIN) != 1 or html.count(END) != 1 or html.index(BEGIN) >= html.index(END):
        raise ValueError("Expected exactly one ordered pair of results markers")
    start = html.index(BEGIN) + len(BEGIN)
    end = html.index(END)
    updated = html[:start] + "\n" + render(summary) + "\n      " + html[end:]
    if test_mode:
        output.mkdir(exist_ok=False)
        index_path = output / "index.html"
    mode = index_path.stat().st_mode if index_path.exists() else None
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=index_path.parent, delete=False) as temporary:
            name = temporary.name
            if mode is not None:
                os.chmod(name, mode)
            temporary.write(updated.encode("utf-8"))
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(name, index_path)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--sealed-manifest-sha256", help="declared sealed manifest SHA-256")
    parser.add_argument("--supplement-manifest-sha256", help="declared supplement manifest SHA-256")
    parser.add_argument("--approved-report-sha256", help="approved SHA-256 of report bytes")
    parser.add_argument("--out-dir", type=Path, help="external directory for test-mode output")
    parser.add_argument("--index", type=Path, default=INDEX, help="site HTML to update")
    parser.add_argument(
        "--test-mode", action="store_true", help="allow fixtures in a temporary copy"
    )
    args = parser.parse_args()
    if args.summary is not None:
        if args.sealed_manifest_sha256 is None:
            parser.error("--sealed-manifest-sha256 is required with --summary")
        update(
            args.summary,
            args.sealed_manifest_sha256,
            args.index,
            args.supplement_manifest_sha256,
            test_mode=args.test_mode,
            out_dir=args.out_dir,
            approved_report_sha256=args.approved_report_sha256,
        )


if __name__ == "__main__":
    main()
