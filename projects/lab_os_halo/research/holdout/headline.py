"""Canonical wording and decision rule for paired holdout outcome headlines.

Dependency-free on purpose: the site and media code import this without numpy or scipy.
"""

import math

HEADLINE_PARTIAL = "Primary results are partial."
HEADLINE_HIGHER = (
    "The tuned model scored higher than the base model on the sealed simulator holdout."
)
HEADLINE_LOWER = "The tuned model scored lower than the base model on the sealed simulator holdout."
HEADLINE_UNRESOLVED = (
    "The 95% interval includes zero, so the difference is not resolved at this sample size."
)
HEADLINE_INELIGIBLE = "No eligible primary result."

REPORT_SCHEMA = "labos.paired_holdout.report.v2"
PRIMARY_CI_METHOD = "paired_t"
_PRIMARY_CI_FIELDS = {"method", "n", "df", "ci95"}


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _is_real(value):
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _partial(report):
    source = _mapping(report.get("source"))
    primary = _mapping(_mapping(report.get("status")).get("primary"))
    return bool(source.get("partial")) or bool(primary.get("partial"))


def primary_ci(report):
    """Return the stored primary task-score interval record, or None.

    Only a complete, eligible sealed v2 report carries one. A partial or ineligible report, or a
    missing or malformed record, gives None; no other interval is substituted. The record is
    {"method": "paired_t", "n": N, "df": N - 1, "ci95": [lower, upper]} with finite bounds.
    """
    if not isinstance(report, dict) or _partial(report):
        return None
    if (
        report.get("schema") != REPORT_SCHEMA
        or _mapping(report.get("source")).get("primary_eligible") is not True
    ):
        return None
    item = report.get("primary_task_score_ci")
    if not isinstance(item, dict) or set(item) != _PRIMARY_CI_FIELDS:
        return None
    n, df, interval = item["n"], item["df"], item["ci95"]
    if (
        item["method"] != PRIMARY_CI_METHOD
        or type(n) is not int
        or type(df) is not int
        or n < 2
        or df != n - 1
        or not isinstance(interval, list)
        or len(interval) != 2
        or not all(_is_real(bound) for bound in interval)
        or interval[0] > interval[1]
    ):
        return None
    return item


def primary_headline(report):
    """Return the headline for a paired holdout report.

    Partial results come first, then ineligible ones. An eligible complete report is decided only
    by the raw bounds of its stored primary paired-t interval: a positive lower bound is higher, a
    negative upper bound is lower, anything else is unresolved. A missing or malformed record
    reports no eligible result; the descriptive bootstrap intervals are never consulted.
    """
    if isinstance(report, dict) and _partial(report):
        return HEADLINE_PARTIAL
    item = primary_ci(report)
    if item is None:
        return HEADLINE_INELIGIBLE
    lower, upper = item["ci95"]
    if lower > 0:
        return HEADLINE_HIGHER
    if upper < 0:
        return HEADLINE_LOWER
    return HEADLINE_UNRESOLVED
