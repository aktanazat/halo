"""Fail closed before rendering an approved sealed-holdout report."""

import hashlib
import json
import math
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().parent / "fixtures"
HOLDOUT = ROOT / "research/holdout"


def _load(path):
    return json.loads(Path(path).read_bytes())


def validate_review(path, out_dir, work):
    """Allow marked fixture previews only in fresh, external directories."""
    if out_dir is None or work is None:
        raise ValueError("Fixture review requires fresh output and work directories")
    out_dir = Path(os.path.abspath(out_dir))
    work = Path(os.path.abspath(work))
    for target in (out_dir, work):
        if target.exists() or target.is_symlink():
            raise ValueError("Fixture review directories must not exist")
        for component in (target, *target.parents):
            if component.is_symlink() or getattr(os.path, "isjunction", lambda _: False)(component):
                raise ValueError("Fixture review paths must not traverse links or junctions")
        if target.resolve().is_relative_to(ROOT):
            raise ValueError("Fixture review directories must be outside the repository")
    if work.parent != out_dir:
        raise ValueError("Fixture work directory must be a direct child of the output directory")
    report = _load(path)
    if not isinstance(report, dict) or report.get("fixture") != "FIXTURE, not a result":
        raise ValueError("Review mode requires a marked synthetic fixture")
    return report


def validate_primary_eligibility(report):
    """Validate eligibility metadata and return whether the primary is eligible."""
    source = report.get("source")
    status = report.get("status")
    primary = status.get("primary") if isinstance(status, dict) else None
    if not isinstance(source, dict) or not isinstance(primary, dict):
        raise ValueError("Missing primary eligibility provenance")  # noqa: TRY004
    eligible = source.get("primary_eligible")
    reasons = source.get("primary_ineligibility_reasons")
    if (
        type(eligible) is not bool
        or not isinstance(reasons, list)
        or any(not isinstance(reason, str) or not reason for reason in reasons)
        or bool(reasons) == eligible
    ):
        raise ValueError("Missing or invalid primary eligibility and ineligibility reasons")
    if (
        primary.get("primary_eligible") is not eligible
        or primary.get("primary_ineligibility_reasons") != reasons
    ):
        raise ValueError("Primary eligibility status disagrees with source")
    if eligible and (source.get("partial") is not False or primary.get("partial") is not False):
        raise ValueError("Eligible primary results must be complete")
    sandbox = source.get("driver_sandbox")
    if (
        not isinstance(sandbox, dict)
        or sandbox.get("provider") != "modal"
        or not isinstance(sandbox.get("app_id"), str)
        or not re.fullmatch(r"ap-.+", sandbox["app_id"])
        or not isinstance(sandbox.get("image_id"), str)
        or not re.fullmatch(r"im-.+", sandbox["image_id"])
        or not isinstance(sandbox.get("modal_sdk_version"), str)
        or not sandbox["modal_sdk_version"].strip()
        or any(
            not isinstance(sandbox.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", sandbox[key])
            for key in ("image_definition_sha256", "evaluator_sha256")
        )
    ):
        raise ValueError("Missing or malformed driver sandbox provenance")
    return eligible


def validate_primary_interval(report, eligible, expected_n):
    """Require the paired Student-t record exactly when the primary is eligible and complete.

    The record is {"method": "paired_t", "n": N, "df": N - 1, "ci95": [lower, upper]}. A missing
    or malformed record rejects the report: no other interval stands in for it, so the
    descriptive bootstrap intervals never decide a published headline.
    """
    record = report.get("primary_task_score_ci")
    if not eligible:
        if record is not None:
            raise ValueError("Only eligible complete reports carry a primary task-score interval")
        return
    if not isinstance(record, dict) or set(record) != {"method", "n", "df", "ci95"}:
        raise ValueError("Missing or invalid primary task-score interval")
    n, df, bounds = record["n"], record["df"], record["ci95"]
    if (
        record["method"] != "paired_t"
        or type(n) is not int
        or type(df) is not int
        or n != expected_n
        or df != n - 1
        or not isinstance(bounds, list)
        or len(bounds) != 2
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in bounds)
        or bounds[0] > bounds[1]
    ):
        raise ValueError("Missing or invalid primary task-score interval")


def validate_report(path, approved_sha256):
    """Check the approved bytes and the provenance actually emitted by report.py.

    An owner-approved digest is an integrity pin, not proof that source data are genuine.
    """
    path = Path(path).resolve()
    if path.is_relative_to(FIXTURES.resolve()):
        raise ValueError("Fixture paths cannot be rendered as results")
    data = path.read_bytes()
    if not isinstance(approved_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", approved_sha256):
        raise ValueError("A lowercase approved report SHA-256 is required")
    if hashlib.sha256(data).hexdigest() != approved_sha256:
        raise ValueError("Report does not match the approved SHA-256")
    report = json.loads(data)
    if not isinstance(report, dict) or "fixture" in report:
        raise ValueError("Fixture reports cannot be rendered as results")
    manifest_bytes = (HOLDOUT / "sealed_holdout_v2.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    pin = re.search(
        r"V2 SHA-256 `([0-9a-f]{64})`", (HOLDOUT / "SEALED.md").read_text(encoding="utf-8")
    )
    if not pin or hashlib.sha256(manifest_bytes).hexdigest() != pin.group(1):
        raise ValueError("Sealed manifest does not match the documented pin")
    source = report.get("source")
    if not isinstance(source, dict) or report.get("schema") != "labos.paired_holdout.report.v2":
        raise ValueError("Expected a sealed v2 report with source provenance")
    if report.get("primary") != "overall" or source.get("manifest_sha256") != pin.group(1):
        raise ValueError("Report does not match the pinned primary manifest")
    if source.get("schema") != "labos.paired_holdout.v1" or any(
        source.get(key) != manifest[key] for key in ("lab_os_commit", "grade_version")
    ):
        raise ValueError("Report evaluator provenance does not match the sealed manifest")
    seeds = source.get("seeds")
    if (
        not isinstance(seeds, list)
        or any(type(seed) is not int for seed in seeds)
        or set(seeds) != {0, 1, 2}
        or len(seeds) != 3
        or not isinstance(source.get("partial"), bool)
    ):
        raise ValueError("Expected evaluator seeds 0, 1, and 2")
    observed_seeds = source.get("observed_seeds")
    if (
        not isinstance(observed_seeds, list)
        or any(type(seed) is not int for seed in observed_seeds)
        or len(set(observed_seeds)) != len(observed_seeds)
        or not set(observed_seeds).issubset(seeds)
        or (not source["partial"] and set(observed_seeds) != set(seeds))
    ):
        raise ValueError("Observed seeds do not match evaluator seeds")
    status = report.get("status")
    if not isinstance(status, dict) or not isinstance(status.get("primary"), dict):
        raise ValueError("Missing primary status")  # noqa: TRY004
    if status["primary"].get("partial") is not source["partial"]:
        raise ValueError("Primary status disagrees with source")
    eligible = validate_primary_eligibility(report)
    if not isinstance(source.get("scope"), str) or not source["scope"]:
        raise ValueError("Missing evaluator scope")
    policies = source.get("policies")
    if not isinstance(policies, dict):
        raise ValueError("Missing arm policies")  # noqa: TRY004
    identities = []
    for arm in ("base", "tuned"):
        policy = policies.get(arm)
        if not isinstance(policy, dict) or policy.get("policy") != "openai":
            raise ValueError("Both arms must be model endpoints")
        url, model = policy.get("url"), policy.get("model")
        if not isinstance(url, str) or not isinstance(model, str) or not model.strip():
            raise ValueError("Missing endpoint or model identity")
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Invalid model endpoint")
        port = parsed.port
        default_port = 80 if parsed.scheme == "http" else 443
        identities.append(
            (
                parsed.scheme,
                parsed.hostname.lower(),
                None if port == default_port else port,
                parsed.path.rstrip("/"),
                model,
            )
        )
    if identities[0] == identities[1]:
        raise ValueError("Base and tuned identities must differ")
    strata = report.get("strata")
    if not isinstance(strata, dict):
        raise ValueError("Missing primary strata")  # noqa: TRY004
    primary_n = len(manifest["episodes"])
    groups = [(report.get("overall"), primary_n)] + [
        (strata.get(key), count)
        for key, count in (("text", 20), ("screencheck_a", 36), ("screencheck_b", 36))
    ]
    if "text_supp" in strata:
        supplement_pin = re.search(
            r"supplement SHA-256 `([0-9a-f]{64})`",
            (HOLDOUT / "SEALED.md").read_text(encoding="utf-8"),
        )
        if (
            not supplement_pin
            or source.get("supplement_manifest_sha256") != supplement_pin.group(1)
            or not isinstance(status.get("supplement"), dict)
            or not isinstance(status["supplement"].get("partial"), bool)
        ):
            raise ValueError("Missing supplement provenance or status")
        groups.append((strata["text_supp"], 40))
    for group, count in groups:
        if not isinstance(group, dict) or group.get("requested_episodes") != count:
            raise ValueError("Primary scope does not match the sealed manifest")
        metric = group.get("metrics", {}).get("task_score", {})
        if not isinstance(metric, dict) or any(
            k not in metric for k in ("base", "tuned", "delta", "ci95", "episodes", "paired_runs")
        ):
            raise ValueError("Missing paired task-score fields")
        n, runs = metric["episodes"], metric["paired_runs"]
        if type(n) is not int or type(runs) is not int or not 0 <= n <= count or runs < n:
            raise ValueError("Invalid paired counts")
        max_seeds = len(seeds) if count == 40 else len(observed_seeds)
        if runs > n * max_seeds:
            raise ValueError("Paired runs exceed observed episode-seed combinations")
        partial = status["supplement"]["partial"] if count == 40 else source["partial"]
        if not partial and (n != count or runs != count * len(seeds)):
            raise ValueError("Complete result does not contain every episode and seed")
        for key in ("base", "tuned", "delta"):
            value = metric[key]
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError("Invalid paired estimate")
        if n and any(metric[k] is None for k in ("base", "tuned", "delta")):
            raise ValueError("Both paired arms are required")
        if not n and (
            runs or any(metric[k] is not None for k in ("base", "tuned", "delta", "ci95"))
        ):
            raise ValueError("Empty paired scope must not contain estimates")
        ci = metric["ci95"]
        if ci is not None and (
            not isinstance(ci, list)
            or len(ci) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in ci)
            or ci[0] > ci[1]
        ):
            raise ValueError("Invalid confidence interval")
    validate_primary_interval(report, eligible, primary_n)
    return report
