"""Scrape public vendor instrument documentation via Firecrawl to ground Lab OS physics and SCPI protocols.

Pure standard library implementation with a hard ``--max-urls`` cap (<= 10, default 7)
to stay tightly within Firecrawl competition credit budgets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_MANIFEST = REPO_ROOT / "docs" / "vendor_sources_manifest.json"
DEFAULT_OUT_DOC = REPO_ROOT / "docs" / "FIRECRAWL_MANUAL_GROUNDING.md"
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v1/scrape"
API_KEY_ENV = "FIRECRAWL_API_KEY"
HARD_MAX_URLS = 10
DEFAULT_EXCERPT_CHARS = 1200

CURATED_MANUAL_SOURCES: tuple[dict[str, str], ...] = (
    {
        "url": "https://pyvisa.readthedocs.io/en/latest/introduction/communication.html",
        "domain": "manual2driver",
        "instrument": "PyVISA / SCPI Communication",
        "grounding_scope": "Termination characters, read-back query verification, and VISA timeout handling.",
    },
    {
        "url": "https://www.lakeshore.com/products/categories/overview/temperature-products/cryogenic-temperature-controllers/model-336-cryogenic-temperature-controller",
        "domain": "manual2driver",
        "instrument": "Lake Shore Model 336 Cryogenic Controller",
        "grounding_scope": "Unseen TC-336 analog: zone/ramp telemetry, sensor read-back, and cryogenic limits.",
    },
    {
        "url": "https://www.qdusa.com/products/ppms.html",
        "domain": "ppms",
        "instrument": "Quantum Design PPMS",
        "grounding_scope": "Persistent-mode switch heater sequencing, helium thermal margin, and field limits.",
    },
    {
        "url": "https://www.gamry.com/application-notes/EIS/basics-of-electrochemical-impedance-spectroscopy/",
        "domain": "potentiostat",
        "instrument": "Gamry EIS Basics Application Note",
        "grounding_scope": "Randles equivalent circuit spectroscopy, small-signal linearity, and iR compensation.",
    },
    {
        "url": "https://www.palmsens.com/knowledgebase-article/cyclic-voltammetry/",
        "domain": "potentiostat",
        "instrument": "PalmSens Cyclic Voltammetry Guide",
        "grounding_scope": "OCP read-back, potential scan limits, vertex reversals, and current compliance bounds.",
    },
    {
        "url": "https://www.agilent.com/en/product/liquid-chromatography/hplc-systems/analytical-hplc-systems/1260-infinity-ii-lc-system",
        "domain": "hplc",
        "instrument": "Agilent 1260 Infinity II LC System",
        "grounding_scope": "Binary gradient pump pressure envelope, flow rate limits, and equilibration.",
    },
    {
        "url": "https://www.agilent.com/en/support/liquid-chromatography/hplc-troubleshooting-guide",
        "domain": "hplc",
        "instrument": "Agilent HPLC Troubleshooting Guide",
        "grounding_scope": "Salt precipitation flush transitions, trapped air bubbles, clogged frit pressure creep.",
    },
)


def _strip_unicode_dashes(text: str) -> str:
    return text.replace("\u2014", "-").replace("\u2013", "-")


def compact_excerpt(markdown: str, max_chars: int = DEFAULT_EXCERPT_CHARS) -> str:
    """Clean markdown into a compact ASCII-dash technical excerpt up to ``max_chars``."""
    cleaned = _strip_unicode_dashes(markdown)
    # Drop markdown image links and excessive whitespace while preserving readable headings/text.
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", cleaned)
    lines = [line.strip() for line in cleaned.splitlines()]
    kept = [line for line in lines if line and not line.startswith("![")]
    joined = "\n".join(kept)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    if len(joined) <= max_chars:
        return joined
    clipped = joined[: max_chars - 3].rstrip()
    return f"{clipped}..."


def scrape_url(
    url: str,
    *,
    api_key: str,
    scrape_endpoint: str = FIRECRAWL_SCRAPE_URL,
    timeout: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Scrape one public URL via Firecrawl v1 ``/scrape``."""
    payload = json.dumps({"url": url, "formats": ["markdown"], "onlyMainContent": True}).encode("utf-8")
    req = urllib.request.Request(
        scrape_endpoint,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    with opener(req, timeout=timeout) as resp:
        status_code = getattr(resp, "status", 200)
        body = json.loads(resp.read().decode("utf-8"))
    if not body.get("success", True):
        raise RuntimeError(str(body.get("error") or "Firecrawl returned success=false"))
    data = body.get("data") or {}
    markdown = data.get("markdown") or ""
    metadata = data.get("metadata") or {}
    digest = hashlib.sha256(markdown.encode("utf-8")).hexdigest() if markdown else ""
    title = " ".join(str(metadata.get("title") or "").split())
    return {
        "http_status": int(status_code),
        "title": _strip_unicode_dashes(title),
        "markdown_sha256": digest,
        "markdown_chars": len(markdown),
        "excerpt": compact_excerpt(markdown, max_chars=DEFAULT_EXCERPT_CHARS),
    }


def ingest_sources(
    sources: Sequence[dict[str, str]] = CURATED_MANUAL_SOURCES,
    *,
    max_urls: int = 7,
    api_key: str,
    scrape_endpoint: str = FIRECRAWL_SCRAPE_URL,
    timeout: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Ingest up to ``max_urls`` curated sources, tolerating per-URL errors."""
    if max_urls < 1 or max_urls > HARD_MAX_URLS:
        raise ValueError(f"--max-urls must be between 1 and {HARD_MAX_URLS}, got {max_urls}")
    selected = list(sources[:max_urls])
    entries: list[dict[str, Any]] = []

    for src in selected:
        t0 = time.monotonic()
        url = src["url"]
        base_record: dict[str, Any] = {
            "url": url,
            "domain": src["domain"],
            "instrument": _strip_unicode_dashes(src["instrument"]),
            "grounding_scope": _strip_unicode_dashes(src["grounding_scope"]),
        }
        try:
            scraped = scrape_url(
                url,
                api_key=api_key,
                scrape_endpoint=scrape_endpoint,
                timeout=timeout,
                opener=opener,
            )
            entries.append(
                {
                    **base_record,
                    "status": "ok",
                    "error": None,
                    "latency_s": round(time.monotonic() - t0, 3),
                    **scraped,
                }
            )
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:240]
            entries.append(
                {
                    **base_record,
                    "status": "error",
                    "http_status": exc.code,
                    "error": _strip_unicode_dashes(f"HTTP {exc.code}: {err_body}"),
                    "title": "",
                    "markdown_sha256": "",
                    "markdown_chars": 0,
                    "excerpt": "",
                    "latency_s": round(time.monotonic() - t0, 3),
                }
            )
        except (urllib.error.URLError, TimeoutError, ValueError, RuntimeError) as exc:
            entries.append(
                {
                    **base_record,
                    "status": "error",
                    "http_status": None,
                    "error": _strip_unicode_dashes(str(exc)[:240]),
                    "title": "",
                    "markdown_sha256": "",
                    "markdown_chars": 0,
                    "excerpt": "",
                    "latency_s": round(time.monotonic() - t0, 3),
                }
            )

    ok_count = sum(1 for item in entries if item["status"] == "ok")
    return {
        "schema": "lab_os.vendor_sources.v1",
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "requested_urls": len(selected),
        "succeeded_urls": ok_count,
        "failed_urls": len(selected) - ok_count,
        "sources": entries,
    }


def render_grounding_markdown(manifest: dict[str, Any]) -> str:
    """Render a compact, em-dash-free markdown summary of Firecrawl-scraped vendor docs."""
    lines: list[str] = [
        "# Firecrawl Vendor Manual Grounding",
        "",
        f"- Generated (UTC): `{manifest['generated_at_utc']}`",
        f"- Schema: `{manifest['schema']}`",
        f"- Scraped URLs: `{manifest['succeeded_urls']} / {manifest['requested_urls']}` succeeded (`{manifest['failed_urls']}` failed)",
        "",
        "## Grounded Sources & Simulator Mapping",
        "",
        "| Domain | Instrument / Topic | Status | Chars | SHA-256 (prefix) | URL |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for src in manifest["sources"]:
        sha_prefix = f"`{src['markdown_sha256'][:12]}`" if src["markdown_sha256"] else "n/a"
        lines.append(
            f"| `{src['domain']}` | {src['instrument']} | `{src['status']}` | "
            f"{src['markdown_chars']} | {sha_prefix} | {src['url']} |"
        )

    lines.extend(["", "## Extracted Technical Excerpts", ""])
    for src in manifest["sources"]:
        lines.append(f"### {src['instrument']} (`{src['domain']}`)")
        lines.append("")
        lines.append(f"- URL: {src['url']}")
        lines.append(f"- Grounding scope: {src['grounding_scope']}")
        if src["status"] == "ok":
            lines.append(f"- Page title: `{src['title'] or 'untitled'}` (`{src['markdown_chars']}` chars)")
            lines.append("")
            lines.append("```markdown")
            lines.append(src["excerpt"] or "(empty content)")
            lines.append("```")
        else:
            lines.append(f"- Scrape error: `{src['error']}`")
        lines.append("")

    rendered = "\n".join(lines).rstrip() + "\n"
    return _strip_unicode_dashes(rendered)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scrape public vendor documentation via Firecrawl.")
    parser.add_argument("--max-urls", type=int, default=7, help="Hard cap on URLs scraped (max 10).")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    parser.add_argument("--out-doc", type=Path, default=DEFAULT_OUT_DOC)
    args = parser.parse_args(argv)

    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        raise SystemExit(f"Set {API_KEY_ENV} before running vendor manual ingestion.")

    manifest = ingest_sources(max_urls=args.max_urls, api_key=api_key, timeout=args.timeout)
    markdown_doc = render_grounding_markdown(manifest)

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    args.out_doc.parent.mkdir(parents=True, exist_ok=True)
    args.out_doc.write_text(markdown_doc, encoding="utf-8")

    print(
        f"Firecrawl ingestion finished: {manifest['succeeded_urls']}/{manifest['requested_urls']} succeeded, "
        f"wrote {args.out_manifest} and {args.out_doc}"
    )
    return 0 if manifest["succeeded_urls"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
