"""Unit tests for Firecrawl vendor manual ingestion (zero network)."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest
from scripts import ingest_vendor_manuals as ivm


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self.status = status
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_max_urls_cap_enforced():
    with pytest.raises(ValueError, match="between 1 and 10"):
        ivm.ingest_sources(max_urls=11, api_key="fc-test")
    with pytest.raises(ValueError, match="between 1 and 10"):
        ivm.ingest_sources(max_urls=0, api_key="fc-test")


def test_partial_failure_tolerance_and_em_dash_stripping(tmp_path):
    sources = [
        {
            "url": "https://example.org/ok",
            "domain": "hplc",
            "instrument": "HPLC Pump \u2014 Guide",
            "grounding_scope": "Pressure \u2014 safety limits",
        },
        {
            "url": "https://example.org/fail",
            "domain": "ppms",
            "instrument": "PPMS Guide",
            "grounding_scope": "Switch heater sequence",
        },
    ]

    def fake_opener(req, timeout=30.0):
        body = json.loads(req.data.decode("utf-8"))
        assert req.headers.get("Authorization") == "Bearer fc-test"
        if body["url"].endswith("/fail"):
            raise urllib.error.HTTPError(
                body["url"], 403, "Forbidden", hdrs=None, fp=io.BytesIO(b"blocked")
            )
        return _FakeResponse(
            {
                "success": True,
                "data": {
                    "markdown": "# HPLC Spec\n\nMax pressure \u2014 600 bar.\n" + ("word " * 300),
                    "metadata": {"title": "Pump Spec \u2014 Agilent"},
                },
            }
        )

    manifest = ivm.ingest_sources(sources, max_urls=2, api_key="fc-test", opener=fake_opener)
    assert manifest["requested_urls"] == 2
    assert manifest["succeeded_urls"] == 1
    assert manifest["failed_urls"] == 1

    ok_entry, err_entry = manifest["sources"]
    assert ok_entry["status"] == "ok"
    assert len(ok_entry["markdown_sha256"]) == 64
    assert len(ok_entry["excerpt"]) <= ivm.DEFAULT_EXCERPT_CHARS
    assert err_entry["status"] == "error"
    assert err_entry["http_status"] == 403

    doc = ivm.render_grounding_markdown(manifest)
    assert "\u2014" not in doc
    assert "\u2014" not in json.dumps(manifest)
    assert "fc-test" not in doc
    assert "fc-test" not in json.dumps(manifest)

    out_doc = tmp_path / "grounding.md"
    out_doc.write_text(doc, encoding="utf-8")
    assert out_doc.stat().st_size < 200_000
