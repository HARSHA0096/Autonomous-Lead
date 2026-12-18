"""Tests for domain validation, URL normalisation, link discovery, and failed-site classification."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.browser import (
    classify_error_message,
    classify_http_status,
    detect_bot_protection,
    extract_links_and_title,
)
from app.crawler import build_common_subpage_urls, heuristic_select_links
from utils.helpers import (
    canonicalize_url,
    is_approved_domain_url,
    normalize_domain,
    validate_and_dedupe_domains,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_domain_validation_and_dedupe():
    raw = [
        "postman.com",
        "https://www.Postman.com/pricing",
        "http://supabase.com",
        "not_a_domain",
        "bad domain.com",
        "localhost",
        "vapi.ai/",
    ]
    valid, invalid = validate_and_dedupe_domains(raw)
    assert valid == ["postman.com", "supabase.com", "vapi.ai"]
    assert len(invalid) == 3
    assert normalize_domain("HTTPS://WWW.Example.IO/about") == "example.io"
    assert normalize_domain("") is None


def test_url_normalisation_and_approved_subdomains():
    assert (
        canonicalize_url("/contact?utm_source=nav&ref=1#top", base_url="https://acmecloud.io")
        == "https://acmecloud.io/contact"
    )
    assert canonicalize_url("/assets/logo.png", base_url="https://acmecloud.io") is None
    assert canonicalize_url("mailto:sales@acmecloud.io", base_url="https://acmecloud.io") is None

    approved = ("www", "docs", "about")
    assert is_approved_domain_url("https://acmecloud.io/about", "acmecloud.io", approved)
    assert is_approved_domain_url("https://docs.acmecloud.io/start", "acmecloud.io", approved)
    assert is_approved_domain_url("https://webflow.com/pricing", "webflow.com", approved)
    assert not is_approved_domain_url("https://status.acmecloud.io", "acmecloud.io", approved)
    assert not is_approved_domain_url("https://external-partner.com/promo", "acmecloud.io", approved)


def test_link_discovery_and_priority_selection():
    html = (FIXTURES_DIR / "acme_home.html").read_text(encoding="utf-8")
    title, links, visible = extract_links_and_title(html, "https://acmecloud.io/")

    assert "AcmeCloud" in title
    assert "https://acmecloud.io/about" in links
    assert "https://acmecloud.io/team" in links
    assert "https://acmecloud.io/contact" in links
    assert "https://docs.acmecloud.io/getting-started" in links
    assert all(not u.endswith(".png") for u in links)
    assert len(visible) > 50

    common = build_common_subpage_urls("https://acmecloud.io/", ("/about", "/team", "/pricing"))
    assert common == [
        "https://acmecloud.io/about",
        "https://acmecloud.io/team",
        "https://acmecloud.io/pricing",
    ]

    selected = heuristic_select_links(
        "acmecloud.io",
        [
            "https://acmecloud.io/blog/tag/release",
            "https://acmecloud.io/pricing",
            "https://acmecloud.io/about",
            "https://acmecloud.io/leadership",
        ],
        limit=2,
    )
    assert selected == ["https://acmecloud.io/about", "https://acmecloud.io/leadership"]


def test_failed_site_and_bot_block_classification():
    assert classify_http_status(403) == "403_forbidden"
    assert classify_http_status(404) == "404_not_found"
    assert classify_http_status(503) == "5xx_server_error"
    assert classify_http_status(200) == "ok"

    dns_label, _ = classify_error_message(RuntimeError("net::ERR_NAME_NOT_RESOLVED at https://bad.invalid"))
    assert dns_label == "dns_error"

    to_label, _ = classify_error_message(TimeoutError("Page.goto: Timeout 30000ms exceeded"))
    assert to_label == "timeout"

    cf_html = (FIXTURES_DIR / "cloudflare_block.html").read_text(encoding="utf-8")
    assert detect_bot_protection(403, "Just a moment...", cf_html, "Checking your browser")

    healthy_html = (FIXTURES_DIR / "acme_home.html").read_text(encoding="utf-8")
    assert not detect_bot_protection(200, "AcmeCloud", healthy_html, "A" * 3000)
