"""Tests for HTML cleaning, deduplication, truncation logging, email & LinkedIn regex extraction."""

from __future__ import annotations

from pathlib import Path

from app.extractor import extract_candidates_from_html, normalize_email, normalize_linkedin_url
from app.preprocessor import (
    load_preprocessed_cache,
    preprocess_crawl_summary,
    save_preprocessed_cache,
)
from models.schemas import CrawledPage, CrawlSummary

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_email_and_linkedin_extraction_and_filtering():
    home_html = (FIXTURES_DIR / "acme_home.html").read_text(encoding="utf-8")
    about_html = (FIXTURES_DIR / "acme_about.html").read_text(encoding="utf-8")

    c1 = extract_candidates_from_html(home_html)
    assert c1.emails == ["sales@acmecloud.io"]
    assert c1.linkedin_company_urls == ["https://www.linkedin.com/company/acmecloud-io"]

    c2 = extract_candidates_from_html(about_html)
    assert c2.emails == ["sales@acmecloud.io", "support@acmecloud.io"]
    assert c2.linkedin_in_urls == [
        "https://www.linkedin.com/in/elenavance",
        "https://www.linkedin.com/in/marcus-chen-cto",
    ]

    # Placeholders, JSON-escaped prefixes, and asset names are rejected/cleaned
    assert normalize_email("u003einfo@postman.com") == "info@postman.com"
    assert normalize_email("example@example.com") is None
    assert normalize_email("logo@2x.png") is None
    assert normalize_email("noreply@acmecloud.io") is None
    assert normalize_linkedin_url("in", "sharing") is None


def test_html_cleaning_dedupe_truncation_and_cache(tmp_path: Path):
    home_html = (FIXTURES_DIR / "acme_home.html").read_text(encoding="utf-8")
    about_html = (FIXTURES_DIR / "acme_about.html").read_text(encoding="utf-8")

    summary = CrawlSummary(
        domain="acmecloud.io",
        root_url="https://acmecloud.io/",
        visited_pages=[
            CrawledPage(
                url="https://acmecloud.io/",
                final_url="https://acmecloud.io/",
                status_code=200,
                status_label="ok",
                title="AcmeCloud — Enterprise Workflow Automation",
                raw_html=home_html,
            ),
            CrawledPage(
                url="https://acmecloud.io/about",
                final_url="https://acmecloud.io/about",
                status_code=200,
                status_label="ok",
                title="Leadership & Contact | AcmeCloud",
                raw_html=about_html,
            ),
            CrawledPage(
                url="https://acmecloud.io/careers",
                final_url="https://acmecloud.io/careers",
                status_code=200,
                status_label="ok",
                title="Careers",
                raw_html="<html><body><main><h1>Careers</h1><p>" + ("Join our engineering team building distributed systems. " * 60) + "</p></main></body></html>",
            ),
        ],
    )

    # Normal budget: preserves clean text without nav/cookie/script noise and dedupes paragraphs
    pre = preprocess_crawl_summary(summary, max_content_tokens=12000)
    assert "Accept cookies" not in pre.combined_text
    assert "console.log" not in pre.combined_text
    assert "=== PAGE: https://acmecloud.io/about" in pre.combined_text
    assert pre.candidates.emails == ["sales@acmecloud.io", "support@acmecloud.io"]
    assert not pre.truncation.was_truncated

    # Duplicate paragraph on home page appears only once
    assert pre.combined_text.count("AI-assisted cloud orchestration platform") == 1

    # Save and reload cache
    save_preprocessed_cache(tmp_path, pre)
    loaded = load_preprocessed_cache(tmp_path, "acmecloud.io")
    assert loaded is not None
    assert loaded.total_tokens == pre.total_tokens
    assert loaded.candidates.emails == pre.candidates.emails

    # Tight budget triggers explicit truncation record (never silent)
    tight = preprocess_crawl_summary(summary, max_content_tokens=180)
    assert tight.truncation.was_truncated
    assert tight.truncation.reason is not None
    assert tight.truncation.dropped_pages or tight.truncation.trimmed_pages
