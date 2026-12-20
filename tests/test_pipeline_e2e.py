"""End-to-end multi-domain pipeline tests using local fixtures and mocked LLM/browser."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import main as cli_main
from app.llm_service import BaseLLMProvider, LLMCompletionResult
from models.schemas import CrawledPage, CrawlSummary

FIXTURES_DIR = Path(__file__).parent / "fixtures"


class _FakeBrowserClient:
    def __init__(self, timeout_ms: int = 30000, headless: bool = True) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None


class _FakeCrawler:
    def __init__(self, settings, browser_client, link_selector=None) -> None:
        self.settings = settings

    async def crawl_domain(self, domain: str) -> CrawlSummary:
        if domain == "acmecloud.io":
            home_html = (FIXTURES_DIR / "acme_home.html").read_text(encoding="utf-8")
            about_html = (FIXTURES_DIR / "acme_about.html").read_text(encoding="utf-8")
            return CrawlSummary(
                domain=domain,
                root_url="https://acmecloud.io/",
                robots_checked=True,
                robots_status="loaded",
                visited_pages=[
                    CrawledPage(
                        url="https://acmecloud.io/",
                        final_url="https://acmecloud.io/",
                        status_code=200,
                        status_label="ok",
                        title="AcmeCloud",
                        raw_html=home_html,
                    ),
                    CrawledPage(
                        url="https://acmecloud.io/about",
                        final_url="https://acmecloud.io/about",
                        status_code=200,
                        status_label="ok",
                        title="Leadership | AcmeCloud",
                        raw_html=about_html,
                    ),
                ],
                scraping_time_seconds=0.42,
            )

        # Simulated failed DNS site
        return CrawlSummary(
            domain=domain,
            root_url=f"https://{domain}/",
            robots_checked=True,
            robots_status="unavailable (ConnectError)",
            visited_pages=[
                CrawledPage(
                    url=f"https://{domain}/",
                    final_url=f"https://{domain}/",
                    status_code=None,
                    status_label="dns_error",
                    error_detail="DNS resolution failed: ERR_NAME_NOT_RESOLVED",
                )
            ],
            access_errors=[f"could not access https://{domain}/: dns_error"],
            scraping_time_seconds=0.15,
        )


class _MockLLMProvider(BaseLLMProvider):
    async def complete_json(self, messages, model, json_schema=None, schema_name="x", temperature=0.0):
        payload = {
            "company_name": "AcmeCloud",
            "domain": "acmecloud.io",
            "company_overview": "AcmeCloud offers AI-assisted cloud orchestration for DevOps teams. It helps companies automate Kubernetes and reduce cloud waste.",
            "products_services": ["AcmeCluster Autopilot", "AcmeGuard Policy Engine"],
            "target_audience": {
                "primary_icp": "Mid-market DevOps and platform engineering teams",
                "customer_segments": ["Mid-market SaaS"],
                "personas": ["VP of Engineering", "SRE Leaders"],
            },
            "contact_points": {
                "emails": ["sales@acmecloud.io", "support@acmecloud.io"],
                "sales_email": "sales@acmecloud.io",
                "support_email": "support@acmecloud.io",
                "contact_page": "https://acmecloud.io/about",
            },
            "leadership": [
                {
                    "name": "Elena Vance",
                    "title": "CEO & Co-Founder",
                    "linkedin_url": "https://www.linkedin.com/in/elenavance",
                    "source_url": "https://acmecloud.io/about",
                }
            ],
        }
        return LLMCompletionResult(
            content=json.dumps(payload),
            model=model,
            input_tokens=450,
            output_tokens=160,
            total_tokens=610,
            requests_made=1,
        )


@pytest.mark.asyncio
async def test_multi_domain_run_with_one_failure_and_one_invalid(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("TAVILY_API_KEY", "")

    out_json = tmp_path / "output.json"
    out_csv = tmp_path / "output.csv"
    out_evidence_csv = tmp_path / "evidence.csv"

    args = SimpleNamespace(
        domains=["acmecloud.io", "thisdoesnotexist-xyz123.com", "invalid_domain"],
        input=None,
        no_llm=False,
        refresh=True,
        max_pages=5,
        max_tokens=12000,
        agentic_nav=False,
        debug_model=False,
        output_json=out_json,
        output_csv=out_csv,
        output_evidence_csv=out_evidence_csv,
        show_stage_details=False,
    )

    from config import Settings

    test_settings = Settings(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        logs_dir=tmp_path / "logs",
        groq_api_key="test-groq-key",
        tavily_api_key="",
    )
    test_settings.ensure_directories()

    with (
        patch.object(cli_main, "get_settings", return_value=test_settings),
        patch.object(cli_main, "BrowserClient", _FakeBrowserClient),
        patch.object(cli_main, "DomainCrawler", _FakeCrawler),
        patch.object(cli_main, "get_llm_provider", return_value=_MockLLMProvider()),
    ):
        exit_code = await cli_main.run_pipeline(args)

    assert exit_code == 0
    assert out_json.exists()
    assert out_csv.exists()
    assert out_evidence_csv.exists()

    exported = json.loads(out_json.read_text(encoding="utf-8"))
    assert exported["run_summary"]["total_domains"] == 3
    assert exported["run_summary"]["success"] == 1
    assert exported["run_summary"]["failed"] == 2
    assert exported["run_summary"]["total_llm_requests"] == 1

    by_domain = {r["domain"]: r for r in exported["results"]}
    assert by_domain["acmecloud.io"]["scraping_status"] == "success"
    assert by_domain["acmecloud.io"]["confidence_score"] > 0.8
    assert by_domain["thisdoesnotexist-xyz123.com"]["scraping_status"] == "failed"
    assert by_domain["invalid_domain"]["scraping_status"] == "failed"
