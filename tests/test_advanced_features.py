"""Focused tests for evidence, dynamic navigation, costs, confidence, and exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from app.confidence import compute_confidence_score
from app.cost_tracker import calculate_domain_cost, summarize_run
from app.crawler import DomainCrawler, dynamic_select_links
from app.evidence import validate_extracted_facts
from app.exporter import export_csv, export_evidence_csv, export_json
from app.search_service import TavilySearchService
from app.llm_service import (
    BaseLLMProvider,
    LLMCompletionResult,
    LLMProviderError,
    extract_lead_with_llm_detailed,
    fit_extraction_request,
    build_strict_lead_json_schema,
)
from app.validator import validate_and_sanitize_extraction
from config import Settings
from models.schemas import (
    CandidateEvidence,
    CleanedPage,
    ContactPoints,
    CrawledPage,
    DomainCostMetrics,
    EvidenceConfidenceBreakdown,
    EvidenceRecord,
    LeadEnrichmentResult,
    LeadershipMember,
    LLMExtractionPayload,
    PreprocessedDomainData,
    RegexCandidates,
    TargetAudience,
)


class _Context:
    async def close(self) -> None:
        return None


class _FakeBrowser:
    async def new_context(self) -> _Context:
        return _Context()

    async def fetch_page(self, context, url, discovered_from=None, max_retries=1):
        links = {
            "https://acmecloud.io/": [
                "https://acmecloud.io/about",
                "https://acmecloud.io/pricing",
            ],
            "https://acmecloud.io/about": [
                "https://acmecloud.io/leadership",
            ],
        }
        text = {
            "https://acmecloud.io/": "AcmeCloud homepage",
            "https://acmecloud.io/about": "AcmeCloud leadership",
            "https://acmecloud.io/pricing": "AcmeCloud pricing",
            "https://acmecloud.io/leadership": "AcmeCloud leadership team",
        }
        return (
            CrawledPage(
                url=url,
                final_url=url,
                status_code=200,
                status_label="ok",
                raw_html=f"<html><body>{text[url]}</body></html>",
                discovered_from=discovered_from,
            ),
            links.get(url, []),
        )


def _preprocessed() -> PreprocessedDomainData:
    page_text = (
        "AcmeCloud automates cloud orchestration for DevOps teams. "
        "AcmeCluster is a managed product for platform teams. "
        "Mid-market SaaS companies use AcmeCloud. "
        "VP Engineering is a typical buyer persona. "
        "Elena Vance is CEO of AcmeCloud."
    )
    return PreprocessedDomainData(
        domain="acmecloud.io",
        root_url="https://acmecloud.io/",
        pages=[
            CleanedPage(
                url="https://acmecloud.io/about",
                title="About",
                text=page_text,
            )
        ],
        combined_text=page_text,
        sources=["https://acmecloud.io/about"],
        page_statuses={"https://acmecloud.io/about": "ok"},
        candidates=RegexCandidates(emails=["sales@acmecloud.io"]),
        candidate_evidence={
            "sales@acmecloud.io": CandidateEvidence(
                source_url="https://acmecloud.io/about",
                evidence_snippet="Contact sales@acmecloud.io",
            )
        },
    )


def test_evidence_validation_rejects_fabricated_fact_and_records_exact_sources():
    payload = LLMExtractionPayload(
        domain="acmecloud.io",
        company_name="AcmeCloud",
        company_overview="AcmeCloud automates cloud orchestration for DevOps teams.",
        products_services=["AcmeCluster", "Invented Product"],
        target_audience=TargetAudience(
            primary_icp="Mid-market SaaS companies",
            customer_segments=["Mid-market SaaS"],
            personas=["VP Engineering"],
        ),
        contact_points=ContactPoints(emails=["sales@acmecloud.io"]),
        leadership=[
            {
                "name": "Elena Vance",
                "title": "CEO",
                "source_url": "https://acmecloud.io/about",
                "evidence": "Elena Vance is CEO of AcmeCloud.",
                "identity_verified": True,
            }
        ],
    )
    sanitized, records, warnings = validate_extracted_facts(payload, _preprocessed())

    assert sanitized.products_services == ["AcmeCluster"]
    assert "Invented Product" not in sanitized.products_services
    assert any("Removed unsupported product_or_service" in warning for warning in warnings)
    assert all(record.source_url == "https://acmecloud.io/about" for record in records)
    assert all(record.evidence_snippet for record in records)
    assert all(record.verification_status == "verified" for record in records)
    assert {"company_overview", "product_or_service", "email", "leadership"} <= {
        record.fact_type for record in records
    }


def test_evidence_validation_accepts_facts_supported_across_page_windows():
    prefix = "Enterprise context. Development authentication production " + ("x " * 500)
    overview_source = (
        "Supabase open-source Postgres development platform managed databases "
        "authentication APIs realtime storage vector embeddings\n\n"
        "AI-friendly It serves developers AI builders enterprise innovation teams "
        "production-ready applications"
    )
    icp_source = "Enterprise\n\ninnovation teams\n\nand AI builders"
    page_text = f"{prefix}\n\n{overview_source}\n\n{icp_source}"
    preprocessed = PreprocessedDomainData(
        domain="supabase.com",
        root_url="https://supabase.com/",
        pages=[
            CleanedPage(
                url="https://supabase.com/",
                title="Supabase",
                text=page_text,
            )
        ],
        combined_text=page_text,
        sources=["https://supabase.com/"],
        page_statuses={"https://supabase.com/": "ok"},
    )
    payload = LLMExtractionPayload(
        domain="supabase.com",
        company_overview=(
            "Supabase is an open-source Postgres development platform that provides "
            "managed databases, authentication, APIs, realtime, storage, and "
            "AI-friendly vector embeddings. It serves developers, AI builders, and "
            "enterprise innovation teams building production-ready applications."
        ),
        target_audience=TargetAudience(
            primary_icp="Enterprise innovation teams and AI builders",
        ),
    )

    sanitized, records, warnings = validate_extracted_facts(payload, preprocessed)

    assert sanitized.company_overview == payload.company_overview
    assert sanitized.target_audience.primary_icp == payload.target_audience.primary_icp
    assert all("Removed unsupported" not in warning for warning in warnings)
    assert {"company_overview", "primary_icp"} <= {
        record.fact_type for record in records
    }
    assert all(record.evidence_snippet for record in records)


def test_first_party_and_third_party_email_separation():
    preprocessed = _preprocessed()
    preprocessed.candidates.emails = [
        "sales@acmecloud.io",
        "support@inworld.ai",
    ]
    preprocessed.candidate_evidence["support@inworld.ai"] = CandidateEvidence(
        source_url="https://acmecloud.io/partners",
        evidence_snippet="Contact support@inworld.ai for partner support.",
    )
    payload = LLMExtractionPayload(
        domain="acmecloud.io",
        contact_points=ContactPoints(
            emails=["sales@acmecloud.io", "support@inworld.ai"],
        ),
    )
    sanitized, warnings = validate_and_sanitize_extraction(
        payload,
        candidates=preprocessed.candidates,
        valid_source_urls=preprocessed.sources,
        preprocessed=preprocessed,
    )
    assert sanitized.contact_points.emails == ["sales@acmecloud.io"]
    assert [e.email for e in sanitized.contact_points.third_party_emails] == [
        "support@inworld.ai"
    ]
    assert sanitized.contact_points.third_party_emails[0].source_url == (
        "https://acmecloud.io/partners"
    )


def test_complete_request_token_reduction_and_safe_budget():
    data = _preprocessed()
    data.pages = [
        CleanedPage(
            url=f"https://acmecloud.io/page-{index}",
            text=("AcmeCloud product evidence " * 100),
            priority_score=100 - index,
        )
        for index in range(8)
    ]
    data.combined_text = "\n".join(page.text for page in data.pages)
    messages, before, after, reductions, reason = fit_extraction_request(
        data,
        build_strict_lead_json_schema(),
        safe_request_tokens=1000,
    )
    assert before > 1000
    assert after <= 1000
    assert reductions > 0
    assert reason
    assert messages


@pytest.mark.asyncio
async def test_http_413_retry_reduces_request_and_records_retry():
    class RetryProvider(BaseLLMProvider):
        def __init__(self) -> None:
            self.calls = 0

        async def complete_json(self, messages, model, json_schema=None, schema_name="x", temperature=0.0):
            self.calls += 1
            if self.calls == 1:
                raise LLMProviderError(
                    "Groq HTTP 413 token limit",
                    requests_made=1,
                    failed_requests=1,
                    retry_count=0,
                )
            return LLMCompletionResult(
                content=json.dumps(
                    {
                        "company_name": "AcmeCloud",
                        "domain": "acmecloud.io",
                        "company_overview": None,
                        "products_services": [],
                        "target_audience": {
                            "primary_icp": None,
                            "customer_segments": [],
                            "personas": [],
                        },
                        "contact_points": {
                            "emails": [],
                            "sales_email": None,
                            "support_email": None,
                            "contact_page": None,
                        },
                        "leadership": [],
                    }
                ),
                model=model,
                input_tokens=100,
                output_tokens=20,
                total_tokens=120,
            )

    large_data = _preprocessed()
    large_data.pages = [
        CleanedPage(
            url=f"https://acmecloud.io/page-{index}",
            text=("AcmeCloud product evidence " * 100),
            priority_score=100 - index,
        )
        for index in range(8)
    ]
    large_data.combined_text = "\n".join(page.text for page in large_data.pages)

    payload, metrics = await extract_lead_with_llm_detailed(
        RetryProvider(),
        "test-model",
        large_data,
        safe_request_tokens=2000,
    )
    assert payload.domain == "acmecloud.io"
    assert metrics.token_limit_retries == 1
    assert metrics.content_reduction_count > 0
    assert metrics.request_tokens_after_reduction <= 1000


@pytest.mark.asyncio
async def test_dynamic_navigation_discovers_links_and_respects_depth():
    settings = Settings(
        max_pages_per_domain=4,
        max_crawl_depth=1,
        max_crawl_time_seconds=10,
        crawl_delay_seconds=0,
        respect_robots_txt=False,
        common_subpaths=(),
    )
    crawler = DomainCrawler(settings, _FakeBrowser())
    summary = await crawler.crawl_domain("acmecloud.io")

    assert len(summary.visited_pages) == 3
    assert "https://acmecloud.io/leadership" in summary.discovered_urls
    assert any(d.action == "skipped_depth" for d in summary.navigation_decisions)
    assert any(d.action == "selected" for d in summary.navigation_decisions)


def test_dynamic_selection_uses_collected_content():
    selected = dynamic_select_links(
        "acmecloud.io",
        ["https://acmecloud.io/pricing", "https://acmecloud.io/leadership"],
        limit=1,
        collected_text="AcmeCloud pricing is available.",
    )
    assert selected == ["https://acmecloud.io/leadership"]


def test_cost_calculation_and_run_summary_are_not_double_counted():
    settings = Settings(
        groq_free_tier=False,
        groq_input_cost_per_1m=1.0,
        groq_output_cost_per_1m=2.0,
        tavily_cost_known=True,
        tavily_cost_per_request=0.01,
    )
    metrics = calculate_domain_cost(
        settings=settings,
        model_used="test-model",
        llm_requests=2,
        input_tokens=1000,
        output_tokens=1000,
        scraping_time_seconds=1.2,
        total_time_seconds=2.3,
        retry_count=1,
        failed_requests=1,
        search_api_requests=2,
        search_api_failures=1,
    )
    assert metrics.estimated_input_cost_usd == 0.001
    assert metrics.estimated_output_cost_usd == 0.002
    assert metrics.estimated_paid_cost_usd == 0.003
    assert metrics.actual_billed_cost_usd is None
    assert metrics.estimated_search_cost_usd == 0.02
    assert metrics.retry_count == 1

    summary = summarize_run(
        [LeadEnrichmentResult(domain="acmecloud.io", metrics=metrics)],
        wall_time_seconds=2.3,
        free_tier=False,
    )
    assert summary.total_llm_requests == 2
    assert summary.total_tokens == 2000
    assert summary.total_retry_count == 1
    assert summary.total_search_api_requests == 2


@pytest.mark.asyncio
async def test_tavily_missing_key_and_failure_are_graceful():
    missing = await TavilySearchService("").find_leadership("AcmeCloud", "acmecloud.io")
    assert missing.members == []
    assert missing.api_requests == 0
    assert missing.error == "TAVILY_API_KEY is not configured"

    async def mock_post(self, url, headers=None, json=None):
        return httpx.Response(500, text="failure")

    with patch.object(httpx.AsyncClient, "post", new=mock_post):
        failed = await TavilySearchService("test-key").find_leadership(
            "AcmeCloud", "acmecloud.io"
        )
    assert failed.members == []
    assert failed.api_requests == 1
    assert failed.failures == 1


def test_confidence_breakdown_explains_evidence_factors():
    evidence = EvidenceRecord(
        fact_type="product_or_service",
        value="AcmeCluster",
        source_url="https://acmecloud.io/about",
        evidence_snippet="AcmeCluster is a managed product.",
        evidence_type="company_website",
        verification_status="verified",
        confidence_score=0.9,
        confidence_breakdown=EvidenceConfidenceBreakdown(
            evidence_quality=0.9,
            source_reliability=0.9,
            verification=1.0,
            completeness=1.0,
            cross_source_agreement=0.7,
            identity_verification=0.8,
            evidence_type=1.0,
            total_score=0.9,
        ),
    )
    confidence = compute_confidence_score(
        company_overview="AcmeCloud automates cloud orchestration.",
        products_services=["AcmeCluster"],
        target_audience=TargetAudience(),
        contact_points=ContactPoints(),
        leadership=[],
        sources=["https://acmecloud.io/about"],
        scraping_status="success",
        evidence_records=[evidence],
    )
    assert 0.0 <= confidence.total_score <= 1.0
    assert confidence.evidence_quality_score == 0.9
    assert confidence.calculation_explanation


def test_missing_primary_icp_caps_confidence():
    evidence_breakdown = EvidenceConfidenceBreakdown(
        evidence_quality=1.0,
        source_reliability=0.9,
        verification=1.0,
        completeness=1.0,
        cross_source_agreement=0.7,
        identity_verification=0.8,
        evidence_type=1.0,
        total_score=0.94,
    )
    evidence = [
        EvidenceRecord(
            fact_type=fact_type,
            value=value,
            source_url="https://acmecloud.io/about",
            evidence_snippet=value,
            confidence_score=0.95,
            confidence_breakdown=evidence_breakdown,
        )
        for fact_type, value in [
            ("company_overview", "AcmeCloud automates cloud orchestration."),
            ("product_or_service", "AcmeCluster"),
            ("primary_icp", "Mid-market SaaS"),
            ("email", "sales@acmecloud.io"),
            ("leadership", "Elena Vance — CEO"),
        ]
    ]
    confidence = compute_confidence_score(
        company_overview=evidence[0].value,
        products_services=["AcmeCluster", "Policy Engine", "Cost Optimizer"],
        target_audience=TargetAudience(
            customer_segments=["Mid-market"],
            personas=["VP Engineering"],
        ),
        contact_points=ContactPoints(
            emails=["sales@acmecloud.io"],
            contact_page="https://acmecloud.io/contact",
        ),
        leadership=[
            LeadershipMember(name="Elena Vance", source_url="https://acmecloud.io/about"),
            LeadershipMember(name="Marcus Chen", source_url="https://acmecloud.io/about"),
        ],
        sources=[
            "https://acmecloud.io/",
            "https://acmecloud.io/about",
            "https://acmecloud.io/team",
            "https://acmecloud.io/contact",
        ],
        scraping_status="success",
        evidence_records=evidence,
    )
    assert confidence.total_score <= 0.75
    assert any("primary_icp is missing" in line for line in confidence.calculation_explanation)


def test_json_csv_and_evidence_csv_export_accuracy(tmp_path: Path):
    evidence = EvidenceRecord(
        fact_type="company_overview",
        value="AcmeCloud automates cloud orchestration.",
        source_url="https://acmecloud.io/about",
        evidence_snippet="AcmeCloud automates cloud orchestration.",
        evidence_type="company_website",
        verification_status="verified",
        confidence_score=0.9,
    )
    result = LeadEnrichmentResult(
        domain="acmecloud.io",
        company_overview=evidence.value,
        evidence_records=[evidence],
        metrics=DomainCostMetrics(
            llm_requests=1,
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            estimated_paid_cost_usd=0.001,
            actual_billed_cost_usd=0.0,
            actual_billed_cost_known=True,
        ),
    )
    summary = summarize_run([result], wall_time_seconds=1.0, free_tier=True)
    json_path = tmp_path / "output.json"
    csv_path = tmp_path / "output.csv"
    evidence_path = tmp_path / "evidence.csv"

    export_json([result], summary, json_path)
    export_csv([result], csv_path)
    export_evidence_csv([result], evidence_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["results"][0]["evidence_records"][0]["source_url"] == evidence.source_url
    assert payload["run_summary"]["total_actual_billed_cost_usd"] == 0.0
    with evidence_path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]["fact_type"] == "company_overview"
    assert rows[0]["evidence_snippet"] == evidence.evidence_snippet
