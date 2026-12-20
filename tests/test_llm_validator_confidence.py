"""Tests for LLM extraction retries, rate limits, schema validation, confidence, and Tavily."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import ValidationError

from app.confidence import compute_confidence_score
from app.extractor import classify_email
from app.llm_service import (
    BaseLLMProvider,
    GroqProvider,
    LLMCompletionResult,
    LLMProviderError,
    extract_lead_with_llm,
)
from app.search_service import _parse_leader_from_result
from app.validator import validate_and_sanitize_extraction
from models.schemas import (
    CleanedPage,
    ContactPoints,
    LLMExtractionPayload,
    LeadershipMember,
    PreprocessedDomainData,
    RegexCandidates,
    TargetAudience,
)


def _sample_preprocessed() -> PreprocessedDomainData:
    return PreprocessedDomainData(
        domain="acmecloud.io",
        root_url="https://acmecloud.io/",
        combined_text="=== PAGE: https://acmecloud.io/ | TITLE: AcmeCloud ===\nAcmeCloud automates Kubernetes.",
        total_tokens=20,
        sources=["https://acmecloud.io/", "https://acmecloud.io/about"],
        page_statuses={"https://acmecloud.io/": "ok", "https://acmecloud.io/about": "ok"},
        candidates=RegexCandidates(
            emails=["sales@acmecloud.io"],
            linkedin_in_urls=["https://www.linkedin.com/in/elenavance"],
            linkedin_company_urls=["https://www.linkedin.com/company/acmecloud-io"],
        ),
    )


def test_pydantic_schema_and_anti_hallucination_validator():
    with pytest.raises(ValidationError):
        ContactPoints(sales_email="not-an-email")

    with pytest.raises(ValidationError):
        LeadershipMember(name="Elena", linkedin_url="https://twitter.com/elena")

    payload = LLMExtractionPayload(
        company_name="AcmeCloud",
        domain="acmecloud.io",
        company_overview="AcmeCloud automates cloud orchestration. Built for DevOps teams.",
        products_services=["AcmeCluster", "AcmeCluster"],
        target_audience=TargetAudience(primary_icp="Mid-market DevOps teams"),
        contact_points=ContactPoints(
            emails=["sales@acmecloud.io", "hallucinated@acmecloud.io"],
            sales_email="sales@acmecloud.io",
            support_email="fake@acmecloud.io",
        ),
        leadership=[
            LeadershipMember(
                name="Elena Vance",
                title="CEO",
                linkedin_url="https://www.linkedin.com/in/elenavance",
                source_url="https://acmecloud.io/about",
                evidence="Elena Vance is CEO of AcmeCloud.",
            ),
            LeadershipMember(
                name="Bob Fake",
                title="VP",
                linkedin_url="https://www.linkedin.com/in/invented-profile",
                source_url="https://acmecloud.io/about",
                evidence="Bob Fake works at AcmeCloud.",
            ),
        ],
    )

    sanitized, warnings = validate_and_sanitize_extraction(
        payload,
        candidates=_sample_preprocessed().candidates,
        valid_source_urls=["https://acmecloud.io/", "https://acmecloud.io/about"],
    )
    assert sanitized.contact_points.emails == ["sales@acmecloud.io"]
    assert sanitized.contact_points.support_email is None
    assert sanitized.leadership[0].linkedin_url == "https://www.linkedin.com/in/elenavance"
    assert sanitized.leadership[1].linkedin_url is None
    assert sanitized.products_services == ["AcmeCluster"]
    assert len(warnings) == 3


def test_leadership_verification_rejects_customer_testimonial_and_investor_attribution():
    preprocessed = PreprocessedDomainData(
        domain="vapi.ai",
        root_url="https://vapi.ai/",
        pages=[
            CleanedPage(
                url="https://vapi.ai/",
                title="Vapi",
                text=(
                    '"When Ring customers call in, they expect fast, high-quality support. '
                    '100% of our inbound volume now runs through Vapi and CSAT scores have improved."\n\n'
                    "Jason Mitura\n\nVP of Software Development"
                ),
            ),
            CleanedPage(
                url="https://vapi.ai/customers/rally",
                title="Rally Story",
                text=(
                    "> We could not have built this company without Vapi.\n>\n"
                    "> Thiago Peres, Founder & CTO, Rally"
                ),
            ),
            CleanedPage(
                url="https://vapi.ai/company",
                title="Company",
                text=(
                    "## Individual investors\n\nAlex Solomon\n\nPagerDuty Cofounder\n\n"
                    "## Leadership\n\nJordan Lee\n\nCo-Founder & CEO, Vapi\n\n"
                    "## Grievance Officer\n\nAttn: Tracy Lane, General Counsel of Vapi, Inc."
                ),
            ),
        ],
        sources=[
            "https://vapi.ai/",
            "https://vapi.ai/customers/rally",
            "https://vapi.ai/company",
        ],
        candidates=RegexCandidates(),
    )

    payload = LLMExtractionPayload(
        company_name="Vapi",
        domain="vapi.ai",
        leadership=[
            LeadershipMember(
                name="Jason Mitura",
                title="VP of Software Development",
                source_url="https://vapi.ai/",
            ),
            LeadershipMember(
                name="Thiago Peres",
                title="Founder & CTO, Rally",
                source_url="https://vapi.ai/customers/rally",
            ),
            LeadershipMember(
                name="Alex Solomon",
                title="PagerDuty Cofounder",
                source_url="https://vapi.ai/company",
            ),
            LeadershipMember(
                name="Jordan Lee",
                title="Co-Founder & CEO",
                source_url="https://vapi.ai/company",
            ),
            LeadershipMember(
                name="Tracy Lane",
                title="General Counsel",
                source_url="https://vapi.ai/company",
            ),
        ],
    )

    sanitized, warnings = validate_and_sanitize_extraction(
        payload=payload,
        candidates=preprocessed.candidates,
        valid_source_urls=preprocessed.sources,
        preprocessed=preprocessed,
    )
    retained_names = [m.name for m in sanitized.leadership]
    assert retained_names == ["Jordan Lee", "Tracy Lane"]
    assert all(m.evidence for m in sanitized.leadership)
    excluded_warnings = [w for w in warnings if w.startswith("Excluded unverified leadership candidate")]
    assert len(excluded_warnings) == 3


def test_email_classification_and_contact_page_extraction():
    assert classify_email("sales@example.com") == "sales"
    assert classify_email("help@example.com") == "support"
    assert classify_email("info-jp@example.com") == "general"
    assert classify_email("legal@example.com") == "legal"
    assert classify_email("privacy@example.com") == "privacy"
    assert classify_email("security@example.com") == "security"
    assert classify_email("abuse@example.com") == "security"
    assert classify_email("help-events@example.com") == "other"
    assert classify_email("accommodations@example.com") == "other"

    payload = LLMExtractionPayload(
        company_name="Supabase",
        domain="supabase.com",
        contact_points=ContactPoints(
            emails=["privacy@supabase.com"],
            sales_email="legal@supabase.com",
            contact_page="https://supabase.com/contact/sales",
        ),
    )
    candidates = RegexCandidates(
        emails=[
            "legal@supabase.com",
            "privacy@supabase.com",
            "security@supabase.com",
            "help-events@supabase.com",
        ]
    )
    sanitized, warnings = validate_and_sanitize_extraction(
        payload=payload,
        candidates=candidates,
        valid_source_urls=[
            "https://supabase.com/",
            "https://supabase.com/contact-us",
            "https://supabase.com/contact/sales",
        ],
    )
    # Preserves all valid public emails and never misclassifies legal@ as sales
    assert set(sanitized.contact_points.emails) == set(candidates.emails)
    assert sanitized.contact_points.sales_email is None
    assert sanitized.contact_points.contact_page == "https://supabase.com/contact-us"
    assert len(sanitized.contact_points.contact_pages) == 2
    assert any("Cleared misclassified sales_email" in w for w in warnings)


@pytest.mark.asyncio
async def test_llm_validation_retry_and_failure():
    class FlakyProvider(BaseLLMProvider):
        def __init__(self) -> None:
            self.calls = 0

        async def complete_json(self, messages, model, json_schema=None, schema_name="x", temperature=0.0):
            self.calls += 1
            if self.calls == 1:
                return LLMCompletionResult(content="{bad json", model=model, input_tokens=10, output_tokens=5)
            valid = {
                "company_name": "AcmeCloud",
                "domain": "acmecloud.io",
                "company_overview": "Sentence one. Sentence two.",
                "products_services": ["Autopilot"],
                "target_audience": {"primary_icp": "DevOps", "customer_segments": [], "personas": []},
                "contact_points": {
                    "emails": ["sales@acmecloud.io"],
                    "sales_email": "sales@acmecloud.io",
                    "support_email": None,
                    "contact_page": None,
                },
                "leadership": [],
            }
            return LLMCompletionResult(content=json.dumps(valid), model=model, input_tokens=15, output_tokens=20)

    provider = FlakyProvider()
    payload, reqs, in_tok, out_tok = await extract_lead_with_llm(provider, "test-model", _sample_preprocessed())
    assert payload.company_name == "AcmeCloud"
    assert reqs == 2
    assert in_tok == 25 and out_tok == 25

    class AlwaysBrokenProvider(BaseLLMProvider):
        async def complete_json(self, messages, model, json_schema=None, schema_name="x", temperature=0.0):
            return LLMCompletionResult(content="not json at all", model=model)

    with pytest.raises(LLMProviderError):
        await extract_lead_with_llm(AlwaysBrokenProvider(), "test-model", _sample_preprocessed())


@pytest.mark.asyncio
async def test_groq_429_retry_after_and_schema_fallback():
    responses = [
        httpx.Response(400, json={"error": {"message": "response_format json_schema is not supported"}}),
        httpx.Response(429, headers={"Retry-After": "0.1"}, text="rate limited"),
        httpx.Response(
            200,
            headers={"x-ratelimit-remaining-requests": "99", "x-ratelimit-remaining-tokens": "50000"},
            json={
                "model": "test-model",
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        ),
    ]

    async def mock_post(self, url, headers=None, json=None):
        return responses.pop(0)

    groq = GroqProvider(api_key="test-key", max_retries=3)
    with patch.object(httpx.AsyncClient, "post", new=mock_post):
        res = await groq.complete_json(
            messages=[{"role": "user", "content": "hi"}],
            model="test-model",
            json_schema={"type": "object"},
        )
    assert res.content == '{"ok": true}'
    assert res.total_tokens == 120
    assert res.requests_made == 3


@pytest.mark.asyncio
async def test_groq_json_schema_validation_error_falls_back_to_json_object():
    responses = [
        httpx.Response(
            400,
            json={
                "error": {
                    "message": "Failed to validate JSON. Please adjust your prompt.",
                    "type": "invalid_request_error",
                    "code": "json_validate_failed",
                    "failed_generation": "",
                }
            },
        ),
        httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            },
        ),
    ]
    request_formats = []

    async def mock_post(self, url, headers=None, json=None):
        request_formats.append(json["response_format"]["type"])
        return responses.pop(0)

    groq = GroqProvider(api_key="test-key", max_retries=3)
    with patch.object(httpx.AsyncClient, "post", new=mock_post):
        res = await groq.complete_json(
            messages=[{"role": "user", "content": "hi"}],
            model="test-model",
            json_schema={"type": "object"},
        )

    assert res.content == '{"ok": true}'
    assert res.requests_made == 2
    assert request_formats == ["json_schema", "json_object"]


def test_confidence_scoring_rubric():
    full = compute_confidence_score(
        company_overview="AcmeCloud automates cloud orchestration for DevOps and SRE teams.",
        products_services=["Autopilot", "Policy Engine", "Cost Optimizer"],
        target_audience=TargetAudience(
            primary_icp="Mid-market SaaS",
            customer_segments=["Mid-market"],
            personas=["VP Engineering"],
        ),
        contact_points=ContactPoints(
            emails=["sales@acmecloud.io"],
            contact_page="https://acmecloud.io/contact",
        ),
        leadership=[
            LeadershipMember(
                name="Elena Vance",
                linkedin_url="https://www.linkedin.com/in/elenavance",
                source_url="https://acmecloud.io/about",
                evidence="Elena Vance is CEO.",
            ),
            LeadershipMember(
                name="Marcus Chen",
                source_url="https://acmecloud.io/about",
                evidence="Marcus Chen is CTO.",
            ),
        ],
        sources=[
            "https://acmecloud.io/",
            "https://acmecloud.io/about",
            "https://acmecloud.io/team",
            "https://acmecloud.io/contact",
        ],
        scraping_status="success",
        page_statuses={
            "https://acmecloud.io/": "ok",
            "https://acmecloud.io/about": "ok",
            "https://acmecloud.io/team": "ok",
            "https://acmecloud.io/contact": "ok",
        },
    )
    # Complete record must NOT automatically receive 1.0
    assert full.total_score == 0.95
    assert full.total_score < 1.0

    # Ambiguous non-commercial emails + excluded leadership candidate get penalized
    penalized = compute_confidence_score(
        company_overview="AcmeCloud automates cloud orchestration for DevOps and SRE teams.",
        products_services=["Autopilot", "Policy Engine", "Cost Optimizer"],
        target_audience=TargetAudience(primary_icp="Mid-market SaaS"),
        contact_points=ContactPoints(
            emails=["privacy@acmecloud.io", "security@acmecloud.io"],
            contact_page="https://acmecloud.io/contact-us",
        ),
        leadership=[],
        sources=[
            "https://acmecloud.io/",
            "https://acmecloud.io/company",
            "https://acmecloud.io/contact-us",
            "https://acmecloud.io/customers",
        ],
        scraping_status="success",
        rejected_leadership_count=1,
    )
    assert penalized.contacts_score == 0.07
    assert penalized.attribution_penalty == 0.08
    assert penalized.total_score < full.total_score

    partial = compute_confidence_score(
        company_overview="AcmeCloud automates cloud ops. Built for platform teams.",
        products_services=["Autopilot"],
        target_audience=TargetAudience(),
        contact_points=ContactPoints(),
        leadership=[],
        sources=["https://acmecloud.io/"],
        scraping_status="partial",
        page_statuses={"https://acmecloud.io/": "ok", "https://acmecloud.io/about": "403_forbidden"},
    )
    assert 0.20 <= partial.total_score < 0.35
    assert partial.access_penalty == 0.05

    failed = compute_confidence_score(
        company_overview=None,
        products_services=[],
        target_audience=TargetAudience(),
        contact_points=ContactPoints(),
        leadership=[],
        sources=[],
        scraping_status="failed",
    )
    assert failed.total_score == 0.0


def test_tavily_company_verification():
    matched = _parse_leader_from_result(
        {
            "url": "https://www.linkedin.com/in/elenavance",
            "title": "Elena Vance - CEO & Co-Founder - AcmeCloud | LinkedIn",
            "content": "CEO at AcmeCloud (acmecloud.io).",
        },
        company_name="AcmeCloud",
        domain="acmecloud.io",
    )
    assert matched is not None
    assert matched.name == "Elena Vance"
    assert matched.linkedin_url == "https://www.linkedin.com/in/elenavance"

    unmatched = _parse_leader_from_result(
        {
            "url": "https://www.linkedin.com/in/randomperson",
            "title": "Random Person - CEO - OtherCorp | LinkedIn",
            "content": "Leads OtherCorp in retail.",
        },
        company_name="AcmeCloud",
        domain="acmecloud.io",
    )
    assert unmatched is None
