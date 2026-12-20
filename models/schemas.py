"""Pydantic v2 data schemas for crawling, preprocessing, extraction, and output."""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

_EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")
_LINKEDIN_URL_RE = re.compile(
    r"^https?://(?:[a-z0-9-]+\.)?linkedin\.com/(?:in|company)/[A-Za-z0-9\-_%./]+$",
    re.IGNORECASE,
)

EmailCategory = Literal[
    "sales",
    "support",
    "general",
    "legal",
    "privacy",
    "security",
    "other",
]


def is_valid_email(value: str) -> bool:
    return bool(_EMAIL_RE.match(value.strip()))


def is_valid_linkedin_url(value: str) -> bool:
    return bool(_LINKEDIN_URL_RE.match(value.strip()))


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 operational models
# ---------------------------------------------------------------------------

PageStatusLabel = Literal[
    "ok",
    "403_forbidden",
    "404_not_found",
    "5xx_server_error",
    "http_error",
    "timeout",
    "dns_error",
    "bot_blocked",
    "empty_content",
    "robots_disallowed",
    "network_error",
]


class CrawledPage(BaseModel):
    """Raw crawl result for a single URL."""

    url: str
    final_url: str | None = None
    status_code: int | None = None
    status_label: PageStatusLabel = "ok"
    title: str = ""
    raw_html: str = ""
    error_detail: str | None = None
    discovered_from: str | None = None


class NavigationDecision(BaseModel):
    url: str
    action: Literal["selected", "skipped_duplicate", "skipped_irrelevant", "skipped_depth", "skipped_time", "skipped_page_limit", "skipped_robots"]
    reason: str
    depth: int = 0
    priority_score: int = 0
    discovered_from: str | None = None


class CrawlSummary(BaseModel):
    """Stage 1 output per domain."""

    domain: str
    root_url: str
    robots_checked: bool = False
    robots_status: str = "not_checked"
    discovered_urls: list[str] = Field(default_factory=list)
    visited_pages: list[CrawledPage] = Field(default_factory=list)
    skipped_urls: dict[str, str] = Field(default_factory=dict)
    scraping_time_seconds: float = 0.0
    access_errors: list[str] = Field(default_factory=list)
    navigation_decisions: list[NavigationDecision] = Field(default_factory=list)


class CleanedPage(BaseModel):
    """Stage 2 cleaned text representation for one page."""

    url: str
    title: str | None = ""
    text: str = ""
    token_count: int = 0
    priority_score: int = 0
    truncated: bool = False


class RegexCandidates(BaseModel):
    """Deterministic candidates extracted from raw HTML."""

    emails: list[str] = Field(default_factory=list)
    linkedin_in_urls: list[str] = Field(default_factory=list)
    linkedin_company_urls: list[str] = Field(default_factory=list)

    @property
    def all_linkedin_urls(self) -> list[str]:
        return list(dict.fromkeys(self.linkedin_in_urls + self.linkedin_company_urls))


class CandidateEvidence(BaseModel):
    source_url: str
    evidence_snippet: str


class TruncationRecord(BaseModel):
    """Explicit record of anything dropped or trimmed during preprocessing."""

    was_truncated: bool = False
    original_tokens: int = 0
    retained_tokens: int = 0
    max_token_budget: int = 0
    dropped_pages: list[str] = Field(default_factory=list)
    trimmed_pages: list[str] = Field(default_factory=list)
    reason: str | None = None


class PreprocessedDomainData(BaseModel):
    """Complete Stage 2 output (also cached to disk in data/cache/)."""

    domain: str
    root_url: str
    pages: list[CleanedPage] = Field(default_factory=list)
    combined_text: str = ""
    total_tokens: int = 0
    candidates: RegexCandidates = Field(default_factory=RegexCandidates)
    candidate_evidence: dict[str, CandidateEvidence] = Field(default_factory=dict)
    truncation: TruncationRecord = Field(default_factory=TruncationRecord)
    sources: list[str] = Field(default_factory=list)
    page_statuses: dict[str, str] = Field(default_factory=dict)
    access_errors: list[str] = Field(default_factory=list)
    scraping_time_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Stage 3: LLM Extraction & Final Output Schema
# ---------------------------------------------------------------------------

class TargetAudience(BaseModel):
    primary_icp: str | None = None
    customer_segments: list[str] = Field(default_factory=list)
    personas: list[str] = Field(default_factory=list)


class ClassifiedEmail(BaseModel):
    email: str
    category: EmailCategory = "other"
    source_url: str | None = None
    ownership: Literal["first_party", "third_party"] = "first_party"

    @field_validator("email", mode="before")
    @classmethod
    def _validate_email(cls, v: str) -> str:
        val = v.strip().lower()
        if not is_valid_email(val):
            raise ValueError(f"Invalid email format: {v}")
        return val


class ContactPoints(BaseModel):
    emails: list[str] = Field(default_factory=list)
    classified_emails: list[ClassifiedEmail] = Field(default_factory=list)
    third_party_emails: list[ClassifiedEmail] = Field(default_factory=list)
    sales_email: str | None = None
    support_email: str | None = None
    contact_page: str | None = None
    contact_pages: list[str] = Field(default_factory=list)

    @field_validator("emails", mode="before")
    @classmethod
    def _validate_emails(cls, v: list[str] | None) -> list[str]:
        if not v:
            return []
        cleaned: list[str] = []
        for item in v:
            if isinstance(item, str) and is_valid_email(item):
                norm = item.strip().lower()
                if norm not in cleaned:
                    cleaned.append(norm)
        return cleaned

    @field_validator("sales_email", "support_email", mode="before")
    @classmethod
    def _validate_single_email(cls, v: str | None) -> str | None:
        if v is None or not isinstance(v, str) or not v.strip():
            return None
        val = v.strip().lower()
        if not is_valid_email(val):
            raise ValueError(f"Invalid email format: {v}")
        return val

    @field_validator("contact_page", mode="before")
    @classmethod
    def _validate_contact_page(cls, v: str | None) -> str | None:
        if v is None or not isinstance(v, str) or not v.strip():
            return None
        parsed = urlparse(v.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid contact_page URL: {v}")
        return v.strip()

    @field_validator("contact_pages", mode="before")
    @classmethod
    def _validate_contact_pages(cls, v: list[str] | None) -> list[str]:
        if not v:
            return []
        cleaned: list[str] = []
        for item in v:
            if isinstance(item, str) and item.strip():
                parsed = urlparse(item.strip())
                if parsed.scheme in {"http", "https"} and parsed.netloc and item.strip() not in cleaned:
                    cleaned.append(item.strip())
        return cleaned


class LeadershipMember(BaseModel):
    name: str
    title: str | None = None
    linkedin_url: str | None = None
    source_url: str | None = None
    evidence: str | None = None
    evidence_type: Literal["company_website", "external_search"] = "company_website"
    verification_status: Literal["verified", "unverified", "rejected"] = "unverified"
    discovery_method: str = "website_crawl"
    identity_verified: bool = False

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Leadership member name cannot be empty")
        return cleaned

    @field_validator("linkedin_url", mode="before")
    @classmethod
    def _validate_linkedin(cls, v: str | None) -> str | None:
        if v is None or not isinstance(v, str) or not v.strip():
            return None
        val = v.strip()
        if not is_valid_linkedin_url(val):
            raise ValueError(f"Invalid LinkedIn URL format: {v}")
        return val


class LLMExtractionPayload(BaseModel):
    """Schema requested directly from the LLM (without code-computed fields)."""

    company_name: str | None = None
    domain: str
    company_overview: str | None = None
    products_services: list[str] = Field(default_factory=list)
    target_audience: TargetAudience = Field(default_factory=TargetAudience)
    contact_points: ContactPoints = Field(default_factory=ContactPoints)
    leadership: list[LeadershipMember] = Field(default_factory=list)


class ConfidenceBreakdown(BaseModel):
    overview_score: float = 0.0
    products_score: float = 0.0
    icp_score: float = 0.0
    contacts_score: float = 0.0
    leadership_score: float = 0.0
    sources_score: float = 0.0
    access_penalty: float = 0.0
    attribution_penalty: float = 0.0
    total_score: float = 0.0
    evidence_quality_score: float = 0.0
    source_reliability_score: float = 0.0
    verification_score: float = 0.0
    completeness_score: float = 0.0
    cross_source_agreement_score: float = 0.0
    leadership_identity_score: float = 0.0
    evidence_type_score: float = 0.0
    ambiguity_penalty: float = 0.0
    calculation_explanation: list[str] = Field(default_factory=list)


class EvidenceConfidenceBreakdown(BaseModel):
    evidence_quality: float = 0.0
    source_reliability: float = 0.0
    verification: float = 0.0
    completeness: float = 0.0
    cross_source_agreement: float = 0.0
    identity_verification: float = 0.0
    evidence_type: float = 0.0
    ambiguity_penalty: float = 0.0
    total_score: float = 0.0
    explanation: list[str] = Field(default_factory=list)


class EvidenceRecord(BaseModel):
    fact_type: Literal[
        "company_overview",
        "product_or_service",
        "primary_icp",
        "customer_segment",
        "buyer_persona",
        "email",
        "third_party_email",
        "leadership",
        "linkedin_profile",
    ]
    value: str
    source_url: str
    evidence_snippet: str
    evidence_type: Literal["company_website", "external_search"] = "company_website"
    verification_status: Literal["verified", "unverified", "rejected"] = "unverified"
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_breakdown: EvidenceConfidenceBreakdown = Field(
        default_factory=EvidenceConfidenceBreakdown
    )
    discovery_method: str = "website_crawl"
    email_ownership: Literal["first_party", "third_party"] | None = None


class DomainCostMetrics(BaseModel):
    model_used: str | None = None
    llm_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    scraping_time_seconds: float = 0.0
    total_time_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    would_be_cost_usd: float = 0.0
    estimated_input_cost_usd: float = 0.0
    estimated_output_cost_usd: float = 0.0
    estimated_paid_cost_usd: float = 0.0
    actual_billed_cost_usd: float | None = None
    actual_billed_cost_known: bool = False
    free_tier: bool = True
    cost_note: str = "Estimated from provider token usage"
    retry_count: int = 0
    failed_requests: int = 0
    usage_missing: bool = False
    search_api_requests: int = 0
    search_api_failures: int = 0
    estimated_search_cost_usd: float | None = None
    search_cost_known: bool = False
    processing_time_seconds: float = 0.0
    request_tokens_before_reduction: int = 0
    request_tokens_after_reduction: int = 0
    content_reduction_count: int = 0
    reduction_reason: str | None = None
    token_limit_retries: int = 0


class LeadEnrichmentResult(BaseModel):
    """Final enriched output schema per company domain."""

    company_name: str | None = None
    domain: str
    company_overview: str | None = None
    products_services: list[str] = Field(default_factory=list)
    target_audience: TargetAudience = Field(default_factory=TargetAudience)
    contact_points: ContactPoints = Field(default_factory=ContactPoints)
    leadership: list[LeadershipMember] = Field(default_factory=list)
    external_leadership: list[LeadershipMember] = Field(default_factory=list)
    evidence_records: list[EvidenceRecord] = Field(default_factory=list)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    sources: list[str] = Field(default_factory=list)
    scraping_status: Literal["success", "partial", "failed"] = "failed"
    errors: list[str] = Field(default_factory=list)

    # Operational transparency fields
    confidence_breakdown: ConfidenceBreakdown = Field(default_factory=ConfidenceBreakdown)
    truncation: TruncationRecord = Field(default_factory=TruncationRecord)
    regex_candidates: RegexCandidates = Field(default_factory=RegexCandidates)
    metrics: DomainCostMetrics = Field(default_factory=DomainCostMetrics)
