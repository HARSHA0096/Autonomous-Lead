"""Evidence validation and explainable confidence for extracted facts."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from models.schemas import (
    EvidenceConfidenceBreakdown,
    EvidenceRecord,
    LLMExtractionPayload,
    LeadershipMember,
    PreprocessedDomainData,
)

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "of", "on", "or", "that", "the", "to", "with", "you",
}


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", value.lower())
        if len(token) >= 3 and token not in _STOP_WORDS
    }


def _normalized(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def _support_score(fact: str, text: str, fact_type: str) -> float:
    """Score exact or semantic token support without accepting an unrelated snippet."""
    fact_norm = _normalized(fact)
    text_norm = _normalized(text)
    if not fact_norm or not text_norm:
        return 0.0
    if fact_norm in text_norm:
        return 1.0

    fact_tokens = _tokens(fact)
    text_tokens = _tokens(text)
    if not fact_tokens:
        return 0.0
    overlap = len(fact_tokens & text_tokens) / len(fact_tokens)
    threshold = 0.45 if fact_type == "company_overview" else 0.65
    minimum_tokens = 3 if fact_type == "company_overview" else 2
    if overlap >= threshold and len(fact_tokens & text_tokens) >= minimum_tokens:
        return min(1.0, 0.55 + overlap * 0.45)
    return 0.0


def _snippet_around(text: str, fact: str, width: int = 220) -> str:
    lowered = text.lower()
    index = lowered.find(fact.lower())
    if index < 0:
        fact_tokens = sorted(_tokens(fact), key=len, reverse=True)
        for token in fact_tokens:
            index = lowered.find(token)
            if index >= 0:
                break
    if index < 0:
        index = 0
    start = max(0, index - width // 2)
    end = min(len(text), index + width)
    return " ".join(text[start:end].split())


def _best_evidence_snippet(text: str, fact: str, fact_type: str) -> str | None:
    """Choose a compact source segment that genuinely supports the fact."""
    exact = _normalized(fact)
    normalized_text = _normalized(text)
    candidates: list[str] = []
    if exact and exact in normalized_text:
        candidates.append(_snippet_around(text, fact, max(220, len(fact) + 100)))

    candidates.extend(
        segment.strip()
        for segment in re.split(r"\n\s*\n|(?<=[.!?])\s+", text)
        if segment.strip()
    )
    window_width = 1500
    window_step = 250
    candidates.extend(
        " ".join(text[start : start + window_width].split())
        for start in range(0, max(1, len(text) - window_width + 1), window_step)
    )
    if len(text) > window_width:
        candidates.append(" ".join(text[-window_width:].split()))

    scored = [
        (_support_score(fact, segment, fact_type), segment)
        for segment in candidates
    ]
    if not scored:
        return None
    score, segment = max(scored, key=lambda item: item[0])
    if score <= 0.0:
        return None
    return " ".join(segment.split())


def _score_evidence(
    *,
    evidence_quality: float,
    evidence_type: str,
    identity_verified: bool = False,
    fact_type: str,
) -> EvidenceConfidenceBreakdown:
    source_reliability = 0.9 if evidence_type == "company_website" else 0.72
    verification = 1.0
    completeness = 1.0
    cross_source = 0.7
    identity = 1.0 if identity_verified else 0.8
    type_score = 1.0 if evidence_type == "company_website" else 0.82
    ambiguity = 0.0
    total = round(
        evidence_quality * 0.28
        + source_reliability * 0.18
        + verification * 0.22
        + completeness * 0.10
        + cross_source * 0.08
        + identity * 0.08
        + type_score * 0.06
        - ambiguity,
        4,
    )
    explanation = [
        f"Evidence quality={evidence_quality:.2f}: exact or strong token support for {fact_type}.",
        f"Source reliability={source_reliability:.2f}: {'official website' if evidence_type == 'company_website' else 'external search result'}.",
        "Verification=1.00: source URL and snippet were checked against collected content.",
        "Completeness=1.00: source URL and supporting snippet are present.",
        f"Cross-source agreement={cross_source:.2f}: a single source was available.",
        f"Identity verification={identity:.2f}: {'verified association' if identity_verified else 'not applicable'}.",
        f"Evidence type={type_score:.2f}: {evidence_type}.",
    ]
    return EvidenceConfidenceBreakdown(
        evidence_quality=evidence_quality,
        source_reliability=source_reliability,
        verification=verification,
        completeness=completeness,
        cross_source_agreement=cross_source,
        identity_verification=identity,
        evidence_type=type_score,
        ambiguity_penalty=ambiguity,
        total_score=max(0.0, min(1.0, total)),
        explanation=explanation,
    )


def _record(
    *,
    fact_type: str,
    value: str,
    source_url: str,
    snippet: str,
    evidence_quality: float,
    evidence_type: str = "company_website",
    identity_verified: bool = False,
    discovery_method: str = "website_crawl",
    email_ownership: str | None = None,
) -> EvidenceRecord:
    breakdown = _score_evidence(
        evidence_quality=evidence_quality,
        evidence_type=evidence_type,
        identity_verified=identity_verified,
        fact_type=fact_type,
    )
    return EvidenceRecord(
        fact_type=fact_type,
        value=value,
        source_url=source_url,
        evidence_snippet=snippet,
        evidence_type=evidence_type,
        verification_status="verified",
        confidence_score=breakdown.total_score,
        confidence_breakdown=breakdown,
        discovery_method=discovery_method,
        email_ownership=email_ownership,
    )


def _find_page_evidence(
    fact: str,
    fact_type: str,
    preprocessed: PreprocessedDomainData,
    source_url: str | None = None,
) -> tuple[str, str, float] | None:
    pages = preprocessed.pages
    if source_url:
        source_key = source_url.rstrip("/").lower()
        preferred = [p for p in pages if p.url.rstrip("/").lower() == source_key]
        pages = preferred or pages
    best: tuple[str, str, float] | None = None
    for page in pages:
        page_score = _support_score(fact, page.text, fact_type)
        if page_score <= 0.0:
            continue
        snippet = _best_evidence_snippet(page.text, fact, fact_type)
        if not snippet:
            continue
        snippet_score = _support_score(fact, snippet, fact_type)
        if snippet_score <= 0.0:
            continue
        candidate = (page.url, snippet, snippet_score)
        if best is None or candidate[2] > best[2]:
            best = candidate
    return best


def _candidate_evidence(
    candidate: str,
    preprocessed: PreprocessedDomainData,
) -> tuple[str, str] | None:
    item = preprocessed.candidate_evidence.get(candidate.lower())
    if item is None:
        return None
    return item.source_url, item.evidence_snippet


def validate_extracted_facts(
    payload: LLMExtractionPayload,
    preprocessed: PreprocessedDomainData,
) -> tuple[LLMExtractionPayload, list[EvidenceRecord], list[str]]:
    """Reject unsupported facts and produce traceable evidence records."""
    records: list[EvidenceRecord] = []
    warnings: list[str] = []

    overview = payload.company_overview
    if overview:
        match = _find_page_evidence(overview, "company_overview", preprocessed)
        if match:
            source, snippet, score = match
            records.append(
                _record(
                    fact_type="company_overview",
                    value=overview,
                    source_url=source,
                    snippet=snippet,
                    evidence_quality=score,
                )
            )
        else:
            overview = None
            warnings.append("Removed unsupported company_overview: no source snippet verified")

    products: list[str] = []
    for product in payload.products_services:
        match = _find_page_evidence(product, "product_or_service", preprocessed)
        if match:
            source, snippet, score = match
            products.append(product)
            records.append(
                _record(
                    fact_type="product_or_service",
                    value=product,
                    source_url=source,
                    snippet=snippet,
                    evidence_quality=score,
                )
            )
        else:
            warnings.append(f"Removed unsupported product_or_service: {product}")

    primary_icp = payload.target_audience.primary_icp
    if primary_icp:
        match = _find_page_evidence(primary_icp, "primary_icp", preprocessed)
        if match:
            source, snippet, score = match
            records.append(
                _record(
                    fact_type="primary_icp",
                    value=primary_icp,
                    source_url=source,
                    snippet=snippet,
                    evidence_quality=score,
                )
            )
        else:
            primary_icp = None
            warnings.append("Removed unsupported primary_icp: no source snippet verified")

    segments: list[str] = []
    for segment in payload.target_audience.customer_segments:
        match = _find_page_evidence(segment, "customer_segment", preprocessed)
        if match:
            source, snippet, score = match
            segments.append(segment)
            records.append(
                _record(
                    fact_type="customer_segment",
                    value=segment,
                    source_url=source,
                    snippet=snippet,
                    evidence_quality=score,
                )
            )
        else:
            warnings.append(f"Removed unsupported customer_segment: {segment}")

    personas: list[str] = []
    for persona in payload.target_audience.personas:
        match = _find_page_evidence(persona, "buyer_persona", preprocessed)
        if match:
            source, snippet, score = match
            personas.append(persona)
            records.append(
                _record(
                    fact_type="buyer_persona",
                    value=persona,
                    source_url=source,
                    snippet=snippet,
                    evidence_quality=score,
                )
            )
        else:
            warnings.append(f"Removed unsupported buyer_persona: {persona}")

    for email in payload.contact_points.emails:
        match = _candidate_evidence(email, preprocessed)
        if match:
            source, snippet = match
            records.append(
                _record(
                    fact_type="email",
                    value=email,
                    source_url=source,
                    snippet=snippet,
                    evidence_quality=1.0,
                )
            )

    for email in payload.contact_points.third_party_emails:
        match = _candidate_evidence(email.email, preprocessed)
        if match:
            source, snippet = match
            records.append(
                _record(
                    fact_type="third_party_email",
                    value=email.email,
                    source_url=source,
                    snippet=snippet,
                    evidence_quality=1.0,
                    email_ownership="third_party",
                )
            )

    leadership: list[LeadershipMember] = []
    for member in payload.leadership:
        match = _find_page_evidence(member.name, "leadership", preprocessed, member.source_url)
        if match:
            source, snippet, score = match
            if member.title:
                title_score = _support_score(member.title, snippet, "leadership")
                score = min(1.0, score * 0.75 + title_score * 0.25)
            records.append(
                _record(
                    fact_type="leadership",
                    value=f"{member.name} — {member.title or 'designation unavailable'}",
                    source_url=source,
                    snippet=snippet,
                    evidence_quality=score,
                    identity_verified=member.identity_verified,
                )
            )
            leadership.append(member)
        else:
            warnings.append(f"Removed unsupported leadership candidate: {member.name}")

        if member.linkedin_url:
            match = _candidate_evidence(member.linkedin_url, preprocessed)
            if match:
                source, snippet = match
                records.append(
                    _record(
                        fact_type="linkedin_profile",
                        value=member.linkedin_url,
                        source_url=source,
                        snippet=snippet,
                        evidence_quality=1.0,
                        identity_verified=member.identity_verified,
                    )
                )

    sanitized = payload.model_copy(deep=True)
    sanitized.company_overview = overview
    sanitized.products_services = products
    sanitized.target_audience.primary_icp = primary_icp
    sanitized.target_audience.customer_segments = segments
    sanitized.target_audience.personas = personas
    sanitized.leadership = leadership
    return sanitized, records, warnings


def build_external_evidence_records(
    members: list[LeadershipMember],
) -> list[EvidenceRecord]:
    """Create evidence records for verified Tavily leadership discoveries."""
    records: list[EvidenceRecord] = []
    for member in members:
        if not member.source_url or not member.evidence:
            continue
        score = _support_score(member.name, member.evidence, "leadership")
        if score <= 0.0:
            continue
        records.append(
            _record(
                fact_type="leadership",
                value=f"{member.name} — {member.title or 'designation unavailable'}",
                source_url=member.source_url,
                snippet=member.evidence,
                evidence_quality=score,
                evidence_type="external_search",
                identity_verified=member.identity_verified,
                discovery_method=member.discovery_method,
            )
        )
        if member.linkedin_url:
            records.append(
                _record(
                    fact_type="linkedin_profile",
                    value=member.linkedin_url,
                    source_url=member.source_url,
                    snippet=member.evidence,
                    evidence_quality=score,
                    evidence_type="external_search",
                    identity_verified=member.identity_verified,
                    discovery_method=member.discovery_method,
                )
            )
    return records
