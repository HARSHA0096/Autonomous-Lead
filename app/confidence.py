"""Transparent, deterministic code-computed confidence scoring rubric."""

from __future__ import annotations

from urllib.parse import urlparse

from app.extractor import classify_email
from models.schemas import (
    ConfidenceBreakdown,
    ContactPoints,
    LeadershipMember,
    TargetAudience,
)

_HIGH_RELEVANCE_COMPANY_TOKENS = ("about", "company", "team", "leadership", "founders", "press", "media")
_HIGH_RELEVANCE_CONTACT_TOKENS = ("contact", "sales")
_DIRECT_EMAIL_CATEGORIES = {"sales", "support", "general"}
_MAX_AUTOMATED_CONFIDENCE = 0.95


def compute_confidence_score(
    company_overview: str | None,
    products_services: list[str],
    target_audience: TargetAudience,
    contact_points: ContactPoints,
    leadership: list[LeadershipMember],
    sources: list[str],
    scraping_status: str,
    page_statuses: dict[str, str] | None = None,
    rejected_leadership_count: int = 0,
) -> ConfidenceBreakdown:
    """Compute a 0.0-0.95 confidence score using evidence quality, relevance, and attribution.

    Rubric (max 0.95; automated scraping never receives 1.00):
      - Company overview quality:               0.18 (0.18 if >=40 chars, 0.10 if short)
      - Products/services completeness:         0.14 (0.14 if >=3 items, 0.09 if 1-2)
      - Target audience / ICP:                  0.14 (0.08 primary_icp + 0.03 segments + 0.03 personas)
      - Contact points & ambiguity check:       0.14 (0.12 direct email + 0.02 contact page; 0.05-0.07 if only legal/privacy/security/other)
      - Leadership & attribution quality:       0.14 (0.09-0.11 verified leader(s) + 0.03 LinkedIn)
      - Source count & page relevance:          0.21 (up to 0.14 count + 0.04 company/team page + 0.03 contact page)
      - Access penalty:                        -0.10 max (partial access failures; 0.0 total if failed)
      - Attribution penalty:                   -0.12 max (excluded/unsupported leadership or ambiguous non-commercial emails)
    """
    if scraping_status == "failed" or not sources:
        return ConfidenceBreakdown(total_score=0.0)

    # 1. Overview quality (max 0.18)
    overview_clean = (company_overview or "").strip()
    if len(overview_clean) >= 40:
        overview_score = 0.18
    elif len(overview_clean) >= 15:
        overview_score = 0.10
    else:
        overview_score = 0.0

    # 2. Products completeness (max 0.14)
    if len(products_services) >= 3:
        products_score = 0.14
    elif len(products_services) >= 1:
        products_score = 0.09
    else:
        products_score = 0.0

    # 3. ICP & audience completeness (max 0.14)
    icp_score = 0.0
    if target_audience.primary_icp:
        icp_score = round(icp_score + 0.08, 4)
    if target_audience.customer_segments:
        icp_score = round(icp_score + 0.03, 4)
    if target_audience.personas:
        icp_score = round(icp_score + 0.03, 4)
    icp_score = min(0.14, icp_score)

    # 4. Contacts quality & ambiguity check (max 0.14)
    email_cats = (
        [ce.category for ce in contact_points.classified_emails]
        if contact_points.classified_emails
        else [classify_email(e) for e in contact_points.emails]
    )
    has_direct_email = any(cat in _DIRECT_EMAIL_CATEGORIES for cat in email_cats)
    has_only_ambiguous_emails = bool(email_cats) and not has_direct_email
    has_contact_page = bool(contact_points.contact_page or contact_points.contact_pages)

    contacts_score = 0.0
    if has_direct_email:
        contacts_score = 0.12
        if has_contact_page:
            contacts_score = 0.14
    elif has_only_ambiguous_emails:
        contacts_score = 0.05
        if has_contact_page:
            contacts_score = 0.07
    elif has_contact_page:
        contacts_score = 0.06

    # 5. Leadership attribution quality (max 0.14)
    attributed_leaders = [m for m in leadership if m.source_url or m.evidence]
    unattributed_leaders = [m for m in leadership if not m.source_url and not m.evidence]

    leadership_score = 0.0
    if len(attributed_leaders) >= 2:
        leadership_score = 0.11
    elif len(attributed_leaders) == 1:
        leadership_score = 0.09
    if attributed_leaders and any(m.linkedin_url for m in attributed_leaders):
        leadership_score = round(leadership_score + 0.03, 4)

    # 6. Source relevance & count (max 0.21)
    n_sources = len(sources)
    if n_sources >= 4:
        sources_score = 0.14
    elif n_sources >= 2:
        sources_score = 0.10
    else:
        sources_score = 0.05

    paths = [urlparse(src).path.lower() for src in sources]
    if any(any(tok in p for tok in _HIGH_RELEVANCE_COMPANY_TOKENS) for p in paths):
        sources_score = round(sources_score + 0.04, 4)
    if any(any(tok in p for tok in _HIGH_RELEVANCE_CONTACT_TOKENS) for p in paths):
        sources_score = round(sources_score + 0.03, 4)
    sources_score = min(0.21, sources_score)

    # 7. Access penalty (max 0.10)
    access_penalty = 0.0
    if page_statuses:
        relevant_pages = [st for st in page_statuses.values() if st != "404_not_found"]
        failed_access = [st for st in relevant_pages if st != "ok"]
        if relevant_pages and failed_access:
            failure_ratio = len(failed_access) / len(relevant_pages)
            access_penalty = round(min(0.10, 0.10 * failure_ratio), 4)
    elif scraping_status == "partial":
        access_penalty = 0.05

    # 8. Attribution & contact-ambiguity penalty (max 0.12)
    attribution_penalty = 0.0
    if rejected_leadership_count > 0:
        attribution_penalty = round(attribution_penalty + min(0.08, 0.05 * rejected_leadership_count), 4)
    if unattributed_leaders:
        attribution_penalty = round(attribution_penalty + min(0.06, 0.04 * len(unattributed_leaders)), 4)
    if has_only_ambiguous_emails:
        attribution_penalty = round(attribution_penalty + 0.03, 4)
    attribution_penalty = min(0.12, attribution_penalty)

    raw_total = (
        overview_score
        + products_score
        + icp_score
        + contacts_score
        + leadership_score
        + sources_score
        - access_penalty
        - attribution_penalty
    )
    total = round(max(0.0, min(_MAX_AUTOMATED_CONFIDENCE, raw_total)), 4)

    return ConfidenceBreakdown(
        overview_score=overview_score,
        products_score=products_score,
        icp_score=icp_score,
        contacts_score=contacts_score,
        leadership_score=leadership_score,
        sources_score=sources_score,
        access_penalty=access_penalty,
        attribution_penalty=attribution_penalty,
        total_score=total,
    )
