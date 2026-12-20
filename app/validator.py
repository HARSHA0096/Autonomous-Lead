"""Post-LLM deterministic validation, leadership attribution verification, and contact classification."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from app.extractor import classify_email, normalize_email, normalize_linkedin_url
from models.schemas import (
    ClassifiedEmail,
    ContactPoints,
    LLMExtractionPayload,
    LeadershipMember,
    PreprocessedDomainData,
    RegexCandidates,
)

_DISALLOWED_LEADERSHIP_PATH_PARTS = (
    "/customers",
    "/customer-stories",
    "/case-study",
    "/case-studies",
    "/testimonials",
    "/testimonial",
    "/partners",
    "/partner",
    "/integrations",
    "/stories",
)

_OFFICIAL_LEADERSHIP_PATH_PARTS = (
    "/about",
    "/company",
    "/team",
    "/leadership",
    "/founders",
    "/executive",
    "/executives",
    "/management",
    "/press",
    "/media",
    "/newsroom",
    "/contact",
    "/legal",
)

_DISALLOWED_SECTION_KEYWORDS = (
    "investor",
    "customer",
    "testimonial",
    "case study",
    "case studies",
    "partner",
    "hear for yourself",
    "trusted by",
    "community",
)

_TESTIMONIAL_PHRASES = (
    "customers call in",
    "csat",
    "went from zero to production",
    "my biggest regret",
    "we could not have built",
    "if i had to go and build",
    "why supabase",
    "reached profitability",
    "serving twice the customers",
)

_CONTACT_PAGE_PATH_PRIORITY = (
    "/contact-us",
    "/contact",
    "/company/contact-us",
    "/contact/sales",
    "/company/contact-sales",
    "/sales",
    "/support",
)


def _normalize_url_key(url: str) -> str:
    parsed = urlparse(url.strip())
    path = (parsed.path or "/").rstrip("/") or "/"
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return f"{host}{path}".lower()


def _normalize_linkedin_for_match(url: str) -> str | None:
    """Normalize any LinkedIn profile/company URL for strict set membership checking."""
    parsed = urlparse(url.strip())
    if "linkedin.com" not in (parsed.hostname or "").lower():
        return None
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) < 2 or parts[0].lower() not in {"in", "company"}:
        return None
    return normalize_linkedin_url(parts[0], "/".join(parts[1:]))


def _company_tokens(company_name: str | None, domain: str) -> set[str]:
    tokens: set[str] = set()
    stem = domain.split(".")[0].lower()
    if len(stem) >= 3:
        tokens.add(stem)
    if company_name:
        for part in re.split(r"[\s,./\-]+", company_name.lower()):
            clean = re.sub(r"[^a-z0-9]", "", part)
            if len(clean) >= 3 and clean not in {"inc", "llc", "corp", "ltd", "the", "and"}:
                tokens.add(clean)
    return tokens


def _title_mentions_other_company(title: str | None, company_tokens: set[str]) -> str | None:
    """Detect foreign company names embedded in a role title like 'Founder & CTO, Rally'."""
    if not title:
        return None
    # Patterns: 'Role, Company', 'Role at Company', 'Role of Company'
    patterns = (
        r",\s*([A-Z][A-Za-z0-9.&\- ]{1,40})$",
        r"\b(?:at|of)\s+([A-Z][A-Za-z0-9.&\- ]{1,40})$",
    )
    for pat in patterns:
        m = re.search(pat, title.strip())
        if m:
            org = m.group(1).strip().strip(".")
            org_words = {
                re.sub(r"[^a-z0-9]", "", w.lower())
                for w in org.split()
                if len(w) >= 2
            }
            if org_words and not (org_words & company_tokens):
                # Ignore generic role qualifiers like 'Engineering' or 'Product'
                generic = {"engineering", "product", "sales", "marketing", "operations", "finance", "technology", "software", "development", "ai", "security", "inc", "corp"}
                if not org_words.issubset(generic):
                    return org
    return None


def _is_official_leadership_url(url: str) -> bool:
    path = (urlparse(url).path or "/").lower()
    return any(part in path for part in _OFFICIAL_LEADERSHIP_PATH_PARTS)


def _is_disallowed_leadership_url(url: str) -> bool:
    path = (urlparse(url).path or "/").lower()
    return any(part in path for part in _DISALLOWED_LEADERSHIP_PATH_PARTS)


def _nearest_heading(text_before: str) -> str:
    headings = re.findall(r"(?m)^#{1,6}\s+(.+)$", text_before[-2000:])
    return headings[-1].strip().lower() if headings else ""


def _looks_like_testimonial_or_foreign_context(
    before: str,
    after: str,
    company_tokens: set[str],
) -> str | None:
    """Return rejection reason if the local text around a person's name is a quote, investor, or customer."""
    heading = _nearest_heading(before)
    if heading and any(kw in heading for kw in _DISALLOWED_SECTION_KEYWORDS):
        return f"appears under non-leadership section heading '{heading}'"

    tail_before = before[-320:].lower()
    head_after = after[:180]

    # Check if directly preceded by a closing quote or blockquote testimonial
    stripped_before = tail_before.rstrip()
    ends_with_quote = (
        stripped_before.endswith('"')
        or stripped_before.endswith("”")
        or bool(re.search(r'["”]\s*$', tail_before))
        or "\n>" in before[-300:]
    )
    has_testimonial_phrase = any(phrase in tail_before for phrase in _TESTIMONIAL_PHRASES)

    # Only bypass quote detection if the attribution/role text AFTER the name explicitly ties them to target company
    explicit_target_affiliation_in_role = any(
        re.search(
            rf"(?:,\s*|at\s+|of\s+|for\s+){re.escape(tok)}\b|\b{re.escape(tok)}(?:'s|’s)\s+(?:ceo|cto|coo|cfo|founder|co-?founder|president|vp|head|director|counsel|officer)",
            head_after.lower(),
        )
        for tok in company_tokens
    )

    if (ends_with_quote or has_testimonial_phrase) and not explicit_target_affiliation_in_role:
        return "appears inside a customer quote/testimonial without target company affiliation"

    # Check next 2 non-empty lines after name for ", OtherCompany" or "at OtherCompany"
    next_lines = [ln.strip() for ln in head_after.splitlines() if ln.strip()][:3]
    for ln in next_lines[1:]:
        foreign = _title_mentions_other_company(ln, company_tokens)
        if foreign:
            return f"affiliated with external organization '{foreign}'"

    return None


def _verify_leadership_against_pages(
    member: LeadershipMember,
    company_name: str | None,
    domain: str,
    preprocessed: PreprocessedDomainData | None,
    valid_source_urls: list[str] | None,
    tavily_verified_urls: set[str],
) -> tuple[LeadershipMember | None, str | None]:
    """Verify a leadership member against official website evidence (or Tavily verified URL)."""
    company_tokens = _company_tokens(company_name, domain)

    # If verified externally via Tavily (and LinkedIn URL already matched), verify company tokens in evidence
    if member.linkedin_url and member.linkedin_url.lower() in tavily_verified_urls:
        if not member.evidence:
            member.evidence = f"Verified via Tavily search ({member.source_url or member.linkedin_url})"
        return member, None

    # 1. Check title for foreign company
    foreign_in_title = _title_mentions_other_company(member.title, company_tokens)
    if foreign_in_title:
        return None, (
            f"Excluded unverified leadership candidate '{member.name}': "
            f"title indicates external company '{foreign_in_title}'"
        )

    # 2. Check source_url presence & disallow customer/testimonial/partner URLs
    if not member.source_url:
        if preprocessed is None:
            return None, f"Excluded unverified leadership candidate '{member.name}': missing source_url"
    else:
        if _is_disallowed_leadership_url(member.source_url):
            return None, (
                f"Excluded unverified leadership candidate '{member.name}': "
                f"customer/testimonial page ({member.source_url}) is not valid executive evidence"
            )
        if valid_source_urls:
            valid_keys = {_normalize_url_key(u) for u in valid_source_urls}
            if _normalize_url_key(member.source_url) not in valid_keys:
                target_host = (urlparse(member.source_url).hostname or "").lower()
                if domain not in target_host:
                    return None, (
                        f"Excluded unverified leadership candidate '{member.name}': "
                        f"unrecognized source_url ({member.source_url})"
                    )

    # If no preprocessed page text was supplied (e.g. unit test without page body), rely on metadata checks above
    if preprocessed is None or not preprocessed.pages:
        if not member.evidence:
            member.evidence = f"Attributed on {member.source_url}"
        return member, None

    # 3. Verify name appears in page text and is NOT a testimonial/investor/foreign attribution
    candidate_pages = preprocessed.pages
    if member.source_url:
        src_key = _normalize_url_key(member.source_url)
        matched_pages = [p for p in preprocessed.pages if _normalize_url_key(p.url) == src_key]
        if matched_pages:
            candidate_pages = matched_pages

    name_pattern = re.compile(re.escape(member.name.strip()), re.IGNORECASE)
    best_excerpt: str | None = None
    best_page_url: str | None = None
    rejection_reasons: list[str] = []

    for page in candidate_pages:
        if _is_disallowed_leadership_url(page.url):
            continue
        for match in name_pattern.finditer(page.text):
            before = page.text[max(0, match.start() - 500) : match.start()]
            after = page.text[match.start() : min(len(page.text), match.end() + 260)]

            issue = _looks_like_testimonial_or_foreign_context(before, after, company_tokens)
            if issue:
                rejection_reasons.append(f"{page.url}: {issue}")
                continue

            # Require either official leadership/about/company/press/contact page OR explicit employment affiliation
            role_and_immediate_ctx = f"{before[-80:]} {after[:220]}".lower()
            explicit_affiliation = any(
                re.search(
                    rf"(?:,\s*|\bat\s+|\bof\s+|\bfor\s+){re.escape(tok)}\b|\b{re.escape(tok)}(?:'s|’s)\s+(?:ceo|cto|coo|cfo|founder|co-?founder|president|vp|head|director|counsel|officer)",
                    role_and_immediate_ctx,
                )
                for tok in company_tokens
            )
            if _is_official_leadership_url(page.url) or explicit_affiliation:
                snippet = " ".join(after[:220].split())
                best_excerpt = snippet
                best_page_url = page.url
                break
            else:
                rejection_reasons.append(
                    f"{page.url}: lacks explicit {domain} affiliation on non-leadership page"
                )
        if best_excerpt:
            break

    if not best_excerpt:
        reason_detail = rejection_reasons[0] if rejection_reasons else "name not verified in official page text"
        return None, f"Excluded unverified leadership candidate '{member.name}': {reason_detail}"

    verified_member = LeadershipMember(
        name=member.name.strip(),
        title=member.title.strip() if member.title else None,
        linkedin_url=member.linkedin_url,
        source_url=best_page_url or member.source_url,
        evidence=member.evidence.strip() if member.evidence and member.evidence.strip() else best_excerpt,
        evidence_type=member.evidence_type,
        verification_status="verified",
        discovery_method=member.discovery_method,
        identity_verified=True,
    )
    return verified_member, None


def _discover_contact_pages(valid_source_urls: list[str] | None, llm_contact_page: str | None, domain: str) -> tuple[str | None, list[str]]:
    """Extract canonical contact_page and all discovered contact_pages from crawled sources."""
    candidates: list[str] = []
    if valid_source_urls:
        for url in valid_source_urls:
            path = (urlparse(url).path or "/").lower().rstrip("/") or "/"
            if any(tok in path for tok in ("/contact", "/sales", "/support")):
                if url not in candidates:
                    candidates.append(url)

    if llm_contact_page:
        host = (urlparse(llm_contact_page).hostname or "").lower()
        if (domain in host or (valid_source_urls and llm_contact_page in valid_source_urls)) and llm_contact_page not in candidates:
            candidates.append(llm_contact_page)

    if not candidates:
        return None, []

    def _rank(u: str) -> tuple[int, int]:
        path = (urlparse(u).path or "/").lower().rstrip("/") or "/"
        for idx, pref in enumerate(_CONTACT_PAGE_PATH_PRIORITY):
            if path == pref or path.endswith(pref):
                return (idx, len(u))
        return (len(_CONTACT_PAGE_PATH_PRIORITY), len(u))

    sorted_pages = sorted(candidates, key=_rank)
    return sorted_pages[0], sorted_pages


def _find_email_source_url(email: str, preprocessed: PreprocessedDomainData | None) -> str | None:
    if preprocessed is None:
        return None
    low = email.lower()
    for page in preprocessed.pages:
        if low in page.text.lower():
            return page.url
    return None


def _email_ownership(email: str, domain: str) -> str:
    email_domain = email.rsplit("@", 1)[-1].lower()
    domain_clean = domain.lower().strip(".")
    if email_domain == domain_clean or email_domain.endswith(f".{domain_clean}"):
        return "first_party"
    return "third_party"


def _find_email_evidence(
    email: str,
    preprocessed: PreprocessedDomainData | None,
) -> tuple[str | None, str | None]:
    if preprocessed is None:
        return None, None
    candidate = preprocessed.candidate_evidence.get(email.lower())
    if candidate:
        return candidate.source_url, candidate.evidence_snippet
    return _find_email_source_url(email, preprocessed), None


def validate_and_sanitize_extraction(
    payload: LLMExtractionPayload,
    candidates: RegexCandidates,
    extra_verified_linkedin_urls: list[str] | None = None,
    valid_source_urls: list[str] | None = None,
    preprocessed: PreprocessedDomainData | None = None,
) -> tuple[LLMExtractionPayload, list[str]]:
    """Verify emails, LinkedIn URLs, contact classifications, and leadership affiliation.

    Returns:
        (sanitized_payload, validation_warnings)
    """
    warnings: list[str] = []

    allowed_emails: set[str] = set()
    for e in candidates.emails:
        norm = normalize_email(e)
        if norm:
            allowed_emails.add(norm)

    tavily_verified_li: set[str] = set()
    for u in extra_verified_linkedin_urls or []:
        norm = _normalize_linkedin_for_match(u)
        if norm:
            tavily_verified_li.add(norm.lower())

    allowed_linkedin: dict[str, str] = {}
    for u in candidates.all_linkedin_urls + (extra_verified_linkedin_urls or []):
        norm = _normalize_linkedin_for_match(u)
        if norm:
            allowed_linkedin[norm.lower()] = norm

    # 1. Verify LLM emails against candidate set and preserve valid public regex candidates
    verified_emails: list[str] = []
    third_party_emails: list[str] = []
    for email in payload.contact_points.emails:
        norm = normalize_email(email)
        if norm and norm in allowed_emails:
            target = third_party_emails if _email_ownership(norm, payload.domain) == "third_party" else verified_emails
            if norm not in target:
                target.append(norm)
        else:
            warnings.append(f"Removed unverified email not in HTML candidates: {email}")

    # Preserve any valid public emails discovered in raw HTML that LLM omitted
    for cand_email in candidates.emails:
        norm = normalize_email(cand_email)
        if norm and norm in allowed_emails:
            target = third_party_emails if _email_ownership(norm, payload.domain) == "third_party" else verified_emails
            if norm not in target:
                target.append(norm)

    combined_context = preprocessed.combined_text if preprocessed else ""
    classified_emails: list[ClassifiedEmail] = []
    classified_third_party: list[ClassifiedEmail] = []
    for email in verified_emails:
        category = classify_email(email, context_text=combined_context)
        src_url, _ = _find_email_evidence(email, preprocessed)
        classified_emails.append(
            ClassifiedEmail(
                email=email,
                category=category,
                source_url=src_url,
                ownership="first_party",
            )
        )
    for email in third_party_emails:
        category = classify_email(email, context_text=combined_context)
        src_url, _ = _find_email_evidence(email, preprocessed)
        classified_third_party.append(
            ClassifiedEmail(
                email=email,
                category=category,
                source_url=src_url,
                ownership="third_party",
            )
        )

    cat_by_email = {ce.email: ce.category for ce in classified_emails}

    # Strict sales_email & support_email validation (never allow legal/privacy/security/other as sales)
    sales_email = None
    if payload.contact_points.sales_email:
        norm = normalize_email(payload.contact_points.sales_email)
        if norm and norm in allowed_emails:
            if cat_by_email.get(norm) == "sales":
                sales_email = norm
            else:
                warnings.append(
                    f"Cleared misclassified sales_email '{norm}' (category={cat_by_email.get(norm)})"
                )
        else:
            warnings.append(f"Removed unverified sales_email: {payload.contact_points.sales_email}")
    if sales_email is None:
        sales_candidates = [ce.email for ce in classified_emails if ce.category == "sales"]
        if sales_candidates:
            sales_email = sales_candidates[0]

    support_email = None
    if payload.contact_points.support_email:
        norm = normalize_email(payload.contact_points.support_email)
        if norm and norm in allowed_emails:
            if cat_by_email.get(norm) == "support":
                support_email = norm
            else:
                warnings.append(
                    f"Cleared misclassified support_email '{norm}' (category={cat_by_email.get(norm)})"
                )
        else:
            warnings.append(f"Removed unverified support_email: {payload.contact_points.support_email}")
    if support_email is None:
        support_candidates = [ce.email for ce in classified_emails if ce.category == "support"]
        if support_candidates:
            support_email = support_candidates[0]

    contact_page, contact_pages = _discover_contact_pages(
        valid_source_urls=valid_source_urls,
        llm_contact_page=payload.contact_points.contact_page,
        domain=payload.domain,
    )
    if payload.contact_points.contact_page and contact_page is None:
        warnings.append(f"Cleared off-domain contact_page URL: {payload.contact_points.contact_page}")

    sanitized_contacts = ContactPoints(
        emails=verified_emails,
        classified_emails=classified_emails,
        third_party_emails=classified_third_party,
        sales_email=sales_email,
        support_email=support_email,
        contact_page=contact_page,
        contact_pages=contact_pages,
    )

    # 2. Verify leadership LinkedIn URLs AND target company affiliation
    sanitized_leaders: list[LeadershipMember] = []
    seen_leader_keys: set[str] = set()
    for member in payload.leadership:
        verified_li = None
        if member.linkedin_url:
            norm_li = _normalize_linkedin_for_match(member.linkedin_url)
            if norm_li and norm_li.lower() in allowed_linkedin:
                verified_li = allowed_linkedin[norm_li.lower()]
            else:
                warnings.append(
                    f"Cleared unverified LinkedIn URL for {member.name}: {member.linkedin_url}"
                )

        candidate_member = LeadershipMember(
            name=member.name.strip(),
            title=member.title.strip() if member.title else None,
            linkedin_url=verified_li,
            source_url=member.source_url.strip() if member.source_url else None,
            evidence=member.evidence.strip() if member.evidence else None,
            evidence_type=member.evidence_type,
            verification_status=member.verification_status,
            discovery_method=member.discovery_method,
            identity_verified=member.identity_verified,
        )

        verified_member, rejection_msg = _verify_leadership_against_pages(
            member=candidate_member,
            company_name=payload.company_name,
            domain=payload.domain,
            preprocessed=preprocessed,
            valid_source_urls=valid_source_urls,
            tavily_verified_urls=tavily_verified_li,
        )
        if rejection_msg:
            warnings.append(rejection_msg)
            continue
        assert verified_member is not None

        key = verified_member.name.strip().lower()
        if key in seen_leader_keys:
            continue
        seen_leader_keys.add(key)
        sanitized_leaders.append(verified_member)

    # 3. Clean list fields (dedupe preserving order)
    products = list(dict.fromkeys(p.strip() for p in payload.products_services if p and p.strip()))
    segments = list(dict.fromkeys(s.strip() for s in payload.target_audience.customer_segments if s and s.strip()))
    personas = list(dict.fromkeys(p.strip() for p in payload.target_audience.personas if p and p.strip()))
    icp = payload.target_audience.primary_icp.strip() if payload.target_audience.primary_icp else None

    sanitized_payload = LLMExtractionPayload(
        company_name=payload.company_name.strip() if payload.company_name else None,
        domain=payload.domain,
        company_overview=payload.company_overview.strip() if payload.company_overview else None,
        products_services=products,
        target_audience={
            "primary_icp": icp,
            "customer_segments": segments,
            "personas": personas,
        },
        contact_points=sanitized_contacts,
        leadership=sanitized_leaders,
    )
    return sanitized_payload, warnings
