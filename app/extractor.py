"""Regex-based extraction of email addresses and LinkedIn URLs from raw HTML."""

from __future__ import annotations

import html as html_lib
import re
from urllib.parse import unquote, urlparse, urlunparse

from models.schemas import CrawledPage, EmailCategory, RegexCandidates

# Matches mailto: links and visible email addresses
_MAILTO_RE = re.compile(r"mailto:([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b([a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b")

# Matches linkedin.com/in/... or linkedin.com/company/...
_LINKEDIN_RE = re.compile(
    r"(?:https?:)?//(?:[a-z0-9-]+\.)?linkedin\.com/(in|company)/([A-Za-z0-9\-_%]+(?:/[A-Za-z0-9\-_%]+)*)",
    re.IGNORECASE,
)

_IGNORED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "domain.com",
    "email.com",
    "test.com",
    "yoursite.com",
    "company.com",
    "sentry.io",
    "sentry-next.wixpress.com",
    "wixpress.com",
    "w3.org",
}

_IGNORED_EMAIL_LOCAL_PREFIXES = (
    "noreply",
    "no-reply",
    "donotreply",
    "do-not-reply",
    "sentry",
)

_IGNORED_TLDS = {
    "png", "jpg", "jpeg", "gif", "svg", "webp", "ico", "css", "js", "mjs",
    "woff", "woff2", "ttf", "map", "mp4", "webm", "json", "xml",
}


def normalize_email(raw_email: str) -> str | None:
    """Clean, validate, and normalize an email candidate; reject asset filenames and placeholders."""
    if not raw_email:
        return None
    cleaned = unquote(html_lib.unescape(raw_email)).strip().strip(".,;:<>\"'()[]{}").lower()
    # Strip leaked JSON unicode-escape prefixes (e.g. \u003einfo@...)
    cleaned = re.sub(r"^(?:\\?u003[ce])+", "", cleaned)
    if "@" not in cleaned or len(cleaned) > 120:
        return None

    local, domain = cleaned.rsplit("@", 1)
    if not local or not domain or "." not in domain:
        return None

    tld = domain.rsplit(".", 1)[-1]
    if tld in _IGNORED_TLDS:
        return None
    if domain in _IGNORED_EMAIL_DOMAINS:
        return None
    if local in {"user", "name", "email", "someone", "yourname", "placeholder"}:
        return None
    if any(local.startswith(prefix) for prefix in _IGNORED_EMAIL_LOCAL_PREFIXES):
        return None
    # Filter hex-hash-like sentry/telemetry addresses (32+ hex chars local part)
    if len(local) >= 32 and re.fullmatch(r"[0-9a-f]+", local):
        return None
    if not re.fullmatch(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,24}", cleaned):
        return None

    return cleaned


def normalize_linkedin_url(kind: str, slug: str) -> str | None:
    """Normalize a LinkedIn /in/ or /company/ URL to canonical https://www.linkedin.com/... form."""
    kind_clean = kind.lower().strip("/")
    slug_clean = unquote(slug).strip("/").split("?")[0].split("#")[0]
    if not slug_clean or len(slug_clean) < 2:
        return None
    # Filter generic share/feed paths
    if slug_clean.lower() in {"sharing", "share", "feed", "home", "login", "signup"}:
        return None
    return urlunparse(("https", "www.linkedin.com", f"/{kind_clean}/{slug_clean}", "", "", ""))


def extract_candidates_from_html(raw_html: str) -> RegexCandidates:
    """Extract normalized, deduplicated emails and LinkedIn URLs from raw HTML."""
    if not raw_html:
        return RegexCandidates()

    unescaped = html_lib.unescape(raw_html)
    unescaped = (
        unescaped.replace("\\u003c", "<")
        .replace("\\u003e", ">")
        .replace("\\u0026", "&")
        .replace("\\u002f", "/")
        .replace("\\u003d", "=")
    )
    emails: list[str] = []
    seen_emails: set[str] = set()

    for match in _MAILTO_RE.findall(unescaped):
        norm = normalize_email(match)
        if norm and norm not in seen_emails:
            seen_emails.add(norm)
            emails.append(norm)

    for match in _EMAIL_RE.findall(unescaped):
        norm = normalize_email(match)
        if norm and norm not in seen_emails:
            seen_emails.add(norm)
            emails.append(norm)

    in_urls: list[str] = []
    company_urls: list[str] = []
    seen_li: set[str] = set()

    for kind, slug in _LINKEDIN_RE.findall(unescaped):
        norm_url = normalize_linkedin_url(kind, slug)
        if not norm_url or norm_url.lower() in seen_li:
            continue
        seen_li.add(norm_url.lower())
        if kind.lower() == "in":
            in_urls.append(norm_url)
        else:
            company_urls.append(norm_url)

    return RegexCandidates(
        emails=emails,
        linkedin_in_urls=in_urls,
        linkedin_company_urls=company_urls,
    )


def classify_email(email: str, context_text: str = "") -> EmailCategory:
    """Classify a valid public email address into a functional category.

    Categories: sales, support, general, legal, privacy, security, other.
    Never classifies legal/privacy/security/other emails as sales or support.
    """
    local = email.strip().lower().split("@", 1)[0]
    tokens = [tok for tok in re.split(r"[._+\-]+", local) if tok]
    token_set = set(tokens)

    # Non-commercial compliance / risk channels checked first so they are never misrouted
    if token_set & {"legal", "counsel", "compliance", "grievance", "dmca", "copyright", "regulatory"}:
        return "legal"
    if token_set & {"privacy", "dpo", "gdpr", "ccpa"}:
        return "privacy"
    if token_set & {"security", "infosec", "abuse", "trust", "vuln", "vulnerability", "psirt", "soc"}:
        return "security"

    # Specific operational/event/HR addresses -> other
    if token_set & {
        "accommodations",
        "events",
        "careers",
        "jobs",
        "recruiting",
        "talent",
        "hr",
        "billing",
        "invoices",
        "accounts",
        "press",
        "media",
    }:
        return "other"

    # Sales & commercial inquiry channels
    if token_set & {"sales", "enterprise", "demo", "bd", "bizdev", "partnerships", "partner", "growth"}:
        return "sales"

    # Support channels
    if token_set & {"support", "help", "helpdesk", "care", "customerservice"}:
        return "support"

    # General contact channels (including regional info@ like info-jp@)
    if token_set & {"info", "contact", "hello", "hi", "team", "office", "enquiries", "inquiries"}:
        return "general"

    # Fallback check on local surrounding context if provided
    if context_text:
        idx = context_text.lower().find(email.lower())
        if idx != -1:
            window = context_text[max(0, idx - 120) : idx + 200].lower()
            if any(k in window for k in ("grievance", "regulatory", "legal")):
                return "legal"
            if any(k in window for k in ("gdpr", "ccpa", "personal data", "privacy")):
                return "privacy"
            if any(k in window for k in ("vulnerability", "security incident", "abuse")):
                return "security"
            if any(k in window for k in ("sales team", "request a demo", "pricing inquiry")):
                return "sales"
            if any(k in window for k in ("customer support", "technical help", "support center")):
                return "support"

    return "other"


def extract_candidates_from_pages(pages: list[CrawledPage]) -> RegexCandidates:
    """Aggregate and deduplicate regex candidates across all crawled pages of a domain."""
    emails: list[str] = []
    in_urls: list[str] = []
    company_urls: list[str] = []
    seen_emails: set[str] = set()
    seen_in: set[str] = set()
    seen_comp: set[str] = set()

    for page in pages:
        if not page.raw_html:
            continue
        res = extract_candidates_from_html(page.raw_html)
        for e in res.emails:
            if e not in seen_emails:
                seen_emails.add(e)
                emails.append(e)
        for u in res.linkedin_in_urls:
            if u.lower() not in seen_in:
                seen_in.add(u.lower())
                in_urls.append(u)
        for u in res.linkedin_company_urls:
            if u.lower() not in seen_comp:
                seen_comp.add(u.lower())
                company_urls.append(u)

    return RegexCandidates(
        emails=emails,
        linkedin_in_urls=in_urls,
        linkedin_company_urls=company_urls,
    )


def classify_email(email: str, context_text: str = "") -> EmailCategory:
    """Classify a valid public email address into a functional category.

    Categories: sales, support, general, legal, privacy, security, other.
    Never classifies legal/privacy/security/other emails as sales or support.
    """
    local = email.strip().lower().split("@", 1)[0]
    tokens = [tok for tok in re.split(r"[._+\-]+", local) if tok]
    token_set = set(tokens)

    # Non-commercial compliance / risk channels checked first so they are never misrouted
    if token_set & {"legal", "counsel", "compliance", "grievance", "dmca", "copyright", "regulatory"}:
        return "legal"
    if token_set & {"privacy", "dpo", "gdpr", "ccpa"}:
        return "privacy"
    if token_set & {"security", "infosec", "abuse", "trust", "vuln", "vulnerability", "psirt", "soc"}:
        return "security"

    # Specific operational/event/HR addresses -> other
    if token_set & {
        "accommodations",
        "events",
        "careers",
        "jobs",
        "recruiting",
        "talent",
        "hr",
        "billing",
        "invoices",
        "accounts",
        "press",
        "media",
    }:
        return "other"

    # Sales & commercial inquiry channels
    if token_set & {"sales", "enterprise", "demo", "bd", "bizdev", "partnerships", "partner", "growth"}:
        return "sales"

    # Support channels
    if token_set & {"support", "help", "helpdesk", "care", "customerservice"}:
        return "support"

    # General contact channels (including regional info@ like info-jp@)
    if token_set & {"info", "contact", "hello", "hi", "team", "office", "enquiries", "inquiries"}:
        return "general"

    # Fallback check on local surrounding context if provided
    if context_text:
        idx = context_text.lower().find(email.lower())
        if idx != -1:
            window = context_text[max(0, idx - 120) : idx + 200].lower()
            if any(k in window for k in ("grievance", "regulatory", "legal")):
                return "legal"
            if any(k in window for k in ("gdpr", "ccpa", "personal data", "privacy")):
                return "privacy"
            if any(k in window for k in ("vulnerability", "security incident", "abuse")):
                return "security"
            if any(k in window for k in ("sales team", "request a demo", "pricing inquiry")):
                return "sales"
            if any(k in window for k in ("customer support", "technical help", "support center")):
                return "support"

    return "other"
