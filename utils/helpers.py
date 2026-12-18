"""Domain validation, URL normalisation, and common helper functions."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

# Strict domain regex: labels of 1-63 alphanumeric/hyphen chars, at least one dot, 2+ char TLD
_DOMAIN_RE = re.compile(
    r"^(?=.{4,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$"
)

_TRACKING_QUERY_PREFIXES = ("utm_", "ref", "source", "fbclid", "gclid", "mc_cid", "mc_eid")

_NON_HTML_EXTENSIONS = (
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico",
    ".css", ".js", ".mjs", ".json", ".xml", ".zip", ".tar", ".gz",
    ".mp4", ".mp3", ".wav", ".woff", ".woff2", ".ttf", ".eot",
)


def normalize_domain(raw_input: str) -> str | None:
    """Validate and normalize a raw domain or URL to a lowercase bare hostname.

    Returns None if the input is invalid (e.g. missing TLD, invalid characters,
    spaces, localhost, IP-only, or malformed host).
    """
    if not raw_input or not isinstance(raw_input, str):
        return None

    candidate = raw_input.strip().lower()
    if not candidate or any(ch.isspace() for ch in candidate):
        return None

    # Prepend scheme if missing so urlparse parses netloc reliably
    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"}:
        return None

    host = parsed.hostname or ""
    host = host.strip(".")
    if host.startswith("www."):
        host = host[4:]

    if not _DOMAIN_RE.match(host):
        return None

    return host


def domain_to_https_url(domain: str) -> str:
    """Convert a normalized domain to its canonical HTTPS root URL."""
    clean = domain.strip().lower().rstrip("/")
    if clean.startswith(("http://", "https://")):
        parsed = urlparse(clean)
        clean = parsed.hostname or clean
    return f"https://{clean}/"


def validate_and_dedupe_domains(raw_domains: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Validate and deduplicate input domains.

    Returns:
        (valid_domains, invalid_entries) where invalid_entries is list of (raw_value, reason).
    """
    valid: list[str] = []
    seen: set[str] = set()
    invalid: list[tuple[str, str]] = []

    for item in raw_domains:
        norm = normalize_domain(item)
        if norm is None:
            invalid.append((str(item), "Invalid domain format"))
            continue
        if norm not in seen:
            seen.add(norm)
            valid.append(norm)

    return valid, invalid


def canonicalize_url(raw_url: str, base_url: str | None = None) -> str | None:
    """Resolve relative links, strip fragments/tracking params, and normalize trailing slash."""
    if not raw_url or not isinstance(raw_url, str):
        return None

    href = raw_url.strip()
    if not href or href.startswith(("#", "mailto:", "tel:", "javascript:", "data:")):
        return None

    resolved = urljoin(base_url, href) if base_url else href
    parsed = urlparse(resolved)

    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None

    # Force https for consistency when scheme is http
    scheme = "https"
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return None

    port = parsed.port
    if port and ((parsed.scheme == "http" and port == 80) or (parsed.scheme == "https" and port == 443)):
        netloc = hostname
    elif port:
        netloc = f"{hostname}:{port}"
    else:
        netloc = hostname

    path = parsed.path or "/"
    # Collapse duplicate slashes in path
    path = re.sub(r"/{2,}", "/", path)
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    # Filter non-HTML binary/asset extensions
    if path.lower().endswith(_NON_HTML_EXTENSIONS):
        return None

    # Remove common tracking query parameters, preserve meaningful ones sorted
    filtered_qs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith(_TRACKING_QUERY_PREFIXES)
    ]
    query = urlencode(sorted(filtered_qs))

    return urlunparse((scheme, netloc, path, "", query, ""))


def is_approved_domain_url(
    url: str,
    root_domain: str,
    approved_subdomain_prefixes: tuple[str, ...] = (),
) -> bool:
    """Check whether URL belongs to root_domain or an approved subdomain."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    root = root_domain.lower()
    if root.startswith("www."):
        root = root[4:]

    if host == root or host == f"www.{root}":
        return True

    if host.endswith(f".{root}"):
        sub = host[: -(len(root) + 1)]
        # Allow single-level approved subdomain prefixes (e.g. docs.example.com)
        if not approved_subdomain_prefixes or sub in approved_subdomain_prefixes:
            return True

    return False


def url_priority_score(url: str) -> int:
    """Heuristic priority score for discovered URLs (higher = more valuable for lead enrichment)."""
    parsed = urlparse(url)
    path = parsed.path.lower().strip("/")

    if not path:
        return 100  # Homepage

    high_value_keywords = {
        "about": 95,
        "about-us": 95,
        "company": 92,
        "leadership": 90,
        "team": 88,
        "founders": 88,
        "contact": 85,
        "contact-us": 85,
        "sales": 82,
        "customers": 75,
        "case-studies": 72,
        "solutions": 70,
        "products": 70,
        "product": 68,
        "pricing": 65,
        "enterprise": 62,
        "careers": 55,
    }

    segments = [seg for seg in path.split("/") if seg]
    score = 20
    for seg in segments:
        if seg in high_value_keywords:
            score = max(score, high_value_keywords[seg])
        else:
            for kw, kw_score in high_value_keywords.items():
                if kw in seg:
                    score = max(score, kw_score - 5)

    # Penalize very deep paths or noisy blog/legal archives
    if len(segments) > 3:
        score -= 15
    noisy_segments = ("privacy", "terms", "cookie", "legal", "security", "changelog", "status", "login", "signup", "tag", "category")
    if any(ns in path for ns in noisy_segments):
        score -= 35

    return score
