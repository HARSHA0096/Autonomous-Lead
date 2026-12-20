"""Stage 2 HTML cleaning, deduplication, token budgeting, and disk caching."""

from __future__ import annotations

import json
import re
from pathlib import Path

import tiktoken
import trafilatura
from bs4 import BeautifulSoup

from app.extractor import extract_candidates_from_html, extract_candidates_from_pages
from models.schemas import (
    CandidateEvidence,
    CleanedPage,
    CrawlSummary,
    PreprocessedDomainData,
    TruncationRecord,
)
from utils.helpers import url_priority_score
from utils.logger import get_logger

logger = get_logger("preprocessor")

_COOKIE_AD_PATTERN = re.compile(
    r"(cookie|consent|gdpr|onetrust|cookiebot|cc-banner|advertisement|ad-banner|sponsored-ad)",
    re.IGNORECASE,
)

try:
    _ENCODING = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENCODING = None


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base (with safe fallback)."""
    if not text:
        return 0
    if _ENCODING is not None:
        return len(_ENCODING.encode(text))
    return max(1, len(text) // 4)


def truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    """Truncate text cleanly to fit within max_tokens."""
    if max_tokens <= 0 or not text:
        return ""
    if _ENCODING is not None:
        tokens = _ENCODING.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return _ENCODING.decode(tokens[:max_tokens])
    approx_chars = max_tokens * 4
    return text[:approx_chars]


def strip_noise_html(raw_html: str) -> tuple[str, str]:
    """Remove script/style/svg/nav/footer/cookie/ad elements using BeautifulSoup."""
    soup = BeautifulSoup(raw_html or "", "lxml")

    title = ""
    if soup.title and soup.title.string:
        title = " ".join(soup.title.string.split())

    for tag in soup(["script", "style", "svg", "noscript", "iframe", "nav", "footer", "aside"]):
        tag.decompose()

    # Remove cookie banners / ad containers by id or class
    for el in list(soup.find_all(True)):
        if el.attrs is None:
            continue
        el_id = str(el.get("id", ""))
        el_cls = " ".join(el.get("class", [])) if isinstance(el.get("class"), list) else str(el.get("class", ""))
        role = str(el.get("role", ""))
        if _COOKIE_AD_PATTERN.search(f"{el_id} {el_cls}") or role.lower() in {"navigation", "banner"}:
            # Avoid accidentally removing <body> or <html> if body has a generic class
            if el.name not in {"html", "body", "main"}:
                el.decompose()

    return str(soup), title


def extract_clean_text(raw_html: str, page_url: str) -> tuple[str, str]:
    """Clean HTML with BeautifulSoup then extract markdown/text with Trafilatura + BS4 fallback."""
    stripped_html, title = strip_noise_html(raw_html)

    extracted = trafilatura.extract(
        stripped_html,
        url=page_url,
        output_format="markdown",
        include_links=False,
        include_images=False,
        include_tables=True,
        favor_recall=True,
        deduplicate=True,
    )

    if not extracted or len(extracted.strip()) < 60:
        soup = BeautifulSoup(stripped_html, "lxml")
        lines = [line.strip() for line in soup.get_text("\n").splitlines()]
        extracted = "\n".join(line for line in lines if line)

    cleaned = normalize_whitespace(extracted or "")
    return cleaned, title


def normalize_whitespace(text: str) -> str:
    """Normalize line endings, collapse excessive blank lines and spaces."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    normalized_lines: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                normalized_lines.append("")
        else:
            blank_run = 0
            normalized_lines.append(line)
    return "\n".join(normalized_lines).strip()


def _candidate_snippet(raw_html: str, candidate: str) -> str | None:
    """Return an exact source snippet containing a normalized candidate."""
    if not raw_html or not candidate:
        return None
    haystack = raw_html.replace("\\u003c", "<").replace("\\u003e", ">").replace("\\u002f", "/")
    index = haystack.lower().find(candidate.lower())
    if index < 0:
        return None
    start = max(0, index - 100)
    end = min(len(haystack), index + len(candidate) + 100)
    snippet = " ".join(haystack[start:end].split())
    return snippet or None


def extract_candidate_evidence(
    pages: list,
) -> dict[str, CandidateEvidence]:
    """Map regex candidates to exact snippets in collected raw HTML."""
    evidence: dict[str, CandidateEvidence] = {}
    for page in pages:
        if page.status_label != "ok" or not page.raw_html:
            continue
        candidates = extract_candidates_from_html(page.raw_html)
        for candidate in candidates.emails + candidates.all_linkedin_urls:
            if candidate.lower() in evidence:
                continue
            snippet = _candidate_snippet(page.raw_html, candidate)
            if snippet:
                evidence[candidate.lower()] = CandidateEvidence(
                    source_url=page.final_url or page.url,
                    evidence_snippet=snippet,
                )
    return evidence


def deduplicate_paragraphs(pages: list[CleanedPage]) -> list[CleanedPage]:
    """Remove duplicate paragraphs across prioritized pages while preserving headings."""
    seen_paragraphs: set[str] = set()
    deduped_pages: list[CleanedPage] = []

    for page in pages:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page.text) if p.strip()]
        kept: list[str] = []
        for para in paragraphs:
            canonical = re.sub(r"\s+", " ", para).strip().lower()
            # Keep short section headers even if repeated across pages; dedupe substantive paragraphs
            if len(canonical) >= 40:
                if canonical in seen_paragraphs:
                    continue
                seen_paragraphs.add(canonical)
            kept.append(para)

        new_text = "\n\n".join(kept).strip()
        if new_text:
            deduped_pages.append(
                CleanedPage(
                    url=page.url,
                    title=page.title,
                    text=new_text,
                    token_count=count_tokens(new_text),
                    priority_score=page.priority_score,
                    truncated=page.truncated,
                )
            )
    return deduped_pages


def format_page_block(page: CleanedPage) -> str:
    """Render a cleaned page block with explicit URL and title headers."""
    title_str = page.title or "Untitled"
    return f"=== PAGE: {page.url} | TITLE: {title_str} ===\n{page.text}".strip()


def preprocess_crawl_summary(
    summary: CrawlSummary,
    max_content_tokens: int = 12000,
) -> PreprocessedDomainData:
    """Clean, extract candidates, deduplicate, prioritize, and enforce token budget."""
    candidates = extract_candidates_from_pages(summary.visited_pages)
    candidate_evidence = extract_candidate_evidence(summary.visited_pages)

    raw_cleaned: list[CleanedPage] = []
    sources: list[str] = []
    page_statuses: dict[str, str] = {}

    for page in summary.visited_pages:
        page_statuses[page.url] = page.status_label
        if page.status_label != "ok" or not page.raw_html:
            continue

        target_url = page.final_url or page.url
        clean_text, parsed_title = extract_clean_text(page.raw_html, target_url)
        if not clean_text:
            continue

        title = page.title or parsed_title
        score = url_priority_score(target_url)
        sources.append(target_url)
        raw_cleaned.append(
            CleanedPage(
                url=target_url,
                title=title,
                text=clean_text,
                token_count=count_tokens(clean_text),
                priority_score=score,
            )
        )

    # Dedupe sources preserving order
    sources = list(dict.fromkeys(sources))

    # Prioritize homepage + about/team/leadership/contact before product/careers/etc.
    prioritized = sorted(
        raw_cleaned,
        key=lambda p: (-p.priority_score, len(p.url), p.url),
    )
    deduped = deduplicate_paragraphs(prioritized)

    original_blocks = [format_page_block(p) for p in deduped]
    original_tokens = count_tokens("\n\n".join(original_blocks))

    retained_pages: list[CleanedPage] = []
    retained_blocks: list[str] = []
    dropped_pages: list[str] = []
    trimmed_pages: list[str] = []
    used_tokens = 0

    for page in deduped:
        block = format_page_block(page)
        block_tokens = count_tokens(block)

        if used_tokens + block_tokens <= max_content_tokens:
            retained_pages.append(page)
            retained_blocks.append(block)
            used_tokens += block_tokens
        else:
            remaining = max_content_tokens - used_tokens
            # If we still have meaningful budget (>= 250 tokens), trim this page explicitly
            if remaining >= 250:
                header = f"=== PAGE: {page.url} | TITLE: {page.title or 'Untitled'} ===\n"
                header_tokens = count_tokens(header)
                allowed_body_tokens = max(0, remaining - header_tokens - 15)
                trimmed_body = truncate_text_to_tokens(page.text, allowed_body_tokens)
                if trimmed_body:
                    trimmed_block = f"{header}{trimmed_body}\n[TRUNCATED_BY_TOKEN_BUDGET]"
                    trimmed_page = CleanedPage(
                        url=page.url,
                        title=page.title,
                        text=trimmed_body,
                        token_count=count_tokens(trimmed_body),
                        priority_score=page.priority_score,
                        truncated=True,
                    )
                    retained_pages.append(trimmed_page)
                    retained_blocks.append(trimmed_block)
                    trimmed_pages.append(page.url)
                    used_tokens += count_tokens(trimmed_block)
                    continue

            dropped_pages.append(page.url)

    combined_text = "\n\n".join(retained_blocks).strip()
    final_tokens = count_tokens(combined_text)
    was_truncated = bool(dropped_pages or trimmed_pages)

    reason = None
    if was_truncated:
        parts = []
        if trimmed_pages:
            parts.append(f"trimmed {len(trimmed_pages)} page(s) ({', '.join(trimmed_pages)})")
        if dropped_pages:
            parts.append(f"dropped {len(dropped_pages)} lower-priority page(s) ({', '.join(dropped_pages)})")
        reason = (
            f"Content exceeded MAX_CONTENT_TOKENS={max_content_tokens} "
            f"(original={original_tokens} tokens); " + "; ".join(parts)
        )
        logger.warning("[%s] %s", summary.domain, reason)

    truncation = TruncationRecord(
        was_truncated=was_truncated,
        original_tokens=original_tokens,
        retained_tokens=final_tokens,
        max_token_budget=max_content_tokens,
        dropped_pages=dropped_pages,
        trimmed_pages=trimmed_pages,
        reason=reason,
    )

    return PreprocessedDomainData(
        domain=summary.domain,
        root_url=summary.root_url,
        pages=retained_pages,
        combined_text=combined_text,
        total_tokens=final_tokens,
        candidates=candidates,
        candidate_evidence=candidate_evidence,
        truncation=truncation,
        sources=sources,
        page_statuses=page_statuses,
        access_errors=list(summary.access_errors),
        scraping_time_seconds=summary.scraping_time_seconds,
    )


def get_cache_path(cache_dir: Path, domain: str) -> Path:
    """Return safe cache file path for a domain."""
    safe_name = re.sub(r"[^a-zA-Z0-9.\-_]", "_", domain.lower())
    return cache_dir / f"{safe_name}.json"


def save_preprocessed_cache(cache_dir: Path, data: PreprocessedDomainData) -> Path:
    """Persist cleaned text and extracted candidates to data/cache/<domain>.json."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = get_cache_path(cache_dir, data.domain)
    path.write_text(data.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_preprocessed_cache(cache_dir: Path, domain: str) -> PreprocessedDomainData | None:
    """Load cached Stage 2 preprocessed data if present and valid."""
    path = get_cache_path(cache_dir, domain)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return PreprocessedDomainData.model_validate(raw)
    except Exception as exc:
        logger.warning("Failed to load cache for %s (%s); will re-scrape.", domain, exc)
        return None
