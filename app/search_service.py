"""Optional Tavily search fallback when leadership or LinkedIn URLs are missing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import httpx

from app.extractor import normalize_linkedin_url
from models.schemas import LeadershipMember
from utils.logger import get_logger

logger = get_logger("search_service")

_TAVILY_ENDPOINT = "https://api.tavily.com/search"
_LINKEDIN_IN_RE = re.compile(r"https?://(?:[a-z0-9-]+\.)?linkedin\.com/in/([A-Za-z0-9\-_%]+)", re.IGNORECASE)
_NAME_TITLE_RE = re.compile(
    r"^([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){1,3})\s*[-–|,:]\s*(.+?)(?:\s*[-–|]\s*LinkedIn.*)?$"
)
_ROLE_RE = re.compile(
    r"\b(founder|co-founder|cofounder|ceo|cto|cfo|coo|cmo|president|vp|vice president|"
    r"head|director|executive|officer|general counsel)\b",
    re.IGNORECASE,
)
_TESTIMONIAL_RE = re.compile(
    r"\b(customer|testimonial|case study|customer story|quoted|says)\b",
    re.IGNORECASE,
)


@dataclass
class TavilySearchOutcome:
    members: list[LeadershipMember]
    api_requests: int = 0
    failures: int = 0
    results_found: int = 0
    error: str | None = None


def _company_matches_result(company_name: str, domain: str, title: str, content: str, url: str) -> bool:
    """Accept a search result only if snippet/title/URL clearly ties the person to target company."""
    haystack = f"{title}\n{content}\n{url}".lower()
    domain_stem = domain.split(".")[0].lower()
    company_clean = (company_name or "").strip().lower()

    if domain.lower() in haystack:
        return True
    if company_clean and len(company_clean) >= 3 and company_clean in haystack:
        return True
    if len(domain_stem) >= 4 and re.search(rf"\b{re.escape(domain_stem)}\b", haystack):
        return True
    return False


def _parse_leader_from_result(
    result: dict[str, Any],
    company_name: str,
    domain: str,
) -> LeadershipMember | None:
    url = str(result.get("url", "")).strip()
    title = str(result.get("title", "")).strip()
    content = str(result.get("content", "")).strip()

    if not _company_matches_result(company_name, domain, title, content, url):
        return None

    if _TESTIMONIAL_RE.search(f"{title}\n{content}") and "customer" in content.lower():
        return None
    if not _ROLE_RE.search(f"{title}\n{content}"):
        return None

    match = _LINKEDIN_IN_RE.search(f"{url}\n{content}")
    norm_li = normalize_linkedin_url("in", match.group(1)) if match else None

    name = None
    role_title = None
    nt_match = _NAME_TITLE_RE.match(title)
    if nt_match:
        name = nt_match.group(1).strip()
        raw_role = nt_match.group(2).strip()
        # Trim trailing company suffix if present
        role_title = re.sub(r"\s*\|\s*LinkedIn.*$", "", raw_role, flags=re.IGNORECASE).strip() or None

    if not name and match:
        slug_parts = [p for p in match.group(1).split("-") if p and not p.isdigit()]
        if len(slug_parts) >= 2:
            name = " ".join(part.capitalize() for part in slug_parts[:3])

    if not name:
        return None

    return LeadershipMember(
        name=name,
        title=role_title,
        linkedin_url=norm_li,
        source_url=url or norm_li,
        evidence=(content[:280] or title).strip(),
        evidence_type="external_search",
        verification_status="verified",
        discovery_method="tavily_external_search",
        identity_verified=True,
    )


class TavilySearchService:
    """Lightweight optional Tavily client. Skips silently when no API key is configured."""

    def __init__(self, api_key: str, timeout_seconds: float = 15.0) -> None:
        self.api_key = api_key.strip()
        self.timeout_seconds = timeout_seconds

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    async def find_leadership_linkedin(
        self,
        company_name: str | None,
        domain: str,
        max_results: int = 5,
    ) -> list[LeadershipMember]:
        """Compatibility wrapper returning only discovered members."""
        return (await self.find_leadership(company_name, domain, max_results)).members

    async def find_leadership(
        self,
        company_name: str | None,
        domain: str,
        max_results: int = 5,
    ) -> TavilySearchOutcome:
        """Search Tavily for leadership profiles with per-call usage details."""
        if not self.enabled:
            return TavilySearchOutcome(members=[], error="TAVILY_API_KEY is not configured")

        label = company_name or domain.split(".")[0]
        query = f'"{label}" founder OR CEO OR CTO OR executive LinkedIn'
        payload = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": False,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(_TAVILY_ENDPOINT, json=payload)
            if resp.status_code != 200:
                logger.warning("[%s] Tavily search returned HTTP %s", domain, resp.status_code)
                return TavilySearchOutcome(
                    members=[],
                    api_requests=1,
                    failures=1,
                    error=f"Tavily HTTP {resp.status_code}",
                )
            data = resp.json()
        except Exception as exc:
            logger.warning("[%s] Tavily search failed cleanly: %s", domain, exc)
            return TavilySearchOutcome(
                members=[],
                api_requests=1,
                failures=1,
                error=f"Tavily failure: {type(exc).__name__}",
            )

        members: list[LeadershipMember] = []
        seen_keys: set[str] = set()
        for item in data.get("results", []):
            if not isinstance(item, dict):
                continue
            member = _parse_leader_from_result(item, company_name or label, domain)
            key = (member.linkedin_url or member.source_url or member.name).lower()
            if member and key not in seen_keys:
                seen_keys.add(key)
                members.append(member)

        return TavilySearchOutcome(
            members=members,
            api_requests=1,
            results_found=len(data.get("results", [])),
        )
