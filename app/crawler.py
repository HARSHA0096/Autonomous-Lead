"""Domain crawler: robots.txt compliance, link discovery, and polite subpage traversal."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Awaitable, Callable
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import httpx

from app.browser import BrowserClient
from config import Settings
from models.schemas import CrawledPage, CrawlSummary, NavigationDecision
from utils.helpers import (
    canonicalize_url,
    domain_to_https_url,
    is_approved_domain_url,
    url_priority_score,
)
from utils.logger import get_logger

logger = get_logger("crawler")

LinkSelectorFn = Callable[[str, list[str], int, str], Awaitable[list[str]]]


async def fetch_robots_parser(
    root_url: str,
    timeout_seconds: float = 8.0,
) -> tuple[RobotFileParser | None, str]:
    """Fetch and parse robots.txt. Fails open if robots.txt is 404/unavailable."""
    robots_url = urljoin(root_url, "/robots.txt")
    parser = RobotFileParser()
    parser.set_url(robots_url)

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True) as client:
            resp = await client.get(robots_url, headers={"User-Agent": "LeadEnrichmentAgent/1.0"})
        if resp.status_code == 200 and resp.text:
            parser.parse(resp.text.splitlines())
            return parser, "loaded"
        if resp.status_code == 404:
            return None, "not_found_404"
        return None, f"http_{resp.status_code}"
    except Exception as exc:
        logger.debug("Could not fetch robots.txt for %s: %s", root_url, exc)
        return None, f"unavailable ({type(exc).__name__})"


def is_allowed_by_robots(parser: RobotFileParser | None, url: str) -> bool:
    """Return True if robots.txt permits crawling this URL."""
    if parser is None:
        return True
    try:
        return parser.can_fetch("*", url)
    except Exception:
        return True


def build_common_subpage_urls(root_url: str, common_subpaths: tuple[str, ...]) -> list[str]:
    """Generate canonical candidate URLs from standard company subpaths."""
    urls: list[str] = []
    for path in common_subpaths:
        canon = canonicalize_url(urljoin(root_url, path))
        if canon and canon not in urls:
            urls.append(canon)
    return urls


def heuristic_select_links(
    domain: str,
    candidates: list[str],
    limit: int,
    discovered_set: set[str] | None = None,
) -> list[str]:
    """Deterministically rank and select the highest-value subpage URLs.

    Links actually discovered on the homepage receive a +15 bonus over speculative
    common-path guesses so real site routes beat speculative 404 probes.
    """
    discovered = discovered_set or set()
    scored = sorted(
        candidates,
        key=lambda u: (-(url_priority_score(u) + (15 if u in discovered else 0)), len(u), u),
    )
    return scored[:limit]


def dynamic_select_links(
    domain: str,
    candidates: list[str],
    limit: int,
    collected_text: str,
    discovered_set: set[str] | None = None,
) -> list[str]:
    """Prioritize missing information categories using previously collected content."""
    discovered = discovered_set or set()
    content = collected_text.lower()
    missing_categories = {
        "leadership": "leadership" not in content and "founder" not in content,
        "about": "about" not in content and "company" not in content,
        "pricing": "pricing" not in content,
        "contact": "contact" not in content and "email" not in content,
        "product": "product" not in content and "service" not in content,
    }

    def _score(url: str) -> tuple[int, int, str]:
        score = url_priority_score(url)
        path = url.lower()
        if url in discovered:
            score += 15
        for category, missing in missing_categories.items():
            if missing and category in path:
                score += 25
        return (-score, len(url), url)

    return sorted(candidates, key=_score)[:limit]


class DomainCrawler:
    """Crawls a single normalized domain respectfully up to max_pages_per_domain."""

    def __init__(
        self,
        settings: Settings,
        browser_client: BrowserClient,
        link_selector: LinkSelectorFn | None = None,
    ) -> None:
        self.settings = settings
        self.browser = browser_client
        self.link_selector = link_selector

    async def crawl_domain(self, domain: str) -> CrawlSummary:
        start = time.perf_counter()
        root_url = canonicalize_url(domain_to_https_url(domain)) or domain_to_https_url(domain)
        summary = CrawlSummary(domain=domain, root_url=root_url)

        robots_parser: RobotFileParser | None = None
        if self.settings.respect_robots_txt:
            robots_parser, robots_status = await fetch_robots_parser(root_url)
            summary.robots_checked = True
            summary.robots_status = robots_status
        else:
            summary.robots_status = "ignored_by_config"

        if not is_allowed_by_robots(robots_parser, root_url):
            summary.skipped_urls[root_url] = "robots_disallowed"
            summary.access_errors.append(f"could not access {root_url}: disallowed by robots.txt")
            summary.scraping_time_seconds = round(time.perf_counter() - start, 3)
            return summary

        context = await self.browser.new_context()
        try:
            # 1. Load homepage first
            logger.info("[%s] Visiting homepage: %s", domain, root_url)
            home_page, home_links = await self.browser.fetch_page(context, root_url, discovered_from="root")
            summary.visited_pages.append(home_page)
            visited_set: set[str] = {root_url}
            if home_page.final_url:
                canon_final = canonicalize_url(home_page.final_url)
                if canon_final:
                    visited_set.add(canon_final)

            if home_page.status_label != "ok":
                summary.access_errors.append(
                    f"could not access {root_url}: {home_page.status_label} ({home_page.error_detail})"
                )
                # If DNS failure or bot block on root, skip subpages cleanly
                if home_page.status_label in {"dns_error", "bot_blocked"}:
                    summary.scraping_time_seconds = round(time.perf_counter() - start, 3)
                    return summary

            # 2. Collect candidate subpages from homepage links + common paths
            candidate_urls: list[str] = []
            seen_candidates: set[str] = set(visited_set)
            discovered_on_home: set[str] = set()

            for link in home_links:
                canon_link = canonicalize_url(link)
                if canon_link:
                    discovered_on_home.add(canon_link)

            raw_candidates = list(home_links) + build_common_subpage_urls(
                root_url, self.settings.common_subpaths
            )
            for candidate in raw_candidates:
                canon = canonicalize_url(candidate)
                if not canon or canon in seen_candidates:
                    continue
                if not is_approved_domain_url(
                    canon,
                    root_domain=domain,
                    approved_subdomain_prefixes=self.settings.approved_subdomain_prefixes,
                ):
                    continue
                seen_candidates.add(canon)
                if not is_allowed_by_robots(robots_parser, canon):
                    summary.skipped_urls[canon] = "robots_disallowed"
                    continue
                candidate_urls.append(canon)

            summary.discovered_urls = [root_url] + candidate_urls
            queue: list[tuple[str, int, str]] = [
                (url, 1, root_url) for url in candidate_urls
            ]
            collected_text_parts = [home_page.raw_html[:12000]]

            # 3. Iteratively prioritize, visit, and discover additional relevant links.
            while queue and len(summary.visited_pages) < self.settings.max_pages_per_domain:
                elapsed = time.perf_counter() - start
                if elapsed >= self.settings.max_crawl_time_seconds:
                    for url, depth, parent in queue:
                        summary.navigation_decisions.append(
                            NavigationDecision(
                                url=url,
                                action="skipped_time",
                                reason=f"crawl time limit reached ({self.settings.max_crawl_time_seconds}s)",
                                depth=depth,
                                discovered_from=parent,
                            )
                        )
                    break

                available: list[tuple[str, int, str]] = []
                for url, depth, parent in queue:
                    if url in visited_set:
                        summary.navigation_decisions.append(
                            NavigationDecision(
                                url=url,
                                action="skipped_duplicate",
                                reason="URL already visited",
                                depth=depth,
                                discovered_from=parent,
                            )
                        )
                        continue
                    if depth > self.settings.max_crawl_depth:
                        summary.navigation_decisions.append(
                            NavigationDecision(
                                url=url,
                                action="skipped_depth",
                                reason=f"depth {depth} exceeds configured maximum",
                                depth=depth,
                                discovered_from=parent,
                            )
                        )
                        continue
                    if url_priority_score(url) < 20:
                        summary.navigation_decisions.append(
                            NavigationDecision(
                                url=url,
                                action="skipped_irrelevant",
                                reason="URL has low relevance or a noisy path",
                                depth=depth,
                                priority_score=url_priority_score(url),
                                discovered_from=parent,
                            )
                        )
                        continue
                    if not is_allowed_by_robots(robots_parser, url):
                        summary.skipped_urls[url] = "robots_disallowed"
                        summary.navigation_decisions.append(
                            NavigationDecision(
                                url=url,
                                action="skipped_robots",
                                reason="robots.txt disallows URL",
                                depth=depth,
                                discovered_from=parent,
                            )
                        )
                        continue
                    available.append((url, depth, parent))

                queue = []
                if not available:
                    break

                remaining_budget = self.settings.max_pages_per_domain - len(summary.visited_pages)
                collected_text = "\n".join(collected_text_parts)[-12000:]
                candidate_urls_for_selection = [u for u, _, _ in available]
                if self.link_selector is not None:
                    try:
                        selected_urls = await self.link_selector(
                            domain,
                            candidate_urls_for_selection,
                            remaining_budget,
                            collected_text,
                        )
                    except Exception as exc:
                        logger.warning(
                            "[%s] Agentic link selector failed (%s), falling back to dynamic heuristic",
                            domain,
                            exc,
                        )
                        selected_urls = dynamic_select_links(
                            domain,
                            candidate_urls_for_selection,
                            remaining_budget,
                            collected_text,
                            discovered_on_home,
                        )
                else:
                    selected_urls = dynamic_select_links(
                        domain,
                        candidate_urls_for_selection,
                        remaining_budget,
                        collected_text,
                        discovered_on_home,
                    )

                by_url = {u: (depth, parent) for u, depth, parent in available}
                selected_set = set(selected_urls)
                for url, depth, parent in available:
                    if url not in selected_set:
                        summary.navigation_decisions.append(
                            NavigationDecision(
                                url=url,
                                action="skipped_irrelevant",
                                reason="lower priority than selected navigation candidates",
                                depth=depth,
                                priority_score=url_priority_score(url),
                                discovered_from=parent,
                            )
                        )

                for sub_url in selected_urls:
                    if len(summary.visited_pages) >= self.settings.max_pages_per_domain:
                        summary.navigation_decisions.append(
                            NavigationDecision(
                                url=sub_url,
                                action="skipped_page_limit",
                                reason="configured page limit reached",
                                depth=by_url[sub_url][0],
                                priority_score=url_priority_score(sub_url),
                                discovered_from=by_url[sub_url][1],
                            )
                        )
                        break
                    depth, parent = by_url[sub_url]
                    summary.navigation_decisions.append(
                        NavigationDecision(
                            url=sub_url,
                            action="selected",
                            reason="highest-value URL based on priority and collected content",
                            depth=depth,
                            priority_score=url_priority_score(sub_url),
                            discovered_from=parent,
                        )
                    )
                    delay = self.settings.crawl_delay_seconds + random.uniform(0.1, 0.45)
                    await asyncio.sleep(delay)

                    logger.info("[%s] Visiting subpage: %s", domain, sub_url)
                    page_res, sub_links = await self.browser.fetch_page(
                        context, sub_url, discovered_from=parent, max_retries=1
                    )
                    visited_set.add(sub_url)
                    if page_res.final_url:
                        canon_final = canonicalize_url(page_res.final_url)
                        if canon_final and canon_final != sub_url and canon_final in visited_set:
                            summary.skipped_urls[sub_url] = f"duplicate_redirect_to:{canon_final}"
                            continue
                        if canon_final:
                            visited_set.add(canon_final)

                    summary.visited_pages.append(page_res)
                    if page_res.raw_html:
                        collected_text_parts.append(page_res.raw_html[:12000])

                    for link in sub_links:
                        canon = canonicalize_url(link)
                        if not canon or canon in visited_set:
                            continue
                        if not is_approved_domain_url(
                            canon,
                            root_domain=domain,
                            approved_subdomain_prefixes=self.settings.approved_subdomain_prefixes,
                        ):
                            continue
                        if canon not in summary.discovered_urls:
                            summary.discovered_urls.append(canon)
                        queue.append((canon, depth + 1, sub_url))

                    if page_res.status_label != "ok":
                        if page_res.status_label != "404_not_found":
                            summary.access_errors.append(
                                f"could not access {sub_url}: {page_res.status_label} ({page_res.error_detail})"
                            )
                        if page_res.status_label == "bot_blocked":
                            logger.warning(
                                "[%s] Bot protection hit at %s; stopping crawl for domain",
                                domain,
                                sub_url,
                            )
                            break
        finally:
            await context.close()

        summary.scraping_time_seconds = round(time.perf_counter() - start, 3)
        return summary
