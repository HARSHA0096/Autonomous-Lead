"""Async Playwright Chromium browser wrapper with resilience and block detection."""

from __future__ import annotations

import asyncio
from typing import Iterable
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from playwright.async_api import (
    Browser,
    BrowserContext,
    Playwright,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)

from models.schemas import CrawledPage, PageStatusLabel
from utils.helpers import canonicalize_url
from utils.logger import get_logger

logger = get_logger("browser")

_BOT_BLOCK_MARKERS = (
    "just a moment...",
    "checking your browser before accessing",
    "cf-browser-verification",
    "attention required! | cloudflare",
    "verify you are human",
    "please verify you are a human",
    "access to this page has been denied",
    "bot protection",
    "px-captcha",
    "datadome",
    "g-recaptcha",
    "h-captcha",
    "cf-turnstile",
)

_DNS_ERROR_MARKERS = (
    "err_name_not_resolved",
    "err_name_resolution_failed",
    "name_not_resolved",
    "getaddrinfo",
)

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def classify_error_message(exc: Exception) -> tuple[PageStatusLabel, str]:
    """Map Playwright/network exceptions to structured status labels."""
    msg = str(exc)
    lower = msg.lower()
    if isinstance(exc, (PlaywrightTimeoutError, asyncio.TimeoutError, TimeoutError)) or "timeout" in lower:
        return "timeout", f"Timed out loading page: {msg}"
    if any(marker in lower for marker in _DNS_ERROR_MARKERS):
        return "dns_error", f"DNS resolution failed: {msg}"
    return "network_error", f"Network/browser error: {msg}"


def detect_bot_protection(status_code: int | None, title: str, html: str, visible_text: str) -> bool:
    """Detect Cloudflare/WAF/CAPTCHA challenge pages without attempting any bypass."""
    combined = f"{title}\n{html[:8000]}".lower()
    has_marker = any(marker in combined for marker in _BOT_BLOCK_MARKERS)
    if not has_marker:
        return False
    # If the page has substantial normal content (> 2500 chars) and HTTP 200,
    # avoid false positives from e.g. a passive script mention in footer.
    if status_code == 200 and len(visible_text) > 2500 and "just a moment" not in title.lower():
        return False
    return True


def classify_http_status(status_code: int | None) -> PageStatusLabel:
    """Classify HTTP status codes into standard labels."""
    if status_code is None:
        return "network_error"
    if status_code == 403:
        return "403_forbidden"
    if status_code == 404:
        return "404_not_found"
    if 500 <= status_code < 600:
        return "5xx_server_error"
    if status_code >= 400:
        return "http_error"
    return "ok"


def extract_links_and_title(html: str, base_url: str) -> tuple[str, list[str], str]:
    """Parse title, internal/external canonical links, and rough visible text."""
    soup = BeautifulSoup(html or "", "lxml")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    links: list[str] = []
    seen: set[str] = set()
    for tag in soup.find_all("a", href=True):
        href = tag.get("href")
        canon = canonicalize_url(str(href), base_url=base_url)
        if canon and canon not in seen:
            seen.add(canon)
            links.append(canon)

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    visible_text = " ".join(soup.get_text(" ", strip=True).split())
    return title, links, visible_text


class BrowserClient:
    """Manages an async Playwright Chromium browser instance."""

    def __init__(self, timeout_ms: int = 30000, headless: bool = True) -> None:
        self.timeout_ms = timeout_ms
        self.headless = headless
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None

    async def __aenter__(self) -> "BrowserClient":
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.headless,
            args=["--disable-dev-shm-usage", "--no-sandbox"],
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._browser:
            await self._browser.close()
            self._browser = None
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None

    async def new_context(self) -> BrowserContext:
        if not self._browser:
            raise RuntimeError("BrowserClient must be used inside an async context manager")
        return await self._browser.new_context(
            user_agent=_USER_AGENT,
            viewport={"width": 1366, "height": 900},
            ignore_https_errors=False,
        )

    async def fetch_page(
        self,
        context: BrowserContext,
        url: str,
        discovered_from: str | None = None,
        max_retries: int = 2,
    ) -> tuple[CrawledPage, list[str]]:
        """Load a single URL with Playwright, scroll for lazy content, and classify errors."""
        last_page: CrawledPage | None = None

        for attempt in range(max_retries + 1):
            page = await context.new_page()
            try:
                response = await page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
                # Best-effort networkidle wait (many modern SaaS pages hold analytics sockets open)
                try:
                    await page.wait_for_load_state("networkidle", timeout=min(self.timeout_ms, 8000))
                except PlaywrightTimeoutError:
                    logger.debug("networkidle timeout (continuing with DOM content) for %s", url)

                await self._scroll_page(page)
                html = await page.content()
                final_url = page.url or url
                status_code = response.status if response else None

                title, discovered_links, visible_text = extract_links_and_title(html, final_url)

                if detect_bot_protection(status_code, title, html, visible_text):
                    return (
                        CrawledPage(
                            url=url,
                            final_url=final_url,
                            status_code=status_code,
                            status_label="bot_blocked",
                            title=title,
                            raw_html="",
                            error_detail=f"Bot protection / challenge detected (HTTP {status_code})",
                            discovered_from=discovered_from,
                        ),
                        [],
                    )

                label = classify_http_status(status_code)
                if label != "ok":
                    # Do not retry deterministic 403/404
                    if label in {"403_forbidden", "404_not_found"} or attempt == max_retries:
                        return (
                            CrawledPage(
                                url=url,
                                final_url=final_url,
                                status_code=status_code,
                                status_label=label,
                                title=title,
                                raw_html="",
                                error_detail=f"HTTP {status_code} ({label})",
                                discovered_from=discovered_from,
                            ),
                            [],
                        )
                    await asyncio.sleep(1.0 * (2**attempt))
                    continue

                if len(visible_text) < 40:
                    return (
                        CrawledPage(
                            url=url,
                            final_url=final_url,
                            status_code=status_code,
                            status_label="empty_content",
                            title=title,
                            raw_html=html,
                            error_detail="Page returned empty or near-empty visible content",
                            discovered_from=discovered_from,
                        ),
                        discovered_links,
                    )

                return (
                    CrawledPage(
                        url=url,
                        final_url=final_url,
                        status_code=status_code,
                        status_label="ok",
                        title=title,
                        raw_html=html,
                        discovered_from=discovered_from,
                    ),
                    discovered_links,
                )

            except Exception as exc:
                label, detail = classify_error_message(exc)
                last_page = CrawledPage(
                    url=url,
                    final_url=url,
                    status_code=None,
                    status_label=label,
                    title="",
                    raw_html="",
                    error_detail=detail,
                    discovered_from=discovered_from,
                )
                # DNS errors won't resolve with retries; timeout/network errors get exponential backoff
                if label == "dns_error" or attempt == max_retries:
                    return last_page, []
                backoff = 1.0 * (2**attempt)
                logger.warning("Retrying %s after %s (sleep %.1fs)", url, label, backoff)
                await asyncio.sleep(backoff)
            finally:
                await page.close()

        assert last_page is not None
        return last_page, []

    @staticmethod
    async def _scroll_page(page, steps: int = 3) -> None:
        """Scroll down in increments to trigger lazy-loaded sections."""
        try:
            for idx in range(1, steps + 1):
                ratio = idx / steps
                await page.evaluate(f"window.scrollTo(0, document.body.scrollHeight * {ratio:.2f});")
                await asyncio.sleep(0.35)
            await page.evaluate("window.scrollTo(0, 0);")
        except Exception as exc:
            logger.debug("Scroll failed cleanly: %s", exc)
