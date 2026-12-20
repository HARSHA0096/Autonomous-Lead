"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value.strip())


@dataclass
class Settings:
    """Central runtime configuration for the Lead Enrichment Agent."""

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    cache_dir: Path = BASE_DIR / "data" / "cache"
    logs_dir: Path = BASE_DIR / "logs"
    default_input_path: Path = BASE_DIR / "data" / "input.json"
    default_output_json: Path = BASE_DIR / "data" / "output.json"
    default_output_csv: Path = BASE_DIR / "data" / "output.csv"
    default_output_evidence_csv: Path = BASE_DIR / "data" / "evidence.csv"

    # LLM
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").strip().lower())
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip())
    groq_debug_model: str = field(default_factory=lambda: os.getenv("GROQ_DEBUG_MODEL", "openai/gpt-oss-20b").strip())
    groq_base_url: str = field(default_factory=lambda: os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip().rstrip("/"))

    # Optional Tavily Search
    tavily_api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", "").strip())
    tavily_cost_per_request: float = field(
        default_factory=lambda: _parse_float(os.getenv("TAVILY_COST_PER_REQUEST"), 0.0)
    )
    tavily_cost_known: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("TAVILY_COST_KNOWN"), False)
    )

    # Crawling / Browser
    max_pages_per_domain: int = field(default_factory=lambda: _parse_int(os.getenv("MAX_PAGES_PER_DOMAIN"), 10))
    max_crawl_depth: int = field(default_factory=lambda: _parse_int(os.getenv("MAX_CRAWL_DEPTH"), 2))
    max_crawl_time_seconds: float = field(
        default_factory=lambda: _parse_float(os.getenv("MAX_CRAWL_TIME_SECONDS"), 180.0)
    )
    browser_timeout_ms: int = field(default_factory=lambda: _parse_int(os.getenv("BROWSER_TIMEOUT"), 30000))
    max_concurrent_domains: int = field(default_factory=lambda: _parse_int(os.getenv("MAX_CONCURRENT_DOMAINS"), 2))
    crawl_delay_seconds: float = field(default_factory=lambda: _parse_float(os.getenv("CRAWL_DELAY_SECONDS"), 0.75))
    respect_robots_txt: bool = field(default_factory=lambda: _parse_bool(os.getenv("RESPECT_ROBOTS_TXT"), True))
    approved_subdomain_prefixes: tuple[str, ...] = (
        "www",
        "about",
        "company",
        "team",
        "careers",
        "jobs",
        "docs",
        "help",
        "support",
        "blog",
        "pricing",
        "customers",
        "solutions",
        "products",
        "enterprise",
        "contact",
    )
    common_subpaths: tuple[str, ...] = (
        "/about",
        "/about-us",
        "/company",
        "/team",
        "/leadership",
        "/founders",
        "/contact",
        "/pricing",
        "/careers",
        "/customers",
        "/products",
        "/solutions",
    )

    # Preprocessing & Token Budget
    max_content_tokens: int = field(default_factory=lambda: _parse_int(os.getenv("MAX_CONTENT_TOKENS"), 12000))
    safe_llm_request_tokens: int = field(
        default_factory=lambda: _parse_int(os.getenv("SAFE_LLM_REQUEST_TOKENS"), 6500)
    )

    # Cost Estimation (USD per 1M tokens)
    groq_input_cost_per_1m: float = field(default_factory=lambda: _parse_float(os.getenv("GROQ_INPUT_COST_PER_1M"), 0.33))
    groq_output_cost_per_1m: float = field(default_factory=lambda: _parse_float(os.getenv("GROQ_OUTPUT_COST_PER_1M"), 0.71))
    groq_free_tier: bool = field(default_factory=lambda: _parse_bool(os.getenv("GROQ_FREE_TIER"), True))

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper())

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Return a fresh Settings instance with directories ensured."""
    settings = Settings()
    settings.ensure_directories()
    return settings
