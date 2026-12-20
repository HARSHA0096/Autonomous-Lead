"""CLI entrypoint and async orchestration pipeline for the Autonomous Lead Enrichment Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from app.browser import BrowserClient
from app.confidence import compute_confidence_score
from app.cost_tracker import RunCostSummary, calculate_domain_cost, summarize_run
from app.crawler import DomainCrawler, heuristic_select_links
from app.evidence import build_external_evidence_records, validate_extracted_facts
from app.exporter import export_csv, export_evidence_csv, export_json
from app.llm_service import (
    BaseLLMProvider,
    LLMProviderError,
    extract_lead_with_llm_detailed,
    get_llm_provider,
    select_links_with_llm_detailed,
)
from app.preprocessor import (
    load_preprocessed_cache,
    preprocess_crawl_summary,
    save_preprocessed_cache,
)
from app.search_service import TavilySearchService
from app.validator import validate_and_sanitize_extraction
from config import Settings, get_settings
from models.schemas import (
    ContactPoints,
    LeadEnrichmentResult,
    LLMExtractionPayload,
    PreprocessedDomainData,
)
from utils.helpers import validate_and_dedupe_domains
from utils.logger import get_logger, setup_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Lead Enrichment Agent: crawl company websites and extract structured B2B JSON."
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        help="One or more company domains (e.g. --domains postman.com supabase.com vapi.ai)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Path to JSON file containing {'domains': [...]} or a list of domains (default: data/input.json)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Run scraping, HTML cleaning, and regex extraction only (0 LLM requests)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Ignore cached preprocessed data in data/cache/ and re-scrape websites",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Override MAX_PAGES_PER_DOMAIN",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override MAX_CONTENT_TOKENS",
    )
    parser.add_argument(
        "--agentic-nav",
        action="store_true",
        help="Use 1 cheap LLM call per domain to choose subpages to crawl (otherwise heuristic scorer)",
    )
    parser.add_argument(
        "--debug-model",
        action="store_true",
        help="Use GROQ_DEBUG_MODEL (e.g. 8B/20B fast model) instead of GROQ_MODEL",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Custom output JSON path (defaults to data/output.json when LLM runs)",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Custom output CSV path (defaults to data/output.csv when LLM runs)",
    )
    parser.add_argument(
        "--output-evidence-csv",
        type=Path,
        default=None,
        help="Custom evidence CSV path (defaults to data/evidence.csv when LLM runs)",
    )
    parser.add_argument(
        "--show-stage-details",
        action="store_true",
        help="Print Stage 1 (discovered/visited pages) and Stage 2 (tokens + regex candidates) details",
    )
    return parser.parse_args(argv)


def load_domains_from_args(args: argparse.Namespace, settings: Settings) -> list[str]:
    """Load raw domain strings from --domains, --input, or default data/input.json."""
    if args.domains:
        return list(args.domains)

    input_path = args.input or settings.default_input_path
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, dict) and isinstance(raw.get("domains"), list):
        return [str(x) for x in raw["domains"]]
    raise ValueError(f"Unsupported input JSON format in {input_path}; expected list or {{'domains': [...]}}")


def _determine_scraping_status(
    preprocessed: PreprocessedDomainData,
    llm_failed: bool = False,
    llm_skipped: bool = False,
) -> str:
    ok_pages = [url for url, st in preprocessed.page_statuses.items() if st == "ok"]
    if not ok_pages:
        return "failed"
    if preprocessed.access_errors or llm_failed or llm_skipped:
        return "partial"
    return "success"


def _collect_missing_field_notes(payload: LLMExtractionPayload, has_usable_pages: bool) -> list[str]:
    """Distinguish 'not found on site' from 'could not access' errors."""
    if not has_usable_pages:
        return []
    notes: list[str] = []
    if not payload.company_overview:
        notes.append("not found on site: company_overview")
    if not payload.products_services:
        notes.append("not found on site: products_services")
    if not payload.target_audience.primary_icp:
        notes.append("not found on site: target_audience.primary_icp")
    if not payload.contact_points.emails and not payload.contact_points.contact_page:
        notes.append("not found on site: contact_points")
    if not payload.leadership:
        notes.append("not found on site: leadership")
    return notes


async def process_single_domain(
    domain: str,
    settings: Settings,
    browser_client: BrowserClient | None,
    provider: BaseLLMProvider | None,
    search_service: TavilySearchService,
    model_name: str,
    no_llm: bool,
    refresh_cache: bool,
    agentic_nav: bool,
    show_stage_details: bool,
) -> LeadEnrichmentResult:
    """End-to-end enrichment pipeline for one normalized domain with full error isolation."""
    domain_start = time.perf_counter()
    logger = get_logger("pipeline")

    nav_requests = 0
    nav_in_tokens = 0
    nav_out_tokens = 0
    nav_retry_count = 0
    nav_failed_requests = 0
    nav_usage_missing = False

    try:
        preprocessed: PreprocessedDomainData | None = None
        if not refresh_cache:
            preprocessed = load_preprocessed_cache(settings.cache_dir, domain)
            if preprocessed is not None:
                logger.info("[%s] Loaded Stage 2 cache (%d tokens, %d sources)", domain, preprocessed.total_tokens, len(preprocessed.sources))

        if preprocessed is None:
            if browser_client is None:
                raise RuntimeError("BrowserClient is required when cache miss occurs")

            async def _agentic_link_selector(
                dom: str,
                candidates: list[str],
                limit: int,
                collected_text: str,
            ) -> list[str]:
                nonlocal nav_requests, nav_in_tokens, nav_out_tokens
                nonlocal nav_retry_count, nav_failed_requests, nav_usage_missing
                if not agentic_nav or no_llm or provider is None:
                    return heuristic_select_links(dom, candidates, limit)
                try:
                    chosen, nav_metrics = await select_links_with_llm_detailed(
                        provider=provider,
                        model=settings.groq_debug_model,
                        domain=dom,
                        candidate_urls=candidates,
                        limit=limit,
                        collected_text=collected_text,
                    )
                except LLMProviderError as exc:
                    nav_requests += exc.requests_made
                    nav_failed_requests += exc.failed_requests
                    nav_retry_count += exc.retry_count
                    nav_usage_missing = True
                    raise
                nav_requests += nav_metrics.requests_made
                nav_in_tokens += nav_metrics.input_tokens
                nav_out_tokens += nav_metrics.output_tokens
                nav_retry_count += nav_metrics.retry_count
                nav_failed_requests += nav_metrics.failed_requests
                nav_usage_missing = nav_usage_missing or nav_metrics.usage_missing
                return chosen

            crawler = DomainCrawler(
                settings=settings,
                browser_client=browser_client,
                link_selector=_agentic_link_selector if agentic_nav else None,
            )
            crawl_summary = await crawler.crawl_domain(domain)

            if show_stage_details:
                _print_stage1_report(crawl_summary)

            preprocessed = preprocess_crawl_summary(
                crawl_summary, max_content_tokens=settings.max_content_tokens
            )
            save_preprocessed_cache(settings.cache_dir, preprocessed)

        if show_stage_details:
            _print_stage2_report(preprocessed)

        has_usable_pages = bool(preprocessed.sources and preprocessed.combined_text)
        errors: list[str] = list(preprocessed.access_errors)

        if preprocessed.truncation.was_truncated and preprocessed.truncation.reason:
            errors.append(f"truncation: {preprocessed.truncation.reason}")

        # Handle --no-llm mode or missing usable content
        if no_llm:
            payload = LLMExtractionPayload(
                domain=domain,
                contact_points=ContactPoints(emails=preprocessed.candidates.emails),
            )
            scraping_status = _determine_scraping_status(preprocessed, llm_skipped=True)
            errors.append("LLM extraction skipped (--no-llm mode)")
            conf = compute_confidence_score(
                company_overview=payload.company_overview,
                products_services=payload.products_services,
                target_audience=payload.target_audience,
                contact_points=payload.contact_points,
                leadership=payload.leadership,
                sources=preprocessed.sources,
                scraping_status=scraping_status,
                page_statuses=preprocessed.page_statuses,
            )
            total_time = time.perf_counter() - domain_start
            metrics = calculate_domain_cost(
                settings=settings,
                model_used=None,
                llm_requests=0,
                input_tokens=0,
                output_tokens=0,
                scraping_time_seconds=preprocessed.scraping_time_seconds,
                total_time_seconds=total_time,
            )
            return LeadEnrichmentResult(
                domain=domain,
                contact_points=payload.contact_points,
                confidence_score=conf.total_score,
                sources=preprocessed.sources,
                scraping_status=scraping_status,
                errors=errors,
                confidence_breakdown=conf,
                truncation=preprocessed.truncation,
                regex_candidates=preprocessed.candidates,
                metrics=metrics,
            )

        if not has_usable_pages:
            total_time = time.perf_counter() - domain_start
            metrics = calculate_domain_cost(
                settings=settings,
                model_used=model_name,
                llm_requests=nav_requests,
                input_tokens=nav_in_tokens,
                output_tokens=nav_out_tokens,
                scraping_time_seconds=preprocessed.scraping_time_seconds,
                total_time_seconds=total_time,
            )
            return LeadEnrichmentResult(
                domain=domain,
                confidence_score=0.0,
                sources=[],
                scraping_status="failed",
                errors=errors or [f"could not access {domain}: no readable content extracted"],
                truncation=preprocessed.truncation,
                regex_candidates=preprocessed.candidates,
                metrics=metrics,
            )

        if provider is None:
            errors.append("could not run LLM extraction: GROQ_API_KEY is not configured")
            conf = compute_confidence_score(
                company_overview=None,
                products_services=[],
                target_audience=LLMExtractionPayload(domain=domain).target_audience,
                contact_points=ContactPoints(emails=preprocessed.candidates.emails),
                leadership=[],
                sources=preprocessed.sources,
                scraping_status="partial",
                page_statuses=preprocessed.page_statuses,
            )
            total_time = time.perf_counter() - domain_start
            metrics = calculate_domain_cost(
                settings=settings,
                model_used=model_name,
                llm_requests=nav_requests,
                input_tokens=nav_in_tokens,
                output_tokens=nav_out_tokens,
                scraping_time_seconds=preprocessed.scraping_time_seconds,
                total_time_seconds=total_time,
            )
            return LeadEnrichmentResult(
                domain=domain,
                contact_points=ContactPoints(emails=preprocessed.candidates.emails),
                confidence_score=conf.total_score,
                sources=preprocessed.sources,
                scraping_status="partial",
                errors=errors,
                confidence_breakdown=conf,
                truncation=preprocessed.truncation,
                regex_candidates=preprocessed.candidates,
                metrics=metrics,
            )

        # Stage 3: LLM Extraction
        llm_failed = False
        ext_reqs = 0
        ext_in = 0
        ext_out = 0
        ext_retry_count = 0
        ext_failed_requests = 0
        ext_usage_missing = False
        ext_request_before = 0
        ext_request_after = 0
        ext_reduction_count = 0
        ext_reduction_reason = None
        ext_token_limit_retries = 0
        extra_linkedin_urls: list[str] = []
        external_leadership = []
        external_evidence_records = []
        search_api_requests = 0
        search_api_failures = 0

        try:
            raw_payload, ext_metrics = await extract_lead_with_llm_detailed(
                provider=provider,
                model=model_name,
                data=preprocessed,
                safe_request_tokens=settings.safe_llm_request_tokens,
            )
            ext_reqs = ext_metrics.requests_made
            ext_in = ext_metrics.input_tokens
            ext_out = ext_metrics.output_tokens
            ext_retry_count = ext_metrics.retry_count
            ext_failed_requests = ext_metrics.failed_requests
            ext_usage_missing = ext_metrics.usage_missing
            ext_request_before = ext_metrics.request_tokens_before_reduction
            ext_request_after = ext_metrics.request_tokens_after_reduction
            ext_reduction_count = ext_metrics.content_reduction_count
            ext_reduction_reason = ext_metrics.reduction_reason
            ext_token_limit_retries = ext_metrics.token_limit_retries
        except LLMProviderError as exc:
            llm_failed = True
            logger.error("[%s] LLM extraction failed: %s", domain, exc)
            errors.append(f"llm_error: {exc}")
            ext_reqs = exc.requests_made
            ext_retry_count = exc.retry_count
            ext_failed_requests = exc.failed_requests
            ext_usage_missing = True
            raw_payload = LLMExtractionPayload(
                domain=domain,
                contact_points=ContactPoints(emails=preprocessed.candidates.emails),
            )

        # Deterministic verification against regex candidates & page evidence first
        sanitized, val_warnings = validate_and_sanitize_extraction(
            payload=raw_payload,
            candidates=preprocessed.candidates,
            extra_verified_linkedin_urls=extra_linkedin_urls,
            valid_source_urls=preprocessed.sources,
            preprocessed=preprocessed,
        )

        # Stage 5: External leadership discovery via Tavily.
        missing_leadership = len(sanitized.leadership) == 0
        missing_linkedin = all(m.linkedin_url is None for m in sanitized.leadership)
        if missing_leadership or missing_linkedin:
            logger.info("[%s] Triggering optional Tavily search for missing leadership/LinkedIn", domain)
            tavily_outcome = await search_service.find_leadership(
                company_name=sanitized.company_name,
                domain=domain,
            )
            search_api_requests = tavily_outcome.api_requests
            search_api_failures = tavily_outcome.failures
            if tavily_outcome.error:
                errors.append(f"tavily_search_error: {tavily_outcome.error}")
            external_leadership = tavily_outcome.members
            external_evidence_records = build_external_evidence_records(external_leadership)

        errors.extend(val_warnings)
        rejected_leadership_count = sum(
            1 for w in val_warnings if w.startswith("Excluded unverified leadership candidate")
        )

        scraping_status = _determine_scraping_status(preprocessed, llm_failed=llm_failed)
        if not llm_failed:
            errors.extend(_collect_missing_field_notes(sanitized, has_usable_pages=True))

        sanitized, evidence_records, evidence_warnings = validate_extracted_facts(
            sanitized, preprocessed
        )
        errors.extend(evidence_warnings)
        evidence_records.extend(external_evidence_records)

        conf = compute_confidence_score(
            company_overview=sanitized.company_overview,
            products_services=sanitized.products_services,
            target_audience=sanitized.target_audience,
            contact_points=sanitized.contact_points,
            leadership=sanitized.leadership,
            sources=preprocessed.sources,
            scraping_status=scraping_status,
            page_statuses=preprocessed.page_statuses,
            rejected_leadership_count=rejected_leadership_count,
            evidence_records=evidence_records,
        )

        total_time = time.perf_counter() - domain_start
        metrics = calculate_domain_cost(
            settings=settings,
            model_used=model_name,
            llm_requests=nav_requests + ext_reqs,
            input_tokens=nav_in_tokens + ext_in,
            output_tokens=nav_out_tokens + ext_out,
            scraping_time_seconds=preprocessed.scraping_time_seconds,
            total_time_seconds=total_time,
            search_api_requests=search_api_requests,
            search_api_failures=search_api_failures,
            retry_count=nav_retry_count + ext_retry_count,
            failed_requests=nav_failed_requests + ext_failed_requests,
            usage_missing=nav_usage_missing or ext_usage_missing,
            request_tokens_before_reduction=ext_request_before,
            request_tokens_after_reduction=ext_request_after,
            content_reduction_count=ext_reduction_count,
            reduction_reason=ext_reduction_reason,
            token_limit_retries=ext_token_limit_retries,
        )

        return LeadEnrichmentResult(
            company_name=sanitized.company_name,
            domain=domain,
            company_overview=sanitized.company_overview,
            products_services=sanitized.products_services,
            target_audience=sanitized.target_audience,
            contact_points=sanitized.contact_points,
            leadership=sanitized.leadership,
            external_leadership=external_leadership,
            confidence_score=conf.total_score,
            sources=preprocessed.sources,
            scraping_status=scraping_status,
            errors=errors,
            confidence_breakdown=conf,
            truncation=preprocessed.truncation,
            regex_candidates=preprocessed.candidates,
            metrics=metrics,
            evidence_records=evidence_records,
        )

    except Exception as exc:
        logger.exception("[%s] Unhandled domain pipeline failure: %s", domain, exc)
        total_time = time.perf_counter() - domain_start
        return LeadEnrichmentResult(
            domain=domain,
            confidence_score=0.0,
            sources=[],
            scraping_status="failed",
            errors=[f"unhandled_pipeline_error: {type(exc).__name__}: {exc}"],
            metrics=calculate_domain_cost(
                settings=settings,
                model_used=model_name if not no_llm else None,
                llm_requests=nav_requests,
                input_tokens=nav_in_tokens,
                output_tokens=nav_out_tokens,
                scraping_time_seconds=0.0,
                total_time_seconds=total_time,
            ),
        )


def _print_stage1_report(crawl_summary) -> None:
    print(f"\n--- STAGE 1 REPORT: {crawl_summary.domain} ---")
    print(f"Robots.txt: {crawl_summary.robots_status}")
    print(f"Discovered URLs ({len(crawl_summary.discovered_urls)}):")
    for u in crawl_summary.discovered_urls[:20]:
        print(f"  - {u}")
    if len(crawl_summary.discovered_urls) > 20:
        print(f"  ... (+{len(crawl_summary.discovered_urls) - 20} more)")
    print(f"Visited Pages ({len(crawl_summary.visited_pages)}):")
    for p in crawl_summary.visited_pages:
        print(f"  - [{p.status_label}] {p.url} (HTTP {p.status_code}) | title={p.title!r}")
    if crawl_summary.skipped_urls:
        print(f"Skipped URLs: {crawl_summary.skipped_urls}")


def _print_stage2_report(data: PreprocessedDomainData) -> None:
    print(f"\n--- STAGE 2 REPORT: {data.domain} ---")
    print(f"Cleaned pages retained: {len(data.pages)} | Total tokens: {data.total_tokens}")
    if data.truncation.was_truncated:
        print(f"Truncation recorded: {data.truncation.reason}")
    print(f"Regex Emails ({len(data.candidates.emails)}): {data.candidates.emails}")
    print(f"Regex LinkedIn /in/ ({len(data.candidates.linkedin_in_urls)}): {data.candidates.linkedin_in_urls}")
    print(f"Regex LinkedIn /company/ ({len(data.candidates.linkedin_company_urls)}): {data.candidates.linkedin_company_urls}")


def print_terminal_summary(results: list[LeadEnrichmentResult], summary: RunCostSummary) -> None:
    print("\n" + "=" * 72)
    print("LEAD ENRICHMENT RUN SUMMARY")
    print("=" * 72)
    for r in results:
        print(
            f"- {r.domain:<28} | status={r.scraping_status:<7} | "
            f"conf={r.confidence_score:.2f} | pages={len(r.sources):<2} | "
            f"tokens={r.metrics.total_tokens:<6} | reqs={r.metrics.llm_requests} | "
            f"emails={len(r.contact_points.emails)} | leaders={len(r.leadership)}"
        )
    print("-" * 72)
    print(
        f"Processed: {summary.total_domains} | "
        f"Success: {summary.success_count} | Partial: {summary.partial_count} | Failed: {summary.failed_count}"
    )
    print(
        f"Total Time: {summary.total_run_time_seconds:.2f}s "
        f"(Scraping: {summary.total_scraping_time_seconds:.2f}s)"
    )
    print(
        f"LLM Requests: {summary.total_llm_requests} | "
        f"Tokens: {summary.total_tokens} "
        f"(in={summary.total_input_tokens}, out={summary.total_output_tokens})"
    )
    if summary.free_tier:
        print(
            f"Estimated Cost: $0.00 (Free Tier; would-be paid cost: ${summary.would_be_cost_usd:.6f})"
        )
    else:
        print(f"Estimated Cost: ${summary.estimated_cost_usd:.6f}")
    print("=" * 72 + "\n")


async def run_pipeline(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.max_pages is not None:
        settings.max_pages_per_domain = args.max_pages
    if args.max_tokens is not None:
        settings.max_content_tokens = args.max_tokens

    setup_logging(settings.log_level, settings.logs_dir)
    logger = get_logger("main")

    raw_domains = load_domains_from_args(args, settings)
    valid_domains, invalid_domains = validate_and_dedupe_domains(raw_domains)

    model_name = settings.groq_debug_model if args.debug_model else settings.groq_model

    provider: BaseLLMProvider | None = None
    if not args.no_llm and settings.groq_api_key:
        provider = get_llm_provider(settings)
    elif not args.no_llm and not settings.groq_api_key:
        logger.warning("GROQ_API_KEY is not set; LLM extraction will fail cleanly per domain.")

    search_service = TavilySearchService(settings.tavily_api_key)

    run_start = time.perf_counter()
    results: list[LeadEnrichmentResult] = []

    for raw_val, reason in invalid_domains:
        logger.warning("Rejecting invalid domain %r: %s", raw_val, reason)
        results.append(
            LeadEnrichmentResult(
                domain=raw_val,
                confidence_score=0.0,
                sources=[],
                scraping_status="failed",
                errors=[f"invalid_domain: {reason} ({raw_val})"],
            )
        )

    # Check if we need Playwright (only launch browser if at least one domain needs crawling)
    needs_browser = any(
        args.refresh or load_preprocessed_cache(settings.cache_dir, d) is None
        for d in valid_domains
    )

    semaphore = asyncio.Semaphore(max(1, settings.max_concurrent_domains))

    async def _bounded_process(dom: str, browser_client: BrowserClient | None) -> LeadEnrichmentResult:
        async with semaphore:
            return await process_single_domain(
                domain=dom,
                settings=settings,
                browser_client=browser_client,
                provider=provider,
                search_service=search_service,
                model_name=model_name,
                no_llm=args.no_llm,
                refresh_cache=args.refresh,
                agentic_nav=args.agentic_nav,
                show_stage_details=args.show_stage_details,
            )

    if valid_domains:
        if needs_browser:
            async with BrowserClient(timeout_ms=settings.browser_timeout_ms, headless=True) as browser_client:
                domain_results = await asyncio.gather(
                    *[_bounded_process(dom, browser_client) for dom in valid_domains]
                )
        else:
            domain_results = await asyncio.gather(
                *[_bounded_process(dom, None) for dom in valid_domains]
            )
        results.extend(domain_results)

    wall_time = time.perf_counter() - run_start
    summary = summarize_run(results, wall_time_seconds=wall_time, free_tier=settings.groq_free_tier)

    # Export JSON and CSV:
    # In --no-llm mode, only export if caller explicitly specifies --output-json / --output-csv
    # so debug runs never overwrite production data/output.json and data/output.csv.
    json_path = args.output_json or (None if args.no_llm else settings.default_output_json)
    csv_path = args.output_csv or (None if args.no_llm else settings.default_output_csv)
    evidence_csv_path = getattr(args, "output_evidence_csv", None) or (
        None if args.no_llm else settings.default_output_evidence_csv
    )

    if json_path is not None:
        export_json(results, summary, json_path)
        logger.info("Exported JSON output to %s", json_path)
    if csv_path is not None:
        export_csv(results, csv_path)
        logger.info("Exported CSV output to %s", csv_path)
    if evidence_csv_path is not None:
        export_evidence_csv(results, evidence_csv_path)
        logger.info("Exported evidence CSV output to %s", evidence_csv_path)

    print_terminal_summary(results, summary)
    return 0


def main() -> None:
    args = parse_args()
    exit_code = asyncio.run(run_pipeline(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
