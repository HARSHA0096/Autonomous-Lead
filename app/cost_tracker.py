"""Token usage and estimated cost tracking per domain and across runs."""

from __future__ import annotations

from dataclasses import dataclass, field

from config import Settings
from app.model_pricing import calculate_token_cost, get_model_pricing
from models.schemas import DomainCostMetrics, LeadEnrichmentResult


@dataclass
class RunCostSummary:
    total_domains: int = 0
    success_count: int = 0
    partial_count: int = 0
    failed_count: int = 0
    total_llm_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_scraping_time_seconds: float = 0.0
    total_run_time_seconds: float = 0.0
    estimated_cost_usd: float = 0.0
    would_be_cost_usd: float = 0.0
    free_tier: bool = True
    total_retry_count: int = 0
    total_failed_requests: int = 0
    total_search_api_requests: int = 0
    total_search_api_failures: int = 0
    total_estimated_input_cost_usd: float = 0.0
    total_estimated_output_cost_usd: float = 0.0
    total_estimated_paid_cost_usd: float = 0.0
    total_actual_billed_cost_usd: float | None = 0.0
    actual_billed_cost_known: bool = True
    total_usage_missing_count: int = 0
    total_processing_time_seconds: float = 0.0
    total_request_tokens_before_reduction: int = 0
    total_request_tokens_after_reduction: int = 0
    total_content_reduction_count: int = 0
    total_token_limit_retries: int = 0


def calculate_domain_cost(
    settings: Settings,
    model_used: str | None,
    llm_requests: int,
    input_tokens: int,
    output_tokens: int,
    scraping_time_seconds: float,
    total_time_seconds: float,
    retry_count: int = 0,
    failed_requests: int = 0,
    usage_missing: bool = False,
    search_api_requests: int = 0,
    search_api_failures: int = 0,
    request_tokens_before_reduction: int = 0,
    request_tokens_after_reduction: int = 0,
    content_reduction_count: int = 0,
    reduction_reason: str | None = None,
    token_limit_retries: int = 0,
) -> DomainCostMetrics:
    """Calculate estimated cost and free-tier 'would-be' cost from token usage."""
    total_tokens = input_tokens + output_tokens
    pricing = get_model_pricing(
        model_used,
        settings.groq_input_cost_per_1m,
        settings.groq_output_cost_per_1m,
    )
    input_cost, output_cost, would_be = calculate_token_cost(
        input_tokens, output_tokens, pricing
    )
    would_be = round(would_be, 6)
    estimated = 0.0 if settings.groq_free_tier else would_be

    note = (
        f"Free tier ($0.00 billed; estimated would-be cost at "
        f"${settings.groq_input_cost_per_1m}/1M in, ${settings.groq_output_cost_per_1m}/1M out: "
        f"${would_be:.6f})"
        if settings.groq_free_tier
        else f"Estimated paid cost (${estimated:.6f})"
    )

    return DomainCostMetrics(
        model_used=model_used,
        llm_requests=llm_requests,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        scraping_time_seconds=round(scraping_time_seconds, 3),
        total_time_seconds=round(total_time_seconds, 3),
        estimated_cost_usd=estimated,
        would_be_cost_usd=would_be,
        estimated_input_cost_usd=input_cost,
        estimated_output_cost_usd=output_cost,
        estimated_paid_cost_usd=would_be,
        actual_billed_cost_usd=0.0 if settings.groq_free_tier else None,
        actual_billed_cost_known=settings.groq_free_tier,
        free_tier=settings.groq_free_tier,
        cost_note=note,
        retry_count=retry_count,
        failed_requests=failed_requests,
        usage_missing=usage_missing,
        search_api_requests=search_api_requests,
        search_api_failures=search_api_failures,
        estimated_search_cost_usd=(
            round(search_api_requests * settings.tavily_cost_per_request, 6)
            if settings.tavily_cost_known
            else None
        ),
        search_cost_known=settings.tavily_cost_known,
        processing_time_seconds=round(total_time_seconds, 3),
        request_tokens_before_reduction=request_tokens_before_reduction,
        request_tokens_after_reduction=request_tokens_after_reduction,
        content_reduction_count=content_reduction_count,
        reduction_reason=reduction_reason,
        token_limit_retries=token_limit_retries,
    )


def summarize_run(results: list[LeadEnrichmentResult], wall_time_seconds: float, free_tier: bool) -> RunCostSummary:
    """Aggregate per-domain metrics into a run-level summary."""
    summary = RunCostSummary(
        total_domains=len(results),
        total_run_time_seconds=round(wall_time_seconds, 3),
        free_tier=free_tier,
    )
    for res in results:
        if res.scraping_status == "success":
            summary.success_count += 1
        elif res.scraping_status == "partial":
            summary.partial_count += 1
        else:
            summary.failed_count += 1

        summary.total_llm_requests += res.metrics.llm_requests
        summary.total_input_tokens += res.metrics.input_tokens
        summary.total_output_tokens += res.metrics.output_tokens
        summary.total_tokens += res.metrics.total_tokens
        summary.total_retry_count += res.metrics.retry_count
        summary.total_failed_requests += res.metrics.failed_requests
        summary.total_search_api_requests += res.metrics.search_api_requests
        summary.total_search_api_failures += res.metrics.search_api_failures
        summary.total_usage_missing_count += int(res.metrics.usage_missing)
        summary.total_processing_time_seconds = round(
            summary.total_processing_time_seconds + res.metrics.processing_time_seconds, 3
        )
        summary.total_request_tokens_before_reduction += res.metrics.request_tokens_before_reduction
        summary.total_request_tokens_after_reduction += res.metrics.request_tokens_after_reduction
        summary.total_content_reduction_count += res.metrics.content_reduction_count
        summary.total_token_limit_retries += res.metrics.token_limit_retries
        summary.total_scraping_time_seconds = round(
            summary.total_scraping_time_seconds + res.metrics.scraping_time_seconds, 3
        )
        summary.estimated_cost_usd = round(summary.estimated_cost_usd + res.metrics.estimated_cost_usd, 6)
        summary.would_be_cost_usd = round(summary.would_be_cost_usd + res.metrics.would_be_cost_usd, 6)
        summary.total_estimated_input_cost_usd = round(
            summary.total_estimated_input_cost_usd + res.metrics.estimated_input_cost_usd, 6
        )
        summary.total_estimated_output_cost_usd = round(
            summary.total_estimated_output_cost_usd + res.metrics.estimated_output_cost_usd, 6
        )
        summary.total_estimated_paid_cost_usd = round(
            summary.total_estimated_paid_cost_usd + res.metrics.estimated_paid_cost_usd, 6
        )
        if res.metrics.actual_billed_cost_known:
            if summary.total_actual_billed_cost_usd is None:
                summary.total_actual_billed_cost_usd = 0.0
            summary.total_actual_billed_cost_usd = round(
                summary.total_actual_billed_cost_usd + (res.metrics.actual_billed_cost_usd or 0.0), 6
            )
        else:
            summary.actual_billed_cost_known = False
            summary.total_actual_billed_cost_usd = None
    return summary
