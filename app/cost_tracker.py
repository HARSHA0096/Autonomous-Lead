"""Token usage and estimated cost tracking per domain and across runs."""

from __future__ import annotations

from dataclasses import dataclass, field

from config import Settings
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


def calculate_domain_cost(
    settings: Settings,
    model_used: str | None,
    llm_requests: int,
    input_tokens: int,
    output_tokens: int,
    scraping_time_seconds: float,
    total_time_seconds: float,
) -> DomainCostMetrics:
    """Calculate estimated cost and free-tier 'would-be' cost from token usage."""
    total_tokens = input_tokens + output_tokens
    would_be = (
        (input_tokens / 1_000_000.0) * settings.groq_input_cost_per_1m
        + (output_tokens / 1_000_000.0) * settings.groq_output_cost_per_1m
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
        free_tier=settings.groq_free_tier,
        cost_note=note,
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
        summary.total_scraping_time_seconds = round(
            summary.total_scraping_time_seconds + res.metrics.scraping_time_seconds, 3
        )
        summary.estimated_cost_usd = round(summary.estimated_cost_usd + res.metrics.estimated_cost_usd, 6)
        summary.would_be_cost_usd = round(summary.would_be_cost_usd + res.metrics.would_be_cost_usd, 6)
    return summary
