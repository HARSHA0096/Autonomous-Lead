"""Export enriched results to JSON and flat CSV formats."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from app.cost_tracker import RunCostSummary
from models.schemas import LeadEnrichmentResult


def export_json(
    results: list[LeadEnrichmentResult],
    summary: RunCostSummary,
    output_path: Path,
) -> Path:
    """Write full structured enrichment output + run summary to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_summary": {
            "total_domains": summary.total_domains,
            "success": summary.success_count,
            "partial": summary.partial_count,
            "failed": summary.failed_count,
            "total_llm_requests": summary.total_llm_requests,
            "total_input_tokens": summary.total_input_tokens,
            "total_output_tokens": summary.total_output_tokens,
            "total_tokens": summary.total_tokens,
            "total_scraping_time_seconds": summary.total_scraping_time_seconds,
            "total_run_time_seconds": summary.total_run_time_seconds,
            "estimated_cost_usd": summary.estimated_cost_usd,
            "would_be_cost_usd": summary.would_be_cost_usd,
            "free_tier": summary.free_tier,
            "total_estimated_input_cost_usd": summary.total_estimated_input_cost_usd,
            "total_estimated_output_cost_usd": summary.total_estimated_output_cost_usd,
            "total_estimated_paid_cost_usd": summary.total_estimated_paid_cost_usd,
            "total_actual_billed_cost_usd": summary.total_actual_billed_cost_usd,
            "actual_billed_cost_known": summary.actual_billed_cost_known,
            "total_retry_count": summary.total_retry_count,
            "total_failed_requests": summary.total_failed_requests,
            "total_search_api_requests": summary.total_search_api_requests,
            "total_search_api_failures": summary.total_search_api_failures,
            "total_processing_time_seconds": summary.total_processing_time_seconds,
            "total_request_tokens_before_reduction": summary.total_request_tokens_before_reduction,
            "total_request_tokens_after_reduction": summary.total_request_tokens_after_reduction,
            "total_content_reduction_count": summary.total_content_reduction_count,
            "total_token_limit_retries": summary.total_token_limit_retries,
        },
        "results": [r.model_dump(mode="json") for r in results],
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def export_csv(results: list[LeadEnrichmentResult], output_path: Path) -> Path:
    """Write flattened lead enrichment summary rows to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "domain",
        "company_name",
        "scraping_status",
        "confidence_score",
        "company_overview",
        "products_services",
        "primary_icp",
        "customer_segments",
        "personas",
        "emails",
        "classified_emails",
        "sales_email",
        "support_email",
        "contact_page",
        "contact_pages",
        "leadership",
        "sources_count",
        "sources",
        "llm_requests",
        "total_tokens",
        "estimated_cost_usd",
        "would_be_cost_usd",
        "estimated_input_cost_usd",
        "estimated_output_cost_usd",
        "estimated_paid_cost_usd",
        "actual_billed_cost_usd",
        "retry_count",
        "failed_requests",
        "usage_missing",
        "search_api_requests",
        "search_api_failures",
        "processing_time_seconds",
        "evidence_records",
        "external_leadership",
        "errors",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            leaders_fmt = " | ".join(
                f"{m.name} ({m.title or 'N/A'}) [{m.linkedin_url or 'no-linkedin'}] (src: {m.source_url or 'N/A'})"
                for m in r.leadership
            )
            classified_fmt = "; ".join(
                f"{ce.email} [{ce.category}]" for ce in r.contact_points.classified_emails
            )
            writer.writerow(
                {
                    "domain": r.domain,
                    "company_name": r.company_name or "",
                    "scraping_status": r.scraping_status,
                    "confidence_score": r.confidence_score,
                    "company_overview": r.company_overview or "",
                    "products_services": "; ".join(r.products_services),
                    "primary_icp": r.target_audience.primary_icp or "",
                    "customer_segments": "; ".join(r.target_audience.customer_segments),
                    "personas": "; ".join(r.target_audience.personas),
                    "emails": "; ".join(r.contact_points.emails),
                    "classified_emails": classified_fmt,
                    "sales_email": r.contact_points.sales_email or "",
                    "support_email": r.contact_points.support_email or "",
                    "contact_page": r.contact_points.contact_page or "",
                    "contact_pages": "; ".join(r.contact_points.contact_pages),
                    "leadership": leaders_fmt,
                    "sources_count": len(r.sources),
                    "sources": "; ".join(r.sources),
                    "llm_requests": r.metrics.llm_requests,
                    "total_tokens": r.metrics.total_tokens,
                    "estimated_cost_usd": r.metrics.estimated_cost_usd,
                    "would_be_cost_usd": r.metrics.would_be_cost_usd,
                    "estimated_input_cost_usd": r.metrics.estimated_input_cost_usd,
                    "estimated_output_cost_usd": r.metrics.estimated_output_cost_usd,
                    "estimated_paid_cost_usd": r.metrics.estimated_paid_cost_usd,
                    "actual_billed_cost_usd": r.metrics.actual_billed_cost_usd,
                    "retry_count": r.metrics.retry_count,
                    "failed_requests": r.metrics.failed_requests,
                    "usage_missing": r.metrics.usage_missing,
                    "search_api_requests": r.metrics.search_api_requests,
                    "search_api_failures": r.metrics.search_api_failures,
                    "processing_time_seconds": r.metrics.processing_time_seconds,
                    "evidence_records": len(r.evidence_records),
                    "external_leadership": " | ".join(
                        f"{m.name} ({m.title or 'N/A'}) [{m.linkedin_url or 'no-linkedin'}]"
                        for m in r.external_leadership
                    ),
                    "errors": " | ".join(r.errors),
                }
            )
    return output_path


def export_evidence_csv(
    results: list[LeadEnrichmentResult],
    output_path: Path,
) -> Path:
    """Write one row per evidence-backed fact for auditability."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "domain",
        "fact_type",
        "value",
        "source_url",
        "evidence_snippet",
        "evidence_type",
        "verification_status",
        "confidence_score",
        "discovery_method",
        "confidence_breakdown",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            for record in result.evidence_records:
                writer.writerow(
                    {
                        "domain": result.domain,
                        "fact_type": record.fact_type,
                        "value": record.value,
                        "source_url": record.source_url,
                        "evidence_snippet": record.evidence_snippet,
                        "evidence_type": record.evidence_type,
                        "verification_status": record.verification_status,
                        "confidence_score": record.confidence_score,
                        "discovery_method": record.discovery_method,
                        "confidence_breakdown": json.dumps(
                            record.confidence_breakdown.model_dump(mode="json"),
                            ensure_ascii=False,
                        ),
                    }
                )
    return output_path
