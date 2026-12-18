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
                    "errors": " | ".join(r.errors),
                }
            )
    return output_path
