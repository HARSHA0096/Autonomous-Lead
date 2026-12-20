"""Centralized model pricing and cost calculation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    input_usd_per_million: float
    output_usd_per_million: float


MODEL_PRICING: dict[str, ModelPricing] = {
    "openai/gpt-oss-120b": ModelPricing(0.33, 0.71),
    "openai/gpt-oss-20b": ModelPricing(0.33, 0.71),
}


def get_model_pricing(model: str | None, fallback_input: float, fallback_output: float) -> ModelPricing:
    """Return centralized pricing, with configured values as the explicit fallback."""
    if model and model in MODEL_PRICING:
        return MODEL_PRICING[model]
    return ModelPricing(fallback_input, fallback_output)


def calculate_token_cost(
    input_tokens: int,
    output_tokens: int,
    pricing: ModelPricing,
) -> tuple[float, float, float]:
    input_cost = (input_tokens / 1_000_000.0) * pricing.input_usd_per_million
    output_cost = (output_tokens / 1_000_000.0) * pricing.output_usd_per_million
    return (
        round(input_cost, 8),
        round(output_cost, 8),
        round(input_cost + output_cost, 8),
    )
