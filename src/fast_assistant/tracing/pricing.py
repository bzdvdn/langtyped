"""Model pricing and token-cost calculation for LLM trace spans."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelPrice:
    """USD price per one million tokens."""

    input_per_million: float
    output_per_million: float
    cache_read_per_million: float = 0.0
    cache_write_per_million: float = 0.0

    def cost(
        self,
        *,
        prompt_tokens: float = 0.0,
        completion_tokens: float = 0.0,
        cache_read_tokens: float = 0.0,
        cache_write_tokens: float = 0.0,
    ) -> float:
        total = (
            prompt_tokens * self.input_per_million
            + completion_tokens * self.output_per_million
            + cache_read_tokens * self.cache_read_per_million
            + cache_write_tokens * self.cache_write_per_million
        )
        return total / 1_000_000.0


@dataclass(frozen=True)
class Pricing:
    """Model price table with exact and longest-prefix name lookup."""

    prices: Mapping[str, ModelPrice] = field(default_factory=dict)
    fallback: ModelPrice | None = None

    def price_for(self, model: str) -> ModelPrice | None:
        if not model:
            return self.fallback
        if model in self.prices:
            return self.prices[model]
        lowered = model.lower()
        for name in sorted(self.prices, key=len, reverse=True):
            key = name.lower()
            if lowered == key or lowered.startswith(key):
                return self.prices[name]
        for name, price in self.prices.items():
            if name.lower() in lowered:
                return price
        return self.fallback

    def cost_usd(self, model: str, token_usage: Mapping[str, Any]) -> float | None:
        price = self.price_for(model)
        if price is None:
            return None
        prompt = _number(token_usage, "prompt_tokens", "input_tokens")
        completion = _number(token_usage, "completion_tokens", "output_tokens")
        cache_read = _number(
            token_usage,
            "cache_read_tokens",
            "cache_read_input_tokens",
            "cached_tokens",
        )
        cache_write = _number(
            token_usage,
            "cache_write_tokens",
            "cache_creation_input_tokens",
            "cache_write_input_tokens",
        )
        cost = price.cost(
            prompt_tokens=prompt,
            completion_tokens=completion,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        )
        return round(cost, 10)

    @classmethod
    def default(cls) -> Pricing:
        """Small built-in price table; override with your own :class:`Pricing`."""
        return cls(
            prices={
                "gpt-4o-mini": ModelPrice(0.15, 0.60),
                "gpt-4o": ModelPrice(2.50, 10.00),
                "gpt-4.1-mini": ModelPrice(0.40, 1.60),
                "gpt-4.1": ModelPrice(2.00, 8.00),
                "gpt-3.5-turbo": ModelPrice(0.50, 1.50),
                "claude-3-5-haiku": ModelPrice(0.80, 4.00),
                "claude-3-5-sonnet": ModelPrice(3.00, 15.00),
            }
        )


def _number(usage: Mapping[str, Any], *keys: str) -> float:
    for key in keys:
        value = usage.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return 0.0


def attach_cost(
    pricing: Pricing | None,
    *,
    kind: str,
    name: str,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Add ``cost_usd`` to LLM/embedding span metadata from token usage."""
    result = dict(metadata)
    if pricing is None or kind not in ("llm", "embedding"):
        return result
    usage = result.get("token_usage")
    if not isinstance(usage, Mapping):
        return result
    cost_usage: Mapping[str, Any] = usage
    if kind == "embedding":
        has_prompt = usage.get("prompt_tokens") is not None or (
            usage.get("input_tokens") is not None
        )
        total = usage.get("total_tokens")
        if not has_prompt and total is not None:
            cost_usage = {**usage, "prompt_tokens": total}
    model = str(result.get("model") or name)
    cost = pricing.cost_usd(model, cost_usage)
    if cost is not None:
        result["cost_usd"] = cost
    return result


__all__ = ["ModelPrice", "Pricing", "attach_cost"]
