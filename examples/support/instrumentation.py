"""Observability adapters kept outside the clean support services."""

from __future__ import annotations

from typing import Any

from langtyped.tracing import traced

from .models import Order
from .services import OrderRepository


class TracedOrderRepository(OrderRepository):
    """Proxy that adds an ``orders.lookup`` tool span at the wiring boundary.

    The underlying ``OrderRepository`` stays free of tracing concerns; tests or
    production can opt into this proxy (or inject a real CRM adapter) without
    changing the graph nodes.
    """

    def __init__(self, inner: OrderRepository) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    @traced(
        name="orders.lookup",
        kind="tool",
        input_selector=lambda self, text: {"text": text},
        output_selector=lambda order: order.model_dump(mode="json"),
        metadata={"tool": "orders.lookup", "provider": "order_book"},
    )
    def lookup(self, text: str) -> Order:
        return self._inner.lookup(text)


__all__ = ["TracedOrderRepository"]
