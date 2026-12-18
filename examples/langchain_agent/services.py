"""Deterministic demo data and LangChain tools for the create_agent example."""

from __future__ import annotations

import json

from fast_assistant import typed_tool

ORDERS: dict[str, dict[str, object]] = {
    "ORD-1042": {
        "order_id": "ORD-1042",
        "customer": "Ada Lovelace",
        "status": "delivered",
        "days_since_delivery": 6,
        "refund_amount": "$89.00",
    },
    "ORD-2087": {
        "order_id": "ORD-2087",
        "customer": "Grace Hopper",
        "status": "delivered",
        "days_since_delivery": 3,
        "refund_amount": "$349.00",
    },
    "ORD-3301": {
        "order_id": "ORD-3301",
        "customer": "Alan Turing",
        "status": "delivered",
        "days_since_delivery": 45,
        "refund_amount": "$129.00",
    },
}

POLICY = (
    "Refunds are available within 30 days of delivery for delivered orders. "
    "Refunds above $200 require manager approval."
)


@typed_tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status, delivery age and refund amount by order id."""
    key = order_id.strip().upper()
    order = ORDERS.get(key, {"order_id": key, "error": "order not found"})
    return json.dumps(order, ensure_ascii=False)


@typed_tool
def refund_policy() -> str:
    """Return the current refund policy summary."""
    return POLICY


__all__ = ["ORDERS", "POLICY", "lookup_order", "refund_policy"]
