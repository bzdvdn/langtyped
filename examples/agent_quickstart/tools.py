"""Example tools for the create_agent quickstart."""

from __future__ import annotations

from langtyped import tool


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status by id."""
    return f"{order_id}: delivered"


@tool
def issue_refund(order_id: str) -> str:
    """Issue a refund (requires human approval via HITL middleware)."""
    return f"refunded:{order_id}"


__all__ = ["issue_refund", "lookup_order"]
