"""Domain services: deterministic refund policy, stores, fake LLM, DI protocol."""

from __future__ import annotations

import re
from typing import Protocol

from .models import Decision, Order, PolicyEvidence, Question


class OrderStore:
    def __init__(self, orders: dict[str, Order]) -> None:
        self._orders = orders

    def get(self, question: Question) -> Order:
        match = re.search(r"ORD-\d+", question.text)
        if match is None:
            raise ValueError(f"no order id found in question: {question.text!r}")
        order_id = match.group(0)
        if order_id not in self._orders:
            raise KeyError(f"unknown order {order_id!r}")
        return self._orders[order_id]

    @classmethod
    def demo(cls) -> OrderStore:
        return cls(
            {
                "ORD-1": Order(
                    order_id="ORD-1",
                    amount_cents=12900,
                    days_since_delivery=5,
                    status="delivered",
                ),
                "ORD-2": Order(
                    order_id="ORD-2",
                    amount_cents=42000,
                    days_since_delivery=20,
                    status="delivered",
                ),
                "ORD-3": Order(
                    order_id="ORD-3",
                    amount_cents=42000,
                    days_since_delivery=3,
                    status="delivered",
                ),
                "ORD-4": Order(
                    order_id="ORD-4",
                    amount_cents=5000,
                    days_since_delivery=2,
                    status="processing",
                ),
            }
        )


class PolicyStore:
    def retrieve(self, question: Question) -> PolicyEvidence:
        # In a real app this would be a retriever / vector search / MCP tool.
        return PolicyEvidence(
            source="refund-policy.md",
            window_days=14,
            auto_limit_cents=20000,
        )


class LLM(Protocol):
    def phrase(self, decision: Decision) -> str: ...


class FakeLLM:
    """Deterministic offline stand-in for a chat model."""

    def phrase(self, decision: Decision) -> str:
        if decision.approved:
            return (
                f"Refund of ${decision.refund_cents / 100:.2f} approved for "
                f"{decision.order_id}: {decision.reason}."
            )
        return f"No refund issued for {decision.order_id}: {decision.reason}."


def decide_refund(order: Order, policy: PolicyEvidence) -> Decision:
    """The deterministic decision: Python owns the numbers, the model phrases it."""
    if order.status != "delivered":
        return Decision(
            order_id=order.order_id,
            refund_cents=0,
            approved=False,
            reason="order is not delivered yet",
            citations=[],
        )
    citations = [policy.source]
    if order.days_since_delivery > policy.window_days:
        return Decision(
            order_id=order.order_id,
            refund_cents=0,
            approved=False,
            reason=f"outside the {policy.window_days}-day refund window",
            citations=citations,
        )
    if order.amount_cents > policy.auto_limit_cents:
        return Decision(
            order_id=order.order_id,
            refund_cents=0,
            approved=False,
            reason=(
                f"exceeds the ${policy.auto_limit_cents // 100} auto-approval "
                "limit; manager approval required"
            ),
            citations=citations,
        )
    return Decision(
        order_id=order.order_id,
        refund_cents=order.amount_cents,
        approved=True,
        reason=f"within the {policy.window_days}-day refund window",
        citations=citations,
    )
