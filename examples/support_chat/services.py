"""Deterministic support services and data loading for the web chat example."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .models import ApprovalDecision, Decision, Order, Policy, Reply

DATA_DIR = Path(__file__).parent / "data"
_ORDER_ID = re.compile(r"\bORD-\d+\b", re.IGNORECASE)


def format_cents(cents: int) -> str:
    return f"${cents / 100:.2f}"


class OrderRepository:
    def __init__(self, orders: dict[str, Order]) -> None:
        self._orders = orders

    @classmethod
    def from_file(cls, path: str | Path = DATA_DIR / "orders.json") -> OrderRepository:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({row["order_id"]: Order.model_validate(row) for row in rows})

    def lookup(self, text: str) -> Order:
        match = _ORDER_ID.search(text)
        requested = match.group(0).upper() if match else ""
        if requested and requested in self._orders:
            return self._orders[requested]
        return Order(order_id=requested or "unknown", status="not_found")


class PolicyBook:
    def __init__(self, policy: Policy) -> None:
        self._policy = policy

    @classmethod
    def from_file(cls, path: str | Path = DATA_DIR / "policy.json") -> PolicyBook:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(Policy.model_validate(data))

    def current(self) -> Policy:
        return self._policy


class ReplyWriter:
    """Deterministic reply composer; swap for a real model if desired."""

    def compose(
        self,
        order: Order,
        policy: Policy,
        decision: Decision,
        approval: ApprovalDecision | None,
    ) -> Reply:
        if order.status == "not_found":
            return Reply(
                text=(
                    "I couldn't find that order. Check the order number — try "
                    "ORD-1042, ORD-2087, ORD-3301, or ORD-4410."
                ),
                approved=False,
                order_id=order.order_id,
                amount_cents=0,
            )
        amount = format_cents(decision.amount_cents)
        if order.status != "delivered":
            return Reply(
                text=(
                    f"Order {order.order_id} is currently in transit. A refund can "
                    "be started once the order is delivered."
                ),
                approved=False,
                order_id=order.order_id,
                amount_cents=decision.amount_cents,
            )
        if not decision.eligible:
            return Reply(
                text=(
                    f"Order {order.order_id} was delivered "
                    f"{order.days_since_delivery} days ago, which is outside our "
                    f"{policy.window_days}-day refund window ({decision.reason})."
                ),
                approved=False,
                order_id=order.order_id,
                amount_cents=decision.amount_cents,
            )
        if decision.requires_approval:
            if approval is not None and approval.approved:
                note = f" Manager note: {approval.note}." if approval.note else ""
                return Reply(
                    text=(
                        f"Refund of {amount} for order {order.order_id} was "
                        f"approved by a manager.{note}\nPolicy: {policy.excerpt}"
                    ),
                    approved=True,
                    order_id=order.order_id,
                    amount_cents=decision.amount_cents,
                )
            note = (
                f" Manager note: {approval.note}."
                if approval is not None and approval.note
                else ""
            )
            return Reply(
                text=(
                    f"Manager declined the refund of {amount} for order "
                    f"{order.order_id}.{note}"
                ),
                approved=False,
                order_id=order.order_id,
                amount_cents=decision.amount_cents,
            )
        return Reply(
            text=(
                f"Refund of {amount} for order {order.order_id} is approved "
                f"automatically ({decision.reason}).\nPolicy: {policy.excerpt}"
            ),
            approved=True,
            order_id=order.order_id,
            amount_cents=decision.amount_cents,
        )
