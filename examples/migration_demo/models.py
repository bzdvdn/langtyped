"""Domain models shared by the before/after support-agent graphs."""

from __future__ import annotations

from pydantic import BaseModel


class Question(BaseModel):
    text: str


class Order(BaseModel):
    order_id: str
    amount_cents: int
    days_since_delivery: int
    status: str


class PolicyEvidence(BaseModel):
    source: str
    window_days: int
    auto_limit_cents: int


class Decision(BaseModel):
    order_id: str
    refund_cents: int
    approved: bool
    reason: str
    citations: list[str]


class Reply(BaseModel):
    text: str
