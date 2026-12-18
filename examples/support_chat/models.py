"""Typed artifacts for the Northstar support chat example."""

from __future__ import annotations

from pydantic import BaseModel


class Question(BaseModel):
    text: str


class Order(BaseModel):
    order_id: str
    customer: str = ""
    amount_cents: int = 0
    status: str = "not_found"
    days_since_delivery: int | None = None


class Policy(BaseModel):
    window_days: int
    approval_threshold_cents: int
    excerpt: str


class Decision(BaseModel):
    eligible: bool
    approved: bool
    requires_approval: bool
    amount_cents: int
    reason: str


class ApprovalRequest(BaseModel):
    order_id: str
    customer: str
    amount_cents: int
    reason: str
    policy_excerpt: str


class ApprovalDecision(BaseModel):
    approved: bool
    note: str = ""


class Reply(BaseModel):
    text: str
    approved: bool
    order_id: str
    amount_cents: int


class StageEvent(BaseModel):
    stage: str
    label: str
