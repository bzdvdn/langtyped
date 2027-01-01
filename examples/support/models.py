"""Typed artifacts and receipts for the Northstar Support flagship example."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

OrderStatus = Literal["delivered", "in_transit", "not_found"]
ApprovalState = Literal[
    "not_required",
    "approved",
    "rejected",
    "stale",
    "expired",
    "missing",
]
PolishMode = Literal["deterministic", "llm", "fallback"]


class Question(BaseModel):
    text: str
    session_id: str = ""
    turn_id: str = ""


class Order(BaseModel):
    order_id: str
    customer: str = ""
    item: str = ""
    amount_cents: int = 0
    currency: str = "USD"
    status: OrderStatus = "not_found"
    days_since_delivery: int | None = None


class Policy(BaseModel):
    window_days: int
    approval_threshold_cents: int
    currency: str = "USD"
    excerpt: str = ""
    citations: list[str] = Field(default_factory=list)
    policy_version: str = ""
    approval_ttl_seconds: int = 900


class Decision(BaseModel):
    order_id: str
    customer: str = ""
    eligible: bool = False
    approved: bool = False
    requires_approval: bool = False
    amount_cents: int = 0
    currency: str = "USD"
    reason: str = ""
    window_days: int = 30
    approval_threshold_cents: int = 20000
    policy_version: str = ""
    citations: list[str] = Field(default_factory=list)
    refund_key: str = ""
    decision_hash: str = ""


class ApprovalRequest(BaseModel):
    title: str
    order_id: str
    customer: str = ""
    item: str = ""
    amount_cents: int
    currency: str = "USD"
    reason: str = ""
    policy_excerpt: str = ""
    policy_version: str = ""
    decision_hash: str = ""
    refund_key: str = ""
    citations: list[str] = Field(default_factory=list)
    ttl_seconds: int = 900
    expires_at: str = ""


class ApprovalDecision(BaseModel):
    approved: bool
    note: str = ""


class RefundIntent(BaseModel):
    """Business-keyed refund intent stored by the ledger/outbox dispatcher."""

    refund_key: str
    order_id: str
    amount_cents: int
    currency: str = "USD"
    decision_hash: str = ""
    policy_version: str = ""
    status: Literal["reserved"] = "reserved"


class Reply(BaseModel):
    text: str
    approved: bool = False
    order_id: str = ""
    amount_cents: int = 0
    currency: str = "USD"
    refund_key: str = ""
    decision_hash: str = ""
    policy_version: str = ""
    citations: list[str] = Field(default_factory=list)
    approval_state: ApprovalState = "not_required"
    approval_note: str = ""
    polish: PolishMode = "deterministic"


class SupportReceipt(BaseModel):
    """Audit receipt attached to a completed support turn."""

    schema_version: int = 1
    session_id: str
    trace_id: str = ""
    thread_id: str = ""
    order_id: str = ""
    approved: bool = False
    amount_cents: int = 0
    currency: str = "USD"
    refund_key: str = ""
    decision_hash: str = ""
    policy_version: str = ""
    approval_state: ApprovalState = "not_required"
    approval_note: str = ""
    citations: list[str] = Field(default_factory=list)
    polish: PolishMode = "deterministic"
    state_hash: str | None = None
    provenance_records: int = 0
    outbox_warning: str | None = None
    ledger: RefundIntent | None = None
    provider: str = "offline"
    model: str = "deterministic"
    prompt_version: str = "support-reply-v1"
    code_version: str = ""
    created_at: str = ""

    def summary(self) -> str:
        parts = [
            f"decision={self.approval_state}",
            f"approved={self.approved}",
            f"order={self.order_id or 'unknown'}",
            f"amount=${self.amount_cents / 100:.2f}",
            f"policy={self.policy_version or '?'}",
        ]
        if self.refund_key:
            parts.append(f"refund_key={self.refund_key}")
        if self.ledger is not None:
            parts.append("ledger=reserved")
        if self.state_hash:
            parts.append(f"state_hash={self.state_hash[:12]}")
        parts.append(f"provenance={self.provenance_records}")
        return " · ".join(parts)


class StageEvent(BaseModel):
    stage: str
    label: str


__all__ = [
    "ApprovalDecision",
    "ApprovalRequest",
    "ApprovalState",
    "Decision",
    "Order",
    "OrderStatus",
    "Policy",
    "PolishMode",
    "Question",
    "RefundIntent",
    "Reply",
    "StageEvent",
    "SupportReceipt",
]
