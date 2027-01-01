"""Typed nodes, routing and deterministic refund logic for Northstar Support."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from langtyped import ask, typed_router
from langtyped.hashing import content_hash
from langtyped.outbox import Outbox
from langtyped.streaming import emit

from .models import (
    ApprovalDecision,
    ApprovalRequest,
    ApprovalState,
    Decision,
    Order,
    Policy,
    Question,
    RefundIntent,
    Reply,
    StageEvent,
)
from .replies import ReplyWriter
from .services import (
    Clock,
    OrderRepository,
    PolicyBook,
    approval_deadline,
    format_cents,
)
from .state import SupportState


def _stage(stage: str, label: str) -> None:
    emit(StageEvent(stage=stage, label=label))


def compute_decision(order: Order, policy: Policy) -> Decision:
    """Deterministic refund decision; money and eligibility stay in Python."""
    refund_key = (
        f"refund:{order.order_id}"
        if order.order_id and order.status != "not_found"
        else ""
    )
    if order.status == "not_found":
        base = Decision(
            order_id=order.order_id,
            customer=order.customer,
            eligible=False,
            approved=False,
            requires_approval=False,
            amount_cents=0,
            currency=order.currency or policy.currency,
            reason="order not found",
            window_days=policy.window_days,
            approval_threshold_cents=policy.approval_threshold_cents,
            policy_version=policy.policy_version,
            citations=list(policy.citations),
            refund_key=refund_key,
        )
    elif order.status != "delivered":
        base = Decision(
            order_id=order.order_id,
            customer=order.customer,
            eligible=False,
            approved=False,
            requires_approval=False,
            amount_cents=order.amount_cents,
            currency=order.currency or policy.currency,
            reason="order has not been delivered yet",
            window_days=policy.window_days,
            approval_threshold_cents=policy.approval_threshold_cents,
            policy_version=policy.policy_version,
            citations=list(policy.citations),
            refund_key=refund_key,
        )
    else:
        days = order.days_since_delivery or 0
        if days > policy.window_days:
            base = Decision(
                order_id=order.order_id,
                customer=order.customer,
                eligible=False,
                approved=False,
                requires_approval=False,
                amount_cents=order.amount_cents,
                currency=order.currency or policy.currency,
                reason=(
                    f"delivered {days} days ago, outside the 30-day refund window "
                    f"(window is {policy.window_days} days)"
                ),
                window_days=policy.window_days,
                approval_threshold_cents=policy.approval_threshold_cents,
                policy_version=policy.policy_version,
                citations=list(policy.citations),
                refund_key=refund_key,
            )
        elif order.amount_cents > policy.approval_threshold_cents:
            base = Decision(
                order_id=order.order_id,
                customer=order.customer,
                eligible=True,
                approved=False,
                requires_approval=True,
                amount_cents=order.amount_cents,
                currency=order.currency or policy.currency,
                reason=(
                    f"refund is above the {format_cents(policy.approval_threshold_cents)} "
                    "manager approval limit"
                ),
                window_days=policy.window_days,
                approval_threshold_cents=policy.approval_threshold_cents,
                policy_version=policy.policy_version,
                citations=list(policy.citations),
                refund_key=refund_key,
            )
        else:
            base = Decision(
                order_id=order.order_id,
                customer=order.customer,
                eligible=True,
                approved=True,
                requires_approval=False,
                amount_cents=order.amount_cents,
                currency=order.currency or policy.currency,
                reason=(
                    "delivered within the refund window and below the approval "
                    "threshold"
                ),
                window_days=policy.window_days,
                approval_threshold_cents=policy.approval_threshold_cents,
                policy_version=policy.policy_version,
                citations=list(policy.citations),
                refund_key=refund_key,
            )
    fingerprint = content_hash(base.model_dump(mode="json"))
    return base.model_copy(update={"decision_hash": fingerprint})


def fetch_order(question: Question, orders: OrderRepository) -> Order:
    _stage("lookup", "Looking up the order…")
    return orders.lookup(question.text)


def retrieve_policy(question: Question, policies: PolicyBook) -> Policy:
    _stage("policy", "Searching the refund policy…")
    return policies.lookup(question.text)


def decide(order: Order, policy: Policy) -> Decision:
    _stage("decision", "Applying the refund policy…")
    return compute_decision(order, policy)


@typed_router(state_schema=SupportState)
def choose_approval(decision: Decision) -> Literal["prepare_approval", "finalize"]:
    return "prepare_approval" if decision.requires_approval else "finalize"


def prepare_approval(
    order: Order,
    decision: Decision,
    policy: Policy,
    clock: Clock,
) -> ApprovalRequest:
    return ApprovalRequest(
        title=(
            f"Approve {format_cents(decision.amount_cents)} refund for "
            f"{order.order_id}?"
        ),
        order_id=order.order_id,
        customer=order.customer,
        item=order.item,
        amount_cents=decision.amount_cents,
        currency=decision.currency,
        reason=decision.reason,
        policy_excerpt=policy.excerpt,
        policy_version=decision.policy_version,
        decision_hash=decision.decision_hash,
        refund_key=decision.refund_key,
        citations=list(decision.citations),
        ttl_seconds=policy.approval_ttl_seconds,
        expires_at=approval_deadline(clock, policy.approval_ttl_seconds),
    )


def approval(request: ApprovalRequest) -> ApprovalDecision:
    _stage("approval", "Waiting for manager approval…")
    return ask(request, response_model=ApprovalDecision, kind="approval")


def resolve_approval_state(
    *,
    order: Order,
    policy: Policy,
    decision: Decision,
    approval_request: ApprovalRequest | None,
    approval: ApprovalDecision | None,
    clock: Clock,
    current_policy: Policy | None = None,
) -> ApprovalState:
    """Bind manager approvals to the exact decision hash, policy and TTL."""
    if not decision.requires_approval:
        return "not_required"
    if approval_request is None or approval is None:
        return "missing"
    policy_now = current_policy or policy
    if approval_request.policy_version != policy_now.policy_version:
        return "stale"
    current = compute_decision(order, policy_now)
    if (
        approval_request.decision_hash != decision.decision_hash
        or current.decision_hash != approval_request.decision_hash
    ):
        return "stale"
    try:
        expires_at = datetime.fromisoformat(approval_request.expires_at)
    except ValueError:
        return "stale"
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if clock.now().astimezone(UTC) > expires_at.astimezone(UTC):
        return "expired"
    return "approved" if approval.approved else "rejected"


def finalize(
    order: Order,
    policy: Policy,
    decision: Decision,
    approval_request: ApprovalRequest | None,
    approval: ApprovalDecision | None,
    writer: ReplyWriter,
    outbox: Outbox,
    clock: Clock,
    policies: PolicyBook,
) -> Reply:
    _stage("reply", "Composing the reply…")
    approval_state = resolve_approval_state(
        order=order,
        policy=policy,
        decision=decision,
        approval_request=approval_request,
        approval=approval,
        clock=clock,
        current_policy=policies.current_rules(),
    )
    approved = approval_state == "approved" or (
        approval_state == "not_required" and decision.approved
    )
    if approved and decision.refund_key:
        intent = RefundIntent(
            refund_key=decision.refund_key,
            order_id=order.order_id,
            amount_cents=decision.amount_cents,
            currency=decision.currency,
            decision_hash=decision.decision_hash,
            policy_version=decision.policy_version,
        )
        outbox.act(
            "refund.reserve",
            key=decision.refund_key,
            payload=intent.model_dump(mode="json"),
        )
    return writer.compose(
        order=order,
        policy=policy,
        decision=decision,
        approval=approval,
        approval_state=approval_state,
    )


__all__ = [
    "approval",
    "choose_approval",
    "compute_decision",
    "decide",
    "fetch_order",
    "finalize",
    "prepare_approval",
    "resolve_approval_state",
    "retrieve_policy",
]
