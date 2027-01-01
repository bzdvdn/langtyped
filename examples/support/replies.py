"""Deterministic reply composer with guarded optional LLM polish."""

from __future__ import annotations

from typing import cast

from .models import (
    ApprovalDecision,
    ApprovalState,
    Decision,
    Order,
    Policy,
    PolishMode,
    Reply,
)
from .polish import Polisher
from .services import format_cents


class ReplyWriter:
    """Compose verified customer replies; the LLM only phrases, never decides."""

    def __init__(self, polisher: Polisher | None = None) -> None:
        self.polisher = polisher or Polisher(None)

    def compose(
        self,
        *,
        order: Order,
        policy: Policy,
        decision: Decision,
        approval: ApprovalDecision | None,
        approval_state: ApprovalState,
    ) -> Reply:
        draft = self._deterministic(
            order=order,
            policy=policy,
            decision=decision,
            approval=approval,
            approval_state=approval_state,
        )
        text, mode = self.polisher.polish(draft)
        return draft.model_copy(update={"text": text, "polish": cast(PolishMode, mode)})

    @staticmethod
    def _deterministic(
        *,
        order: Order,
        policy: Policy,
        decision: Decision,
        approval: ApprovalDecision | None,
        approval_state: ApprovalState,
    ) -> Reply:
        amount = format_cents(decision.amount_cents)
        citations = list(policy.citations)
        note = approval.note.strip() if approval is not None else ""
        base = {
            "order_id": order.order_id,
            "amount_cents": decision.amount_cents,
            "currency": decision.currency,
            "refund_key": decision.refund_key,
            "decision_hash": decision.decision_hash,
            "policy_version": decision.policy_version,
            "citations": citations,
            "approval_state": approval_state,
            "approval_note": note,
        }

        if order.status == "not_found":
            target = (
                order.order_id
                if order.order_id and order.order_id != "unknown"
                else "that order"
            )
            return Reply(
                text=(
                    f"I couldn't find order {target}. Check the order number — "
                    "try ORD-1042, ORD-2087, ORD-3301, or ORD-4410."
                ),
                approved=False,
                **base,
            )

        if order.status == "in_transit":
            return Reply(
                text=(
                    f"Order {order.order_id} ({order.item}) is currently in "
                    f"transit. Refund of {amount} can be started once the order "
                    "is delivered."
                ),
                approved=False,
                **base,
            )

        if not decision.eligible:
            return Reply(
                text=(
                    f"Refund of {amount} for order {order.order_id} is denied: "
                    f"{decision.reason}. Policy: {policy.excerpt}"
                ),
                approved=False,
                **base,
            )

        if decision.requires_approval:
            if approval_state == "approved":
                extra = f" Manager note: {note}." if note else ""
                return Reply(
                    text=(
                        f"Refund of {amount} for order {order.order_id} was "
                        f"approved by a manager.{extra} Decision: "
                        f"{decision.reason}. Policy: {policy.excerpt}"
                    ),
                    approved=True,
                    **base,
                )
            if approval_state == "rejected":
                extra = f" Manager note: {note}." if note else ""
                return Reply(
                    text=(
                        f"Manager declined the refund of {amount} for order "
                        f"{order.order_id}.{extra}"
                    ),
                    approved=False,
                    **base,
                )
            if approval_state in {"stale", "expired", "missing"}:
                return Reply(
                    text=(
                        f"The approval for the {amount} refund of order "
                        f"{order.order_id} is {approval_state}; the refund was "
                        "not applied. Please ask again so a fresh approval can "
                        "be requested."
                    ),
                    approved=False,
                    **base,
                )
            return Reply(
                text=(
                    f"The approval for the {amount} refund of order "
                    f"{order.order_id} was not applied ({approval_state}); "
                    "please ask again."
                ),
                approved=False,
                **base,
            )

        # Auto-approved path (requires_approval is False and eligible is True).
        return Reply(
            text=(
                f"Refund of {amount} for order {order.order_id} is approved "
                f"automatically ({decision.reason}). Refund key: "
                f"{decision.refund_key}. Policy: {policy.excerpt}"
            ),
            approved=True,
            **base,
        )


__all__ = ["ReplyWriter"]
