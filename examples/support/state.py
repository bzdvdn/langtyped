"""Composed state schema for the Northstar Support flagship example."""

from __future__ import annotations

from typing import TypedDict

from langtyped import compose_state
from langtyped.state import outbox
from langtyped.state.extensions import provenance

from .models import (
    ApprovalDecision,
    ApprovalRequest,
    Decision,
    Order,
    Policy,
    Question,
    Reply,
)


class SupportBaseState(TypedDict, total=False):
    question: Question
    order: Order
    policy: Policy
    decision: Decision
    approval_request: ApprovalRequest
    approval: ApprovalDecision
    reply: Reply


SupportState = compose_state(
    SupportBaseState,
    provenance(limit=60),
    outbox(),
    name="SupportState",
)


__all__ = ["SupportBaseState", "SupportState"]
