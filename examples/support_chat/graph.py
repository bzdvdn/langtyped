"""Typed LangGraph refund-support workflow for the web chat example."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START

from fast_assistant import (
    TypedGraph,
    ask,
    bounded_provenance_reducer,
    emit,
    typed_router,
)

from .models import (
    ApprovalDecision,
    ApprovalRequest,
    Decision,
    Order,
    Policy,
    Question,
    Reply,
    StageEvent,
)
from .services import OrderRepository, PolicyBook, ReplyWriter


class SupportState(TypedDict, total=False):
    question: Question
    order: Order
    policy: Policy
    decision: Decision
    approval: ApprovalDecision
    reply: Reply
    __fast_assistant_provenance__: Annotated[
        list[dict[str, Any]], bounded_provenance_reducer(40)
    ]


def _stage(stage: str, label: str) -> None:
    emit(StageEvent(stage=stage, label=label))


def fetch_order(question: Question, orders: OrderRepository) -> Order:
    _stage("lookup", "Looking up the order…")
    return orders.lookup(question.text)


def retrieve_policy(question: Question, policies: PolicyBook) -> Policy:
    _stage("policy", "Checking the refund policy…")
    return policies.current()


def decide(order: Order, policy: Policy) -> Decision:
    _stage("decision", "Applying the refund policy…")
    if order.status == "not_found":
        return Decision(
            eligible=False,
            approved=False,
            requires_approval=False,
            amount_cents=0,
            reason="order not found",
        )
    if order.status != "delivered":
        return Decision(
            eligible=False,
            approved=False,
            requires_approval=False,
            amount_cents=order.amount_cents,
            reason="order has not been delivered yet",
        )
    days = order.days_since_delivery or 0
    if days > policy.window_days:
        return Decision(
            eligible=False,
            approved=False,
            requires_approval=False,
            amount_cents=order.amount_cents,
            reason=f"delivered {days} days ago (window is {policy.window_days} days)",
        )
    if order.amount_cents > policy.approval_threshold_cents:
        return Decision(
            eligible=True,
            approved=False,
            requires_approval=True,
            amount_cents=order.amount_cents,
            reason="refund is above the manager approval limit",
        )
    return Decision(
        eligible=True,
        approved=True,
        requires_approval=False,
        amount_cents=order.amount_cents,
        reason="delivered within the refund window and below the approval limit",
    )


@typed_router(state_schema=SupportState)
def choose_approval(decision: Decision) -> Literal["approval", "finalize"]:
    return "approval" if decision.requires_approval else "finalize"


def manager_approval(
    order: Order, policy: Policy, decision: Decision
) -> ApprovalDecision:
    _stage("approval", "Waiting for manager approval…")
    return ask(
        ApprovalRequest(
            order_id=order.order_id,
            customer=order.customer,
            amount_cents=decision.amount_cents,
            reason=decision.reason,
            policy_excerpt=policy.excerpt,
        ),
        response_model=ApprovalDecision,
        kind="approval",
    )


def finalize(
    order: Order,
    policy: Policy,
    decision: Decision,
    approval: ApprovalDecision | None,
    writer: ReplyWriter,
) -> Reply:
    _stage("reply", "Composing the reply…")
    return writer.compose(order, policy, decision, approval)


def build_support_typed_graph() -> TypedGraph:
    graph = TypedGraph(
        SupportState,
        resources={
            OrderRepository: OrderRepository.from_file(),
            PolicyBook: PolicyBook.from_file(),
            ReplyWriter: ReplyWriter(),
        },
    )
    graph.typed_node(fetch_order)
    graph.typed_node(retrieve_policy)
    graph.typed_node(decide)
    graph.typed_node(manager_approval, name="approval")
    graph.typed_node(finalize)
    graph.add_edge(START, "fetch_order").add_edge("fetch_order", "retrieve_policy")
    graph.add_edge("retrieve_policy", "decide")
    graph.add_conditional_edges("decide", choose_approval)
    graph.add_edge("approval", "finalize")
    graph.add_edge("finalize", END)
    return graph
