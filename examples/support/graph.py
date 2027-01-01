"""LangGraph wiring for the Northstar Support flagship example."""

from __future__ import annotations

from langgraph.graph import END, START

from langtyped import TypedGraph

from .instrumentation import TracedOrderRepository
from .nodes import (
    approval,
    choose_approval,
    decide,
    fetch_order,
    finalize,
    prepare_approval,
    retrieve_policy,
)
from .polish import Polisher
from .replies import ReplyWriter
from .services import Clock, OrderRepository, PolicyBook, RefundLedger
from .state import SupportState


def build_support_typed_graph(
    *,
    orders: OrderRepository | None = None,
    policies: PolicyBook | None = None,
    ledger: RefundLedger | None = None,
    polisher: Polisher | None = None,
    clock: Clock | None = None,
) -> TypedGraph:
    orders_client = orders or OrderRepository.from_file()
    policy_book = policies or PolicyBook.from_file()
    ledger_store = ledger or RefundLedger(":memory:")
    writer = ReplyWriter(polisher or Polisher(None))
    clock_client = clock or Clock()
    graph = TypedGraph(
        SupportState,
        resources={
            OrderRepository: TracedOrderRepository(orders_client),
            PolicyBook: policy_book,
            ReplyWriter: writer,
            RefundLedger: ledger_store,
            Clock: clock_client,
        },
    )
    graph.register_dispatcher("refund.reserve", ledger_store.dispatch)
    for node in (
        fetch_order,
        retrieve_policy,
        decide,
        prepare_approval,
        approval,
        finalize,
    ):
        graph.typed_node(node)
    graph.add_edge(START, "fetch_order")
    graph.add_edge(START, "retrieve_policy")
    graph.add_edge("fetch_order", "decide")
    graph.add_edge("retrieve_policy", "decide")
    graph.add_conditional_edges("decide", choose_approval)
    graph.add_edge("prepare_approval", "approval")
    graph.add_edge("approval", "finalize")
    graph.add_edge("finalize", END)
    return graph


__all__ = ["build_support_typed_graph"]
