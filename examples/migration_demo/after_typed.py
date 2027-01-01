"""AFTER: the same SupportState + StateGraph, with typed_node handlers.

The state schema and graph wiring are unchanged. Node signatures now declare
typed inputs/outputs; collaborators are injected from one shared registry.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from langtyped import ResourceRegistry, Tracer, TraceStore, typed_node
from langtyped.tracing import trace_graph

from .before_langgraph import SupportState
from .models import Decision, Order, PolicyEvidence, Question, Reply
from .services import (
    LLM,
    FakeLLM,
    OrderStore,
    PolicyStore,
    decide_refund,
)


def default_registry() -> ResourceRegistry:
    registry = ResourceRegistry()
    registry.register(OrderStore, OrderStore.demo())
    registry.register(PolicyStore, PolicyStore())
    registry.register(LLM, FakeLLM())
    return registry


# Node bodies no longer touch state dicts: typed params in, artifact out.
def fetch_order(question: Question, orders: OrderStore) -> Order:
    return orders.get(question)


def retrieve_policy(question: Question, policy: PolicyStore) -> PolicyEvidence:
    return policy.retrieve(question)


def decide(order: Order, policy: PolicyEvidence) -> Decision:
    return decide_refund(order, policy)


def compose(decision: Decision, llm: LLM) -> Reply:
    return Reply(text=llm.phrase(decision))


def build_after_graph(
    registry: ResourceRegistry | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    resources = registry or default_registry()
    builder = StateGraph(SupportState)
    for name, handler in (
        ("fetch_order", fetch_order),
        ("retrieve_policy", retrieve_policy),
        ("decide", decide),
        ("compose", compose),
    ):
        builder.add_node(
            name,
            typed_node(handler, state_schema=SupportState, registry=resources),
        )
    builder.add_edge(START, "fetch_order")
    builder.add_edge(START, "retrieve_policy")
    builder.add_edge("fetch_order", "decide")
    builder.add_edge("retrieve_policy", "decide")
    builder.add_edge("decide", "compose")
    builder.add_edge("compose", END)
    return builder.compile()


def traced_graph(store: TraceStore, registry: ResourceRegistry | None = None):
    """Compiled graph wrapped with local tracing for the dashboard."""
    graph = build_after_graph(registry)
    return trace_graph(graph, tracer=Tracer(store), name="support-typed")
