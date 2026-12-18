"""BEFORE: a typical state-dict LangGraph support agent.

Nodes receive the whole state, pull fields by key, return partial dicts, and use
module-level collaborators. No local trace dashboard or eval gate here.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from .models import Decision, Order, PolicyEvidence, Question, Reply
from .services import FakeLLM, OrderStore, PolicyStore, decide_refund


class SupportState(TypedDict, total=False):
    question: Question
    order: Order
    policy: PolicyEvidence
    decision: Decision
    reply: Reply


# Typical LangGraph app: dependencies are module globals / closures.
_ORDERS = OrderStore.demo()
_POLICY = PolicyStore()
_LLM = FakeLLM()


def fetch_order(state: SupportState) -> dict[str, Any]:
    return {"order": _ORDERS.get(state["question"])}


def retrieve_policy(state: SupportState) -> dict[str, Any]:
    return {"policy": _POLICY.retrieve(state["question"])}


def decide(state: SupportState) -> dict[str, Any]:
    return {"decision": decide_refund(state["order"], state["policy"])}


def compose(state: SupportState) -> dict[str, Any]:
    decision = state["decision"]
    return {"reply": Reply(text=_LLM.phrase(decision))}


def build_before_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    builder = StateGraph(SupportState)
    builder.add_node("fetch_order", fetch_order)
    builder.add_node("retrieve_policy", retrieve_policy)
    builder.add_node("decide", decide)
    builder.add_node("compose", compose)
    builder.add_edge(START, "fetch_order")
    builder.add_edge(START, "retrieve_policy")
    builder.add_edge("fetch_order", "decide")
    builder.add_edge("retrieve_policy", "decide")
    builder.add_edge("decide", "compose")
    builder.add_edge("compose", END)
    return builder.compile()
