"""Runnable langtyped example: typed fan-in, DI and provenance with typed_node.

Run:  .venv/bin/python examples/refund.py
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from langtyped import Relate, ResourceRegistry, typed_node
from langtyped.graph import state_provenance
from langtyped.state import PROVENANCE_CHANNEL, provenance_reducer


class Question(BaseModel):
    text: str


class Order(BaseModel):
    order_id: str
    amount_cents: int


class Evidence(BaseModel):
    source: str
    text: str


class Answer(BaseModel):
    text: str


class OrderStore:
    def __init__(self, orders: dict[str, Order]) -> None:
        self._orders = orders

    def get(self, text: str) -> Order:
        return self._orders["ORD-1"]


class FakeLLM:
    def summarize(self, order: Order, evidence: list[Evidence]) -> str:
        return (
            f"Refund for {order.order_id}: {order.amount_cents / 100:.2f}. "
            f"Policy: {evidence[0].text}"
        )


class State(TypedDict, total=False):
    question: Question
    order: Order
    evidence: Annotated[list[Evidence], operator.add]
    answer: Answer
    __langtyped_provenance__: Annotated[list[dict[str, Any]], provenance_reducer]


registry = ResourceRegistry()
registry.register(
    OrderStore,
    OrderStore({"ORD-1": Order(order_id="ORD-1", amount_cents=12900)}),
)
registry.register(FakeLLM, FakeLLM())


def fetch_order(question: Question, store: OrderStore) -> Order:
    return store.get(question.text)


def retrieve_policy(question: Question) -> Evidence:
    return Evidence(source="refund-policy.md", text="full refund within 14 days")


def answer(
    order: Order,
    evidence: Annotated[list[Evidence], Relate("supported_by")],
    llm: FakeLLM,
) -> Answer:
    # The amount is computed deterministically in Python; the LLM only phrases it.
    return Answer(text=llm.summarize(order, evidence))


builder = StateGraph(State)
for _name, _handler in (
    ("fetch_order", fetch_order),
    ("retrieve_policy", retrieve_policy),
    ("answer", answer),
):
    builder.add_node(
        _name,
        typed_node(_handler, state_schema=State, registry=registry),
    )
builder.add_edge(START, "fetch_order")
builder.add_edge(START, "retrieve_policy")
builder.add_edge("fetch_order", "answer")
builder.add_edge("retrieve_policy", "answer")
builder.add_edge("answer", END)
graph = builder.compile()

if __name__ == "__main__":
    state = graph.invoke({"question": Question(text="Where is my refund for ORD-1?")})
    print(state["answer"].text)
    print()
    print(state_provenance(state, State, Answer).to_mermaid())
    print()
    print("provenance records:", len(state[PROVENANCE_CHANNEL]))
