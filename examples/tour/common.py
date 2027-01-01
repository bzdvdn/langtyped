"""Shared typed graph used by several tour stages."""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import TypedGraph, assistant_state


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


@assistant_state(provenance_limit=20, outbox=True)
class State(TypedDict, total=False):
    question: Question
    answer: Answer


def build_typed_graph() -> TypedGraph:
    tg = TypedGraph(State)

    @tg.node
    def answer(question: Question) -> Answer:
        return Answer(text="A:" + question.text)

    tg.chain(START, "answer", END)
    return tg


__all__ = ["Answer", "Question", "State", "build_typed_graph"]
