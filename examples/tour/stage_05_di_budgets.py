"""Stage 05 — FastAPI-style DI, budgets and provenance."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

from langgraph.graph import END, START

from langtyped import ChatAssistant, Depends, RunBudget, TypedGraph

from .common import Answer, Question, State


class GreetingService:
    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    def render(self, text: str) -> str:
        return self.prefix + text


def greeting_service() -> GreetingService:
    return GreetingService("A:")


def run() -> dict[str, Any]:
    tg = TypedGraph(State)

    @tg.node
    def answer(
        question: Question,
        service: Annotated[GreetingService, Depends(greeting_service)],
    ) -> Answer:
        return Answer(text=service.render(question.text))

    tg.chain(START, "answer", END)
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        output_field="answer",
        trace_store=":memory:",
        trace_name="tour-di",
        budget=RunBudget(max_seconds=5, max_tokens=1000, max_tool_calls=2),
    )
    try:
        event = asyncio.run(assistant.invoke("hello DI", "tour-5"))
        trace_id = str(event.data.get("trace_id") or "")
        trace = assistant.store.get_trace(trace_id)
        result = {
            "answer": event.message,
            "trace_id": trace_id,
            "provenance_records": int(event.data.get("provenance_records") or 0),
            "state_hash": event.data.get("state_hash"),
            "trace_status": (trace or {}).get("status"),
        }
        print(f"answer:     {result['answer']}")
        print(f"provenance: {result['provenance_records']} records")
        print(f"state_hash: {result['state_hash']}")
        print("budget:     max_seconds=5 max_tokens=1000 max_tool_calls=2")
        return result
    finally:
        assistant.close()


if __name__ == "__main__":
    run()
