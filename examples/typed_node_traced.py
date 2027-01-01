"""Hero path: one typed_node inside an existing LangGraph graph, traced locally.

Run:
    .venv/bin/python examples/typed_node_traced.py
    .venv/bin/python examples/typed_node_traced.py --dashboard
"""

from __future__ import annotations

import contextlib
import sys
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from langtyped import Tracer, TraceStore, typed_node
from langtyped.tracing import trace_graph


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class FakeLLM:
    def complete(self, prompt: str) -> str:
        return "answer: " + prompt


class State(TypedDict, total=False):
    question: Question
    answer: Answer


@typed_node(state_schema=State, resources={FakeLLM: FakeLLM()})
def answer(question: Question, llm: FakeLLM) -> Answer:
    return Answer(text=llm.complete(question.text))


builder = StateGraph(State)
builder.add_node("answer", answer)
builder.add_edge(START, "answer")
builder.add_edge("answer", END)
graph = builder.compile()

store = TraceStore("traces.db")
tracer = Tracer(store)
traced = trace_graph(graph, tracer=tracer, name="qa")

if __name__ == "__main__":
    result = traced.invoke(
        {"question": Question(text="why is the sky blue?")},
        config={"configurable": {"thread_id": "demo-thread"}},
    )
    print("answer:", result["answer"].text)

    latest = store.list_traces(limit=1)[0]
    detail = store.get_trace(latest["id"])
    assert detail is not None
    print(
        f"trace {detail['name']} status={detail['status']} spans={len(detail['spans'])}"
    )
    for span in detail["spans"]:
        print(f"  - {span['name']} ({span['kind']}) {span['duration_ms']:.2f}ms")

    if "--dashboard" in sys.argv:
        import uvicorn

        from langtyped.web import create_dashboard_app

        app = create_dashboard_app(store)
        print("dashboard: http://127.0.0.1:8765/traces  (Ctrl+C to stop)")
        with contextlib.suppress(KeyboardInterrupt):
            uvicorn.run(app, host="127.0.0.1", port=8765, timeout_graceful_shutdown=3)
    else:
        print("hint: langtyped-dashboard --db traces.db  (or --dashboard)")
