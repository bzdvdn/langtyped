from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import ChatAssistant, TypedGraph
from langtyped.tracing.artifacts import build_artifact_flow
from langtyped.tracing.store import TraceStore


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class State(TypedDict, total=False):
    question: Question
    answer: Answer


def _assistant(store: TraceStore) -> ChatAssistant:
    tg = TypedGraph(State)

    @tg.node
    def answer(question: Question) -> Answer:
        return Answer(text="A:" + question.text)

    tg.chain(START, "answer", END)
    return ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        output_field="answer",
        trace_store=store,
        trace_name="flow",
    )


def test_typed_node_spans_record_reads_writes_and_artifact_flow() -> None:
    store = TraceStore(":memory:")
    assistant = _assistant(store)
    try:
        import asyncio

        event = asyncio.run(assistant.invoke("hi", "s1"))
        trace_id = event.data["trace_id"]
        trace = store.get_trace(trace_id)
        assert trace is not None
        node = next(span for span in trace["spans"] if span["name"] == "answer")
        assert node["metadata"]["reads"] == [
            {
                "channel": "question",
                "type": "Question",
                "collection": False,
                "relation": "derived_from",
            }
        ]
        assert node["metadata"]["writes"] == [
            {
                "channel": "answer",
                "type": "Answer",
                "collection": False,
            }
        ]
        flow = {item["artifact"]: item for item in trace["artifact_flow"]}
        assert flow["Question"]["type"] == "Question"
        assert flow["Question"]["channel"] == "question"
        assert flow["Question"]["initial"] is True
        assert [item["name"] for item in flow["Question"]["consumers"]] == ["answer"]
        assert flow["Answer"]["initial"] is False
        assert [item["name"] for item in flow["Answer"]["producers"]] == ["answer"]
        assert flow["Answer"]["consumers"] == []
    finally:
        assistant.close()


def test_artifact_flow_falls_back_to_legacy_span_types() -> None:
    spans = [
        {
            "id": "a",
            "name": "route",
            "kind": "node",
            "status": "success",
            "metadata": {
                "input_types": ["Question"],
                "output_types": ["Intent"],
            },
        },
        {
            "id": "b",
            "name": "handle",
            "kind": "node",
            "status": "success",
            "metadata": {
                "input_types": ["Intent"],
                "output_types": ["Answer"],
            },
        },
        {
            "id": "c",
            "name": "tool",
            "kind": "tool",
            "status": "success",
            "metadata": {"input_types": ["dict"], "output_types": ["dict"]},
        },
    ]
    flow = {item["artifact"]: item for item in build_artifact_flow(spans)}
    assert set(flow) == {"Question", "Intent", "Answer"}
    assert [item["name"] for item in flow["Intent"]["producers"]] == ["route"]
    assert [item["name"] for item in flow["Intent"]["consumers"]] == ["handle"]
    assert flow["Answer"]["initial"] is False
