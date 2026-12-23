from __future__ import annotations

import warnings
from typing import Any, TypedDict

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel

from langtyped import (
    Tracer,
    TraceStore,
    ask,
    span,
    trace_graph,
    typed_node,
)
from langtyped.web import create_dashboard_app


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class ExistingState(TypedDict, total=False):
    question: Question
    answer: Answer


class SimpleState(TypedDict, total=False):
    question: Question
    answer: Answer


def _compile_answer_graph(answer_fn: Any, *, checkpointer: Any = None) -> Any:
    builder = StateGraph(SimpleState)
    builder.add_node(
        "answer",
        typed_node(answer_fn, state_schema=SimpleState),
    )
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    return builder.compile(checkpointer=checkpointer)


def test_trace_store_roundtrip_truncation_and_delete() -> None:
    store = TraceStore(":memory:")
    trace_id = store.create_trace(
        "demo",
        {"long": "x" * 200},
        thread_id="thread-1",
        run_id="run-1",
        metadata={"env": "test"},
        max_payload_chars=40,
    )
    store.add_span(
        trace_id,
        "node-a",
        input={"ok": True},
        output={"answer": 42},
        duration_ms=3.5,
        metadata={"attempt": 1},
    )
    store.finish_trace(
        trace_id,
        status="success",
        output={"done": True},
        duration_ms=10.0,
    )
    listed = store.list_traces()
    assert len(listed) == 1
    assert listed[0]["id"] == trace_id
    assert listed[0]["name"] == "demo"
    assert listed[0]["status"] == "success"
    assert listed[0]["span_count"] == 1
    assert listed[0]["thread_id"] == "thread-1"

    detail = store.get_trace(trace_id)
    assert detail is not None
    assert detail["input"]["__langtyped_truncated__"] is True
    assert detail["output"] == {"done": True}
    assert detail["metadata"] == {"env": "test"}
    assert len(detail["spans"]) == 1
    item = detail["spans"][0]
    assert item["name"] == "node-a"
    assert item["input"] == {"ok": True}
    assert item["output"] == {"answer": 42}
    assert item["metadata"] == {"attempt": 1}

    assert store.get_trace("missing") is None
    assert store.delete_trace(trace_id) is True
    assert store.count_traces() == 0
    store.close()


def test_typed_node_in_existing_graph_is_traced() -> None:
    def answer(question: Question) -> Answer:
        with span("llm", kind="llm", input=question.text) as item:
            item.set_output("A:" + question.text)
        return Answer(text="A:" + question.text)

    builder = StateGraph(ExistingState)
    builder.add_node("answer", typed_node(answer, state_schema=ExistingState))
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    graph = builder.compile()

    store = TraceStore(":memory:")
    traced = trace_graph(graph, store=store, name="existing")
    result = traced.invoke(
        {"question": Question(text="hi")},
        config={"configurable": {"thread_id": "t-1"}, "run_id": "r-1"},
    )
    assert result["answer"] == Answer(text="A:hi")
    traces = store.list_traces()
    assert len(traces) == 1
    summary = traces[0]
    assert summary["name"] == "existing:invoke"
    assert summary["status"] == "success"
    assert summary["thread_id"] == "t-1"
    assert summary["run_id"] == "r-1"
    assert summary["span_count"] == 2

    detail = store.get_trace(summary["id"])
    assert detail is not None
    spans = detail["spans"]
    node_span = next(item for item in spans if item["name"] == "answer")
    llm_span = next(item for item in spans if item["name"] == "llm")
    assert node_span["kind"] == "node"
    assert node_span["input"] == {"question": {"text": "hi"}}
    assert node_span["output"] == {"text": "A:hi"}
    assert llm_span["kind"] == "llm"
    assert llm_span["parent_id"] == node_span["id"]
    assert llm_span["output"] == "A:hi"


def test_typed_node_error_is_traced_with_span_error() -> None:
    def explode(question: Question) -> Answer:
        raise ValueError("boom")

    builder = StateGraph(ExistingState)
    builder.add_node("explode", typed_node(explode, state_schema=ExistingState))
    builder.add_edge(START, "explode")
    builder.add_edge("explode", END)
    graph = builder.compile()

    store = TraceStore(":memory:")
    traced = trace_graph(graph, store=store)
    with pytest.raises(ValueError, match="boom"):
        traced.invoke({"question": Question(text="x")})

    trace = store.list_traces()[0]
    assert trace["status"] == "error"
    detail = store.get_trace(trace["id"])
    assert detail is not None
    assert "ValueError: boom" in detail["error"]
    span_item = detail["spans"][0]
    assert span_item["status"] == "error"
    assert "ValueError: boom" in span_item["error"]


def test_traced_graph_run_stream_and_error() -> None:
    store = TraceStore(":memory:")

    def answer(question: Question) -> Answer:
        return Answer(text="A:" + question.text)

    traced = Tracer(store).wrap(_compile_answer_graph(answer), name="traced")
    state = traced.invoke(
        {"question": Question(text="x")},
        config={"configurable": {"thread_id": "thread-9"}},
    )
    assert state["answer"] == Answer(text="A:x")
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    assert detail["name"] == "traced:invoke"
    assert detail["status"] == "success"
    assert detail["thread_id"] == "thread-9"
    assert [item["name"] for item in detail["spans"]] == ["answer"]

    chunks = list(
        traced.stream({"question": Question(text="y")}, stream_mode="updates")
    )
    assert any("answer" in chunk for chunk in chunks)
    stream_traces = [
        trace for trace in store.list_traces() if ":stream" in trace["name"]
    ]
    assert len(stream_traces) == 1
    assert stream_traces[0]["status"] == "success"

    bad_store = TraceStore(":memory:")

    def fail(question: Question) -> Answer:
        raise RuntimeError("nope")

    bad_traced = Tracer(bad_store).wrap(_compile_answer_graph(fail), name="bad")
    with pytest.raises(RuntimeError, match="nope"):
        bad_traced.invoke({"question": Question(text="z")})
    error_trace = bad_store.list_traces()[0]
    assert error_trace["status"] == "error"
    error_detail = bad_store.get_trace(error_trace["id"])
    assert error_detail is not None
    assert "RuntimeError: nope" in error_detail["error"]
    assert error_detail["spans"][0]["status"] == "error"


def test_traced_graph_interrupt_and_resume() -> None:
    store = TraceStore(":memory:")

    def approve(question: Question) -> Answer:
        decision = ask({"question": question.text}, kind="approval")
        return Answer(text=f"{question.text}:{decision}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = _compile_answer_graph(approve, checkpointer=InMemorySaver())
        traced = Tracer(store).wrap(graph, name="hitl")
        config = {"configurable": {"thread_id": "hitl-1"}}
        first = traced.invoke({"question": Question(text="ship")}, config=config)
        assert "__interrupt__" in first
        first_trace = store.get_trace(store.list_traces()[0]["id"])
        assert first_trace is not None
        assert first_trace["status"] == "interrupted"
        assert first_trace["spans"][0]["status"] == "interrupted"

        resumed = traced.invoke(Command(resume="yes"), config=config)
        assert resumed["answer"] == Answer(text="ship:yes")
        resumed_trace = store.get_trace(store.list_traces()[0]["id"])
        assert resumed_trace is not None
        assert resumed_trace["name"] == "hitl:invoke"
        assert resumed_trace["status"] == "success"
        assert resumed_trace["spans"][0]["status"] == "success"


def test_dashboard_serves_html_and_json_api(tmp_path) -> None:
    store = TraceStore(tmp_path / "traces.db")
    tracer = Tracer(store)
    with tracer.trace("demo", {"x": 1}, thread_id="t1") as active:
        with span("work", kind="node", input={"q": "hi"}) as item:
            item.set_output({"a": "ok"})
        active.set_output({"done": True})

    with TestClient(create_dashboard_app(store)) as client:
        html = client.get("/traces").text
        assert "langtyped traces" in html
        assert "/api/traces" in html
        assert client.get("/health").json() == {"ok": True, "traces": 1}
        traces = client.get("/api/traces?limit=10").json()["items"]
        assert len(traces) == 1
        assert traces[0]["status"] == "success"
        assert traces[0]["span_count"] == 1
        trace_id = traces[0]["id"]
        detail = client.get(f"/api/traces/{trace_id}").json()
        assert detail["input"] == {"x": 1}
        assert detail["output"] == {"done": True}
        assert detail["spans"][0]["name"] == "work"
        assert detail["spans"][0]["output"] == {"a": "ok"}
        assert client.get("/api/traces/missing").status_code == 404
    store.close()


def test_tracer_accepts_store_path(tmp_path) -> None:
    db_path = tmp_path / "nested" / "traces.db"
    tracer = Tracer(db_path)
    with tracer.trace("path-test") as active:
        active.set_output("ok")
    assert db_path.exists()
    traces = tracer.store.list_traces()
    assert len(traces) == 1
    assert traces[0]["name"] == "path-test"


def test_nested_manual_spans_parent_chain() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    with tracer.trace("parent") as active:
        with span("outer", kind="node") as outer:
            with span("inner", kind="tool") as inner:
                inner.set_output("done")
            outer.set_output("outer-done")
        active.set_output("trace-done")
    trace = store.list_traces()[0]
    detail = store.get_trace(trace["id"])
    assert detail is not None
    spans = detail["spans"]
    outer_span = next(item for item in spans if item["name"] == "outer")
    inner_span = next(item for item in spans if item["name"] == "inner")
    assert outer_span["parent_id"] is None
    assert inner_span["parent_id"] == outer_span["id"]


def test_manual_span_auto_records_runtime_types_and_step() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    with tracer.trace("auto") as active:
        with span(
            "outer", kind="node", input={"question": Question(text="hi")}
        ) as outer:
            with span("inner", kind="tool") as inner:
                inner.set_output(Answer(text="ok"))
            outer.set_output(Answer(text="done"))
        active.set_output("ok")

    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    outer_span = next(item for item in detail["spans"] if item["name"] == "outer")
    inner_span = next(item for item in detail["spans"] if item["name"] == "inner")
    assert outer_span["metadata"]["input_types"] == ["Question"]
    assert outer_span["metadata"]["output_types"] == ["Answer"]
    assert outer_span["metadata"]["step"] == "outer"
    assert inner_span["metadata"]["output_types"] == ["Answer"]
    assert inner_span["metadata"]["step"] == "outer"


def test_runtime_type_names_handles_models_enums_containers_and_limits() -> None:
    from enum import Enum

    from langtyped.tracing.io_types import runtime_type_names

    class Mode(Enum):
        FAST = "fast"

    class Custom:
        pass

    assert runtime_type_names(None) == []
    assert runtime_type_names("plain") == []
    assert runtime_type_names(42) == []
    assert runtime_type_names(Question(text="q")) == ["Question"]
    assert runtime_type_names([Question(text="a"), Question(text="b")]) == ["Question"]
    assert runtime_type_names({"q": Question(text="q"), "m": Mode.FAST}) == [
        "Question",
        "Mode",
    ]
    assert runtime_type_names({Custom()}) == ["Custom"]
    deep: Any = Question(text="deep")
    for _ in range(5):
        deep = {"x": deep}
    assert runtime_type_names(deep) == []
    many = [Question(text=str(i)) for i in range(10)]
    assert runtime_type_names(many) == ["Question"]
    mixed = [Custom(), Mode.FAST, Answer(text="a")]
    assert runtime_type_names(mixed) == ["Custom", "Mode", "Answer"]
