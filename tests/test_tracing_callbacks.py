from __future__ import annotations

import contextlib
from typing import Any, TypedDict

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from langtyped import Tracer, TraceStore, span, typed_node
from langtyped.tracing import Redactor, trace_graph


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class Receipt(BaseModel):
    status: str


class State(TypedDict, total=False):
    question: Question
    answer: Answer


class ModelBox:
    def __init__(self, model: Any = None, responses: list[str] | None = None) -> None:
        self.model = model or FakeListChatModel(responses=responses or ["model answer"])


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order status."""
    return f"{order_id}:delivered"


@tool
def broken_tool(api_key: str) -> str:
    """Tool that always fails (for error spans)."""
    raise ValueError(f"tool failed with {api_key}")


class UsageModel(FakeListChatModel):
    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        result = super()._generate(
            messages, stop=stop, run_manager=run_manager, **kwargs
        )
        result.generations[0].message.usage_metadata = {
            "input_tokens": 3,
            "output_tokens": 5,
            "total_tokens": 8,
        }
        return result


class ErrorModel(FakeListChatModel):
    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        raise RuntimeError("model failed with sk-modelsecret1234567890")


class ProbeHandler(BaseCallbackHandler):
    run_inline = True

    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []

    def on_llm_start(
        self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any
    ) -> None:
        self.events.append("llm_start")

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, **kwargs: Any
    ) -> None:
        self.events.append("tool_start")


def build_graph(box: ModelBox):
    def answer(question: Question, box: ModelBox) -> Answer:
        tool_result = lookup_order.invoke({"order_id": "ORD-1"})
        response = box.model.invoke(question.text)
        return Answer(text=f"{response.content}|{tool_result}")

    builder = StateGraph(State)
    builder.add_node(
        "answer",
        typed_node(answer, state_schema=State, resources={ModelBox: box}),
    )
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    return builder.compile()


def test_langchain_llm_and_tool_spans_attach_to_node_span() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    traced = trace_graph(build_graph(ModelBox()), tracer=tracer, name="cb")
    probe = ProbeHandler()
    result = traced.invoke(
        {"question": {"text": "hi"}},
        config={
            "configurable": {"thread_id": "cb-thread"},
            "callbacks": [probe],
        },
    )
    assert result["answer"] == Answer(text="model answer|ORD-1:delivered")
    assert probe.events == ["tool_start", "llm_start"]

    trace = store.list_traces()[0]
    assert trace["name"] == "cb:invoke"
    assert trace["status"] == "success"
    assert trace["thread_id"] == "cb-thread"
    detail = store.get_trace(trace["id"])
    assert detail is not None
    spans = detail["spans"]
    kinds = {item["kind"] for item in spans}
    assert kinds == {"node", "llm", "tool"}
    node_span = next(item for item in spans if item["kind"] == "node")
    llm_span = next(item for item in spans if item["kind"] == "llm")
    tool_span = next(item for item in spans if item["kind"] == "tool")

    assert llm_span["parent_id"] == node_span["id"]
    assert tool_span["parent_id"] == node_span["id"]
    assert llm_span["status"] == "success"
    assert "FakeListChatModel" in llm_span["name"]
    assert llm_span["input"]["messages"][0]["role"] == "human"
    assert llm_span["input"]["messages"][0]["content"] == "hi"
    assert llm_span["output"] == "model answer"
    assert llm_span["metadata"]["model"] == llm_span["name"]
    assert tool_span["status"] == "success"
    assert tool_span["input"] == {"order_id": "ORD-1"}
    assert tool_span["output"] == "ORD-1:delivered"


def test_token_usage_is_recorded_and_not_redacted() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    box = ModelBox(model=UsageModel(responses=["usage answer"]))
    traced = trace_graph(build_graph(box), tracer=tracer)
    traced.invoke({"question": {"text": "hi"}})
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    llm_span = next(item for item in detail["spans"] if item["kind"] == "llm")
    assert llm_span["metadata"]["token_usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 5,
        "total_tokens": 8,
    }
    # Prompt usage metadata keys are not treated as secret "token" keys.
    assert "__langtyped_truncated__" not in str(detail)


def test_llm_and_tool_errors_are_recorded_and_redacted() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)

    def failing(question: Question, box: ModelBox) -> Answer:
        with contextlib.suppress(ValueError):
            broken_tool.invoke({"api_key": "sk-toolsecret123456789"})
        response = box.model.invoke(question.text)
        return Answer(text=str(response.content))

    builder = StateGraph(State)
    builder.add_node(
        "failing",
        typed_node(
            failing,
            state_schema=State,
            resources={ModelBox: ModelBox(model=ErrorModel(responses=["unused"]))},
        ),
    )
    builder.add_edge(START, "failing")
    builder.add_edge("failing", END)
    traced = trace_graph(builder.compile(), tracer=tracer)
    with pytest.raises(RuntimeError, match="model failed"):
        traced.invoke({"question": {"text": "hi"}})

    trace = store.list_traces()[0]
    assert trace["status"] == "error"
    detail = store.get_trace(trace["id"])
    assert detail is not None
    assert detail["error"] is not None
    assert "[redacted]" in detail["error"]
    assert "sk-modelsecret1234567890" not in detail["error"]

    by_kind = {item["kind"]: item for item in detail["spans"]}
    assert set(by_kind) == {"node", "llm", "tool"}
    assert by_kind["node"]["status"] == "error"
    assert by_kind["llm"]["status"] == "error"
    assert by_kind["tool"]["status"] == "error"
    assert "sk-modelsecret1234567890" not in by_kind["llm"]["error"]
    assert "[redacted]" in by_kind["llm"]["error"]
    assert by_kind["tool"]["input"]["api_key"] == "[redacted]"
    assert "sk-toolsecret123456789" not in str(detail)
    assert "[redacted]" in by_kind["tool"]["error"]


def test_default_redactor_masks_payloads_and_errors() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    with tracer.trace(
        "secret-trace",
        {
            "api_key": "sk-proj-abcdefghijklmnop",
            "nested": {"Authorization": "Bearer aaa.bbb.ccc"},
            "token_usage": {"total_tokens": 12},
            "prompt_tokens": 12,
            "safe": "visible",
        },
        metadata={"password": "hunter2", "token": "topsecret"},
    ) as active:
        with span(
            "work",
            input={"note": "contains sk-spanabcdefghijklmnop"},
            metadata={"x-api-key": "secret"},
        ) as item:
            item.set_output("Bearer zzzzzzzzzz and sk-outputsecret123456")
        active.set_output({"ok": True, "leak": "sk-outputsecret123456"})

    with pytest.raises(RuntimeError), tracer.trace("secret-error") as active:
        active.set_output("sk-good-output123456")
        raise RuntimeError("bad sk-errsecret1234567890")

    secrets = [
        "sk-proj-abcdefghijklmnop",
        "Bearer aaa.bbb.ccc",
        "hunter2",
        "topsecret",
        "sk-spanabcdefghijklmnop",
        "zzzzzzzzzz",
        "sk-outputsecret123456",
        "sk-errsecret1234567890",
    ]
    detail = store.get_trace(store.list_traces(limit=5)[1]["id"])
    assert detail is not None
    assert detail["input"]["api_key"] == "[redacted]"
    assert detail["input"]["nested"]["Authorization"] == "[redacted]"
    assert detail["input"]["token_usage"] == {"total_tokens": 12}
    assert detail["input"]["prompt_tokens"] == 12
    assert detail["input"]["safe"] == "visible"
    assert detail["metadata"]["password"] == "[redacted]"
    assert detail["metadata"]["token"] == "[redacted]"
    assert detail["output"]["leak"] == "[redacted]"
    span_item = detail["spans"][0]
    assert span_item["input"]["note"] == "contains [redacted]"
    assert span_item["metadata"]["x-api-key"] == "[redacted]"
    assert span_item["output"] == "[redacted] and [redacted]"
    dumped = str(detail)
    for secret in secrets:
        assert secret not in dumped

    traces = store.list_traces(limit=5)
    error_trace = next(item for item in traces if item["name"] == "secret-error")
    error_detail = store.get_trace(error_trace["id"])
    assert error_detail is not None
    assert error_detail["status"] == "error"
    assert "[redacted]" in error_detail["error"]
    assert "sk-errsecret1234567890" not in str(error_detail)
    assert error_detail["output"] == "[redacted]"


def test_redactor_can_be_disabled_or_customized() -> None:
    raw_store = TraceStore(":memory:")
    raw_tracer = Tracer(raw_store, redactor=False)
    with raw_tracer.trace("raw", {"api_key": "sk-rawsecret12345678"}) as active:
        active.set_output("sk-outputsecret12345678")
    raw_detail = raw_store.get_trace(raw_store.list_traces()[0]["id"])
    assert raw_detail is not None
    assert raw_detail["input"]["api_key"] == "sk-rawsecret12345678"
    assert raw_detail["output"] == "sk-outputsecret12345678"

    store = TraceStore(":memory:")
    custom = Redactor(
        keys="custom_key",
        patterns=[r"SECRET-\d+"],
        replacement="***",
    )
    tracer = Tracer(store, redactor=custom)
    with tracer.trace(
        "custom",
        {
            "custom_key": "value",
            "api_key": "sk-kept123456789",
            "note": "code SECRET-42",
        },
    ) as active:
        active.set_output("SECRET-99 and sk-kept123456789")
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    assert detail["input"]["custom_key"] == "***"
    assert detail["input"]["api_key"] == "sk-kept123456789"
    assert detail["input"]["note"] == "code ***"
    assert detail["output"] == "*** and sk-kept123456789"


def test_manual_span_redacts_via_active_tracer_configuration() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    with (
        tracer.trace("manual"),
        span("tool", kind="tool", input={"secret": "sk-manual123456789"}) as item,
    ):
        item.set_output({"token": "tok-123", "visible": 1})
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    span_item = detail["spans"][0]
    assert span_item["input"]["secret"] == "[redacted]"
    assert span_item["output"]["token"] == "[redacted]"
    assert span_item["output"]["visible"] == 1


def test_typed_node_and_nested_spans_record_type_metadata_and_step() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    traced = trace_graph(build_graph(ModelBox()), tracer=tracer, name="types")
    traced.invoke({"question": {"text": "hi"}})
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    spans = detail["spans"]
    node_span = next(item for item in spans if item["kind"] == "node")
    llm_span = next(item for item in spans if item["kind"] == "llm")
    tool_span = next(item for item in spans if item["kind"] == "tool")

    assert node_span["metadata"]["step"] == "answer"
    assert node_span["metadata"]["input_types"] == ["Question"]
    assert node_span["metadata"]["input_fields"] == {"question": "Question"}
    assert node_span["metadata"]["output_types"] == ["Answer"]
    assert llm_span["metadata"]["step"] == "answer"
    assert tool_span["metadata"]["step"] == "answer"


def test_tool_span_records_pydantic_output_type() -> None:
    @tool
    def receipt_tool(order_id: str) -> Receipt:
        """Return a typed receipt."""
        return Receipt(status=f"{order_id}:ok")

    def run_tool(question: Question) -> Answer:
        receipt = receipt_tool.invoke({"order_id": question.text})
        assert isinstance(receipt, Receipt)
        return Answer(text=receipt.status)

    builder = StateGraph(State)
    builder.add_node("run", typed_node(run_tool, state_schema=State))
    builder.add_edge(START, "run")
    builder.add_edge("run", END)
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    traced = trace_graph(builder.compile(), tracer=tracer, name="typed-tool")
    traced.invoke({"question": {"text": "A1"}})
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    tool_span = next(item for item in detail["spans"] if item["kind"] == "tool")
    assert tool_span["metadata"]["output_types"] == ["Receipt"]
    assert tool_span["metadata"]["step"] == "run_tool"
