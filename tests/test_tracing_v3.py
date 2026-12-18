from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from fast_assistant import (
    ModelPrice,
    Pricing,
    ResourceRegistry,
    Tracer,
    TraceStore,
    span,
    typed_node,
)
from fast_assistant.tracing import build_otlp_payload, export_otlp
from fast_assistant.tracing.pricing import attach_cost
from fast_assistant.web import create_dashboard_app


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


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


def test_pricing_math_prefix_lookup_and_fallback() -> None:
    price = ModelPrice(
        input_per_million=2.0,
        output_per_million=10.0,
        cache_read_per_million=0.5,
        cache_write_per_million=1.0,
    )
    assert price.cost(
        prompt_tokens=1_000_000,
        completion_tokens=500_000,
        cache_read_tokens=2_000_000,
        cache_write_tokens=1_000_000,
    ) == pytest.approx(2.0 + 5.0 + 1.0 + 1.0)

    pricing = Pricing(
        prices={
            "gpt-4o": ModelPrice(2.0, 10.0),
            "gpt-4o-mini": ModelPrice(0.15, 0.6),
        },
        fallback=ModelPrice(1.0, 3.0),
    )
    assert pricing.price_for("gpt-4o-mini") == ModelPrice(0.15, 0.6)
    assert pricing.price_for("gpt-4o-2024-08-06") == ModelPrice(2.0, 10.0)
    assert pricing.price_for("gpt-4o-mini-preview") == ModelPrice(0.15, 0.6)
    assert pricing.price_for("unknown") == ModelPrice(1.0, 3.0)
    assert pricing.price_for("") == ModelPrice(1.0, 3.0)

    cost = pricing.cost_usd(
        "gpt-4o",
        {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
    )
    assert cost == pytest.approx(0.002 + 0.005)
    assert pricing.cost_usd(
        "gpt-4o", {"input_tokens": 1000, "output_tokens": 500}
    ) == pytest.approx(cost)
    assert pricing.cost_usd("gpt-4o", {"token_usage": {"total_tokens": 10}}) == 0.0

    no_fallback = Pricing({"gpt-4o": ModelPrice(2.0, 10.0)})
    assert no_fallback.cost_usd("unknown-model", {"prompt_tokens": 10}) is None
    assert Pricing.default().cost_usd(
        "gpt-4o-mini-2024", {"prompt_tokens": 1_000_000}
    ) == pytest.approx(0.15)


def test_attach_cost_helper() -> None:
    pricing = Pricing({"m": ModelPrice(1.0, 2.0)})
    original = {"model": "m", "token_usage": {"prompt_tokens": 1_000_000}}
    result = attach_cost(pricing, kind="llm", name="m", metadata=original)
    assert result["cost_usd"] == pytest.approx(1.0)
    assert "cost_usd" not in original
    # Non-LLM spans and missing usage are unchanged.
    assert attach_cost(pricing, kind="tool", name="m", metadata=original) == original
    assert attach_cost(pricing, kind="llm", name="m", metadata={"model": "m"}) == {
        "model": "m"
    }


def test_llm_callback_span_records_cost_and_manual_llm_span() -> None:
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    store = TraceStore(":memory:")
    pricing = Pricing(
        {
            "UsageModel": ModelPrice(2.0, 10.0),
            "my-model": ModelPrice(1.0, 2.0),
        }
    )
    tracer = Tracer(store, pricing=pricing)
    registry = ResourceRegistry()
    registry.register(FakeListChatModel, UsageModel(responses=["hi"]))

    def answer(question: Question, model: FakeListChatModel) -> Answer:
        response = model.invoke(question.text)
        return Answer(text=str(response.content))

    builder = StateGraph(State)
    builder.add_node(
        "answer",
        typed_node(answer, state_schema=State, registry=registry),
    )
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    traced = tracer.wrap(builder.compile(), name="cost-app")
    state = traced.invoke(
        {"question": Question(text="hello")},
        config={"configurable": {"thread_id": "cost-thread"}},
    )
    assert state["answer"] == Answer(text="hi")
    detail = store.get_trace(store.list_traces()[0]["id"])
    assert detail is not None
    llm_span = next(item for item in detail["spans"] if item["kind"] == "llm")
    expected_cost = 3 * 2.0 / 1_000_000 + 5 * 10.0 / 1_000_000
    assert llm_span["metadata"]["cost_usd"] == pytest.approx(expected_cost)
    assert llm_span["metadata"]["token_usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 5,
        "total_tokens": 8,
    }

    manual_store = TraceStore(":memory:")
    manual_tracer = Tracer(manual_store, pricing=pricing)
    with manual_tracer.trace("manual-cost") as active:
        with span(
            "llm-call",
            kind="llm",
            input="prompt",
            metadata={
                "model": "my-model",
                "token_usage": {
                    "prompt_tokens": 1_000_000,
                    "completion_tokens": 500_000,
                },
            },
        ) as item:
            item.set_output("ok")
        active.set_output("done")
    span_item = manual_store.get_trace(manual_store.list_traces()[0]["id"])["spans"][0]
    assert span_item["metadata"]["cost_usd"] == pytest.approx(2.0)


def test_otlp_export_payload_structure_and_http_post() -> None:
    store = TraceStore(":memory:")
    pricing = Pricing({"gpt-4o": ModelPrice(2.0, 10.0)})
    tracer = Tracer(store, pricing=pricing)
    with tracer.trace(
        "demo:invoke", {"q": "hi"}, thread_id="t1", run_id="r1"
    ) as active:
        with span(
            "llm",
            kind="llm",
            input={"messages": [{"role": "human", "content": "hi"}]},
            metadata={
                "model": "gpt-4o",
                "token_usage": {"prompt_tokens": 1000, "completion_tokens": 500},
                "tags": ["unit"],
            },
        ) as item:
            item.set_output("hello")
        active.set_output({"answer": "hello"})

    error_trace_id = tracer.store.create_trace("failed", {"q": "bad"})
    tracer.store.add_span(
        error_trace_id,
        "explode",
        kind="node",
        status="error",
        input={"x": 1},
        error="boom",
        duration_ms=1.0,
    )
    tracer.store.finish_trace(error_trace_id, status="error", error="boom")

    payload = build_otlp_payload(
        [store.get_trace(store.list_traces()[1]["id"])],
        service_name="svc",
        scope_version="test-version",
    )
    resource_spans = payload["resourceSpans"]
    assert len(resource_spans) == 1
    resource_attrs = {
        attr["key"]: attr["value"]
        for attr in resource_spans[0]["resource"]["attributes"]
    }
    assert resource_attrs["service.name"] == {"stringValue": "svc"}
    scope_spans = resource_spans[0]["scopeSpans"][0]
    assert scope_spans["scope"] == {"name": "fast_assistant", "version": "test-version"}
    spans = scope_spans["spans"]
    assert len(spans) == 2
    root, child = spans
    assert len(root["traceId"]) == 32
    assert len(root["spanId"]) == 16
    assert len(child["spanId"]) == 16
    assert child["parentSpanId"] == root["spanId"]
    assert "parentSpanId" not in root
    assert root["name"] == "demo:invoke"
    assert root["status"] == {"code": "STATUS_CODE_OK"}
    assert child["name"] == "llm"
    assert child["status"] == {"code": "STATUS_CODE_OK"}
    child_attrs = {attr["key"]: attr["value"] for attr in child["attributes"]}
    assert child_attrs["fast_assistant.kind"] == {"stringValue": "llm"}
    assert child_attrs["gen_ai.request.model"] == {"stringValue": "gpt-4o"}
    assert child_attrs["gen_ai.usage.input_tokens"] == {"intValue": "1000"}
    assert child_attrs["gen_ai.usage.output_tokens"] == {"intValue": "500"}
    assert child_attrs["fast_assistant.cost_usd"] == {"doubleValue": 0.007}
    assert child_attrs["fast_assistant.output"] == {"stringValue": "hello"}
    assert "fast_assistant.metadata.tags" in child_attrs
    assert all(span["startTimeUnixNano"].isdigit() for span in spans)
    assert all(span["endTimeUnixNano"].isdigit() for span in spans)

    error_payload = build_otlp_payload([store.get_trace(error_trace_id)])
    error_spans = error_payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert error_spans[0]["status"]["code"] == "STATUS_CODE_ERROR"
    assert error_spans[1]["status"]["code"] == "STATUS_CODE_ERROR"
    assert error_spans[1]["status"]["message"] == "boom"
    assert error_spans[1]["parentSpanId"] == error_spans[0]["spanId"]

    captured: list[tuple[str, dict[str, str], Any]] = []

    class CaptureHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            captured.append(
                (self.path, dict(self.headers), json.loads(body.decode("utf-8")))
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        exported = export_otlp(
            store,
            f"http://127.0.0.1:{port}/v1/traces",
            trace_id=store.list_traces(limit=5)[1]["id"],
            headers={"X-Test": "yes"},
            service_name="http-svc",
        )
        assert len(captured) == 1
        path, headers, body = captured[0]
        assert path == "/v1/traces"
        assert headers["X-Test"] == "yes"
        assert headers["Content-Type"] == "application/json"
        assert body == exported
        body_spans = body["resourceSpans"][0]["scopeSpans"][0]["spans"]
        assert {span["name"] for span in body_spans} == {"demo:invoke", "llm"}

        with pytest.raises(KeyError, match="not found"):
            export_otlp(store, f"http://127.0.0.1:{port}/v1/traces", trace_id="missing")
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_sse_live_tail_and_cost_assets() -> None:
    import uvicorn

    store = TraceStore(":memory:")
    tracer = Tracer(store, pricing=Pricing({"m": ModelPrice(1.0, 2.0)}))
    with tracer.trace("first", {"n": 1}) as active:
        active.set_output("ok")

    app = create_dashboard_app(store)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    assert server.started
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/traces") as response:
            html = response.read().decode("utf-8")
        assert "/api/events" in html
        assert "EventSource" in html
        assert "Cost" in html

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/events", timeout=3
        ) as stream:
            assert stream.headers.get("Content-Type", "").startswith(
                "text/event-stream"
            )
            first_line = stream.readline().decode("utf-8")
            assert first_line.startswith("data: ")
            first_event = json.loads(first_line[len("data: ") :])
            assert first_event["changed"] is True
            assert first_event["latest"]["name"] == "first"

            new_trace = tracer.store.create_trace("second", {"n": 2})
            tracer.store.finish_trace(new_trace, status="success")
            latest_event = None
            for _ in range(20):
                line = stream.readline().decode("utf-8")
                if not line:
                    break
                if line.startswith("data: "):
                    latest_event = json.loads(line[len("data: ") :])
                    break
            assert latest_event is not None
            assert latest_event["latest"]["name"] == "second"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
