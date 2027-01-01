from __future__ import annotations

import asyncio
import io
import json
import logging
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, TypedDict

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import (
    ResourceRegistry,
    ScenarioLab,
    TraceColumn,
    TraceLimits,
    Tracer,
    TraceStore,
    TypedGraph,
    tool,
)
from langtyped.evals import (
    Dataset,
    Example,
    Feedback,
    aevaluate,
    evaluate_dataset,
    summary_pass_rate,
)
from langtyped.knowledge import (
    Document,
    EmbeddingSpec,
    FileEmbeddingCache,
    HashEmbedder,
    KnowledgeBase,
    KnowledgeRefresher,
    MemoryIndex,
    ProviderConfigError,
    ProviderEmbedder,
    QdrantIndex,
    Section,
    SqliteDocumentArchive,
    build_document_archive,
)
from langtyped.logging import configure_app_logging, get_logger
from langtyped.mcp import (
    McpAuthMiddleware,
    MCPTraceContext,
    bind_mcp_principal,
    build_mcp_trace_config,
    create_mcp_server,
    current_mcp_claims,
    current_mcp_token,
    mcp_columns,
)
from langtyped.mcp.tracing import McpToolCall
from langtyped.metrics import Metrics, MetricsTracer, create_metrics_router
from langtyped.tools.middleware import ToolLoopMiddleware
from langtyped.tracing import CompositeTracer
from langtyped.web import RequestContextMiddleware


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str
    count: int = 0


# --------------------------------------------------------------------------- #
# Logging / middleware
# --------------------------------------------------------------------------- #
def test_structured_json_logging_and_request_context_middleware() -> None:
    buffer = io.StringIO()
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    try:
        assert (
            configure_app_logging(
                SimpleNamespace(
                    log_level="INFO",
                    log_json=True,
                    log_service="svc",
                    environment="test",
                    app_version="1.2.3",
                ),
                stream=buffer,
            )
            is True
        )
        from langtyped.logging import bind_request_fields

        with bind_request_fields(request_id="req-1", uid="user-1"):
            get_logger("probe").info("hello")
        payload = json.loads(buffer.getvalue().strip().splitlines()[-1])
        assert payload["service"] == "svc"
        assert payload["env"] == "test"
        assert payload["version"] == "1.2.3"
        assert payload["level"] == "Information"
        assert payload["logger"] == "langtyped.app.probe"
        assert payload["request_id"] == "req-1"
        assert payload["uid"] == "user-1"
        assert configure_app_logging(SimpleNamespace(log_level="off")) is False
    finally:
        root.handlers = old_handlers
        root.setLevel(old_level)

    app = FastAPI()
    app.add_middleware(RequestContextMiddleware)

    @app.get("/probe")
    async def probe() -> dict[str, Any]:
        from langtyped.logging import current_request_fields

        return dict(current_request_fields())

    with TestClient(app) as client:
        generated = client.get("/probe")
        assert len(generated.headers["x-request-id"]) == 32
        assert generated.json()["request_id"] == generated.headers["x-request-id"]
        trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
        echoed = client.get(
            "/probe",
            headers={
                "X-Request-Id": "req-abc",
                "traceparent": f"00-{trace_id}-00f067aa0ba902b7-01",
                "X-User-Id": "user-9",
            },
        )
        assert echoed.headers["x-request-id"] == "req-abc"
        fields = echoed.json()
        assert fields["request_id"] == "req-abc"
        assert fields["trace_id"] == trace_id
        assert fields["uid"] == "user-9"


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_metrics_registry_dynamic_metrics_and_router() -> None:
    metrics = Metrics()
    counter = metrics.counter("requests_total", "Requests", labelnames=("status",))
    counter.inc(status="ok")
    gauge = metrics.gauge("in_flight", "In flight")
    gauge.set(2)
    histogram = metrics.histogram("latency_seconds", "Latency", buckets=(0.1, 1.0))
    histogram.observe(0.05)
    histogram.observe(2.0)
    metrics.increment("custom_total", 2.0, kind="x")
    metrics.observe("custom_duration_seconds", 0.3)
    text = metrics.render_prometheus()
    assert 'langtyped_requests_total{status="ok"} 1' in text
    assert "langtyped_in_flight 2" in text
    assert "langtyped_latency_seconds_count" in text
    assert 'langtyped_custom_total{kind="x"} 2' in text
    assert "langtyped_custom_duration_seconds_bucket" in text
    assert metrics.render() == text
    snapshot = metrics.snapshot()
    assert snapshot["langtyped_in_flight"][""] == 2.0
    metrics.reset()
    assert "langtyped_custom_total" not in metrics.render()

    app = FastAPI()
    app.include_router(create_metrics_router(metrics, path="/metrics"))
    with TestClient(app) as client:
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]


# --------------------------------------------------------------------------- #
# Tracing limits / composite / scope / columns
# --------------------------------------------------------------------------- #
def test_tracer_limits_background_composite_scope_and_columns() -> None:
    store = TraceStore(":memory:")
    limits = TraceLimits(max_spans=3, max_llm_calls_per_span=1, max_data_chars=300)
    tracer = Tracer(store, limits=limits, background=True, scope="test:inner")
    with tracer.trace("t", {"x": "y" * 500}, metadata={"session_id": "s1"}) as active:
        for index in range(4):
            with tracer_span(f"llm-{index}", kind="llm"):
                pass
        with tracer_span("tool", kind="tool") as item:
            item.set_output("ok")
    tracer.flush()
    asyncio.run(tracer.aclose())
    traces = store.query_traces(scope="test:inner", session_id="s1")
    assert traces["total"] == 1
    detail = store.get_trace(traces["items"][0]["id"])
    assert detail is not None
    assert len(detail["spans"]) == 2
    assert detail["metadata"]["trace_truncated"] is True
    assert "__langtyped_truncated__" in detail["input"]
    assert len(json.dumps(detail["input"])) <= 500

    # Composite fans out to MetricsTracer and forwards lifecycle hooks.
    metrics = Metrics()
    metrics_tracer = MetricsTracer(metrics)
    composite = CompositeTracer([tracer, metrics_tracer], limits=limits)
    with composite.trace("composite-run", {"q": "hi"}) as active:
        with tracer_span("work", kind="node") as item:
            item.set_output({"ok": True})
        active.set_output({"done": True})

    class _Recorder(Tracer):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[str] = []

        def on_generation_start(self, run_id: str, generation: int) -> None:
            self.calls.append(f"gen:{run_id}:{generation}")

        def on_tool_start(self, tool: str, args: dict[str, Any] | None) -> None:
            self.calls.append(f"tool:{tool}")

    recorder = _Recorder()
    fanout = CompositeTracer([recorder])
    fanout.on_generation_start("r", 2)
    fanout.on_tool_start("search", {})
    assert recorder.calls == ["gen:r:2", "tool:search"]

    # Typed artifact columns via reactifact aliases (agent/type/write/run).
    artifact = McpToolCall(
        tool="search_knowledge", arguments={"q": "x"}
    ).model_dump_json()
    trace_id = store.create_trace("mcp", metadata={"scope": "mcp:test"})
    store.add_span(
        trace_id,
        "mcp",
        kind="tool",
        metadata={
            "writes": [
                {
                    "type": "McpToolCall",
                    "data_type": "McpToolCall",
                    "op_type": "create",
                    "data": artifact,
                }
            ]
        },
    )
    store.finish_trace(trace_id, status="success")
    page = store.query_traces(
        scope="mcp:test",
        columns=[
            TraceColumn(
                label="MCP tool",
                field="tool",
                agent="mcp",
                type=McpToolCall,
                direction="write",
                scope="run",
            )
        ],
    )
    assert page["items"][0]["fields"]["MCP tool"] == "search_knowledge"
    assert mcp_columns()[0].label == "MCP tool"


def tracer_span(name: str, *, kind: str = "node") -> Any:
    from langtyped import span

    return span(name, kind=kind)


# --------------------------------------------------------------------------- #
# MCP generic tools / auth / tracing
# --------------------------------------------------------------------------- #
def _call_mcp_tool(server: Any, name: str, arguments: dict[str, Any]) -> Any:
    async def run() -> Any:
        result = await server.call_tool(name, arguments)
        if isinstance(result, tuple) and len(result) == 2:
            content, structured = result
            if structured is not None:
                return structured
            return content[0].text if content else None
        if isinstance(result, list):
            return result[0].text if result else None
        return result

    return asyncio.run(run())


def test_mcp_generic_tools_tracing_errors_and_auth() -> None:
    @tool(
        name="echo_tool",
        description="Echo a value.",
        max_observation_chars=12000,
        schema_version="1",
    )
    async def echo_tool(value: str, token: str = "") -> str:
        """Echo a value."""
        return "x" * 10_000 if value == "long" else value

    store = TraceStore(":memory:")
    tracer = Tracer(
        store,
        limits=TraceLimits(max_data_chars=1000),
    )
    config = build_mcp_trace_config(
        tracer,
        context=MCPTraceContext(
            scope="mcp:test:inner",
            session_id="mcp:user-1",
            metadata={"app_type": "inner"},
        ),
        max_data_chars=500,
    )
    server = create_mcp_server([echo_tool], name="generic-mcp", tracing=config)
    assert (
        _call_mcp_tool(server, "echo_tool", {"value": "hi", "token": "secret-token"})
        == "hi"
    )
    with bind_mcp_principal(claims={"uid": "user-1"}, verified=True):
        assert current_mcp_token() == ""
        assert current_mcp_claims()["uid"] == "user-1"

    runs = store.query_traces(scope="mcp:test:inner", session_id="mcp:user-1")
    assert runs["total"] == 1
    detail = store.get_trace(runs["items"][0]["id"])
    assert detail is not None
    assert detail["metadata"]["channel"] == "mcp"
    assert detail["metadata"]["mcp_tool"] == "echo_tool"
    span = next(item for item in detail["spans"] if item["name"] == "mcp")
    writes = span["metadata"]["writes"]
    artifact_text = writes[0]["data"]
    assert "secret-token" not in artifact_text
    artifact = McpToolCall.model_validate_json(artifact_text)
    assert artifact.tool == "echo_tool"
    assert artifact.arguments["value"] == "hi"
    assert artifact.arguments["token"] == "[redacted]"
    assert len(artifact_text) <= 500
    fields = store.field_values(detail["id"], mcp_columns())
    assert fields["MCP tool"] == "echo_tool"

    # JSON error result is classified as an error trace.
    @tool(name="bad_tool", description="Return JSON error.")
    def bad_tool() -> str:
        """Return JSON error."""
        return '{"error": "not_configured"}'

    error_server = create_mcp_server([bad_tool], name="bad-mcp", tracing=config)
    _call_mcp_tool(error_server, "bad_tool", {})
    error_runs = store.query_traces(scope="mcp:test:inner", session_id="mcp:user-1")
    statuses = {item["name"]: item["status"] for item in error_runs["items"]}
    assert statuses["bad_tool"] == "error"

    # Tool exception records error and still raises.
    @tool(name="explode_tool", description="Fail.")
    async def explode_tool() -> str:
        """Fail."""
        raise RuntimeError("boom")

    boom_server = create_mcp_server([explode_tool], name="boom-mcp", tracing=config)
    with pytest.raises(Exception, match="boom"):
        _call_mcp_tool(boom_server, "explode_tool", {})

    # Auth middleware: invalid/missing token is 401, valid token binds context.
    app = FastAPI()

    @app.get("/who")
    async def who() -> dict[str, Any]:
        return {"token": current_mcp_token(), "claims": current_mcp_claims()}

    def verifier(token: str) -> dict[str, Any]:
        if token != "good":
            raise PermissionError("bad token")
        return {"uid": "u1"}

    wrapped = McpAuthMiddleware(app, verifier=verifier)
    with TestClient(wrapped) as client:
        assert client.get("/who").status_code == 401
        assert (
            client.get("/who", headers={"Authorization": "Bearer bad"}).status_code
            == 401
        )
        ok = client.get("/who", headers={"Authorization": "Bearer good"})
        assert ok.status_code == 200
        assert ok.json() == {"token": "good", "claims": {"uid": "u1"}}


# --------------------------------------------------------------------------- #
# ToolLoopMiddleware
# --------------------------------------------------------------------------- #
class _InspectingModel(BaseChatModel):
    script: list[AIMessage]
    index: int = 0
    calls: list[list[Any]] = []

    @property
    def _llm_type(self) -> str:
        return "inspecting-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> _InspectingModel:
        return self

    def _generate(
        self,
        messages: list[Any],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        message = (
            self.script[self.index]
            if self.index < len(self.script)
            else AIMessage(content="done")
        )
        self.index += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_tool_loop_middleware_truncates_and_folds_observations() -> None:
    @tool
    def long_tool(value: str) -> str:
        """Return a long observation."""
        return "x" * 100 + value

    calls = [
        {
            "name": "long_tool",
            "args": {"value": str(index)},
            "id": f"call_{index}",
            "type": "tool_call",
        }
        for index in range(3)
    ]
    model = _InspectingModel(
        script=[AIMessage(content="", tool_calls=calls), AIMessage(content="final")]
    )
    middleware = ToolLoopMiddleware(
        max_observation_chars=40,
        keep_recent_observations=1,
    )
    graph = create_agent(
        model,
        tools=[long_tool],
        middleware=[middleware],
        checkpointer=InMemorySaver(),
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="run tools")]},
        {"configurable": {"thread_id": "tool-loop"}},
    )
    assert result["messages"][-1].content == "final"
    assert len(model.calls) == 2
    tool_messages = [
        message for message in model.calls[1] if isinstance(message, ToolMessage)
    ]
    assert len(tool_messages) == 3
    assert "omitted" in str(tool_messages[0].content)
    assert "omitted" in str(tool_messages[1].content)
    assert len(str(tool_messages[2].content)) <= 40


# --------------------------------------------------------------------------- #
# Knowledge archive / embedding spec / Qdrant / refresher
# --------------------------------------------------------------------------- #
def test_document_archive_and_knowledge_base_integration(tmp_path: Any) -> None:
    archive = SqliteDocumentArchive(tmp_path / "archive.sqlite3")
    asyncio.run(
        archive.put(
            "docs",
            Document(
                uri="file://page.md",
                title="Page",
                sections=(Section(heading="Page", body="Body text."),),
                metadata={"sourceUrl": "https://example.test/page", "custom": "kept"},
            ),
        )
    )
    from langtyped.knowledge import ArchiveDocumentStore

    store = ArchiveDocumentStore(archive)
    document = asyncio.run(store.get_document("file://page.md"))
    assert document is not None
    assert document.id == "file://page.md"
    assert document.title == "Page"
    assert "Body text." in document.content
    assert document.metadata["sourceUrl"] == "https://example.test/page"
    assert document.metadata["custom"] == "kept"
    listed = asyncio.run(store.list_documents("docs"))
    assert [item.id for item in listed] == ["file://page.md"]
    asyncio.run(archive.reconcile("docs", []))
    assert asyncio.run(archive.get("file://page.md")) is None
    asyncio.run(archive.aclose())

    kb_archive = SqliteDocumentArchive(tmp_path / "kb.sqlite3")
    kb = KnowledgeBase(
        index=MemoryIndex(),
        embedder=HashEmbedder(dimensions=32),
        archive=kb_archive,
    )
    report = kb.add_markdown(
        uri="file://page.md", text="# Page\n\nBody text about refunds."
    )
    assert report.documents == 1
    archived = asyncio.run(kb_archive.get("file://page.md"))
    assert archived is not None
    assert "Body text about refunds." in archived.content
    assert kb.search("refunds", top_k=2)
    asyncio.run(kb_archive.aclose())

    built = build_document_archive(
        SimpleNamespace(ai_meta_url="", checkpoint_dir=str(tmp_path / "cp"))
    )
    assert isinstance(built, SqliteDocumentArchive)
    asyncio.run(built.aclose())


def test_embedding_spec_provider_embedder_and_file_cache(tmp_path: Any) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        inputs = body["input"]
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [0.1, 0.2]}
                    for index, _text in enumerate(inputs)
                ]
            },
        )

    spec = EmbeddingSpec(
        model="m",
        base_url="http://embed.test/v1",
        api_key="k",
        retry_attempts=2,
        retry_backoff=0.0,
        transport=httpx.MockTransport(handler),
    )
    assert spec.is_configured
    embedder = spec.build_required()
    assert embedder.embed_documents(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    assert embedder.embed_query("q") == [0.1, 0.2]
    wrapped = ProviderEmbedder(embedder, dimensions=2, batch_size=1)
    assert wrapped.embed_documents(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]
    with pytest.raises(Exception, match="dimensional"):
        ProviderEmbedder(embedder, dimensions=3).embed_query("q")

    assert EmbeddingSpec().is_configured is False
    parsed = EmbeddingSpec.from_mapping(
        {"model_name": "m2", "base_url": "http://x", "api_token": "secret"},
        prefix="AI_",
    )
    # prefix requires keys prefixed with AI_
    assert parsed is None
    parsed = EmbeddingSpec.from_mapping(
        {"ai_model_name": "m2", "ai_base_url": "http://x", "ai_api_token": "secret"},
        prefix="AI_",
    )
    assert parsed is not None and parsed.model == "m2" and parsed.api_key == "secret"
    errors: list[str] = []
    assert (
        EmbeddingSpec(provider="custom", model="m").build(
            on_error=lambda reason, exc: errors.append(reason)
        )
        is None
    )
    assert "missing_base_url" in errors
    with pytest.raises(ProviderConfigError):
        EmbeddingSpec(provider="custom", model="m").build_required()

    cache = FileEmbeddingCache(tmp_path / "embed_cache")
    cache.set("k1", [1.0, 2.0])
    assert cache.get("k1") == [1.0, 2.0]
    cache.close()
    reopened = FileEmbeddingCache(tmp_path / "embed_cache")
    assert reopened.get("k1") == [1.0, 2.0]
    reopened.close()


def test_qdrant_index_with_mock_transport() -> None:
    points: dict[str, dict[str, Any]] = {}
    collections: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        parts = [part for part in path.split("/") if part]
        method = request.method
        payload = json.loads(request.content) if request.content else {}
        if len(parts) == 2 and parts[0] == "collections":
            name = parts[1]
            if method == "GET":
                if name not in collections:
                    return httpx.Response(404, json={"status": "not found"})
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "config": {
                                "params": {"vectors": {"size": collections[name]}}
                            },
                            "points_count": len(points),
                        }
                    },
                )
            if method == "PUT":
                collections[name] = payload["vectors"]["size"]
                return httpx.Response(200, json={"result": True})
        if parts[:2] == ["collections", request.url.path.split("/")[2]]:
            pass
        if len(parts) >= 3 and parts[0] == "collections" and parts[2] == "points":
            action = parts[3] if len(parts) > 3 else ""
            if method == "PUT" and not action:
                for point in payload.get("points", []):
                    points[str(point["id"])] = point
                return httpx.Response(200, json={"result": True})
            if action == "scroll":
                source = None
                filt = payload.get("filter") or {}
                must = filt.get("must") if isinstance(filt, Mapping) else None
                if isinstance(must, list):
                    for clause in must:
                        if (
                            isinstance(clause, Mapping)
                            and clause.get("key") == "__source"
                        ):
                            source = (clause.get("match") or {}).get("value")
                matched = [
                    point
                    for point in points.values()
                    if source is None or point["payload"].get("__source") == source
                ]
                return httpx.Response(
                    200,
                    json={"result": {"points": matched, "next_page_offset": None}},
                )
            if action == "delete":
                for pid in payload.get("points", []):
                    points.pop(str(pid), None)
                return httpx.Response(200, json={"result": True})
            if action == "search":
                source = None
                must = ((payload.get("filter") or {}).get("must")) or []
                for clause in must:
                    if isinstance(clause, Mapping) and clause.get("key") == "__source":
                        source = (clause.get("match") or {}).get("value")
                matched = [
                    {
                        "id": pid,
                        "score": 0.9,
                        "payload": point["payload"],
                    }
                    for pid, point in points.items()
                    if source is None or point["payload"].get("__source") == source
                ][: int(payload.get("limit", 5))]
                return httpx.Response(200, json={"result": matched})
        return httpx.Response(404, json={"error": path})

    index = QdrantIndex(
        "http://qdrant.test",
        "knowledge",
        dimensions=2,
        transport=httpx.MockTransport(handler),
    )
    from langtyped.knowledge import Chunk

    chunk = Chunk(
        text="refund policy within 14 days",
        source_uri="docs/refund.md",
        metadata={"title": "Refund", "chunk_index": 0},
    )
    index.upsert_batch([(chunk, [0.1, 0.2], "hash-1")], source_id="docs")
    assert index.count() == 1
    assert index.document_hashes("docs") == {"docs/refund.md": "hash-1"}
    hits = index.search([0.1, 0.2], top_k=3, source_id="docs")
    assert len(hits) == 1
    assert hits[0].source_uri == "docs/refund.md"
    assert hits[0].metadata["title"] == "Refund"
    keyword = index.keyword_search("refund", top_k=3, source_id="docs")
    assert keyword and keyword[0].source_uri == "docs/refund.md"
    assert index.reconcile("docs", {}) == 1
    assert index.count() == 0
    index.close()


def test_knowledge_refresher_single_flight_and_loop() -> None:
    async def run() -> None:
        calls = 0

        async def refresh() -> str:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.02)
            return f"ok{calls}"

        refresher = KnowledgeRefresher(
            refresh, interval_seconds=0.02, run_on_start=True
        )
        results = await asyncio.gather(refresher.refresh(), refresher.refresh())
        assert results == ["ok1", "ok2"]
        assert refresher.last_result == "ok2"
        refresher.start()
        await asyncio.sleep(0.07)
        assert refresher.scheduled
        await refresher.aclose()
        assert refresher.last_error is None

    asyncio.run(run())


# --------------------------------------------------------------------------- #
# ScenarioLab + dataset evals
# --------------------------------------------------------------------------- #
class _Greeter:
    def __init__(self, prefix: str = "hello") -> None:
        self.prefix = prefix

    def greet(self, text: str) -> str:
        return f"{self.prefix}:{text}"


class _ChatState(TypedDict, total=False):
    question: Question
    answer: Answer


def _lab_graph(registry: ResourceRegistry | None = None) -> TypedGraph:
    tg = TypedGraph(_ChatState, registry=registry or ResourceRegistry())

    @tg.typed_node
    def answer(question: Question, greeter: _Greeter) -> Answer:
        return Answer(text=greeter.greet(question.text))

    tg.add_edge(START, "answer").add_edge("answer", END)
    return tg


def test_scenario_lab_resource_faults_and_multi_turn(tmp_path: Any) -> None:
    registry = ResourceRegistry()
    registry.register(_Greeter, _Greeter("hello"))
    tg = _lab_graph(registry)
    lab = ScenarioLab(tg)
    result = asyncio.run(lab.run({"question": {"text": "hi"}}))
    assert result.passed and result.state["answer"] == Answer(text="hello:hi")

    lab.fail_resource(_Greeter, TimeoutError("down"), method="greet", times=1)
    failed = asyncio.run(lab.run({"question": {"text": "hi"}}))
    assert not failed.passed and "down" in (failed.error or "")
    recovered = asyncio.run(lab.run({"question": {"text": "hi"}}))
    assert recovered.passed

    lab.stub_resource(_Greeter, method="greet", returns="stub")
    stubbed = asyncio.run(lab.run({"question": {"text": "hi"}}))
    assert stubbed.passed and stubbed.state["answer"] == Answer(text="stub")

    strict = ScenarioLab(tg, isolate_errors=False)
    strict.fail_resource(_Greeter, RuntimeError("strict boom"))
    with pytest.raises(RuntimeError, match="strict boom"):
        asyncio.run(strict.run({"question": {"text": "hi"}}))

    # Multi-turn scenario shares checkpointer/state.
    counter = TypedGraph(
        _ChatState,
    )

    @counter.typed_node
    def count(question: Question, answer: Answer | None) -> Answer:
        return Answer(
            text=question.text,
            count=(answer.count if answer is not None else 0) + 1,
        )

    counter.add_edge(START, "count").add_edge("count", END)
    turn_lab = ScenarioLab(counter)
    session = turn_lab.scenario(thread_id="t1")
    first = asyncio.run(session.turn({"question": {"text": "one"}}))
    second = asyncio.run(session.turn({"question": {"text": "two"}}))
    assert first.state["answer"].count == 1
    assert second.state["answer"].count == 2


def test_scenario_lab_record_replay_chat_model(tmp_path: Any) -> None:
    class Scripted(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "scripted"

        def _generate(
            self,
            messages: list[Any],
            stop: list[str] | None = None,
            run_manager: Any = None,
            **kwargs: Any,
        ) -> ChatResult:
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="model reply"))]
            )

    registry = ResourceRegistry()
    registry.register(Scripted, Scripted())
    tg = TypedGraph(_ChatState, registry=registry)

    @tg.typed_node
    def answer(question: Question, model: Scripted) -> Answer:
        return Answer(text=str(model.invoke(question.text).content))

    tg.add_edge(START, "answer").add_edge("answer", END)
    path = tmp_path / "calls.jsonl"
    recorded = ScenarioLab(tg, mode="record", recording_path=path)
    result = asyncio.run(recorded.run({"question": {"text": "hi"}}))
    assert result.passed and result.state["answer"] == Answer(text="model reply")
    assert path.exists() and path.read_text().strip()

    replayed = ScenarioLab(tg, mode="replay", recording_path=path)
    replay_result = asyncio.run(replayed.run({"question": {"text": "hi"}}))
    assert replay_result.passed
    assert replay_result.state["answer"] == Answer(text="model reply")
    mismatch = asyncio.run(replayed.run({"question": {"text": "different"}}))
    assert not mismatch.passed and "Replay" in (mismatch.error or "")


def test_dataset_eval_compatibility_api() -> None:
    dataset = Dataset.from_list(
        [
            Example(
                id="e1",
                inputs={"q": "hi"},
                reference_outputs={"answer": "hello"},
            ),
            Example(id="e2", inputs={"q": "bye"}, reference_outputs={"answer": "bye"}),
        ],
        name="qa",
    )
    assert len(dataset) == 2
    assert dataset[0].id == "e1"

    def target(inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        return {"answer": "hello" if inputs["q"] == "hi" else "wrong"}

    async def evaluator(eval_input: Any) -> Feedback:
        ok = (
            eval_input.outputs["answer"]
            == eval_input.example.reference_outputs["answer"]
        )
        return Feedback(key="judge", score=1.0 if ok else 0.0, comment="ok")

    report = asyncio.run(
        aevaluate(
            dataset,
            target,
            {"judge": evaluator},
            summary=[summary_pass_rate(0.6)],
        )
    )
    assert len(report.results) == 2
    assert report.scores["judge"] == 0.5
    assert report.passed({"judge": 0.5}) is True
    assert report.passed({"judge": 1.0}) is False
    assert report.summaries[0]["passed"] is False
    assert "eval report" in report.render()
    with pytest.raises(AssertionError):
        report.assert_passed({"judge": 1.0})

    sync_report = evaluate_dataset(dataset, target, {"judge": evaluator})
    assert sync_report.scores["judge"] == 0.5
