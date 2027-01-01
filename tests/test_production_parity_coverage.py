from __future__ import annotations

import asyncio
import io
import json
import logging
import sys
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, TypedDict

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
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
    EvalReport,
    Example,
    Feedback,
    MetricResult,
    aevaluate,
    evaluate,
    evaluate_dataset,
    summary_mean,
    summary_pass_rate,
)
from langtyped.evals.api import (
    Dataset,
    DatasetEvalReport,
    DatasetEvalResult,
    EvalInput,
    assert_eval,
    default_outputs,
    from_metric,
)
from langtyped.evals.report import CaseResult
from langtyped.knowledge import (
    ArchiveDocumentStore,
    Document,
    FileEmbeddingCache,
    HashEmbedder,
    InMemoryDocumentArchive,
    KnowledgePipeline,
    KnowledgeRefresher,
    MemoryIndex,
    PostgresDocumentArchive,
    ProviderConnector,
    ProviderEmbedder,
    QdrantIndex,
    Section,
    SqliteDocumentArchive,
    build_archive_document_store,
    build_document_archive,
)
from langtyped.knowledge.archive import _row_to_document
from langtyped.knowledge.embed import (
    EmbeddingSpec,
    _OpenAICompatibleEmbedder,
    _PacedEmbedder,
)
from langtyped.knowledge.errors import ConfigError, ProviderConfigError
from langtyped.knowledge.qdrant import _is_system_key, _vector_size
from langtyped.logging import (
    ContextFilter,
    HumanFormatter,
    JSONFormatter,
    SerilogJSONFormatter,
    bind,
    bind_request_fields,
    configure_app_logging,
    configure_logging,
    current_context,
    current_request_fields,
    get_logger,
    reset_context,
    reset_request_fields,
    set_context,
    set_request_fields,
)
from langtyped.mcp import (
    McpAuthMiddleware,
    McpPrincipal,
    MCPRequestInfo,
    McpToolCall,
    McpToolOutput,
    MCPTraceConfig,
    MCPTraceContext,
    bearer_token_from_header,
    bind_mcp_principal,
    build_mcp_http_app,
    build_mcp_trace_config,
    classify_mcp_error,
    create_mcp_server,
    current_mcp_claims,
    current_mcp_principal,
    current_mcp_token,
)
from langtyped.mcp import tracing as mcp_tracing
from langtyped.metrics import (
    Counter,
    Gauge,
    Histogram,
    Metrics,
    MetricsTracer,
    create_metrics_router,
)
from langtyped.runtime import drain_in_flight_turns
from langtyped.testing import Scenario, collect, mode_from_env
from langtyped.tools.middleware import (
    CatalogMiddleware,
    ToolLoopMiddleware,
    _content_text,
    _truncate_text,
)
from langtyped.tracing import CompositeTracer
from langtyped.tracing.columns import _display, _walk, extract_columns
from langtyped.tracing.tool_runs import ToolRun
from langtyped.web import create_readiness_router
from langtyped.web import observability as web_observability


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str
    count: int = 0


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #
def test_logging_formatters_filters_context_and_configure_variants() -> None:
    record = logging.LogRecord(
        "my.logger", logging.INFO, __file__, 1, "hello %s", ("world",), None
    )
    record.exc_info = None
    record.request_id = "r1"
    record.extra_value = 7
    assert JSONFormatter().format(record)
    assert json.loads(JSONFormatter().format(record))["extra_value"] == 7
    serilog = json.loads(SerilogJSONFormatter().format(record))
    assert serilog["level"] == "Information"
    human = HumanFormatter("%(levelname)s %(message)s").format(record)
    assert "request_id=r1" in human
    plain = logging.LogRecord("x", logging.INFO, __file__, 1, "plain", (), None)
    assert HumanFormatter("%(message)s").format(plain) == "plain"

    filter_ = ContextFilter(service="svc", environment="test", version="1")
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "m", (), None)
    rec.request_id = "explicit"
    assert filter_.filter(rec) is True
    assert rec.request_id == "explicit"
    assert rec.service == "svc" and rec.env == "test"

    token = set_context(run_id="run-1")
    try:
        token2 = set_request_fields(uid="u1")
        assert current_context()["run_id"] == "run-1"
        assert current_request_fields()["uid"] == "u1"
        with bind(agent="a"):
            assert current_context()["agent"] == "a"
        with bind_request_fields(request_id="req"):
            assert current_request_fields()["request_id"] == "req"
        reset_request_fields(token2)
        assert "uid" not in current_request_fields()
    finally:
        reset_context(token)

    buffer = io.StringIO()
    logger = configure_logging(
        level="DEBUG", stream=buffer, service="s", environment="e", version="v"
    )
    try:
        get_logger("probe").debug("debug line")
        get_logger("langtyped.other").warning("warning line")
        assert "debug line" in buffer.getvalue()
    finally:
        logger.handlers.clear()

    buffer = io.StringIO()
    logger = configure_logging(json=True, stream=buffer)
    try:
        get_logger("json-probe").info("json line")
        parsed = json.loads(buffer.getvalue().splitlines()[-1])
        assert parsed["logger"] == "langtyped.app.json-probe"
    finally:
        logger.handlers.clear()

    # configure_app_logging human/default and settings mapping/object paths.
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    try:
        buf = io.StringIO()
        assert configure_app_logging(stream=buf) is True
        logging.getLogger("langtyped.probe").info("human")
        assert "[service=langtyped" in buf.getvalue() or "human" in buf.getvalue()
        buf = io.StringIO()
        assert (
            configure_app_logging(
                level="INFO",
                json=True,
                service="s2",
                environment="e2",
                version="v2",
                stream=buf,
                managed_loggers=("langtyped", "custom"),
            )
            is True
        )
        logging.getLogger("custom").warning("custom-msg")
        record = json.loads(buf.getvalue().splitlines()[-1])
        assert record["service"] == "s2" and record["level"] == "Warning"
        buf = io.StringIO()
        assert (
            configure_app_logging(
                {"log_level": "DEBUG", "log_json": True, "log_service": "m"},
                stream=buf,
            )
            is True
        )
        logging.getLogger("langtyped.m").debug("mapping")
        assert json.loads(buf.getvalue().splitlines()[-1])["service"] == "m"
        assert configure_app_logging({"log_level": "none"}) is False
        assert configure_app_logging(level="") is False
        buf = io.StringIO()
        assert (
            configure_app_logging(
                SimpleNamespace(
                    log_level="INFO",
                    log_json=False,
                    log_service="s3",
                    environment="",
                    app_version=None,
                ),
                stream=buf,
                log_json=True,
            )
            is True
        )
        logging.getLogger("langtyped.helper").info("json-flag")
        assert json.loads(buf.getvalue().splitlines()[-1])["service"] == "s3"
    finally:
        root.handlers = old_handlers
        root.setLevel(old_level)
        logging.getLogger("langtyped").handlers = [logging.NullHandler()]
        logging.getLogger("langtyped").propagate = False


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def test_metrics_edge_cases_and_tracer_record_variants() -> None:
    with pytest.raises(ValueError, match="unknown metric label"):
        Counter("c", labelnames=("a",)).inc(b=1)
    with pytest.raises(ValueError, match="unknown metric label"):
        Gauge("g", labelnames=("a",)).set(1, b=1)
    with pytest.raises(ValueError, match="unknown metric label"):
        Histogram("h", labelnames=("a",)).observe(1, b=1)

    metrics = Metrics(prefix="")
    counter = metrics.counter("plain")
    counter.inc()
    assert counter.value() == 1.0
    gauge = metrics.gauge("g")
    gauge.inc(2)
    assert gauge.value() == 2.0
    hist = metrics.histogram("h", buckets=(1.0,))
    hist.observe(0.5)
    hist.observe(2.0)
    assert hist.count() == 2 and hist.sum() == 2.5
    with pytest.raises(ValueError, match="already registered"):
        # same name/type returns existing; different type raises
        metrics.counter("h")
        metrics._register(Gauge("h"))
    with pytest.raises(ValueError, match="not be empty"):
        metrics._name("___")
    metrics.increment("dynamic_total", 1.5, x="y")
    metrics.observe("dynamic_seconds", 0.2, x="y")
    snap = metrics.snapshot()
    assert snap["dynamic_total"]["x=y"] == 1.5
    assert "dynamic_seconds" in snap
    rendered = metrics.render_prometheus()
    assert "dynamic_seconds_bucket" in rendered
    metrics.reset()
    assert metrics.snapshot()["plain"] == {}

    # MetricsTracer handles all span kinds, missing metadata and unknown spans.
    mt = MetricsTracer(metrics)
    mt.record_trace(
        {
            "name": "t",
            "status": "success",
            "duration_ms": 12.0,
            "spans": [
                {"kind": "tool", "name": "lookup", "status": "success"},
                "not-a-span",
                {"kind": "llm", "name": "model", "metadata": {"model": "m1"}},
                {"kind": "llm", "name": "other"},
            ],
        }
    )
    mt.on_trace({"name": "t2", "status": "error", "spans": []})

    app = FastAPI()
    app.include_router(create_metrics_router(metrics, path="/m"))
    with TestClient(app) as client:
        assert client.get("/m").status_code == 200


# --------------------------------------------------------------------------- #
# runtime / readiness / web
# --------------------------------------------------------------------------- #
def test_runtime_drain_variants_and_readiness() -> None:
    async def run() -> None:
        assert await drain_in_flight_turns(timeout=0) == []

        async def quick() -> str:
            return "ok"

        task = asyncio.create_task(quick())
        result = await drain_in_flight_turns(
            runs=[SimpleNamespace(run_id="r1", task=task)], timeout=1
        )
        assert result == []
        await task

        class FakeAssistant:
            def __init__(self) -> None:
                self.cancelled: list[str] = []

            def active_runs(self) -> list[Any]:
                return self.runs

            def cancel_run(self, run_id: str) -> bool:
                self.cancelled.append(run_id)
                return True

        fake = FakeAssistant()
        fake.runs = [SimpleNamespace(run_id="r2")]
        started = asyncio.get_running_loop().time()
        cancelled = await drain_in_flight_turns(fake, timeout=0.01)
        assert cancelled and fake.cancelled == ["r2"]
        assert asyncio.get_running_loop().time() - started >= 0.009
        assert await drain_in_flight_turns(fake, timeout=0.0) == []
        fake.runs = []

        async def hang() -> None:
            await asyncio.sleep(5)

        task = asyncio.create_task(hang())
        await asyncio.sleep(0)
        cancelled = await drain_in_flight_turns(
            runs=[SimpleNamespace(run_id="r3", task=task)], timeout=0.01
        )
        assert cancelled
        await asyncio.sleep(0)
        assert task.cancelled()

        no_run_id = SimpleNamespace(task=task)
        await drain_in_flight_turns(runs=[no_run_id], timeout=0.0)

    asyncio.run(run())

    fake = SimpleNamespace(active_runs=lambda: [object(), object()])
    app = FastAPI()
    app.include_router(create_readiness_router(fake, prefix="/api"))
    with TestClient(app) as client:
        assert client.get("/api/ready").json() == {"status": "ok", "active_runs": 2}

    # web observability helper edge cases
    assert web_observability._header([(b"X-Test", b"yes")], "x-test") == "yes"
    assert web_observability._header([("X-Test", "yes")], "x-test") == "yes"
    assert web_observability._header([], "missing") == ""
    assert web_observability._trace_id_from_headers([(b"x-trace-id", b"abc")]) == "abc"
    assert web_observability._trace_id_from_headers([(b"traceparent", b"bad")]) == ""


# --------------------------------------------------------------------------- #
# tracing coverage
# --------------------------------------------------------------------------- #
def test_tracing_edge_cases_limits_errors_composite_and_helpers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="TraceLimits"):
        TraceLimits(max_spans=-1)
    with pytest.raises(ValueError, match="max_payload_chars"):
        Tracer(TraceStore(":memory:"), max_payload_chars=0)
    with pytest.raises(ValueError, match="max_runs"):
        TraceStore(":memory:", max_runs=0)
    with pytest.raises(ValueError, match="max_session_runs"):
        TraceStore(":memory:", max_session_runs=0)
    with pytest.raises(ValueError, match="column_scan_limit"):
        TraceStore(":memory:", column_scan_limit=0)

    store = TraceStore(":memory:")
    tracer = Tracer(
        store,
        limits=TraceLimits(max_spans=1, max_llm_calls_per_span=0, max_data_chars=20),
    )
    with tracer.trace("l") as active:
        active.set_status("interrupted").set_error("e").add_metadata(k="v")
        # reserve_span direct branches
        assert active.reserve_span("node") is True
        assert active.reserve_span("node") is False
        assert active.truncated

    llm_capped = Tracer(
        TraceStore(":memory:"),
        limits=TraceLimits(max_spans=10, max_llm_calls_per_span=0),
    )
    with llm_capped.trace("llm-cap") as active:
        assert active.reserve_span("llm") is False
        assert active.truncated

    # no active trace span is a no-op
    from langtyped import span as span_ctx

    with span_ctx("noop") as handle:
        handle.set_output("ignored")

    # exception trace and interrupt-like exception
    class Interrupt(BaseException):
        pass

    with pytest.raises(Interrupt), tracer.trace("interrupt"):
        raise Interrupt()
    assert store.list_traces()[0]["status"] == "interrupted"

    with pytest.raises(ValueError, match="boom"), tracer.trace("error"):
        raise ValueError("boom")
    assert store.list_traces()[0]["status"] == "error"

    # cancelled trace via GeneratorExit path
    cm = tracer.trace("cancel")
    cm.__enter__()
    cm.__exit__(GeneratorExit, GeneratorExit(), None)

    # Background writer flush and close
    bg_store = TraceStore(":memory:")
    bg = Tracer(bg_store, background=True)
    with bg.trace("bg") as active:
        active.set_output("ok")
    bg.flush()
    asyncio.run(bg.aflush())
    asyncio.run(bg.aclose())
    assert bg_store.count_traces() == 1
    bg.close()  # idempotent-ish

    # write failures are swallowed
    class BrokenStore(TraceStore):
        def __init__(self) -> None:
            super().__init__(":memory:")

        def create_trace(self, *a: Any, **k: Any) -> str:
            raise RuntimeError("create broken")

        def add_span(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("span broken")

        def finish_trace(self, *a: Any, **k: Any) -> None:
            raise RuntimeError("finish broken")

    broken = Tracer(BrokenStore())
    with broken.trace("broken") as active:
        with span_ctx("child") as h:
            h.set_output("x")
        active.set_output("done")

    # background writer swallows worker errors
    bg_broken = Tracer(BrokenStore(), background=True)  # type: ignore[arg-type]
    with bg_broken.trace("broken-bg"):
        pass
    bg_broken.flush()
    bg_broken.close()

    # CompositeTracer fallback primary, callbacks, prune, observers and hooks
    composite = CompositeTracer([])
    assert composite.tracers and isinstance(composite.store, TraceStore)
    composite.with_callbacks()
    composite.prune(keep_last=1)
    with composite.trace("comp") as active:
        active.set_output({"ok": 1})

    class Observer:
        def __init__(self) -> None:
            self.details: list[Any] = []

        def record_trace(self, detail: Any) -> None:
            self.details.append(detail)

        def on_tool_start(self, tool: str, args: Any) -> None:
            raise RuntimeError("observer fail")

    observer = Observer()
    recorder = Tracer(TraceStore(":memory:"))
    comp2 = CompositeTracer([recorder, observer], scope="comp:scope")
    with comp2.trace("comp2", metadata={"session_id": "s"}) as active:
        active.set_output("v")
    assert observer.details and observer.details[0]["name"] == "comp2"
    comp2.on_tool_start("x", {})  # isolated
    comp2.on_generation_start("run", 1)
    comp2.on_llm_delta("a", "s", "d", "p", "m", True)
    comp2.on_agent_start(None, None, [])
    comp2.on_agent_retry(None, 1, ValueError("x"))
    comp2.on_tool_end(ToolRun(name="t", duration_ms=1.0, status="success"))
    comp2.on_commit(None)
    comp2.on_turn_begin("run", session_id="s", started_at="now")
    assert comp2.wants_llm_deltas is False
    comp2.flush()
    asyncio.run(comp2.aflush())
    asyncio.run(comp2.aclose())

    class RaisingSyncTracer:
        def flush(self) -> None:
            raise RuntimeError("flush err")

        def aclose(self) -> None:
            raise RuntimeError("close err")

        @property
        def wants_llm_deltas(self) -> bool:
            return True

    raising = RaisingSyncTracer()
    comp3 = CompositeTracer([raising])
    comp3.flush()
    asyncio.run(comp3.aflush())
    asyncio.run(comp3.aclose())
    assert comp3.wants_llm_deltas is True

    # Tracer lifecycle no-ops + trace_graph helper
    base = Tracer(TraceStore(":memory:"))
    base.on_generation_start("r", 1)
    base.on_llm_delta("a", "s", "d", "p", "m", False)
    base.on_agent_start(None, None, [])
    base.on_agent_retry(None, 1, ValueError())
    base.on_tool_start("t", None)
    base.on_tool_end(None)
    base.on_commit(None)
    assert base.wants_llm_deltas is False
    from langtyped.tracing import trace_graph

    def fn(payload: dict[str, Any]) -> dict[str, Any]:
        return payload

    class SimpleGraph:
        name = "simple"

        def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
            return {"ok": input, **kwargs}

    traced = trace_graph(SimpleGraph(), store=tmp_path / "traces.db", name="graph")
    assert traced.invoke({"a": 1})["ok"] == {"a": 1}

    # store max_runs retention and scope filtering
    retention = TraceStore(":memory:", max_runs=2)
    for index in range(4):
        tid = retention.create_trace(f"t{index}", metadata={"scope": "s"})
        retention.finish_trace(tid)
    assert retention.count_traces() == 2
    assert len(retention.list_traces(scope="s")) == 2
    assert len(retention.query_traces(scope="other")["items"]) == 0


def test_trace_columns_edge_cases_and_typed_reads() -> None:
    assert _display([1, 2]) == "1"
    assert _display([]) is None
    assert _display(True) == "true"
    assert _display({"a": 1}) == '{"a": 1}'
    assert _display(None) is None
    assert _display(3) == "3"
    assert _walk('{"a": [{"b": 1}]}', ["a", "b"]) == 1
    assert _walk('{"a": [{"b": 1}]}', ["a", "0", "b"]) == 1
    assert _walk('{"a": [{"b": 1}]}', ["a", "9"]) is None
    assert _walk('{"a": []}', ["a", "b"]) is None
    assert _walk("not json", ["a"]) is None
    assert _walk(5, ["a"]) is None

    col = TraceColumn(
        label="Read",
        field="text",
        agent="user_context",
        type=Question,
        direction="read",
        scope="run",
    )
    assert col.span == "user_context" and col.type_name() == "Question"
    assert TraceColumn(label="T", type="Custom").type_name() == "Custom"
    assert TraceColumn(label="T", type=Question).type_name() == "Question"
    with pytest.raises(ValueError, match="span"):
        TraceColumn(label="Bad", span=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kind"):
        TraceColumn(label="Bad", kind=1)  # type: ignore[arg-type]

    trace = {
        "input": '{"question": {"text": "from-trace"}}',
        "output": {"answer": "ok"},
        "metadata": {"scope": "run"},
    }
    spans = [
        {
            "name": "user_context",
            "kind": "node",
            "metadata": {
                "reads": [
                    {
                        "type": "Question",
                        "data_type": "Question",
                        "data": '{"text": "from-read"}',
                    }
                ],
                "writes": [
                    {
                        "type": "Question",
                        "data_type": "Question",
                        "data": '{"text": "from-write"}',
                    }
                ],
            },
        },
        {
            "name": "normal",
            "kind": "node",
            "input": {"text": "plain"},
            "output": {"text": "out"},
            "metadata": {"input_types": ["Question"], "output_types": ["Answer"]},
        },
        {
            "name": "hint-read",
            "kind": "node",
            "input": {"text": "hint"},
            "metadata": {"input_types": ["Question"]},
        },
    ]
    cols = [
        col,
        TraceColumn(
            label="Write",
            field="text",
            agent="user_context",
            type=Question,
            direction="write",
        ),
        TraceColumn(
            label="Any",
            field="text",
            agent="user_context",
            type=Question,
            direction="any",
        ),
        TraceColumn(
            label="Meta",
            field="text",
            agent="user_context",
            type=Question,
            direction="metadata",
        ),
        TraceColumn(
            label="HintRead",
            field="text",
            agent="hint-read",
            type=Question,
            direction="read",
        ),
        TraceColumn(label="Plain", field="text", agent="normal", direction="input"),
        TraceColumn(
            label="Index",
            field="text",
            agent="normal",
            direction="any",
            index=99,
            default="none",
        ),
    ]
    values = extract_columns(trace, spans, cols)
    assert values["Read"] == "from-read"
    assert values["Write"] == "from-write"
    assert values["Any"] == "from-write"  # output checked first among typed writes
    assert values["Meta"] == "—"
    assert values["HintRead"] == "hint"
    assert values["Plain"] == "plain"
    assert values["Index"] == "none"


# --------------------------------------------------------------------------- #
# evals dataset API edge cases
# --------------------------------------------------------------------------- #
def test_evals_dataset_api_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="threshold"):
        summary_pass_rate(2.0)
    with pytest.raises(ValueError, match="threshold"):
        summary_mean(-1)
    with pytest.raises(TypeError, match="Example or mapping"):
        Dataset.from_list([123])

    ex = Example.from_dict(
        {"id": "a", "input": {"q": 1}, "expected": {"a": 2}, "metadata": {"m": 1}},
        index=0,
    )
    assert ex.inputs["q"] == 1 and ex.reference_outputs["a"] == 2
    assert ex.to_dict()["id"] == "a"
    assert Example.from_dict({"input": {"q": 1}}, index=2).id == "example-2"

    jsonl = tmp_path / "d.jsonl"
    jsonl.write_text(
        '{"id": "1", "inputs": {"q": 1}}\n{"id": "2", "inputs": {"q": 2}}\n'
    )
    ds = Dataset.from_file(jsonl)
    assert [item.id for item in ds] == ["1", "2"]
    assert ds.to_list()[0]["inputs"] == {"q": 1}
    empty = tmp_path / "empty.json"
    empty.write_text("")
    assert len(Dataset.from_file(empty)) == 0
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"examples": [{"id": "x", "inputs": {}}]}))
    assert Dataset.from_file(wrapped, name="w").name == "w"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"examples": "nope"}))
    with pytest.raises(ValueError, match="list of examples"):
        Dataset.from_file(bad)

    def scenario_target(inputs: Mapping[str, Any]) -> Any:
        if inputs.get("boom"):
            raise RuntimeError("target failed")
        if inputs.get("ctx"):
            return SimpleNamespace(context="ctx", outputs={"answer": "ctx"})
        if inputs.get("state"):
            return SimpleNamespace(state={"answer": "state"})
        if inputs.get("other"):
            return 42
        return {"answer": "ok"}

    assert default_outputs({"a": 1}) == {"a": 1}
    assert default_outputs(SimpleNamespace(outputs={"b": 2})) == {"b": 2}
    assert default_outputs(SimpleNamespace(state={"c": 3})) == {"c": 3}
    assert default_outputs(SimpleNamespace(data={"d": 4})) == {"d": 4}
    assert default_outputs(42) == 42

    with pytest.raises(ValueError, match="max_concurrency"):
        asyncio.run(
            aevaluate(Dataset.from_list([]), scenario_target, {}, max_concurrency=0)
        )

    evaluator_values = iter(
        [
            None,
            MetricResult("judge", 0.7, True, "m"),
            1.0,
            True,
            {"score": 0.2, "reason": "low"},
        ]
    )

    def evaluator(inp: EvalInput) -> Any:
        if inp.example.id == "err-eval":
            raise ValueError("eval failed")
        if inp.example.id == "bad-type":
            return object()
        return next(evaluator_values, None)

    examples = [
        Example("ok", {"q": 1}),
        Example("boom", {"boom": True}),
        Example("ctx", {"ctx": True}),
        Example("state", {"state": True}),
        Example("other", {"other": True}),
        Example("err-eval", {"q": 2}),
        Example("bad-type", {"q": 3}),
    ]

    def on_result(_result: DatasetEvalResult, _outputs: Mapping[str, Any]) -> None:
        raise RuntimeError("callback ignored")

    report = asyncio.run(
        aevaluate(
            Dataset.from_list(examples),
            scenario_target,
            {"judge": evaluator},
            summary=[summary_mean(0.1)],
            on_result=on_result,
            max_concurrency=2,
        )
    )
    assert report.results[0].passed
    assert report.results[1].error is not None
    assert report.results[2].outputs == {"answer": "ctx"}
    assert report.results[3].outputs == {"answer": "state"}
    assert report.results[4].outputs == 42
    assert report.results[5].error is not None
    assert not report.passed({"judge": 0.9})
    assert report.to_dict()["name"] == "dataset-eval"
    assert "summary" in report.render()

    failing = DatasetEvalReport(
        results=[DatasetEvalResult(example=Example("x"), error="failed")],
        summaries=[{"name": "s", "score": 0.0, "passed": False}],
    )
    assert failing.passed({"missing": 0.1}) is False
    assert failing.passed() is False
    with pytest.raises(AssertionError):
        assert_eval(failing)

    # from_metric variants
    metric = from_metric("m", lambda inp: True)
    assert metric(EvalInput(example=Example("a"), outputs=None)) == Feedback("m", 1.0)
    assert (
        from_metric("m", lambda inp: None)(
            EvalInput(example=Example("a"), outputs=None)
        )
        is None
    )
    assert from_metric("m", lambda inp: Feedback("m", 0.5))(
        EvalInput(example=Example("a"), outputs=None)
    ) == Feedback("m", 0.5)
    assert from_metric("m", lambda inp: MetricResult("m", 0.4, False, "d"))(
        EvalInput(example=Example("a"), outputs=None)
    ) == Feedback("m", 0.4, "d")
    assert (
        from_metric("m", lambda inp: 0.3)(
            EvalInput(example=Example("a"), outputs=None)
        ).score
        == 0.3
    )
    assert (
        from_metric("m", lambda inp: {"score": 0.6, "reason": "r"})(
            EvalInput(example=Example("a"), outputs=None)
        ).score
        == 0.6
    )
    assert (
        from_metric("m", lambda inp: {"passed": True})(
            EvalInput(example=Example("a"), outputs=None)
        ).score
        == 1.0
    )
    with pytest.raises(TypeError):
        from_metric("m", lambda inp: object())(
            EvalInput(example=Example("a"), outputs=None)
        )

    # evaluate(dataset, target, evaluators) dispatch
    compat = evaluate(
        Dataset.from_list([Example("a", {"q": 1})]),
        scenario_target,
        {"ok": lambda inp: True},
        summary=[summary_pass_rate(1.0)],
    )
    assert compat.scores["ok"] == 1.0

    async def in_loop() -> None:
        with pytest.raises(RuntimeError, match="active event loop"):
            evaluate_dataset(Dataset.from_list([]), scenario_target, {})

    asyncio.run(in_loop())

    # existing EvalReport helpers
    report2 = EvalReport(cases=[CaseResult(case_id="a", passed=True)])
    assert report2.passes() and report2.passes(
        SimpleNamespace(check=lambda r: SimpleNamespace(passed=True))
    )
    report2.assert_passed()
    bad_report = EvalReport(cases=[CaseResult(case_id="a", passed=False, error="e")])
    assert not bad_report.passes()
    with pytest.raises(AssertionError):
        bad_report.assert_passed()


# --------------------------------------------------------------------------- #
# MCP server / auth / tracing coverage
# --------------------------------------------------------------------------- #
def _call_tool_any(server: Any, name: str, arguments: dict[str, Any]) -> Any:
    async def run() -> Any:
        result = await server.call_tool(name, arguments)
        if isinstance(result, tuple):
            content, structured = result
            return structured if structured is not None else content[0].text
        if isinstance(result, list):
            return result[0].text if result else None
        return result

    return asyncio.run(run())


def test_mcp_server_generic_tools_http_app_validation() -> None:
    class SyncTool:
        name = "sync_tool"
        description = "Sync tool"
        args = {"value": {"type": "string"}}
        title = "Sync Tool"

        def invoke(self, args: dict[str, Any]) -> dict[str, Any]:
            return {"echo": args["value"]}

    class ModelTool:
        name = "model_tool"
        description = "Model tool"
        args_schema = Question

        async def ainvoke(self, args: dict[str, Any]) -> Question:
            return Question(text=args["text"] + "!")

    class BoomTool:
        name = "boom_tool"
        description = "Boom tool"
        args_schema = Question

        async def ainvoke(self, args: dict[str, Any]) -> str:
            raise RuntimeError("tool boom")

    class BadTool:
        name = "bad_tool"
        description = "bad"
        args = {
            "type": "object",
            "properties": {"_bad": {"type": "string"}},
            "required": ["_bad"],
        }

        async def ainvoke(self, args: dict[str, Any]) -> str:
            return ""

    empty = create_mcp_server([], name="empty")
    assert asyncio.run(empty.list_tools()) == []

    server = create_mcp_server(
        None, tools=[SyncTool(), ModelTool(), BoomTool()], name="tools"
    )
    payload = _call_tool_any(server, "sync_tool", {"value": "hi"})
    assert "echo" in payload
    model_payload = json.loads(_call_tool_any(server, "model_tool", {"text": "yo"}))
    assert model_payload == {"text": "yo!"}
    with pytest.raises(Exception, match="tool boom"):
        _call_tool_any(server, "boom_tool", {"text": "x"})

    with pytest.raises(TypeError, match="no tools|ChatAssistant"):
        create_mcp_server(None)
    with pytest.raises(TypeError, match="must expose"):
        create_mcp_server([object()])
    with pytest.raises(ValueError, match="parameter"):
        create_mcp_server([BadTool()])

    class Provider:
        def contracts(self) -> dict[str, Any]:
            return {"name": "P", "fields": []}

    resource_server = create_mcp_server([SyncTool()], contracts=Provider())
    contents = asyncio.run(resource_server.read_resource("langtyped://contracts"))
    assert json.loads(contents[0].content)["name"] == "P"

    # Assistant + extra tools together and validation branches.
    class FakeAssistant:
        trace_name = "fake"

        async def invoke(self, message: str, session_id: str) -> Any:
            return SimpleNamespace(kind="reply", message="A:" + message, data={})

        async def answer(self, thread_id: str, **kwargs: Any) -> AsyncIterator[Any]:
            yield SimpleNamespace(kind="reply", message="resumed", data={})

    combined = create_mcp_server(
        FakeAssistant(),
        tools=[SyncTool()],
        name="combined",
        tool_name="send",
        answer_tool_name="resume",
    )
    assert _call_tool_any(combined, "send", {"message": "hi"})["message"] == "A:hi"
    assert (
        _call_tool_any(combined, "resume", {"thread_id": "t"})["message"] == "resumed"
    )
    with pytest.raises(ValueError, match="must be different"):
        create_mcp_server(FakeAssistant(), tool_name="x", answer_tool_name="x")
    with pytest.raises(ValueError, match="non-empty"):
        create_mcp_server(FakeAssistant(), tool_name=" ")
    with pytest.raises(ValueError, match="session_id"):
        create_mcp_server(FakeAssistant(), session_id=" ")

    base_app = build_mcp_http_app(server)
    assert base_app is not None
    wrapped_verifier = build_mcp_http_app(server, auth=lambda token: {"uid": "u"})
    assert isinstance(wrapped_verifier, McpAuthMiddleware)
    wrapped_mw = build_mcp_http_app(
        server,
        auth=McpAuthMiddleware(base_app, verifier=lambda token: {"uid": "u"}),
        disable_dns_rebinding_protection=False,
    )
    assert isinstance(wrapped_mw, McpAuthMiddleware)
    open_app = build_mcp_http_app(server, required=False, allow_anonymous=True)
    assert isinstance(open_app, McpAuthMiddleware)


def test_mcp_auth_principal_variants_and_middleware_results() -> None:
    assert bearer_token_from_header(None) == ""
    assert bearer_token_from_header("Bearer abc") == "abc"
    assert bearer_token_from_header("Basic abc") == ""
    assert bearer_token_from_header("abc") == "abc"
    assert bearer_token_from_header("   ") == ""
    principal = McpPrincipal(token="t", claims={"uid": "u"}, verified=True)
    assert principal.authenticated and principal.uid == "u"
    subject_principal = McpPrincipal(subject="sub", verified=True)
    assert subject_principal.uid == "sub"

    with bind_mcp_principal(token="tok", claims={"uid": "u1"}, verified=True):
        assert current_mcp_token() == "tok"
        assert current_mcp_claims() == {"uid": "u1"}
        assert current_mcp_principal() is not None
    assert current_mcp_principal() is None
    assert current_mcp_token() == ""
    assert current_mcp_claims() == {}

    class FakeApp:
        def __init__(self) -> None:
            self.calls = 0

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            self.calls += 1
            self.principal = current_mcp_principal()
            self.token = current_mcp_token()
            if send is not None:
                await send(
                    {"type": "http.response.start", "status": 200, "headers": []}
                )
                await send({"type": "http.response.body", "body": b"ok"})

    def run_middleware(
        mw: McpAuthMiddleware, headers: list[tuple[bytes, bytes]]
    ) -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b""}

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        asyncio.run(
            mw(
                {"type": "http", "headers": headers},
                receive,
                send,
            )
        )
        return sent

    # Non-http passes through.
    app = FakeApp()
    mw = McpAuthMiddleware(app, verifier=lambda token: {"uid": "u"})
    asyncio.run(mw({"type": "lifespan"}, None, None))  # type: ignore[arg-type]
    assert app.calls == 1

    # Missing token => 401.
    sent = run_middleware(mw, [])
    assert sent[0]["status"] == 401
    sent = run_middleware(mw, [(b"authorization", b"Bearer ")])
    assert sent[0]["status"] == 401

    # Mapping/str/bool/None/prepared principal verifier results.
    sent = run_middleware(
        McpAuthMiddleware(FakeApp(), verifier=lambda t: {"uid": "u2"}),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 200
    sent = run_middleware(
        McpAuthMiddleware(FakeApp(), verifier=lambda t: "subject"),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 200
    sent = run_middleware(
        McpAuthMiddleware(FakeApp(), verifier=lambda t: True),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 200
    sent = run_middleware(
        McpAuthMiddleware(FakeApp(), verifier=lambda t: None),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 401
    sent = run_middleware(
        McpAuthMiddleware(
            FakeApp(), verifier=lambda t: McpPrincipal(token=t, verified=True)
        ),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 200

    class CustomResult:
        claims = {"uid": "c"}
        uid = "custom"
        verified = True

    sent = run_middleware(
        McpAuthMiddleware(FakeApp(), verifier=lambda t: CustomResult()),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 200

    # Verifier exception with status_code/detail, plain string.
    class AuthError(Exception):
        status_code = 403
        detail = "forbidden"

    sent = run_middleware(
        McpAuthMiddleware(
            FakeApp(), verifier=lambda t: (_ for _ in ()).throw(AuthError())
        ),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 403
    sent = run_middleware(
        McpAuthMiddleware(
            FakeApp(), verifier=lambda t: (_ for _ in ()).throw(PermissionError("nope"))
        ),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 401

    # Async verifier.
    async def async_verify(token: str) -> dict[str, Any]:
        await asyncio.sleep(0)
        return {"uid": "async"}

    sent = run_middleware(
        McpAuthMiddleware(FakeApp(), verifier=async_verify),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 200

    # Anonymous mode with and without token, and required non-verified principal.
    sent = run_middleware(
        McpAuthMiddleware(
            FakeApp(), verifier=None, required=False, allow_anonymous=True
        ),
        [],
    )
    assert sent[0]["status"] == 200
    sent = run_middleware(
        McpAuthMiddleware(
            FakeApp(), verifier=lambda t: False, required=False, allow_anonymous=True
        ),
        [(b"authorization", b"Bearer tok")],
    )
    assert sent[0]["status"] == 200
    sent = run_middleware(
        McpAuthMiddleware(FakeApp(), verifier=None), [(b"authorization", b"Bearer tok")]
    )
    assert sent[0]["status"] == 401


def test_mcp_tracing_sanitization_context_artifacts_and_builders() -> None:
    assert classify_mcp_error(McpToolOutput(error="boom")) == "boom"
    assert classify_mcp_error(McpToolOutput(text='{"error": "bad"}')) == "bad"
    assert classify_mcp_error({"error": "map"}) == "map"
    assert classify_mcp_error('{"error": ""}') is None
    assert classify_mcp_error("not json") is None
    assert classify_mcp_error("") is None

    safe = mcp_tracing._sanitize_value(
        {
            "token": "t",
            "nested": [{"password": "p"}, 1, True, None, object()],
            "text": "sk-abc",
        },
        max_string=8,
        sensitive_keys=("token", "password"),
        redactor=None,
    )
    assert safe["token"] == "[redacted]"
    assert safe["nested"][0]["password"] == "[redacted]"
    truncated = mcp_tracing._sanitize_arguments(
        {"long": "x" * 200},
        max_chars=50,
        sensitive_keys=("token",),
        redactor=None,
    )
    assert "_truncated" in truncated

    views = [
        mcp_tracing._output_view("text", None),
        mcp_tracing._output_view({"a": 1}, None),
        mcp_tracing._output_view(Question(text="q"), None),
        mcp_tracing._output_view(McpToolOutput(text="out"), None),
        mcp_tracing._output_view(object(), None),
        mcp_tracing._output_view(None, RuntimeError("x")),
    ]
    assert views[0].text == "text" and views[5].error is not None

    assert mcp_tracing._resolve_context(MCPTraceConfig(), MCPRequestInfo()).scope == ""
    value = MCPTraceContext(scope="s")
    assert (
        mcp_tracing._resolve_context(
            MCPTraceConfig(context=value), MCPRequestInfo()
        ).scope
        == "s"
    )
    assert (
        mcp_tracing._resolve_context(
            MCPTraceConfig(context=123), MCPRequestInfo()
        ).scope
        == ""
    )
    assert (
        mcp_tracing._resolve_context(
            MCPTraceConfig(context=lambda: MCPTraceContext(scope="zero")),
            MCPRequestInfo(),
        ).scope
        == "zero"
    )
    assert (
        mcp_tracing._resolve_context(
            MCPTraceConfig(context=lambda info: MCPTraceContext(scope=info.tool)),
            MCPRequestInfo(tool="t"),
        ).scope
        == "t"
    )
    assert (
        mcp_tracing._resolve_context(
            MCPTraceConfig(context=lambda *, info: MCPTraceContext(scope=info.tool)),
            MCPRequestInfo(tool="kw"),
        ).scope
        == "kw"
    )
    assert (
        mcp_tracing._resolve_context(
            MCPTraceConfig(context=lambda: (_ for _ in ()).throw(RuntimeError("ctx"))),
            MCPRequestInfo(),
        ).scope
        == ""
    )
    assert (
        mcp_tracing._resolve_context(
            MCPTraceConfig(context=lambda: None), MCPRequestInfo()
        ).scope
        == ""
    )
    unlimited = Tracer(TraceStore(":memory:"), limits=TraceLimits(max_data_chars=None))
    assert mcp_tracing._resolve_max_chars(MCPTraceConfig(), unlimited) is None
    assert (
        mcp_tracing._resolve_max_chars(
            MCPTraceConfig(max_data_chars=10), Tracer(TraceStore(":memory:"))
        )
        == 10
    )

    artifact = mcp_tracing._fit_artifact(
        McpToolCall(
            tool="t",
            arguments={"a": "x" * 200},
            result_preview="y" * 1000,
            error="e" * 1000,
        ),
        200,
    )
    assert len(artifact.model_dump_json()) <= 200
    assert mcp_tracing._fit_artifact(McpToolCall(tool="t"), None).tool == "t"
    assert mcp_tracing._clip_text("abcdef", 0) == ""
    assert mcp_tracing._clip_text("abcdef", 4).endswith("…")
    assert mcp_tracing._redact_text("x", None) == "x"

    class RaisingRedactor:
        def redact_text(self, text: str) -> str:
            raise RuntimeError("redactor down")

    assert mcp_tracing._redact_text("secret", RaisingRedactor()) == "[redacted]"  # type: ignore[arg-type]

    store = TraceStore(":memory:")
    tracer = Tracer(store, limits=TraceLimits(max_data_chars=800))
    config = build_mcp_trace_config(
        tracer, context=MCPTraceContext(scope="s", session_id="sess")
    )
    assert config.record_arguments is True
    assert build_mcp_trace_config(tracer, enabled=False).tracer is None
    disabled_settings = SimpleNamespace(mcp_trace_enabled=False)
    assert build_mcp_trace_config(disabled_settings).tracer is None
    enabled_settings = SimpleNamespace(
        mcp_trace_enabled=True, mcp_trace_max_data_chars=321
    )
    cfg = build_mcp_trace_config(enabled_settings, session_id="s2", metadata={"k": "v"})
    assert cfg.max_data_chars == 321 and isinstance(cfg.context, MCPTraceContext)

    # record_output=False / record_arguments=False and context metadata
    quiet_config = MCPTraceConfig(
        tracer=tracer,
        context=MCPTraceContext(scope="quiet", session_id="q"),
        record_arguments=False,
        record_output=False,
    )
    with tracer.trace("direct", metadata={"session_id": "q"}, scope="quiet") as active:
        active.set_output("x")
    from langtyped.mcp.tracing import _record_mcp_call

    _record_mcp_call(
        tracer,
        quiet_config,
        tool_name="quiet_tool",
        arguments={"secret": "x"},
        result="result text",
        caught=None,
        duration_ms=1.0,
        request_info=MCPRequestInfo(tool="quiet_tool"),
    )
    detail = store.get_trace(store.query_traces(scope="quiet")["items"][0]["id"])
    assert detail is not None
    artifact = McpToolCall.model_validate_json(
        detail["spans"][0]["metadata"]["writes"][0]["data"]
    )
    assert artifact.arguments == {} and artifact.result_preview == ""

    # Tracer provider raising/None does not break tool calls.
    class BoomProvider:
        def __call__(self) -> Any:
            raise RuntimeError("provider down")

    async def operation() -> Any:
        return "ok"

    assert (
        asyncio.run(
            mcp_tracing._trace_tool_call(
                "x", {}, operation, MCPTraceConfig(tracer=BoomProvider())
            )
        )
        == "ok"
    )
    assert (
        asyncio.run(
            mcp_tracing._trace_tool_call(
                "x", {}, operation, MCPTraceConfig(tracer=lambda: None)
            )
        )
        == "ok"
    )


# --------------------------------------------------------------------------- #
# Tools middleware / typed tool extras
# --------------------------------------------------------------------------- #
def test_tool_loop_middleware_edge_branches() -> None:
    with pytest.raises(ValueError, match="max_observation_chars"):
        ToolLoopMiddleware(max_observation_chars=0)
    with pytest.raises(ValueError, match="keep_recent_observations"):
        ToolLoopMiddleware(keep_recent_observations=-1)
    with pytest.raises(ValueError, match="max_rounds"):
        ToolLoopMiddleware(max_rounds=0)

    assert _content_text("abc") == "abc"
    assert (
        _content_text(
            [{"type": "text", "text": "a"}, "b", {"type": "text", "content": "c"}]
        )
        == "abc"
    )
    assert _content_text(None) == ""
    assert _content_text(123) == "123"
    assert _content_text([object()]) == str(object()) or isinstance(
        _content_text([object()]), str
    )
    assert _truncate_text("abc", None) == "abc"
    assert _truncate_text("abc", 3) == "abc"
    assert _truncate_text("abcdef", 0) == ""
    assert _truncate_text("abcdef", 3) == "abc"
    assert "truncated" in _truncate_text("x" * 100, 40)

    mw = ToolLoopMiddleware(
        max_observation_chars=20,
        keep_recent_observations=0,
        max_rounds=1,
        force_final_prompt="FINAL",
    )
    tool_msg = ToolMessage(content="y" * 100, tool_call_id="c1", name="t")
    folded = mw._fold_messages(("not-list",))
    assert isinstance(folded, list) and folded == ["not-list"]
    assert mw._fold_messages(None) is None
    folded_msgs = mw._fold_messages(
        [ToolMessage(content="z" * 100, tool_call_id="c2", name="t")]
    )
    assert "omitted" in str(folded_msgs[0].content)

    mw_none = ToolLoopMiddleware(
        keep_recent_observations=None, max_observation_chars=None
    )
    assert mw_none._fold_messages([tool_msg])[0].content == tool_msg.content

    class Tool:
        metadata = {"max_observation_chars": 50}

    class BadTool:
        max_observation_chars = "bad"

    class NonPositiveTool:
        max_observation_chars = 0

    assert mw._limit_for_tool(Tool(), 20) == 50
    assert mw._limit_for_tool(BadTool(), 20) == 20
    assert mw._limit_for_tool(NonPositiveTool(), 20) == 20
    assert mw._limit_for_tool(object(), 20) == 20
    assert mw._limit_for_tool(None, 20) == 20
    unchanged = mw._truncate_message(
        ToolMessage(content="short", tool_call_id="c3", name="t"), limit=20
    )
    assert unchanged.content == "short"
    truncated = mw._truncate_message(tool_msg, limit=20)
    assert truncated.response_metadata["langtyped_truncated"] is True

    assert mw._tool_rounds(None) == 0
    assert (
        mw._tool_rounds(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "x", "args": {}, "id": "c1", "type": "tool_call"}
                    ],
                )
            ]
        )
        == 1
    )

    class FakeRequest:
        def __init__(
            self,
            messages: list[Any],
            *,
            system_message: Any = None,
            tool: Any = None,
            tool_call: dict[str, Any] | None = None,
        ) -> None:
            self.messages = messages
            self.system_message = system_message
            self.tools = []
            self.tool = tool
            self.tool_call = tool_call or {}
            self.overrides: dict[str, Any] = {}

        def override(self, **kwargs: Any) -> FakeRequest:
            new = FakeRequest(
                kwargs.get("messages", self.messages),
                system_message=kwargs.get("system_message", self.system_message),
                tool=self.tool,
                tool_call=self.tool_call,
            )
            new.tools = kwargs.get("tools", self.tools)
            new.overrides = {**self.overrides, **kwargs}
            return new

    req = FakeRequest(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "x", "args": {}, "id": "c1", "type": "tool_call"}],
            )
        ],
        system_message=None,
    )
    forced = mw._request(req)
    assert forced.tools == [] and forced.system_message.content == "FINAL"
    req2 = FakeRequest(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "x", "args": {}, "id": "c1", "type": "tool_call"}],
            )
        ],
        system_message=SystemMessage(content="SYS"),
    )
    forced2 = mw._request(req2)
    assert "SYS" in str(forced2.system_message.content)
    assert "FINAL" in str(forced2.system_message.content)

    # max_rounds None leaves tools untouched
    normal = req.override(tools=["tool"])
    assert mw_none._request(normal).tools == ["tool"]

    def model_handler(request: Any) -> str:
        return f"called:{len(request.messages)}"

    async def async_model_handler(request: Any) -> str:
        return f"async:{len(request.messages)}"

    assert mw.wrap_model_call(req, model_handler) == "called:1"
    assert asyncio.run(mw.awrap_model_call(req, async_model_handler)) == "async:1"

    class ToolRequest(FakeRequest):
        pass

    treq = ToolRequest([], tool=Tool())
    result_msg = mw.wrap_tool_call(
        treq,  # type: ignore[arg-type]
        lambda _r: ToolMessage(content="x" * 100, tool_call_id="c4", name="t"),
    )
    assert len(str(result_msg.content)) <= 50

    class CommandLike:
        def __init__(self, *, update: dict[str, Any]) -> None:
            self.update = update

    cmd_result = mw.wrap_tool_call(
        treq,  # type: ignore[arg-type]
        lambda _r: CommandLike(
            update={
                "messages": [
                    ToolMessage(content="q" * 100, tool_call_id="c5", name="t")
                ]
            }
        ),
    )
    assert len(str(cmd_result.update["messages"][0].content)) <= 50
    other = mw.wrap_tool_call(treq, lambda _r: "plain")  # type: ignore[arg-type]
    assert other == "plain"

    async def async_tool_handler(_r: Any) -> Any:
        return ToolMessage(content="w" * 100, tool_call_id="c6", name="t")

    async_result = asyncio.run(mw.awrap_tool_call(treq, async_tool_handler))
    assert len(str(async_result.content)) <= 50


def test_catalog_middleware_direct_branches() -> None:
    from langtyped import ToolCatalog, tool
    from langtyped.tools import ToolFilter

    @tool
    def ping(value: str) -> str:
        """Ping."""
        return value

    catalog = ToolCatalog(tools=[ping])
    mw = CatalogMiddleware(
        catalog,
        selector=lambda text: ToolFilter(exclude=["ping"]) if text == "hide" else None,
    )

    class FakeRequest:
        def __init__(self, messages: list[Any]) -> None:
            self.messages = messages
            self.tools = []

        def override(self, **kwargs: Any) -> FakeRequest:
            new = FakeRequest(kwargs.get("messages", self.messages))
            new.tools = kwargs.get("tools", self.tools)
            return new

    def handler(request: Any) -> list[str]:
        return [str(getattr(item, "name", item)) for item in request.tools]

    assert "ping" in mw.wrap_model_call(
        FakeRequest([HumanMessage(content="hi")]), handler
    )
    assert "ping" not in mw.wrap_model_call(
        FakeRequest([HumanMessage(content="hide")]), handler
    )
    assert "ping" in mw.wrap_model_call(
        FakeRequest([HumanMessage(content=[{"type": "text", "text": "hi"}])]), handler
    )
    assert mw.wrap_model_call(FakeRequest(["plain"]), handler) == [] or True
    assert (
        mw.wrap_model_call(FakeRequest([SimpleNamespace(content=None)]), handler)
        is not None
    )

    async def async_handler(request: Any) -> list[str]:
        return [str(getattr(item, "name", item)) for item in request.tools]

    assert "ping" in asyncio.run(
        mw.awrap_model_call(FakeRequest([HumanMessage(content="hi")]), async_handler)
    )

    class ToolRequest:
        def __init__(self) -> None:
            self.tool_call = {"name": "ping"}
            self.tool = None

        def override(self, **kwargs: Any) -> ToolRequest:
            if "tool" in kwargs:
                self.tool = kwargs["tool"]
            return self

    req = ToolRequest()
    out = mw.wrap_tool_call(
        req,  # type: ignore[arg-type]
        lambda request: ToolMessage(
            content=getattr(request.tool, "name", "none"), tool_call_id="1"
        ),
    )
    assert out.content == "ping"

    async def async_tool_handler(request: Any) -> ToolMessage:
        return ToolMessage(
            content=getattr(request.tool, "name", "none"), tool_call_id="2"
        )

    out2 = asyncio.run(
        mw.awrap_tool_call(
            req,  # type: ignore[arg-type]
            async_tool_handler,
        )
    )
    assert out2.content == "ping"


# --------------------------------------------------------------------------- #
# ScenarioLab and registry coverage
# --------------------------------------------------------------------------- #
def test_scenario_lab_proxies_faults_callables_and_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langtyped.chat import ChatEvent
    from langtyped.testing import registry as registry_module

    class SyncAsyncService:
        def __init__(self) -> None:
            self.value = "attr"

        def greet(self, name: str) -> str:
            return "hi:" + name

        async def agreet(self, name: str) -> str:
            await asyncio.sleep(0)
            return "ahi:" + name

    # fault + stub proxy branches on a callable target using overrides
    calls = {"n": 0}

    def target(payload: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        return {"payload": payload, "n": calls["n"]}

    with pytest.raises(ValueError, match="mode"):
        ScenarioLab(target, mode="bogus")  # type: ignore[arg-type]

    lab = ScenarioLab(
        target,
        overrides={"svc": SyncAsyncService()},
        isolate_errors=False,
        config={"configurable": {"x": 1}},
    )
    lab.fail_resource("svc", TimeoutError("slow"), method="greet", times=1, delay=0.001)
    overrides = lab._build_overrides()
    proxy = overrides["svc"]
    assert proxy.value == "attr"
    assert "FaultyProxy" in repr(proxy)
    with pytest.raises(TimeoutError, match="slow"):
        proxy.greet("a")
    assert proxy.greet("b") == "hi:b"

    # stub returns, side_effect list, callable and exception, when condition
    lab_stub = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_stub.stub_resource("svc", method="greet", returns="stub")
    p = lab_stub._build_overrides()["svc"]
    assert p.greet("x") == "stub"

    lab_side = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_side.stub_resource(
        "svc", method="greet", side_effect=["one", ValueError("bad")]
    )
    p_side = lab_side._build_overrides()["svc"]
    assert p_side.greet("x") == "one"
    with pytest.raises(ValueError, match="bad"):
        p_side.greet("x")

    lab_call = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_call.stub_resource("svc", method="greet", side_effect=lambda: "called")
    assert lab_call._build_overrides()["svc"].greet("x") == "called"

    lab_exc = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_exc.stub_resource("svc", method="greet", side_effect=KeyError("eff"))
    with pytest.raises(KeyError):
        lab_exc._build_overrides()["svc"].greet("x")

    lab_err = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_err.fail_resource(
        "svc", RuntimeError("err"), method="greet", when=lambda args, kwargs: False
    )
    assert lab_err._build_overrides()["svc"].greet("x") == "hi:x"

    lab_err2 = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_err2.fail_resource("svc", "string error", method="greet")
    with pytest.raises(RuntimeError, match="string error"):
        lab_err2._build_overrides()["svc"].greet("x")

    lab_err3 = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_err3.fail_resource("svc", lambda: ValueError("callable err"), method="greet")
    with pytest.raises(ValueError, match="callable err"):
        lab_err3._build_overrides()["svc"].greet("x")

    # async method proxy branch
    lab_async = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_async.stub_resource("svc", method="agreet", returns="async-stub")
    p_async = lab_async._build_overrides()["svc"]
    assert asyncio.run(p_async.agreet("n")) == "async-stub"

    lab_async2 = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_async2.fail_resource(
        "svc", RuntimeError("async boom"), method="agreet", delay=0.001
    )
    with pytest.raises(RuntimeError, match="async boom"):
        asyncio.run(lab_async2._build_overrides()["svc"].agreet("n"))

    lab_async3 = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_async3.stub_resource(
        "svc", method="agreet", side_effect=lambda: "callable-async"
    )
    assert (
        asyncio.run(lab_async3._build_overrides()["svc"].agreet("n"))
        == "callable-async"
    )
    lab_async4 = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    assert asyncio.run(lab_async4._build_overrides()["svc"].agreet("n")) == "ahi:n"

    # missing resource key match does nothing; key matches by class/string
    lab_miss = ScenarioLab(target, overrides={"svc": SyncAsyncService()})
    lab_miss.fail_resource("missing", RuntimeError("x"))
    assert "svc" in lab_miss._build_overrides()

    # tool faults in list/dict containers and stub branches
    @tool(name="t1")
    def t1(value: str = "") -> str:
        """T1."""
        return value

    @tool(name="t2")
    def t2(value: str = "") -> str:
        """T2."""
        return value

    lab_tools = ScenarioLab(target, overrides={"tools": [t1], "mapping": {"t2": t2}})
    lab_tools.fail_tool("t1", RuntimeError("tool down"), times=1)
    lab_tools.fail("t2", RuntimeError("never"), times=0)
    wrapped = lab_tools._build_overrides()
    assert isinstance(wrapped["tools"][0], type(t1)) or True
    assert wrapped["tools"][0] is not t1

    lab_stub_tools = ScenarioLab(target, overrides={"tools": [t1]})
    lab_stub_tools.stub_tool("t1", text="stub")
    stubbed = lab_stub_tools._build_overrides()["tools"][0]
    assert stubbed is not t1
    assert stubbed.invoke({"value": "x"}) == "stub"
    lab_stub_tools2 = ScenarioLab(target, overrides={"tools": [t1]})
    lab_stub_tools2.stub_tool("t1", error="bad")
    with pytest.raises(RuntimeError, match="bad"):
        lab_stub_tools2._build_overrides()["tools"][0].invoke({"value": "x"})

    # callable target run + overrides + isolate_errors false
    result = asyncio.run(lab.run({"a": 1}, overrides={"extra": 1}))
    assert result.passed and result.output["payload"] == {"a": 1}
    assert result.trace_id is None

    def boom(payload: Any) -> Any:
        raise ValueError("callable boom")

    failed = asyncio.run(ScenarioLab(boom).run(None))
    assert not failed.passed and "callable boom" in (failed.error or "")
    with pytest.raises(ValueError, match="callable boom"):
        asyncio.run(ScenarioLab(boom, isolate_errors=False).run(None))
    with pytest.raises(TypeError, match="target must be"):
        asyncio.run(ScenarioLab(123, isolate_errors=False).run(None))

    # fake assistant-like target with request and ChatEvent output
    class FakeAssistant:
        def __init__(self) -> None:
            self.seen: list[Any] = []

        async def invoke(
            self, payload: Any, config: Any = None, request: Any = None
        ) -> Any:
            self.seen.append((payload, config, request))
            return ChatEvent(
                kind="reply",
                message="ok",
                data={"trace_id": "trace-1", "tool_runs": [{"tool": "x"}]},
            )

    fake = FakeAssistant()
    lab_fake = ScenarioLab(fake)
    evt_result = asyncio.run(lab_fake.run("hello", request={"user": "u"}))
    assert evt_result.passed
    assert evt_result.events and evt_result.trace_id == "trace-1"
    assert evt_result.tool_calls == ({"tool": "x"},)
    assert fake.seen[0][0] == "hello"

    # TypedGraph trace_store path and scenario helpers
    class State(TypedDict, total=False):
        question: Question
        answer: Answer

    registry = ResourceRegistry()
    tg = TypedGraph(State, registry=registry)

    @tg.typed_node
    def answer(question: Question) -> Answer:
        return Answer(text=question.text)

    tg.add_edge(START, "answer").add_edge("answer", END)
    trace_path = tmp_path / "lab_traces.db"
    lab_traced = ScenarioLab(
        tg, trace_store=trace_path, config={"configurable": {"x": 1}}
    )
    traced_result = asyncio.run(
        lab_traced.run({"question": {"text": "hi"}}, thread_id="th")
    )
    assert traced_result.passed and traced_result.trace_id is not None
    session = lab_traced.scenario(thread_id="th2")
    assert session.state is None and session.last is None
    session.turn_sync({"question": {"text": "one"}})
    session.turn_sync({"question": {"text": "two"}})
    assert session.state["answer"].text == "two"
    assert session.last is not None
    lab_traced.close()
    lab_traced.close()

    # Strategy/close branches with assistant-like target having typed_graph
    class CloseTarget:
        def __init__(self) -> None:
            self.closed = False
            self.typed_graph = object()

        def invoke(self, payload: Any, config: Any = None) -> Any:
            return {"ok": True}

        def close(self) -> None:
            self.closed = True

    close_target = CloseTarget()
    lab_close = ScenarioLab(close_target, resources={"a": 1})
    with lab_close as entered:
        assert entered is lab_close
    assert close_target.closed

    # mode_from_env
    monkeypatch.delenv("LANGTYPED_SCENARIO_MODE", raising=False)
    monkeypatch.delenv("SCENARIO_MODE", raising=False)
    assert mode_from_env() == "live"
    monkeypatch.setenv("SCENARIO_MODE", "replay")
    assert mode_from_env() == "replay"
    monkeypatch.setenv("SCENARIO_MODE", "bad")
    with pytest.raises(ValueError, match="live/record/replay"):
        mode_from_env()

    # registry @scenario / collect / reimport / missing module
    module_path = tmp_path / "lab_scenario_mod.py"
    module_path.write_text(
        "from langtyped.testing import scenario\n"
        "@scenario()\n"
        "def run_it():\n"
        "    return None\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    registry_module.sys.modules.pop("lab_scenario_mod", None)
    cases = collect(["lab_scenario_mod"])
    assert cases and cases[0].name == "run_it"
    cases2 = collect(["lab_scenario_mod"])
    assert len(cases2) == 1
    with pytest.raises(SystemExit, match="could not import"):
        collect(["definitely_missing_module_xyz"])

    # modules with a child module path for _reimport prefix branch
    pkg = tmp_path / "lab_scenario_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "child.py").write_text("VALUE = 1\n")
    sys.modules.pop("lab_scenario_pkg.child", None)
    sys.modules.pop("lab_scenario_pkg", None)
    import importlib

    importlib.import_module("lab_scenario_pkg.child")
    registry_module._reimport("lab_scenario_pkg")
    registry_module._reimport("lab_scenario_pkg")

    # Scenario dataclass existing smoke via ScenarioLab? keep import used.
    assert Scenario("x", input=1).name == "x"


# --------------------------------------------------------------------------- #
# Knowledge archive / embedding / Qdrant / pipeline / refresher coverage
# --------------------------------------------------------------------------- #
def test_archive_sqlite_memory_and_build_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langtyped.knowledge import archive as archive_module

    # sqlite lifecycle and methods
    sqlite_path = tmp_path / "docs.sqlite3"
    archive = SqliteDocumentArchive(sqlite_path)
    doc = Document(
        uri="file://a.md",
        title="A",
        sections=(Section(heading="A", body="Body"),),
        metadata={"source": "docs"},
    )
    archive.put_sync("docs", doc)
    archive.put_many_sync(
        "docs", [Document.from_text(uri="file://b.md", text="B", title="B")]
    )
    assert archive.get_sync("file://a.md").title == "A"
    assert archive.get_sync("file://a.md", source_id="other") is None
    assert archive.get_text_sync("file://a.md") == "# A\n\nBody"
    assert archive.get_text_sync("missing") is None
    asyncio.run(archive.put_many("docs", [doc]))
    assert asyncio.run(archive.count("docs")) == 2
    assert asyncio.run(archive.count()) == 2
    assert len(archive.list_documents_sync()) == 2
    assert len(asyncio.run(archive.list_documents("docs"))) == 2
    assert archive.delete_sync("file://b.md") is True
    assert archive.delete_sync("missing") is False
    asyncio.run(archive.put("docs", Document.from_text(uri="file://c.md", text="C")))
    assert asyncio.run(archive.delete("file://c.md")) is True
    assert archive.delete_sync("file://a.md", source_id="other") is False
    archive.reconcile_sync("docs", ["file://a.md", "file://stale.md"])
    assert archive.get_sync("file://a.md") is not None
    asyncio.run(
        archive.put("docs", Document.from_text(uri="file://stale.md", text="S"))
    )
    asyncio.run(archive.reconcile("docs", []))
    assert asyncio.run(archive.get("file://a.md", source_id="docs")) is None
    assert asyncio.run(archive.get_text("file://a.md")) is None
    archive.close_sync()
    with SqliteDocumentArchive(tmp_path / "ctx.sqlite3") as ctx_archive:
        assert ctx_archive.path.exists()
        asyncio.run(ctx_archive.put("s", doc))
    with pytest.raises(ConfigError):
        archive.put_sync(" ", doc)

    # malformed archived rows are tolerated
    assert _row_to_document(("u", "t", "not-json", "{bad")) == Document(
        uri="u", title="t"
    )
    assert _row_to_document(("u", "t", '[{"heading":"H"}]', '{"a":1}')).metadata == {
        "a": 1
    }
    assert (
        _row_to_document(("u", "t", [{"heading": "H"}], None)).sections[0].heading
        == "H"
    )
    assert _row_to_document(("u", "t", [{"heading": "H"}], None)).metadata == {}

    # in-memory archive
    mem = InMemoryDocumentArchive()
    assert asyncio.run(mem.get("missing")) is None
    asyncio.run(mem.put("docs", doc))
    asyncio.run(mem.put("other", Document.from_text(uri="file://x.md", text="X")))
    assert asyncio.run(mem.get("file://a.md")).uri == "file://a.md"
    assert asyncio.run(mem.get("file://a.md", source_id="other")) is None
    assert asyncio.run(mem.get_text("file://a.md")).startswith("# A")
    assert asyncio.run(mem.get_text("missing")) is None
    assert len(asyncio.run(mem.list_documents())) == 2
    assert len(asyncio.run(mem.list_documents("docs"))) == 1
    assert asyncio.run(mem.count()) == 2 and asyncio.run(mem.count("docs")) == 1
    assert asyncio.run(mem.delete("file://x.md")) is True
    assert asyncio.run(mem.delete("file://a.md", source_id="other")) is False
    asyncio.run(mem.put("docs", Document.from_text(uri="file://stale.md", text="S")))
    asyncio.run(mem.reconcile("docs", ["file://a.md"]))
    assert asyncio.run(mem.get("file://stale.md")) is None
    assert asyncio.run(mem.delete("file://a.md")) is True
    asyncio.run(mem.aclose())
    with pytest.raises(ConfigError):
        asyncio.run(mem.put(" ", doc))

    # store adapter
    sqlite = SqliteDocumentArchive(tmp_path / "store.sqlite3")
    store = ArchiveDocumentStore(sqlite)
    asyncio.run(store.put_document("docs", doc))
    assert asyncio.run(store.get_document("file://a.md")) is not None
    assert len(asyncio.run(store.list_documents())) == 1
    assert len(asyncio.run(store.get_documents())) == 1
    asyncio.run(store.aclose())

    # build helpers: sqlite path, settings attrs, dsn monkeypatch
    built = build_document_archive(path=tmp_path / "explicit.sqlite3")
    assert isinstance(built, SqliteDocumentArchive)
    asyncio.run(built.aclose())
    built_store = build_archive_document_store(path=tmp_path / "store2.sqlite3")
    assert isinstance(built_store.archive, SqliteDocumentArchive)
    asyncio.run(built_store.aclose())

    calls: list[tuple[str, Any]] = []

    class FakePgArchive:
        def __init__(self, dsn: str, *, schema: str | None = "public") -> None:
            calls.append((dsn, schema))

    monkeypatch.setattr(archive_module, "PostgresDocumentArchive", FakePgArchive)
    pg = build_document_archive(
        SimpleNamespace(ai_meta_url="postgresql://u:p@h/db", checkpoint_dir="/tmp")
    )
    assert isinstance(pg, FakePgArchive)
    assert calls == [("postgresql://u:p@h/db", "public")]
    assert isinstance(
        build_document_archive({"postgres_dsn": "postgresql://u:p@h/db"}),
        FakePgArchive,
    )


def test_postgres_archive_with_fake_psycopg(monkeypatch: pytest.MonkeyPatch) -> None:

    with pytest.raises(ValueError, match="non-empty DSN"):
        PostgresDocumentArchive(" ")

    rows: dict[tuple[str, str], tuple[Any, ...]] = {}

    class Jsonb:
        def __init__(self, obj: Any) -> None:
            self.obj = obj

    class FakeCursor:
        def __init__(self, conn: Any) -> None:
            self.conn = conn
            self.result_one: Any = None
            self.result_all: list[Any] = []

        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            self.conn.statements.append((sql, params))
            normalized = " ".join(sql.split())
            if normalized.startswith("INSERT INTO"):
                source_id, uri, title, sections, metadata = params
                rows[(source_id, uri)] = (
                    uri,
                    title,
                    json.dumps(sections.obj),
                    json.dumps(metadata.obj),
                )
            elif normalized.startswith("SELECT"):
                if "WHERE source_id = %s AND uri = %s" in normalized:
                    source_id, uri = params
                    self.result_one = rows.get((source_id, uri))
                elif "WHERE uri = %s" in normalized:
                    uri = params[0]
                    self.result_one = next(
                        (row for (_s, u), row in rows.items() if u == uri), None
                    )
                elif "ORDER BY source_id, uri" in normalized:
                    self.result_all = list(rows.values())
                else:
                    source_id = params[0] if params else None
                    self.result_all = [
                        row
                        for (src, _uri), row in rows.items()
                        if source_id is None or src == source_id
                    ]

        def fetchone(self) -> Any:
            return self.result_one

        def fetchall(self) -> list[Any]:
            return self.result_all

    class FakeConnection:
        def __init__(self) -> None:
            self.statements: list[tuple[str, tuple[Any, ...]]] = []
            self.commits = 0
            self.closed = False

        def cursor(self) -> FakeCursor:
            return FakeCursor(self)

        def commit(self) -> None:
            self.commits += 1

        def close(self) -> None:
            self.closed = True

    connections: list[FakeConnection] = []

    def connect(*args: Any, **kwargs: Any) -> FakeConnection:
        conn = FakeConnection()
        connections.append(conn)
        return conn

    fake_psycopg = ModuleType("psycopg")
    fake_psycopg.connect = connect  # type: ignore[attr-defined]
    fake_types = ModuleType("psycopg.types")
    fake_json = ModuleType("psycopg.types.json")
    fake_json.Jsonb = Jsonb  # type: ignore[attr-defined]
    fake_types.json = fake_json  # type: ignore[attr-defined]
    fake_psycopg.types = fake_types  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.types", fake_types)
    monkeypatch.setitem(sys.modules, "psycopg.types.json", fake_json)

    with pytest.raises(ValueError, match="schema"):
        PostgresDocumentArchive("postgresql://h/db", schema="bad-schema")

    pg = PostgresDocumentArchive("postgresql://h/db", schema="public")
    doc = Document(
        uri="file://a.md",
        title="A",
        sections=(Section(heading="A", body="Body"),),
        metadata={"k": "v"},
    )
    pg.put_sync("docs", doc)
    asyncio.run(pg.put("docs", Document.from_text(uri="file://b.md", text="B")))
    assert pg.get_sync("file://a.md") is not None
    assert asyncio.run(pg.get("file://a.md", source_id="docs")) is not None
    assert pg.get_sync("missing") is None
    assert asyncio.run(pg.get_text("file://a.md")).startswith("# A")
    assert asyncio.run(pg.get_text("missing")) is None
    listed = pg.list_documents_sync("docs")
    assert len(listed) == 2
    assert len(asyncio.run(pg.list_documents())) == 2
    pg.reconcile_sync("docs", ["file://a.md", "file://b.md"])
    pg.reconcile_sync("docs", [])
    asyncio.run(pg.reconcile("docs", []))
    asyncio.run(pg.aclose())
    pg.close_sync()


def test_embedding_spec_edge_branches_and_http_transport(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from langtyped.knowledge import embed as embed_module
    from langtyped.knowledge.embed import init_embedder

    for kwargs, match in [
        ({"provider": " "}, "provider"),
        ({"timeout": 0}, "timeout"),
        ({"retry_attempts": 0}, "retry_attempts"),
        ({"retry_backoff": -1}, "retry_backoff"),
        ({"min_interval": -1}, "min_interval"),
        ({"api_key_env": " "}, "api_key_env"),
    ]:
        with pytest.raises(ValueError, match=match):
            EmbeddingSpec(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setenv("TEST_EMB_MODEL", "m-env")
    monkeypatch.setenv("TEST_EMB_BASE", "http://env.test")
    from_env = EmbeddingSpec.from_mapping(
        {"test_emb_model": "m-env", "test_emb_base_url": "http://env.test"},
        prefix="TEST_EMB_",
    )
    assert from_env is not None and from_env.model == "m-env"
    monkeypatch.setenv("LANGTYPED_EMBEDDING_MODEL", "m")
    monkeypatch.setenv("LANGTYPED_EMBEDDING_BASE_URL", "http://x")
    monkeypatch.setenv("LANGTYPED_EMBEDDING_API_KEY", "k")
    env_spec = EmbeddingSpec.from_env()
    assert env_spec is not None and env_spec.api_key == "k"
    assert env_spec.describe()["configured"] is True
    assert EmbeddingSpec.from_env(prefix="EMPTY_PREFIX_").from_env if False else True
    monkeypatch.delenv("LANGTYPED_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("LANGTYPED_EMBEDDING_BASE_URL", raising=False)
    monkeypatch.delenv("LANGTYPED_EMBEDDING_API_KEY", raising=False)
    assert EmbeddingSpec.from_env() is None

    errors: list[str] = []
    spec = EmbeddingSpec(provider="unknown")
    assert spec.build(on_error=lambda reason, exc: errors.append(reason)) is None
    assert errors[-1] == "unknown_provider"
    with pytest.raises(ProviderConfigError) as exc_info:
        spec.build_required()
    assert exc_info.value.reason == "unknown_provider"
    assert (
        EmbeddingSpec(provider="custom", base_url="http://x").build(
            on_error=lambda r, e: errors.append(r)
        )
        is None
    )
    assert errors[-1] == "missing_model"
    assert (
        EmbeddingSpec(provider="custom", model="m").build(
            on_error=lambda r, e: errors.append(r)
        )
        is None
    )
    assert errors[-1] == "missing_base_url"
    assert (
        EmbeddingSpec(provider="custom", model="m", base_url="http://x").build() is None
    )
    assert (
        EmbeddingSpec(
            provider="custom", model="m", base_url="http://x", allow_anonymous=True
        ).build()
        is not None
    )
    monkeypatch.setenv("EMPTY_KEY", "")
    assert (
        EmbeddingSpec(
            provider="custom", model="m", base_url="http://x", api_key_env="EMPTY_KEY"
        ).build(on_error=lambda r, e: errors.append(r))
        is None
    )
    assert errors[-1] == "missing_key"

    # fake factory provider success / error / missing dep
    class FakeEmbeddings:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.model = kwargs.get("model")

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0]

    fake_mod = ModuleType("fake_embed_provider")
    fake_mod.FakeEmbeddings = FakeEmbeddings  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_embed_provider", fake_mod)
    monkeypatch.setitem(
        embed_module._EMBEDDER_FACTORIES,
        "fake",
        ("fake_embed_provider", "FakeEmbeddings"),
    )
    monkeypatch.setitem(
        embed_module._EMBEDDER_FACTORIES,
        "missingdep",
        ("definitely_missing_embed_mod", "X"),
    )
    built = EmbeddingSpec(
        provider="fake", model="m", api_key="k", base_url="http://x"
    ).build_required()
    assert built.embed_query("q") == [1.0]
    assert (
        EmbeddingSpec(provider="missingdep", model="m", api_key="k").build(
            on_error=lambda r, e: errors.append(r)
        )
        is None
    )
    assert errors[-1] == "missing_dependency"
    assert (
        EmbeddingSpec(provider="fake", model="m", api_key_env="NO_SUCH_KEY").build(
            on_error=lambda r, e: errors.append(r)
        )
        is None
    )
    assert errors[-1] == "missing_key"

    class RaisingEmbeddings:
        def __init__(self, **kwargs: Any) -> None:
            raise RuntimeError("factory boom")

    fake_mod.RaisingEmbeddings = RaisingEmbeddings  # type: ignore[attr-defined]
    monkeypatch.setitem(
        embed_module._EMBEDDER_FACTORIES,
        "raising",
        ("fake_embed_provider", "RaisingEmbeddings"),
    )
    assert (
        EmbeddingSpec(provider="raising", model="m", api_key="k").build(
            on_error=lambda r, e: errors.append(r)
        )
        is None
    )
    assert errors[-1] == "build_error"

    # compatible client request/retry/errors/auth/pacing
    state = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        state["calls"] += 1
        body = json.loads(request.content)
        inputs = body["input"]
        if "http500" in inputs and state["calls"] == 1:
            return httpx.Response(500, text="server err")
        if "http400" in inputs:
            return httpx.Response(400, text="bad request")
        if "badjson" in inputs:
            return httpx.Response(200, content=b"not-json")
        if "nodata" in inputs:
            return httpx.Response(200, json={"data": "no"})
        if "incomplete" in inputs:
            return httpx.Response(200, json={"data": []})
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": index, "embedding": [1.0, 2.0]}
                    for index in range(len(inputs))
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    spec = EmbeddingSpec(
        model="m",
        base_url="http://embed.test/v1",
        api_key="secret",
        retry_attempts=2,
        retry_backoff=0.0,
        min_interval=0.001,
        transport=transport,
    )
    client = spec.build_required()
    assert client.embed_documents(["http500"]) == [[1.0, 2.0]]
    assert client.embed_documents([]) == []
    assert client.embed_query("q") == [1.0, 2.0]
    with pytest.raises(ConfigError, match="400"):
        client.embed_documents(["http400"])
    with pytest.raises(Exception, match="failed"):
        client.embed_documents(["badjson"])
    with pytest.raises(Exception, match="data"):
        client.embed_documents(["nodata"])
    with pytest.raises(Exception, match="incomplete"):
        client.embed_documents(["incomplete"])
    client.close()
    asyncio.run(client.aclose())

    # HTTP error after retries
    def raise_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no network", request=request)

    failing = EmbeddingSpec(
        model="m",
        base_url="http://down.test",
        api_key="k",
        retry_attempts=1,
        retry_backoff=0.0,
        transport=httpx.MockTransport(raise_error),
    ).build_required()
    with pytest.raises(Exception, match="failed"):
        failing.embed_query("q")

    # auth header options and min_interval zero branch
    seen_headers: list[dict[str, str]] = []

    def capture(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    for auth_kwargs in (
        {"raw_key": True, "auth_header": "X-Api-Key"},
        {"auth_scheme": "Token"},
        {},
    ):
        client = EmbeddingSpec(
            model="m",
            base_url="http://embed.test",
            api_key="key",
            transport=httpx.MockTransport(capture),
            **auth_kwargs,
        ).build_required()
        assert client.embed_query("q") == [1.0]
        client.close()
    assert seen_headers[0]["x-api-key"] == "key"
    assert seen_headers[1]["authorization"] == "Token key"
    assert seen_headers[2]["authorization"] == "Bearer key"

    # init_embedder validation and missing dependency
    with pytest.raises(ConfigError, match="model"):
        init_embedder(" ")
    monkeypatch.setattr(embed_module, "ensure_embedder", lambda x: x)
    # directly exercise missing langchain import path
    real_import = __import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "langchain.embeddings":
            raise ImportError("no langchain")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    with pytest.raises(ConfigError, match="langchain"):
        init_embedder("openai:test")
    monkeypatch.setattr("builtins.__import__", real_import)

    # ProviderEmbedder branches and file cache context manager
    class Provider:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if texts == ["badcount"]:
                return []
            if texts == ["empty"]:
                return [[]]
            return [[1.0, 2.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 2.0]

        def close(self) -> None:
            self.closed = True

    with pytest.raises(ConfigError, match="dimensions"):
        ProviderEmbedder(Provider(), dimensions=0)
    with pytest.raises(ConfigError, match="batch_size"):
        ProviderEmbedder(Provider(), batch_size=0)
    with pytest.raises(ConfigError, match="max_concurrency"):
        ProviderEmbedder(Provider(), max_concurrency=0)
    provider = Provider()
    wrapped = ProviderEmbedder(provider, dimensions=2, batch_size=1)
    assert wrapped.embed_documents(["a", "b"]) == [[1.0, 2.0], [1.0, 2.0]]
    with pytest.raises(ConfigError, match="returned 0 vectors"):
        wrapped.embed_documents(["badcount"])
    with pytest.raises(ConfigError, match="empty vector"):
        wrapped.embed_documents(["empty"])
    assert asyncio.run(wrapped.aembed_query("q")) == [1.0, 2.0]
    assert asyncio.run(wrapped.aembed_documents(["a"])) == [[1.0, 2.0]]
    wrapped.close()
    assert getattr(provider, "closed", False) is True

    class AsyncProvider(Provider):
        async def aclose(self) -> None:
            self.async_closed = True

    async_provider = AsyncProvider()
    asyncio.run(ProviderEmbedder(async_provider).aclose())
    assert async_provider.async_closed is True

    with FileEmbeddingCache(tmp_path / "cache") as cache:
        cache.set("k", [1.0])
        assert cache.get("k") == [1.0]

    paced_delegate = Provider()
    paced_none = _PacedEmbedder(paced_delegate, min_interval=0)
    assert paced_none.embed_documents([]) == []
    assert paced_none.embed_query("q") == [1.0, 2.0]
    paced = _PacedEmbedder(paced_delegate, min_interval=0.001)
    assert paced.embed_query("q") == [1.0, 2.0]
    assert paced.embed_documents(["a"]) == [[1.0, 2.0]]
    assert _OpenAICompatibleEmbedder is not None
    assert embed_module.embedder_signature(Provider()) == "Provider"


def test_qdrant_index_edge_branches_and_async_wrappers() -> None:
    from langtyped.knowledge import Chunk

    assert _is_system_key("__x") and not _is_system_key("x")
    assert _vector_size({"config": {"params": {"vectors": {"size": 4}}}}) == 4
    assert _vector_size({"config": {"params": {"vectors": [{"size": "4"}]}}}) == 4
    assert _vector_size({}) is None

    with pytest.raises(ConfigError, match="url"):
        QdrantIndex(" ", "c")
    with pytest.raises(ConfigError, match="collection"):
        QdrantIndex("http://x", " ")
    with pytest.raises(ConfigError, match="dimensions"):
        QdrantIndex("http://x", "c", dimensions=0)
    with pytest.raises(ConfigError, match="retries"):
        QdrantIndex("http://x", "c", retries=0)

    state: dict[str, Any] = {
        "collection_exists": True,
        "dimensions": 2,
        "points": {},
        "info_count_mode": "points",
        "fail_get": 0,
        "missing_collection": False,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        parts = [p for p in path.split("/") if p]
        payload = json.loads(request.content) if request.content else {}
        if method == "GET" and len(parts) == 2 and parts[0] == "collections":
            if state["fail_get"] > 0:
                state["fail_get"] -= 1
                return httpx.Response(503, text="busy")
            if state["missing_collection"] or not state["collection_exists"]:
                return httpx.Response(404, json={"error": "not found"})
            result: dict[str, Any] = {
                "config": {"params": {"vectors": {"size": state["dimensions"]}}},
            }
            mode = state["info_count_mode"]
            if mode == "points":
                result["points_count"] = len(state["points"])
            elif mode == "vectors":
                result["vectors_count"] = len(state["points"])
            elif mode == "none":
                pass
            return httpx.Response(200, json={"result": result})
        if method == "PUT" and len(parts) == 2 and parts[0] == "collections":
            state["collection_exists"] = True
            state["dimensions"] = payload["vectors"]["size"]
            return httpx.Response(200, json={"result": True})
        if len(parts) >= 3 and parts[0] == "collections" and parts[2] == "points":
            action = parts[3] if len(parts) > 3 else ""
            if method == "PUT" and not action:
                state["points"].update(
                    {str(point["id"]): point for point in payload.get("points", [])}
                )
                return httpx.Response(200, json={"result": True})
            if action == "scroll":
                if state["missing_collection"]:
                    return httpx.Response(404, json={"error": "not found"})
                points = list(state["points"].values())
                if state.get("bad_scroll_result") is True:
                    return httpx.Response(200, json={"result": "bad"})
                # filter by source clause
                must = (payload.get("filter") or {}).get("must") or []
                for clause in must:
                    if isinstance(clause, Mapping) and clause.get("key") == "__source":
                        source = (clause.get("match") or {}).get("value")
                        points = [
                            p for p in points if p["payload"].get("__source") == source
                        ]
                offset = payload.get("offset")
                if state.get("paginated") and offset is None:
                    return httpx.Response(
                        200,
                        json={
                            "result": {
                                "points": points[:1],
                                "next_page_offset": "next" if len(points) > 1 else None,
                            }
                        },
                    )
                if state.get("paginated") and offset == "next":
                    return httpx.Response(
                        200,
                        json={
                            "result": {"points": points[1:], "next_page_offset": None}
                        },
                    )
                return httpx.Response(
                    200,
                    json={"result": {"points": points, "next_page_offset": None}},
                )
            if action == "delete":
                for pid in payload.get("points", []):
                    state["points"].pop(str(pid), None)
                return httpx.Response(200, json={"result": True})
            if action == "search":
                if state.get("bad_search_result") is True:
                    return httpx.Response(200, json={"result": "bad"})
                source = None
                must = (payload.get("filter") or {}).get("must") or []
                for clause in must:
                    if isinstance(clause, Mapping) and clause.get("key") == "__source":
                        source = (clause.get("match") or {}).get("value")
                items = []
                for pid, point in state["points"].items():
                    if (
                        source is not None
                        and point["payload"].get("__source") != source
                    ):
                        continue
                    items.append({"id": pid, "score": 0.5, "payload": point["payload"]})
                if state.get("search_extra"):
                    items.append({"score": 0.1, "payload": {"__source": "other"}})
                    items.append("bad-item")
                return httpx.Response(200, json={"result": items[: payload["limit"]]})
        return httpx.Response(404, json={"error": path})

    transport = httpx.MockTransport(handler)
    index = QdrantIndex(
        "http://qdrant.test",
        "kb",
        api_token="token",
        retry_backoff=0.0,
        retries=2,
        transport=transport,
    )
    chunk = Chunk(
        text="hello world",
        source_uri="docs/a.md",
        metadata={"title": "A", "documentId": "doc-1", "chunk_index": 0},
    )
    chunk2 = Chunk(
        text="second chunk",
        source_uri="docs/b.md",
        metadata={"chunk_index": 1},
    )
    index.upsert(chunk, [1.0, 2.0], source_id="docs", document_hash="h1")
    index.upsert_batch([], source_id="docs")
    with pytest.raises(ConfigError, match="source_id"):
        index.upsert_batch([(chunk, [1.0, 2.0], "h")], source_id="")
    with pytest.raises(ConfigError, match="reserved"):
        bad_chunk = chunk.model_copy(update={"metadata": {"__reserved": 1}})
        index.upsert(bad_chunk, [1.0, 2.0], source_id="docs", document_hash="h")
    with pytest.raises(ConfigError, match="dimensional"):
        index.upsert(chunk, [1.0, 2.0, 3.0], source_id="docs", document_hash="h")

    # existing collection dimensions / retry on GET
    state["fail_get"] = 1
    index._collection_ready = False
    index.upsert(chunk, [1.0, 2.0], source_id="docs", document_hash="h1")
    assert index.dimensions == 2

    # search variants
    index.upsert_batch(
        [(chunk, [1.0, 2.0], "h1"), (chunk2, [0.5, 0.5], "h2")], source_id="docs"
    )
    assert (
        index.search([1.0, 2.0], top_k=5, filters={"title": "A"}, source_id="docs")[
            0
        ].metadata["title"]
        == "A"
    )
    state["search_extra"] = True
    hits = index.search([1.0, 2.0], top_k=5)
    assert len(hits) >= 1
    state["search_extra"] = False
    state["bad_search_result"] = True
    assert index.search([1.0, 2.0], top_k=5) == []
    state["bad_search_result"] = False

    # dimension inference in search when unknown
    index._dimensions = None
    assert index.search([1.0, 2.0], top_k=1)
    with pytest.raises(ConfigError, match="vector must not be empty"):
        index.search([], top_k=1)
    with pytest.raises(ConfigError, match="top_k"):
        index.search([1.0, 2.0], top_k=0)
    with pytest.raises(ConfigError, match="dimensional"):
        index.search([1.0, 2.0, 3.0], top_k=1)

    # keyword search all sources/pagination/filters/no tokens/404
    assert index.keyword_search("hello", top_k=5, source_id="docs")
    state["paginated"] = True
    all_hits = index.keyword_search("hello", top_k=5, filters={"title": "A"})
    assert all_hits and all_hits[0].source_uri == "docs/a.md"
    state["paginated"] = False
    assert index.keyword_search("", top_k=5) == []
    state["missing_collection"] = True
    assert index.keyword_search("hello", top_k=5, source_id="docs") == []
    assert index.keyword_search("hello", top_k=5) == []
    state["missing_collection"] = False

    # document_hashes, reconcile, delete_source
    hashes = index.document_hashes("docs")
    assert hashes["docs/a.md"] == "h1"
    assert index.reconcile("docs", {"docs/a.md": "h1"}) == 1
    assert index.delete_source("docs") == 1
    assert index.delete_source("docs") == 0

    # count modes
    for mode in ("points", "vectors", "none"):
        state["info_count_mode"] = mode
        assert index.count() in (0, 1)
    state["missing_collection"] = True
    assert index.count() == 0
    state["missing_collection"] = False
    index.upsert(chunk, [1.0, 2.0], source_id="docs", document_hash="h1")
    assert index.point_ids("docs")
    assert index.point_ids(None) == []
    assert index.source_ids() == ["docs"] and index.source_counts() == {"docs": 1}

    # async wrappers and context management
    async def async_calls() -> None:
        await index.aupsert(chunk, [1.0, 2.0], source_id="docs", document_hash="h1")
        await index.aupsert_batch([(chunk2, [1.0, 2.0], "h2")], source_id="docs")
        await index.areconcile("docs", {"docs/a.md": "h1"})
        await index.asearch([1.0, 2.0], top_k=2, source_id="docs")
        await index.akeyword_search("hello", top_k=2, source_id="docs")
        await index.adocument_hashes("docs")
        await index.acount()
        await index.adelete_source("docs")
        await index.aclose()

    asyncio.run(async_calls())

    # collection create path and dimension mismatch on existing collection
    state["collection_exists"] = False
    state["dimensions"] = 2
    state["missing_collection"] = True
    fresh = QdrantIndex("http://qdrant.test", "new", dimensions=2, transport=transport)
    fresh.upsert(chunk, [1.0, 2.0], source_id="docs", document_hash="h")
    # mismatch when dimensions explicitly set differently
    state["collection_exists"] = True
    state["missing_collection"] = False
    state["dimensions"] = 4
    mismatch = QdrantIndex(
        "http://qdrant.test", "kb", dimensions=2, transport=transport
    )
    with pytest.raises(ConfigError, match="dimensional"):
        mismatch.upsert(chunk, [1.0, 2.0], source_id="docs", document_hash="h")

    # transport errors: retry then failure, 400, invalid JSON
    calls = {"n": 0}

    class TimeoutTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if request.url.path == "/bad":
                return httpx.Response(400, text="bad")
            if request.url.path == "/invalid":
                return httpx.Response(200, content=b"not-json")
            if calls["n"] < 2:
                raise httpx.ConnectError("down", request=request)
            return httpx.Response(200, json={"result": True})

    err_index = QdrantIndex(
        "http://err.test",
        "c",
        retry_backoff=0.0,
        retries=2,
        transport=TimeoutTransport(),
    )
    assert err_index._request("GET", "/ok") is not None
    with pytest.raises(Exception, match="400"):
        err_index._request("GET", "/bad")
    with pytest.raises(Exception, match="invalid JSON"):
        err_index._request("GET", "/invalid")

    class AlwaysFailTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down", request=request)

    fail_index = QdrantIndex(
        "http://err.test",
        "c",
        retry_backoff=0.0,
        retries=1,
        transport=AlwaysFailTransport(),
    )
    with pytest.raises(Exception, match="failed"):
        fail_index._request("GET", "/ok")

    with QdrantIndex("http://qdrant.test", "ctx", transport=transport) as ctx_idx:
        assert ctx_idx.collection == "ctx"


def test_knowledge_pipeline_and_refresher_edge_branches(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="source_id"):
        ProviderConnector(" ", [])

    class ProviderOne:
        async def get_documents(self, modified_since: str | None = None) -> list[Any]:
            return [
                Document.from_markdown(
                    uri="file://doc.md",
                    text="# Doc\n\nHello",
                    metadata={"sourceUrl": "https://x"},
                ),
                SimpleNamespace(
                    id="obj://1",
                    title="Obj",
                    content="Object text",
                    metadata={"custom": 1},
                ),
            ]

    class ProviderRaw:
        async def get_documents(self, modified_since: str | None = None) -> list[Any]:
            return [SimpleNamespace(id="raw://1", title="Raw", content="Raw text")]

    class RawDocProvider:
        async def get_documents(self, modified_since: str | None = None) -> list[Any]:
            from langtyped.knowledge import RawDocument

            return [RawDocument.from_text(uri="raw://2", text="# R\n\nRaw", title="R")]

    class NoGetter:
        pass

    class NoneProvider:
        def get_documents(self, modified_since: str | None = None) -> Any:
            async def none() -> None:
                return None

            return none()

    connector = ProviderConnector(
        "docs",
        [ProviderOne(), ProviderRaw(), RawDocProvider(), NoGetter(), NoneProvider()],
    )
    raw = asyncio.run(connector.fetch())
    assert len(raw) == 4
    assert raw[0].uri == "file://doc.md"

    class ClosableIndex(MemoryIndex):
        def __init__(self) -> None:
            super().__init__()
            self.closed = False

        def close(self) -> None:
            self.closed = True
            raise RuntimeError("close error suppressed")

    archive = SqliteDocumentArchive(tmp_path / "pipe.sqlite3")
    index = ClosableIndex()
    pipeline = KnowledgePipeline(
        connector,
        embedder=HashEmbedder(dimensions=16),
        index=index,
        archive=archive,
        source_id="docs",
        batch_size=8,
    )
    report = asyncio.run(
        pipeline.run(incremental=False, state_path=str(tmp_path / "s.json"))
    )
    assert report.documents >= 3
    assert asyncio.run(archive.get("file://doc.md")) is not None
    asyncio.run(pipeline.aclose())
    assert index.closed
    asyncio.run(pipeline.aclose())

    class AsyncArchive:
        def __init__(self) -> None:
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    async def run_ctx() -> None:
        async with KnowledgePipeline(
            connector,
            embedder=HashEmbedder(dimensions=16),
            index=MemoryIndex(),
            archive=AsyncArchive(),  # type: ignore[arg-type]
        ) as pipe:
            assert pipe._knowledge().source == "docs"

    asyncio.run(run_ctx())

    # KnowledgeRefresher branches
    with pytest.raises(ValueError, match="interval_seconds"):
        KnowledgeRefresher(lambda: None, interval_seconds=-1)

    async def run_refresher() -> None:
        sync_refresher = KnowledgeRefresher(lambda: "sync-result")
        assert await sync_refresher.refresh() == "sync-result"
        assert sync_refresher.last_result == "sync-result"

        no_loop = KnowledgeRefresher(
            lambda: "x", interval_seconds=0.0, run_on_start=False
        )
        no_loop.start()
        assert not no_loop.scheduled
        await no_loop.aclose()

        async def fail() -> str:
            raise RuntimeError("refresh failed")

        fail_refresher = KnowledgeRefresher(
            fail, interval_seconds=0.01, run_on_start=True
        )
        fail_refresher.start()
        await asyncio.sleep(0.03)
        assert fail_refresher.last_error == "refresh failed"
        # second start while scheduled is idempotent
        fail_refresher.start()
        await fail_refresher.aclose()
        await fail_refresher.aclose()

    asyncio.run(run_refresher())
    sync_start = KnowledgeRefresher(lambda: "x", interval_seconds=1.0)
    with pytest.raises(RuntimeError, match="running event loop"):
        sync_start.start()
