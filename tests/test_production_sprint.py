from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, TypedDict

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import (
    ChatAssistant,
    RunBudget,
    ScenarioLab,
    TraceLimits,
    Tracer,
    TraceStore,
    TypedGraph,
)
from langtyped.chat.hitl import HitlManager
from langtyped.chat.sanitize import PayloadSanitizer
from langtyped.chat.session import InMemorySessionStore
from langtyped.chat.types import PendingAnswer
from langtyped.knowledge import (
    Chunk,
    Document,
    InMemoryConnector,
    InMemoryDocumentArchive,
    KnowledgeBase,
    MemoryIndex,
    ProviderEmbedder,
    QdrantIndex,
)
from langtyped.mcp import (
    MCPTraceConfig,
    build_mcp_http_app,
    create_mcp_server,
    request_info_from_context,
)
from langtyped.mcp.auth import current_mcp_claims, current_mcp_token
from langtyped.mcp.context import current_mcp_request_info
from langtyped.metrics import Metrics, MetricsTracer
from langtyped.outbox import OutboxDrainReport
from langtyped.testing import scripted_agent_model
from langtyped.tracing.tracer import span as tracer_span


# --------------------------------------------------------------------------- #
# Embeddings concurrency
# --------------------------------------------------------------------------- #
def test_provider_embedder_batches_concurrently_sync_and_async() -> None:
    class Provider:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def _record(self, start: bool) -> None:
            with self.lock:
                if start:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                else:
                    self.active -= 1

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self._record(True)
            time.sleep(0.02)
            self._record(False)
            return [[float(len(text)), 1.0] for text in texts]

        def embed_query(self, text: str) -> list[float]:
            return [float(len(text)), 1.0]

    provider = Provider()
    wrapped = ProviderEmbedder(provider, dimensions=2, batch_size=1, max_concurrency=3)
    assert wrapped.embed_documents([]) == []
    vectors = wrapped.embed_documents(["a", "bb", "ccc", "dddd"])
    assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]]
    assert provider.max_active >= 2

    # Sequential path when max_concurrency=1.
    sequential = ProviderEmbedder(
        Provider(), dimensions=2, batch_size=1, max_concurrency=1
    )
    assert sequential.embed_documents(["a", "bb"]) == [[1.0, 1.0], [2.0, 1.0]]

    class AsyncProvider:
        def __init__(self) -> None:
            self.active = 0
            self.max_active = 0

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise AssertionError("sync path should not be used")

        def embed_query(self, text: str) -> list[float]:
            raise AssertionError("sync path should not be used")

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.02)
            self.active -= 1
            return [[float(len(text)), 2.0] for text in texts]

        async def aembed_query(self, text: str) -> list[float]:
            await asyncio.sleep(0)
            return [float(len(text)), 2.0]

    async_provider = AsyncProvider()
    async_wrapped = ProviderEmbedder(
        async_provider, dimensions=2, batch_size=1, max_concurrency=2
    )

    async def run_async() -> None:
        assert await async_wrapped.aembed_documents([]) == []
        result = await async_wrapped.aembed_documents(["a", "bb", "ccc"])
        assert result == [[1.0, 2.0], [2.0, 2.0], [3.0, 2.0]]
        assert await async_wrapped.aembed_query("abcd") == [4.0, 2.0]
        # Fallback to threaded sync provider when no async method exists.
        assert await sequential.aembed_documents(["aa"]) == [[2.0, 1.0]]
        assert await sequential.aembed_query("aaa") == [3.0, 1.0]

    asyncio.run(run_async())
    assert 2 <= async_provider.max_active <= 2


# --------------------------------------------------------------------------- #
# Async-native knowledge ingestion
# --------------------------------------------------------------------------- #
def test_knowledge_base_async_ingestion_connector_and_archive() -> None:
    class AsyncOnlyEmbedder:
        def __init__(self) -> None:
            self.async_calls = 0
            self.sync_calls = 0

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self.sync_calls += 1
            raise AssertionError("aingest must not call sync embed_documents")

        def embed_query(self, text: str) -> list[float]:
            self.sync_calls += 1
            raise AssertionError("aingest must not call sync embed_query")

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            self.async_calls += 1
            await asyncio.sleep(0)
            return [[0.1, 0.2] for _ in texts]

        async def aembed_query(self, text: str) -> list[float]:
            await asyncio.sleep(0)
            return [0.1, 0.2]

    embedder = AsyncOnlyEmbedder()
    archive = InMemoryDocumentArchive()
    kb = KnowledgeBase(
        index=MemoryIndex(dimensions=2),
        embedder=embedder,
        archive=archive,
    )

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("aingest must be async-native")

    kb.ingest = forbidden  # type: ignore[method-assign]

    async def run() -> None:
        doc = Document.from_markdown(
            uri="docs/a.md",
            text="# A\n\nRefund policy within 14 days.",
            metadata={"acl": ["team-a"]},
        )
        report = await kb.aingest([doc], source_id="docs")
        assert report.chunks == 1
        assert embedder.async_calls == 1
        assert embedder.sync_calls == 0
        archived = await archive.list_documents("docs")
        assert [item.uri for item in archived] == ["docs/a.md"]
        assert archived[0].metadata["acl"] == ["team-a"]

        connector = InMemoryConnector(
            {
                "docs/a.md": "# A\n\nRefund policy within 14 days.",
                "docs/b.md": "# B\n\nShipping and delivery.",
            },
            source_id="mem",
        )
        first = await kb.aingest_connector(connector)
        assert first.documents == 2 and first.changed == 2
        jobs = kb.sync_jobs("mem")
        assert jobs and jobs[0].status == "success"
        sources = {item["source_id"]: item for item in kb.sources()}
        assert sources["mem"]["listing_fingerprints"] == 2
        assert sources["mem"]["documents"] == 2
        assert {item.uri for item in await archive.list_documents("mem")} == {
            "docs/a.md",
            "docs/b.md",
        }

        calls_before = embedder.async_calls
        second = await kb.aingest_connector(connector)
        assert second.skipped == 2 and second.changed == 0 and second.chunks == 0
        assert embedder.async_calls == calls_before
        assert len(kb.index.listing_fingerprints("mem")) == 2

    asyncio.run(run())


# --------------------------------------------------------------------------- #
# Qdrant sidecar state, ACL and server-side keyword candidates
# --------------------------------------------------------------------------- #
def test_qdrant_state_journal_acl_and_keyword_index(tmp_path: Any) -> None:
    state: dict[str, Any] = {
        "collections": set(),
        "points": {},
        "index_puts": 0,
        "last_scroll_filter": None,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.method
        parts = [part for part in request.url.path.split("/") if part]
        payload = json.loads(request.content) if request.content else {}
        if len(parts) == 2 and parts[0] == "collections":
            name = parts[1]
            if method == "GET":
                if name not in state["collections"]:
                    return httpx.Response(404, json={"error": "missing"})
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "config": {"params": {"vectors": {"size": 2}}},
                            "points_count": len(state["points"]),
                        }
                    },
                )
            if method == "PUT":
                state["collections"].add(name)
                return httpx.Response(200, json={"result": True})
            if method == "DELETE":
                state["collections"].discard(name)
                state["points"].clear()
                return httpx.Response(200, json={"result": True})
        if (
            len(parts) == 3
            and parts[0] == "collections"
            and parts[2] == "index"
            and method == "PUT"
        ):
            state["index_puts"] += 1
            return httpx.Response(200, json={"result": True})
        if len(parts) >= 3 and parts[0] == "collections" and parts[2] == "points":
            action = parts[3] if len(parts) > 3 else ""
            if method == "PUT" and not action:
                for point in payload.get("points", []):
                    state["points"][str(point["id"])] = point
                return httpx.Response(200, json={"result": True})
            if action == "scroll":
                state["last_scroll_filter"] = payload.get("filter")
                must = (payload.get("filter") or {}).get("must") or []
                points = list(state["points"].values())
                should = (payload.get("filter") or {}).get("should") or []
                text_tokens: list[str] = []
                for clause in must:
                    if isinstance(clause, Mapping) and clause.get("key") == "__source":
                        source = (clause.get("match") or {}).get("value")
                        points = [
                            point
                            for point in points
                            if point["payload"].get("__source") == source
                        ]
                for clause in should:
                    if (
                        isinstance(clause, Mapping)
                        and clause.get("key") == "__text"
                        and isinstance(clause.get("match"), Mapping)
                    ):
                        text_tokens.append(str(clause["match"].get("text", "")).lower())
                if text_tokens:
                    points = [
                        point
                        for point in points
                        if any(
                            token in str(point["payload"].get("__text", "")).lower()
                            for token in text_tokens
                        )
                    ]
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points": points[: int(payload.get("limit", 100))],
                            "next_page_offset": None,
                        }
                    },
                )
            if action == "delete":
                for pid in payload.get("points", []):
                    state["points"].pop(str(pid), None)
                return httpx.Response(200, json={"result": True})
            if action == "search":
                must = (payload.get("filter") or {}).get("must") or []
                points = list(state["points"].values())
                for clause in must:
                    if isinstance(clause, Mapping) and clause.get("key") == "__source":
                        source = (clause.get("match") or {}).get("value")
                        points = [
                            point
                            for point in points
                            if point["payload"].get("__source") == source
                        ]
                return httpx.Response(
                    200,
                    json={
                        "result": [
                            {
                                "id": pid,
                                "score": 0.9,
                                "payload": point["payload"],
                            }
                            for pid, point in state["points"].items()
                            if point in points
                        ][: int(payload.get("limit", 5))]
                    },
                )
        return httpx.Response(404, json={"error": request.url.path})

    transport = httpx.MockTransport(handler)
    state_path = tmp_path / "qdrant_state.sqlite3"
    index = QdrantIndex(
        "http://qdrant.test",
        "kb",
        dimensions=2,
        transport=transport,
        state_path=state_path,
    )
    chunk_a = Chunk(
        text="refund policy within 14 days",
        source_uri="docs/a.md",
        metadata={"acl": ["team-a"], "chunk_index": 0},
    )
    chunk_b = Chunk(
        text="refund exceptions for team b",
        source_uri="docs/b.md",
        metadata={"acl": "team-b", "chunk_index": 0},
    )
    chunk_public = Chunk(
        text="public refund overview",
        source_uri="docs/public.md",
        metadata={"chunk_index": 0},
    )
    index.upsert_batch(
        [
            (chunk_a, [0.1, 0.2], "hash-a"),
            (chunk_b, [0.2, 0.1], "hash-b"),
            (chunk_public, [0.3, 0.4], "hash-p"),
        ],
        source_id="docs",
    )
    assert index.source_counts() == {"docs": 3}
    assert index.source_ids() == ["docs"]

    hits = index.search([0.1, 0.2], top_k=5, principals=["team-a"])
    assert {hit.source_uri for hit in hits} == {"docs/a.md", "docs/public.md"}
    hits_b = index.search([0.1, 0.2], top_k=5, principals=["team-b"])
    assert {hit.source_uri for hit in hits_b} == {"docs/b.md", "docs/public.md"}

    keyword = index.keyword_search("refund", top_k=5, principals=["team-a"])
    assert {hit.source_uri for hit in keyword} == {"docs/a.md", "docs/public.md"}
    keyword_b = index.keyword_search("refund", top_k=5, principals=["team-b"])
    assert {hit.source_uri for hit in keyword_b} == {"docs/b.md", "docs/public.md"}
    assert state["index_puts"] == 1

    # Sidecar metadata, listing fingerprints and sync job ledger.
    index.set_metadata({"embedder": "test-embedder", "chunker": "sections"})
    index.set_listing_fingerprints("docs", {"docs/a.md": "fp-a"})
    job = __import__("langtyped.knowledge.models", fromlist=["SyncJob"]).SyncJob(
        job_id="job-1",
        source_id="docs",
        connector="MemoryConnector",
        status="success",
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        duration_ms=12.5,
        documents=3,
        chunks=3,
    )
    index.record_job(job)
    assert index.metadata() == {"embedder": "test-embedder", "chunker": "sections"}
    assert index.listing_fingerprints("docs") == {"docs/a.md": "fp-a"}
    assert [item.job_id for item in index.list_jobs("docs")] == ["job-1"]
    assert index.source_ids() == ["docs"]

    async def async_checks() -> None:
        assert {
            hit.source_uri
            for hit in await index.asearch([0.1, 0.2], top_k=5, principals=["team-a"])
        } == {"docs/a.md", "docs/public.md"}
        assert {
            hit.source_uri
            for hit in await index.akeyword_search(
                "refund", top_k=5, principals=["team-b"]
            )
        } == {"docs/b.md", "docs/public.md"}

    asyncio.run(async_checks())
    index.close()

    # State survives a new QdrantIndex pointed at the same sidecar file.
    reopened = QdrantIndex(
        "http://qdrant.test",
        "kb",
        dimensions=2,
        transport=transport,
        state_path=state_path,
    )
    assert reopened.metadata()["embedder"] == "test-embedder"
    assert reopened.listing_fingerprints("docs") == {"docs/a.md": "fp-a"}
    assert [item.job_id for item in reopened.list_jobs("docs")] == ["job-1"]
    reopened.delete_source("docs")
    assert reopened.listing_fingerprints("docs") == {}
    reopened.reset()
    assert reopened.metadata() == {}
    reopened.close()


# --------------------------------------------------------------------------- #
# ScenarioLab compiled create_agent stubs/faults and model wrapping
# --------------------------------------------------------------------------- #
def test_scenario_lab_create_agent_tool_stub_fault_and_model_wrap(
    tmp_path: Any,
) -> None:
    @tool
    def ping(value: str = "") -> str:
        """Ping a value."""
        return "pong:" + value

    def make_agent(script: list[AIMessage]) -> Any:
        return create_agent(
            scripted_agent_model(script),
            tools=[ping],
            checkpointer=InMemorySaver(),
        )

    graph = make_agent(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "ping", "args": {"value": "1"}, "id": "c1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "ping", "args": {"value": "2"}, "id": "c2"}],
            ),
            AIMessage(content="done"),
        ]
    )
    lab = ScenarioLab(graph, config={"configurable": {"thread_id": "agent-t1"}})
    lab.stub_tool("ping", text="STUBBED", when=lambda args: args.get("value") == "1")
    lab.stub_tool(
        "ping", text="ALSO-STUBBED", when=lambda args: args.get("value") == "2"
    )
    result = asyncio.run(lab.run({"messages": [{"role": "user", "content": "go"}]}))
    assert result.passed, result.error
    tool_messages = [
        message
        for message in result.state["messages"]
        if isinstance(message, ToolMessage)
    ]
    assert [str(message.content) for message in tool_messages] == [
        "STUBBED",
        "ALSO-STUBBED",
    ]
    assert result.state["messages"][-1].content == "done"

    fault_graph = make_agent(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "ping", "args": {"value": "boom"}, "id": "c1"}],
            ),
            AIMessage(content="unreachable"),
        ]
    )
    fault_lab = ScenarioLab(
        fault_graph, config={"configurable": {"thread_id": "agent-fault"}}
    )
    fault_lab.fail_tool(
        "ping",
        RuntimeError("tool exploded"),
        when=lambda args: args.get("value") == "boom",
    )
    failed = asyncio.run(
        fault_lab.run({"messages": [{"role": "user", "content": "go"}]})
    )
    assert not failed.passed and "tool exploded" in (failed.error or "")

    # Assistant target also receives tool faults through the underlying graph.
    assistant_graph = make_agent(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "ping", "args": {"value": "a"}, "id": "c1"}],
            ),
            AIMessage(content="finished"),
        ]
    )
    assistant = ChatAssistant.from_agent(assistant_graph, trace_store=":memory:")
    assistant_lab = ScenarioLab(assistant)
    assistant_lab.stub_tool("ping", text="from-assistant-lab")
    assistant_result = asyncio.run(assistant_lab.run("run tool"))
    assert assistant_result.passed
    assert "from-assistant-lab" in json.dumps(assistant_result.output)
    assistant.close()

    # Record/replay wraps chat models captured by create_agent closures.
    path = tmp_path / "agent_calls.jsonl"
    record_graph = make_agent([AIMessage(content="recorded reply")])
    record_lab = ScenarioLab(
        record_graph,
        mode="record",
        recording_path=path,
        config={"configurable": {"thread_id": "rec"}},
    )
    recorded = asyncio.run(
        record_lab.run({"messages": [{"role": "user", "content": "hi"}]})
    )
    assert recorded.passed, recorded.error
    assert path.exists() and path.read_text().strip()
    closure_models = [
        cell.cell_contents
        for cell in record_graph.nodes["model"].bound.func.__closure__
        if type(cell.cell_contents).__name__ == "ScriptedAgentModel"
    ]
    assert closure_models
    replay_graph = make_agent([AIMessage(content="unused")])
    replay_lab = ScenarioLab(
        replay_graph,
        mode="replay",
        recording_path=path,
        config={"configurable": {"thread_id": "rep"}},
    )
    replayed = asyncio.run(
        replay_lab.run({"messages": [{"role": "user", "content": "hi"}]})
    )
    assert replayed.passed, replayed.error
    assert replayed.state["messages"][-1].content == "recorded reply"


def test_scenario_lab_scenario_tool_async_when_and_delay() -> None:
    @tool
    def echo(value: str = "") -> str:
        """Echo."""
        return "echo:" + value

    def target(payload: dict[str, Any]) -> Any:
        return {"tools": payload}

    lab2 = ScenarioLab(target, overrides={"tools": [echo]})
    lab2.stub_tool(
        "echo",
        text="stubbed",
        times=1,
        when=lambda args: args.get("value") == "yes",
        delay=0.001,
    )
    wrapped = lab2._build_overrides()["tools"][0]
    assert wrapped is not echo
    assert asyncio.run(wrapped.ainvoke({"value": "no"})) == "echo:no"
    assert asyncio.run(wrapped.ainvoke({"value": "yes"})) == "stubbed"
    assert wrapped.invoke({"value": "yes"}) == "echo:yes"
    assert wrapped.invoke({"value": "yes"}) == "echo:yes"


# --------------------------------------------------------------------------- #
# Chat retention, pending TTL, cancellation/timeout and metrics
# --------------------------------------------------------------------------- #
class _Q(BaseModel):
    text: str


class _A(BaseModel):
    text: str


class _S(TypedDict, total=False):
    question: _Q
    answer: _A


def test_session_retention_and_pending_ttl() -> None:
    with pytest.raises(ValueError, match="max_history_items"):
        InMemorySessionStore(max_history_items=0)
    with pytest.raises(ValueError, match="pending_ttl_seconds"):
        InMemorySessionStore(pending_ttl_seconds=0)

    store = InMemorySessionStore(max_history_items=2)
    for index in range(5):
        store.append("s", {"i": index})
    assert [item["i"] for item in store.history("s")] == [3, 4]

    pending_store = InMemorySessionStore(pending_ttl_seconds=60)
    pending_store.save_pending("th1", {"session_id": "s", "kind": "approval"})
    pending_store.save_pending("th2", {"session_id": "s", "kind": "clarify"})
    old = (datetime.now(UTC) - timedelta(seconds=120)).isoformat()
    pending_store._pending_created["th1"] = old
    assert pending_store.prune_pending() == 1
    assert pending_store.load_pending("th1") is None
    assert [item["thread_id"] for item in pending_store.list_pending("s")] == ["th2"]
    pending_store._pending_created["th2"] = old
    assert pending_store.load_pending("th2") is None

    sanitizer = PayloadSanitizer()
    ttl_store = InMemorySessionStore(pending_ttl_seconds=0.01)
    hitl = HitlManager(ttl_store, sanitizer, pending_ttl_seconds=0.01)
    pending = PendingAnswer(
        kind="clarify",
        request={"question": "Which?"},
        context=None,
        session_id="s",
        user_scope="",
        message="m",
        turn_id="t1",
    )
    hitl.remember("th", pending)
    hitl.save("th", pending)
    assert hitl.questions("s")
    assert hitl.get("th") is not None
    stale_iso = (datetime.now(UTC) - timedelta(seconds=5)).isoformat()
    ttl_store._pending_created["th"] = stale_iso
    hitl._created["th"] = time.monotonic() - 5
    assert hitl.questions("s") == []
    assert hitl.get("th") is None


def test_chat_assistant_retention_cancel_timeout_and_metrics() -> None:
    start_event = asyncio.Event()

    def make_graph(*, slow: bool) -> TypedGraph:
        tg = TypedGraph(_S)

        if slow:

            @tg.typed_node
            async def answer(question: _Q) -> _A:
                start_event.set()
                await asyncio.sleep(1.0)
                return _A(text=question.text)

        else:

            @tg.typed_node
            def answer(question: _Q) -> _A:
                return _A(text=question.text)

        tg.add_edge(START, "answer").add_edge("answer", END)
        return tg

    fast = ChatAssistant.from_typed_graph(
        make_graph(slow=False),
        input_model=_Q,
        output_field="answer",
        trace_store=":memory:",
        session_history_limit=4,
        pending_ttl_seconds=30,
    )
    for turn in range(3):
        event = asyncio.run(fast.invoke(f"m{turn}", "history"))
        assert event.kind == "reply"
    history = fast.history("history")
    assert len(history) == 4
    assert [item["role"] for item in history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert history[-2]["text"] == "m2" and history[-1]["text"] == "m2"
    fast.close()

    async def run_metrics() -> None:
        metrics = Metrics()
        budgeted = ChatAssistant.from_typed_graph(
            make_graph(slow=True),
            input_model=_Q,
            output_field="answer",
            trace_store=":memory:",
            metrics=metrics,
            budget=RunBudget(max_seconds=0.03),
        )
        timeout_event = await budgeted.invoke("slow", "timeout-session")
        assert timeout_event.kind == "error"
        assert timeout_event.data["timeout"] is True
        assert timeout_event.data["cancelled"] is False
        trace = budgeted.tracer.store.list_traces(limit=1)[0]
        assert trace["status"] == "timeout"
        text = metrics.render_prometheus()
        assert 'langtyped_chat_turns_total{action="chat",outcome="timeout"} 1' in text
        assert 'langtyped_budget_exceeded_total{reason="max_seconds"} 1' in text
        assert 'langtyped_chat_timeouts_total{reason="max_seconds"} 1' in text
        budgeted.close()

        outbox_metrics = Metrics()
        outbox_assistant = ChatAssistant.from_typed_graph(
            make_graph(slow=False),
            input_model=_Q,
            output_field="answer",
            trace_store=":memory:",
            metrics=outbox_metrics,
            outbox_drainer=lambda graph, config: OutboxDrainReport(
                dispatched=("a",), failed=(), remaining=("b",)
            ),
        )
        outbox_reply = await outbox_assistant.invoke("ok", "outbox-session")
        assert outbox_reply.kind == "reply"
        outbox_text = outbox_metrics.render_prometheus()
        assert 'langtyped_outbox_drains_total{outcome="success"} 1' in outbox_text
        assert 'langtyped_outbox_actions_total{status="dispatched"} 1' in outbox_text
        assert 'langtyped_outbox_actions_total{status="remaining"} 1' in outbox_text
        outbox_assistant.close()

        cancel_metrics = Metrics()
        cancellable = ChatAssistant.from_typed_graph(
            make_graph(slow=True),
            input_model=_Q,
            output_field="answer",
            trace_store=":memory:",
            metrics=cancel_metrics,
        )
        start_event.clear()
        task = asyncio.create_task(cancellable.invoke("slow", "cancel-session"))
        await start_event.wait()
        assert len(cancellable.active_runs()) == 1
        assert "langtyped_active_runs 1" in cancel_metrics.render_prometheus()
        assert cancellable.cancel_run("cancel-session") == 1
        cancelled = await task
        assert cancelled.kind == "error"
        assert cancelled.data["cancelled"] is True
        assert cancelled.data["timeout"] is False
        assert cancelled.data["cancel_reason"] == "cancelled"
        assert "langtyped_active_runs 0" in cancel_metrics.render_prometheus()
        assert (
            'langtyped_chat_cancellations_total{reason="cancelled"} 1'
            in cancel_metrics.render_prometheus()
        )
        statuses = [
            item["status"] for item in cancellable.tracer.store.list_traces(limit=5)
        ]
        assert "cancelled" in statuses

        # A failing outbox drainer records an error metric and warning.
        error_metrics = Metrics()

        def broken_drainer(graph: Any, config: Any) -> Any:
            raise RuntimeError("drain failed")

        broken = ChatAssistant.from_typed_graph(
            make_graph(slow=False),
            input_model=_Q,
            output_field="answer",
            trace_store=":memory:",
            metrics=error_metrics,
            outbox_drainer=broken_drainer,
        )
        reply = await broken.invoke("ok", "outbox-error")
        assert reply.kind == "reply" and reply.data["outbox_warning"] == "drain failed"
        assert (
            'langtyped_outbox_drains_total{outcome="error"} 1'
            in error_metrics.render_prometheus()
        )
        broken.close()
        cancellable.close()

    asyncio.run(run_metrics())


# --------------------------------------------------------------------------- #
# FastMCP context metadata + real streamable HTTP auth/tracing E2E
# --------------------------------------------------------------------------- #
def test_mcp_request_info_from_context_branches() -> None:
    assert request_info_from_context(None, tool="t").tool == "t"

    class Exploding:
        @property
        def request_id(self) -> str:
            raise RuntimeError("no request")

        request_context = None

    info = request_info_from_context(Exploding(), tool="x")
    assert info.tool == "x" and info.request_id == ""

    class Request:
        scope = {"type": "websocket"}
        headers = {"Mcp-Session-Id": "sess-1", "Mcp-Protocol-Version": "2025-11-25"}

    class Session:
        client_params = None
        session_id = "session-attr"

    class Ctx:
        request_id = "42"
        request_context = type("RC", (), {"session": Session(), "request": Request()})()

    metadata = request_info_from_context(Ctx(), tool="ws").to_metadata()
    assert metadata == {
        "mcp_tool": "ws",
        "mcp_request_id": "42",
        "mcp_transport": "websocket",
        "mcp_protocol_version": "2025-11-25",
        "mcp_session_id": "sess-1",
    }


def test_mcp_streamable_http_auth_context_and_tracing_e2e() -> None:
    pytest.importorskip("mcp.server.fastmcp")
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    @tool
    def who() -> str:
        """Return caller identity and MCP request metadata."""
        info = current_mcp_request_info()
        return json.dumps(
            {
                "token": current_mcp_token(),
                "claims": current_mcp_claims(),
                "metadata": info.to_metadata() if info is not None else {},
            }
        )

    store = TraceStore(":memory:")
    tracer = Tracer(store)
    server = create_mcp_server(
        [who],
        name="http-mcp",
        tracing=MCPTraceConfig(tracer=tracer, record_arguments=True),
    )

    def verifier(token: str) -> dict[str, Any]:
        if token != "good":
            raise PermissionError("bad token")
        return {"uid": "u1"}

    app = build_mcp_http_app(server, path="/mcp", auth=verifier)
    assert server.settings.streamable_http_path == "/mcp"

    async def run() -> dict[str, Any]:
        raw_app = app.app
        payload: dict[str, Any] = {}
        async with raw_app.router.lifespan_context(raw_app):
            transport = httpx.ASGITransport(app=app)
            async with (
                httpx.AsyncClient(
                    transport=transport,
                    base_url="http://testserver",
                    headers={"Authorization": "Bearer good"},
                ) as http_client,
                streamable_http_client(
                    "http://testserver/mcp", http_client=http_client
                ) as (read_stream, write_stream, _),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                result = await session.call_tool("who", {})
                payload = json.loads(result.content[0].text)
            unauth_transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=unauth_transport, base_url="http://testserver"
            ) as client:
                response = await client.post("/mcp", json={})
                assert response.status_code == 401
                assert response.json() == {"detail": "missing bearer token"}
                bad = await client.post(
                    "/mcp",
                    json={},
                    headers={"Authorization": "Bearer bad"},
                )
                assert bad.status_code == 401
        return payload

    payload = asyncio.run(run())
    assert payload["token"] == "good"
    assert payload["claims"] == {"uid": "u1"}
    assert payload["metadata"]["mcp_tool"] == "who"
    assert payload["metadata"]["mcp_request_id"]
    assert payload["metadata"]["mcp_transport"] == "streamable-http"
    assert payload["metadata"]["mcp_protocol_version"]
    traces = store.query_traces()
    assert traces["total"] == 1
    detail = store.get_trace(traces["items"][0]["id"])
    assert detail is not None
    assert detail["metadata"]["mcp_request_id"] == payload["metadata"]["mcp_request_id"]
    assert detail["metadata"]["mcp_transport"] == "streamable-http"
    assert (
        detail["metadata"]["mcp_protocol_version"]
        == (payload["metadata"]["mcp_protocol_version"])
    )


# --------------------------------------------------------------------------- #
# TraceLimits refs/operations/decisions and MetricsTracer LLM/tool metrics
# --------------------------------------------------------------------------- #
def test_trace_limits_refs_operations_and_decisions() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(
        store,
        limits=TraceLimits(
            max_spans=10,
            max_refs_per_span=2,
            max_operations_per_span=3,
            max_decisions=2,
            max_data_chars=4000,
        ),
    )
    with tracer.trace(
        "limits",
        metadata={"decisions": [{"id": index} for index in range(5)]},
    ) as active:
        with tracer_span(
            "work",
            kind="node",
            metadata={
                "reads": [{"type": str(index)} for index in range(4)],
                "writes": [{"type": str(index)} for index in range(4)],
                "operations": [{"op": index} for index in range(6)],
                "decisions": [{"id": index} for index in range(4)],
            },
        ) as handle:
            handle.set_output({"ok": True})
        active.set_output({"done": True})
    detail = store.get_trace(store.list_traces(limit=1)[0]["id"])
    assert detail is not None
    assert detail["metadata"]["trace_truncated"] is True
    assert len(detail["metadata"]["decisions"]) == 2
    span = next(item for item in detail["spans"] if item["name"] == "work")
    metadata = span["metadata"]
    assert len(metadata["reads"]) == 2
    assert len(metadata["writes"]) == 2
    assert len(metadata["operations"]) == 3
    assert len(metadata["decisions"]) == 2


def test_metrics_tracer_tokens_cost_and_errors() -> None:
    metrics = Metrics()
    metrics_tracer = MetricsTracer(metrics)
    metrics_tracer.record_trace(
        {
            "name": "run",
            "status": "error",
            "duration_ms": 100.0,
            "spans": [
                {
                    "name": "gpt",
                    "kind": "llm",
                    "status": "error",
                    "duration_ms": 50.0,
                    "metadata": {
                        "model": "gpt",
                        "token_usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                        },
                        "cost_usd": 0.002,
                    },
                },
                {
                    "name": "legacy",
                    "kind": "llm",
                    "status": "success",
                    "duration_ms": 10.0,
                    "metadata": {
                        "model": "m2",
                        "token_usage": {
                            "input_tokens": 2,
                            "output_tokens": 3,
                        },
                    },
                },
                {
                    "name": "total-only",
                    "kind": "llm",
                    "status": "success",
                    "duration_ms": 10.0,
                    "metadata": {
                        "model": "m3",
                        "token_usage": {"total_tokens": 7},
                    },
                },
                {
                    "name": "search",
                    "kind": "tool",
                    "status": "error",
                    "duration_ms": 10.0,
                    "metadata": {},
                },
            ],
        }
    )
    text = metrics.render_prometheus()
    assert 'langtyped_llm_tokens_total{model="gpt",kind="prompt"} 10' in text
    assert 'langtyped_llm_tokens_total{model="gpt",kind="completion"} 5' in text
    assert 'langtyped_llm_tokens_total{model="m2",kind="prompt"} 2' in text
    assert 'langtyped_llm_tokens_total{model="m2",kind="completion"} 3' in text
    assert 'langtyped_llm_tokens_total{model="m3",kind="total"} 7' in text
    assert 'langtyped_llm_cost_total{model="gpt"} 0.002' in text
    assert 'langtyped_llm_errors_total{model="gpt"} 1' in text
    assert 'langtyped_tool_errors_total{tool="search"} 1' in text
