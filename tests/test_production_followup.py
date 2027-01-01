from __future__ import annotations

import asyncio
import json
import sys
import types
from typing import Any, TypedDict

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document as LangChainDocument
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import (
    ChatAssistant,
    Document,
    HashEmbedder,
    KnowledgeBase,
    LangChainVectorStoreIndex,
    MCPTraceConfig,
    MemoryIndex,
    Metrics,
    ScenarioLab,
    SqliteIndex,
    SyncJob,
    Tracer,
    TraceStore,
    TypedGraph,
    ask,
    create_mcp_server,
)
from langtyped.chat.session import InMemorySessionStore
from langtyped.knowledge import PostgresKnowledgeState
from langtyped.web import create_dashboard_app


def test_scenario_lab_serializes_concurrent_runs_on_shared_target() -> None:
    state = {"active": 0, "max_active": 0}

    async def target(payload: dict[str, Any]) -> dict[str, Any]:
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        await asyncio.sleep(0.03)
        state["active"] -= 1
        return payload

    lab = ScenarioLab(target)

    async def run() -> list[Any]:
        return await asyncio.gather(
            lab.run({"n": 1}),
            lab.run({"n": 2}),
            lab.run({"n": 3}),
        )

    results = asyncio.run(run())
    assert all(result.passed for result in results)
    assert state["max_active"] == 1


class _Question(BaseModel):
    text: str


class _Answer(BaseModel):
    text: str


class _State(TypedDict, total=False):
    question: _Question
    answer: _Answer


def _echo_graph() -> TypedGraph:
    tg = TypedGraph(_State)

    @tg.typed_node
    def answer(question: _Question) -> _Answer:
        return _Answer(text=question.text)

    tg.add_edge(START, "answer").add_edge("answer", END)
    return tg


def test_chat_history_compactor_and_replace_history() -> None:
    with pytest.raises(TypeError, match="history_compactor"):
        ChatAssistant.from_typed_graph(
            _echo_graph(),
            input_model=_Question,
            output_field="answer",
            history_compactor="not-callable",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="history_compact_threshold"):
        ChatAssistant.from_typed_graph(
            _echo_graph(),
            input_model=_Question,
            output_field="answer",
            history_compact_threshold=0,
        )

    calls: list[int] = []

    def compactor(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        calls.append(len(items))
        if len(items) < 2:
            return items
        # Fold all older user/assistant turns into one summary item.
        summary = {
            "role": "summary",
            "text": f"{len(items) - 1} earlier items",
            "kind": "summary",
        }
        return [summary, items[-1]]

    assistant = ChatAssistant.from_typed_graph(
        _echo_graph(),
        input_model=_Question,
        output_field="answer",
        trace_store=":memory:",
        history_compactor=compactor,
        history_compact_threshold=2,
    )
    for turn in range(3):
        event = asyncio.run(assistant.invoke(f"m{turn}", "compact"))
        assert event.kind == "reply"
    history = assistant.history("compact")
    assert len(history) <= 3
    assert any(item.get("role") == "summary" for item in history)
    assert calls
    # Direct manual compaction is idempotent when already compact.
    assert assistant.compact_history("compact", compactor=compactor) == 0
    assistant.close()

    # Stores replace history atomically and still enforce retention.
    store = InMemorySessionStore(max_history_items=2)
    store.append("s", {"i": 0})
    store.replace_history("s", [{"i": 1}, {"i": 2}, {"i": 3}])
    assert [item["i"] for item in store.history("s")] == [2, 3]

    # Compactor failures are isolated and return 0.
    bad = ChatAssistant.from_typed_graph(
        _echo_graph(),
        input_model=_Question,
        output_field="answer",
        trace_store=":memory:",
        history_compactor=lambda items: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    bad._append("s", {"role": "user", "text": "hi"})
    assert bad.compact_history("s") == 0
    assert bad.history("s") == [{"role": "user", "text": "hi"}]
    bad.close()


def test_knowledge_acl_policy_defaults_and_metrics() -> None:
    embedder = HashEmbedder(dimensions=16)
    metrics = Metrics()
    kb = KnowledgeBase(
        MemoryIndex(),
        embedder,
        trace=False,
        acl_principals=("team-a",),
        metrics=metrics,
    )
    kb.ingest(
        [
            Document.from_markdown(
                uri="docs/a.md",
                text="# A\n\nrefund policy for team a",
                metadata={"acl": ["team-a"]},
            ),
            Document.from_markdown(
                uri="docs/b.md",
                text="# B\n\nrefund policy for team b",
                metadata={"acl": "team-b"},
            ),
            Document.from_markdown(
                uri="docs/public.md",
                text="# Public\n\npublic refund overview",
            ),
        ],
        source_id="docs",
    )
    default_hits = kb.search("refund policy", top_k=5, hybrid=True)
    assert {hit.source_uri for hit in default_hits} == {
        "docs/a.md",
        "docs/public.md",
    }
    strict_hits = kb.search(
        "refund policy", top_k=5, hybrid=True, principals=["team-b"]
    )
    assert {hit.source_uri for hit in strict_hits} == {"docs/b.md", "docs/public.md"}

    no_public = KnowledgeBase(
        MemoryIndex(),
        embedder,
        trace=False,
        acl_principals=("team-a",),
        acl_allow_public=False,
    )
    no_public.ingest(
        [
            Document.from_markdown(
                uri="docs/a.md",
                text="# A\n\na only",
                metadata={"acl": ["team-a"]},
            ),
            Document.from_markdown(uri="docs/public.md", text="# P\n\npublic only"),
        ],
        source_id="docs",
    )
    assert {hit.source_uri for hit in no_public.search("a only")} == {"docs/a.md"}
    public_hits = {hit.source_uri for hit in no_public.search("public only")}
    assert "docs/public.md" not in public_hits
    assert public_hits <= {"docs/a.md"}

    required = KnowledgeBase(
        SqliteIndex(":memory:"), embedder, trace=False, acl_required=True
    )
    with pytest.raises(Exception, match="ACL principals"):
        required.search("anything")

    tool = kb.as_tool(principals=("team-a",))
    rendered = tool.invoke({"query": "refund policy"})
    assert "docs/a.md" in rendered
    assert "docs/b.md" not in rendered

    text = metrics.render_prometheus()
    assert 'langtyped_knowledge_ingest_total{outcome="success"} 1' in text
    assert "langtyped_knowledge_chunks_total 3" in text
    assert 'langtyped_knowledge_search_total{outcome="success"} 3' in text
    assert "langtyped_knowledge_search_hits_total" in text
    assert "langtyped_knowledge_ingest_duration_seconds" in text
    assert "langtyped_knowledge_search_duration_seconds" in text

    class BrokenIndex:
        def search(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("index down")

    kb.index = BrokenIndex()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="index down"):
        kb.search("refund")
    assert (
        'langtyped_knowledge_search_total{outcome="error"} 1'
        in metrics.render_prometheus()
    )


def test_langchain_vectorstore_index_acl_filtering() -> None:
    class FakeVectorStore:
        def __init__(self) -> None:
            self.docs = [
                LangChainDocument(
                    page_content="secret a",
                    metadata={
                        "acl": ["team-a"],
                        "_langtyped_source_id": "s",
                        "_langtyped_uri": "a.md",
                    },
                ),
                LangChainDocument(
                    page_content="public",
                    metadata={
                        "_langtyped_source_id": "s",
                        "_langtyped_uri": "p.md",
                    },
                ),
            ]

        def similarity_search_with_score_by_vector(
            self, vector: Any, k: int = 4
        ) -> list[tuple[Any, float]]:
            return [(doc, 0.9) for doc in self.docs[:k]]

    index = LangChainVectorStoreIndex(FakeVectorStore())
    hits = index.search([0.1, 0.2], principals=["team-a"])
    assert {hit.source_uri for hit in hits} == {"a.md", "p.md"}
    hits_b = index.search([0.1, 0.2], principals=["team-b"])
    assert {hit.source_uri for hit in hits_b} == {"p.md"}


def test_postgres_knowledge_state_with_fake_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="non-empty DSN"):
        PostgresKnowledgeState(" ")
    with pytest.raises(ValueError, match="schema"):
        PostgresKnowledgeState("postgresql://db/x", schema="bad-schema")
    with pytest.raises(ValueError, match="table_prefix"):
        PostgresKnowledgeState("postgresql://db/x", table_prefix="bad-prefix")

    class Result:
        def __init__(self, rows: list[dict[str, Any]] | None = None, rowcount: int = 0):
            self.rows = rows or []
            self.rowcount = rowcount

        def fetchall(self) -> list[dict[str, Any]]:
            return list(self.rows)

    class Conn:
        def __init__(self) -> None:
            self.metadata: dict[str, str] = {}
            self.listing: dict[tuple[str, str], str] = {}
            self.jobs: dict[str, dict[str, Any]] = {}
            self.closed = False

        def execute(self, sql: str, params: Any = ()) -> Result:
            norm = " ".join(sql.split()).lower()
            if norm.startswith("create"):
                return Result()
            if "delete from" in norm and "metadata" in norm:
                if "any" in norm:
                    for key in params[0]:
                        self.metadata.pop(key, None)
                else:
                    self.metadata.clear()
                return Result()
            if "insert into" in norm and "metadata" in norm:
                self.metadata[str(params[0])] = str(params[1])
                return Result()
            if "select key, value from" in norm and "metadata" in norm:
                return Result(
                    [
                        {"key": key, "value": self.metadata[key]}
                        for key in sorted(self.metadata)
                    ]
                )
            if "select uri, fingerprint" in norm:
                source = params[0]
                return Result(
                    [
                        {"uri": uri, "fingerprint": fp}
                        for (sid, uri), fp in sorted(self.listing.items())
                        if sid == source
                    ]
                )
            if "delete from" in norm and "listing_fingerprints" in norm:
                if "where source_id" in norm:
                    source = params[0]
                    count = sum(1 for sid, _ in self.listing if sid == source)
                    self.listing = {
                        key: value
                        for key, value in self.listing.items()
                        if key[0] != source
                    }
                    return Result(rowcount=count)
                self.listing.clear()
                return Result()
            if "insert into" in norm and "listing_fingerprints" in norm:
                self.listing[(params[0], params[1])] = params[2]
                return Result()
            if "insert into" in norm and "sync_jobs" in norm:
                self.jobs[params[0]] = {
                    "job_id": params[0],
                    "source_id": params[1],
                    "started_at": params[2],
                    "status": params[3],
                    "payload_json": params[4],
                }
                return Result()
            if "select payload_json" in norm and "sync_jobs" in norm:
                rows = sorted(
                    self.jobs.values(),
                    key=lambda item: item["started_at"],
                    reverse=True,
                )
                if "where source_id" in norm:
                    rows = [row for row in rows if row["source_id"] == params[0]]
                limit = params[-1]
                return Result(
                    [{"payload_json": row["payload_json"]} for row in rows[:limit]]
                )
            if "delete from" in norm and "sync_jobs" in norm:
                if "where source_id" in norm:
                    self.jobs = {
                        key: value
                        for key, value in self.jobs.items()
                        if value["source_id"] != params[0]
                    }
                else:
                    self.jobs.clear()
                return Result()
            if "select distinct source_id" in norm:
                return Result(
                    [
                        {"source_id": source}
                        for source in sorted({sid for sid, _ in self.listing})
                    ]
                )
            raise AssertionError(f"unhandled SQL: {sql}")

        def close(self) -> None:
            self.closed = True

    connection = Conn()
    fake = types.ModuleType("psycopg")
    fake.connect = lambda dsn, **kwargs: connection  # type: ignore[attr-defined]
    rows_mod = types.ModuleType("psycopg.rows")
    rows_mod.dict_row = object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    monkeypatch.setitem(sys.modules, "psycopg.rows", rows_mod)

    state = PostgresKnowledgeState("postgresql://db/x", schema="s", table_prefix="kb_")
    state.set_metadata({"embedder": "h"})
    assert state.metadata() == {"embedder": "h"}
    state.delete_metadata(["embedder"])
    assert state.metadata() == {}
    state.set_listing_fingerprints("docs", {"a.md": "fp"})
    assert state.listing_fingerprints("docs") == {"a.md": "fp"}
    assert state.source_ids() == ["docs"]
    job = SyncJob(
        job_id="j1",
        source_id="docs",
        connector="MemoryConnector",
        status="success",
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        duration_ms=1.0,
        documents=1,
        chunks=1,
    )
    state.record_job(job)
    assert [item.job_id for item in state.list_jobs("docs")] == ["j1"]
    assert state.list_jobs("missing") == []
    state.delete_source("docs")
    assert state.listing_fingerprints("docs") == {} and state.list_jobs("docs") == []
    state.set_metadata({"x": "y"})
    state.reset()
    assert state.metadata() == {}
    with state:
        state.close()
    assert connection.closed


def _clarify_graph() -> TypedGraph:
    tg = TypedGraph(_State)

    @tg.typed_node
    def handle(question: _Question) -> _Answer:
        reply = ask({"question": "Which order?"}, kind="clarify")
        text = reply.get("text") if isinstance(reply, dict) else reply
        return _Answer(text=f"{question.text}:{text}")

    tg.add_edge(START, "handle").add_edge("handle", END)
    return tg


def test_mcp_assistant_chat_and_answer_are_traced() -> None:
    pytest.importorskip("mcp.server.fastmcp")
    assistant = ChatAssistant.from_typed_graph(
        _clarify_graph(),
        input_model=_Question,
        output_field="answer",
        trace_store=":memory:",
    )
    store = TraceStore(":memory:")
    tracing = MCPTraceConfig(tracer=Tracer(store), record_arguments=True)
    server = create_mcp_server(assistant, name="traced-mcp", tracing=tracing)

    async def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        content, structured = await server.call_tool(name, arguments)
        return dict(structured) if structured else json.loads(content[0].text)

    first = asyncio.run(call("chat", {"message": "refund", "session_id": "s1"}))
    assert first["status"] == "question"
    resumed = asyncio.run(
        call(
            "answer",
            {"thread_id": first["thread_id"], "text": "ORD-1"},
        )
    )
    assert resumed["status"] == "reply"
    names = {item["name"] for item in store.list_traces(limit=10)}
    assert {"chat", "answer"} <= names
    detail = store.get_trace(store.list_traces(limit=10)[0]["id"])
    assert detail is not None
    assert detail["metadata"]["channel"] == "mcp"
    assert detail["metadata"]["mcp_tool"] in {"chat", "answer"}
    assistant.close()


def test_trace_stats_and_dashboard_timeout_filter() -> None:
    store = TraceStore(":memory:")
    for status in ("success", "error", "cancelled", "timeout"):
        trace_id = store.create_trace(f"t-{status}")
        store.finish_trace(trace_id, status=status)
    stats = store.query_traces()["stats"]
    assert stats["traces"] == 4
    assert stats["success"] == 1
    assert stats["errors"] == 1
    assert stats["cancelled"] == 1
    assert stats["timeout"] == 1
    assert len(store.list_traces(status="timeout")) == 1
    with TestClient(create_dashboard_app(store)) as client:
        html = client.get("/traces").text
        assert 'data-v="timeout"' in html
        items = client.get("/api/traces?status=timeout").json()["items"]
        assert [item["name"] for item in items] == ["t-timeout"]
