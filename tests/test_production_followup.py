from __future__ import annotations

import asyncio
import json
import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, TypedDict

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document as LangChainDocument
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import ChatAssistant, ScenarioLab, Tracer, TraceStore, TypedGraph, ask
from langtyped.chat import (
    ModelSummaryCompactor,
    SummaryHistoryCompactor,
    TokenBudgetHistoryCompactor,
)
from langtyped.chat.session import InMemorySessionStore
from langtyped.knowledge import (
    Document,
    HashEmbedder,
    InMemoryConnector,
    KnowledgeBase,
    LangChainVectorStoreIndex,
    MemoryIndex,
    PostgresKnowledgeState,
    SearchHit,
    SqliteIndex,
    SyncJob,
)
from langtyped.mcp import MCPTraceConfig, create_mcp_server
from langtyped.metrics import Metrics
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
            self.fail_listing_insert = False

        @contextmanager
        def transaction(self) -> Iterator[None]:
            snapshot = (
                dict(self.metadata),
                dict(self.listing),
                {key: dict(value) for key, value in self.jobs.items()},
            )
            try:
                yield
            except BaseException:
                (
                    self.metadata,
                    self.listing,
                    self.jobs,
                ) = snapshot
                raise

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
                if self.fail_listing_insert:
                    raise RuntimeError("listing insert failed")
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
    connection.fail_listing_insert = True
    with pytest.raises(RuntimeError, match="listing insert failed"):
        state.set_listing_fingerprints("docs", {"b.md": "fp-b"})
    assert state.listing_fingerprints("docs") == {"a.md": "fp"}
    connection.fail_listing_insert = False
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
        assert "s.cancelled" in html and "s.timeout" in html
        items = client.get("/api/traces?status=timeout").json()["items"]
        assert [item["name"] for item in items] == ["t-timeout"]


def test_summary_token_budget_and_model_compactors() -> None:
    items = [
        {"role": "user", "text": "hello there"},
        {"role": "assistant", "text": "general kenobi"},
        {"role": "user", "text": "second question"},
        {"role": "assistant", "text": "second answer"},
    ]
    with pytest.raises(ValueError, match="keep_last"):
        SummaryHistoryCompactor(keep_last=-1)
    with pytest.raises(ValueError, match="max_summary_chars"):
        SummaryHistoryCompactor(max_summary_chars=0)
    with pytest.raises(ValueError, match="max_items"):
        SummaryHistoryCompactor(max_items=0)
    with pytest.raises(TypeError, match="summarize"):
        SummaryHistoryCompactor(summarize="bad")  # type: ignore[arg-type]

    compactor = SummaryHistoryCompactor(keep_last=2, max_items=3, max_summary_chars=120)
    compacted = compactor(items)
    assert len(compacted) == 3
    assert compacted[0]["role"] == "summary"
    assert compacted[0]["kind"] == "summary"
    assert compacted[0]["compacted_count"] == 2
    assert compacted[0]["source_roles"] == ["user", "assistant"]
    assert compacted[1:] == items[-2:]
    assert len(str(compacted[0]["text"])) <= 120
    assert compactor(items[:2]) == items[:2]

    custom = SummaryHistoryCompactor(
        keep_last=1, summarize=lambda older: f"{len(older)} messages"
    )
    custom_result = custom(items)
    assert custom_result[0]["text"].endswith("3 messages")
    assert custom_result[1:] == items[-1:]

    with pytest.raises(ValueError, match="max_tokens"):
        TokenBudgetHistoryCompactor(0)
    with pytest.raises(ValueError, match="keep_last"):
        TokenBudgetHistoryCompactor(10, keep_last=-1)
    with pytest.raises(ValueError, match="max_summary_chars"):
        TokenBudgetHistoryCompactor(10, max_summary_chars=0)
    with pytest.raises(ValueError, match="max_items"):
        TokenBudgetHistoryCompactor(10, max_items=0)
    with pytest.raises(TypeError, match="token_counter"):
        TokenBudgetHistoryCompactor(10, token_counter="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="summary_compactor"):
        TokenBudgetHistoryCompactor(10, summary_compactor="bad")  # type: ignore[arg-type]

    def counter(rows: list[dict[str, Any]]) -> int:
        return sum(len(str(row.get("text", ""))) for row in rows)

    token_budget = TokenBudgetHistoryCompactor(
        max_tokens=30,
        keep_last=1,
        max_summary_chars=60,
        token_counter=counter,
    )
    assert token_budget(items[:2]) == items[:2]
    budgeted = token_budget(items)
    assert counter(budgeted) <= 30 or len(budgeted) == 1
    assert any(row.get("role") == "summary" for row in budgeted)
    custom_called: list[int] = []
    token_custom = TokenBudgetHistoryCompactor(
        10,
        token_counter=lambda rows: 100,
        summary_compactor=lambda rows: (
            custom_called.append(len(rows)) or [{"role": "summary", "text": "x" * 100}]
        ),
    )
    shrunk = token_custom(items)
    assert custom_called == [4]
    assert len(str(shrunk[0]["text"])) < 100

    class FakeModel:
        async def ainvoke(self, messages: Any) -> Any:
            await asyncio.sleep(0)
            return types.SimpleNamespace(content="model summary")

    model_compactor = ModelSummaryCompactor(
        FakeModel(), keep_last=1, max_summary_chars=80
    )
    model_result = asyncio.run(model_compactor(items))
    assert model_result[0]["text"] == "model summary"
    assert model_result[1:] == items[-1:]

    class BrokenModel:
        async def ainvoke(self, messages: Any) -> Any:
            raise RuntimeError("model down")

    fallback_result = asyncio.run(
        ModelSummaryCompactor(BrokenModel(), keep_last=1, max_items=2)(items)
    )
    assert fallback_result[0]["role"] == "summary"
    assert "model down" not in fallback_result[0]["text"]

    class SyncModel:
        def invoke(self, messages: Any) -> Any:
            return types.SimpleNamespace(content=[{"text": "sync summary"}])

    sync_result = asyncio.run(
        ModelSummaryCompactor(
            SyncModel(), keep_last=1, system_prompt="Be brief", max_items=2
        )(items)
    )
    assert sync_result[0]["text"] == "sync summary"


def test_chat_async_compactor_and_token_budget_integration() -> None:
    async_calls: list[int] = []

    async def async_compactor(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        await asyncio.sleep(0)
        async_calls.append(len(items))
        if len(items) < 2:
            return items
        return [{"role": "summary", "kind": "summary", "text": "async"}, items[-1]]

    assistant = ChatAssistant.from_typed_graph(
        _echo_graph(),
        input_model=_Question,
        output_field="answer",
        trace_store=":memory:",
        history_compactor=async_compactor,
        history_compact_threshold=2,
    )
    assistant._append("manual", {"role": "user", "text": "one"})
    with pytest.raises(TypeError, match="acompact_history"):
        assistant.compact_history("manual", force=True)
    assistant._append("manual", {"role": "assistant", "text": "two"})
    assistant._append("manual", {"role": "user", "text": "three"})
    removed = asyncio.run(assistant.acompact_history("manual", force=True))
    assert removed == 1
    assert assistant.history("manual")[0]["role"] == "summary"

    event = asyncio.run(assistant.invoke("hello", "auto"))
    assert event.kind == "reply"
    assert async_calls
    assistant.close()

    with pytest.raises(ValueError, match="history_token_budget"):
        ChatAssistant.from_typed_graph(
            _echo_graph(),
            input_model=_Question,
            output_field="answer",
            history_token_budget=0,
        )
    with pytest.raises(TypeError, match="history_token_counter"):
        ChatAssistant.from_typed_graph(
            _echo_graph(),
            input_model=_Question,
            output_field="answer",
            history_token_counter="bad",  # type: ignore[arg-type]
        )

    budget_calls: list[int] = []

    def budget_compactor(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        budget_calls.append(len(items))
        if len(items) < 2:
            return items
        return [{"role": "summary", "text": "compacted"}, items[-1]]

    budget_assistant = ChatAssistant.from_typed_graph(
        _echo_graph(),
        input_model=_Question,
        output_field="answer",
        trace_store=":memory:",
        history_compactor=budget_compactor,
        history_token_budget=15,
        history_token_counter=lambda rows: len(rows) * 10,
    )
    assert asyncio.run(budget_assistant.invoke("one", "budget")).kind == "reply"
    assert budget_calls
    assert any(
        item.get("role") == "summary" for item in budget_assistant.history("budget")
    )
    budget_assistant.close()


def test_knowledge_acl_overfetch_for_legacy_index() -> None:
    class LegacyIndex:
        def __init__(self) -> None:
            self.search_calls: list[int] = []
            self.keyword_calls: list[int] = []
            self.hits = [
                SearchHit(
                    text="forbidden",
                    source_uri="bad.md",
                    metadata={"acl": ["other"]},
                    score=0.9,
                ),
                SearchHit(
                    text="forbidden too",
                    source_uri="bad2.md",
                    metadata={"acl": ["other"]},
                    score=0.8,
                ),
                SearchHit(
                    text="allowed",
                    source_uri="ok.md",
                    metadata={"acl": ["ok"]},
                    score=0.7,
                ),
            ]

        def search(
            self,
            vector: Any,
            *,
            top_k: int = 5,
            filters: Any = None,
            source_id: str | None = None,
        ) -> list[SearchHit]:
            self.search_calls.append(top_k)
            return self.hits[:top_k]

        def keyword_search(
            self,
            text: str,
            *,
            top_k: int = 5,
            filters: Any = None,
            source_id: str | None = None,
        ) -> list[SearchHit]:
            self.keyword_calls.append(top_k)
            return self.hits[:top_k]

        def document_hashes(self, source_id: str) -> dict[str, str]:
            return {}

        def delete_source(self, source_id: str) -> int:
            return 0

        def count(self) -> int:
            return len(self.hits)

        def close(self) -> None:
            return None

    with pytest.raises(Exception, match="acl_overfetch"):
        KnowledgeBase(LegacyIndex(), HashEmbedder(8), trace=False, acl_overfetch=0)
    legacy = LegacyIndex()
    kb = KnowledgeBase(
        legacy,
        HashEmbedder(8),
        trace=False,
        acl_principals=("ok",),
        acl_overfetch=4,
    )
    hits = kb.search("q", top_k=1)
    assert [hit.source_uri for hit in hits] == ["ok.md"]
    assert legacy.search_calls == [4]
    hybrid_hits = kb.search("q", top_k=1, hybrid=True)
    assert [hit.source_uri for hit in hybrid_hits] == ["ok.md"]
    assert legacy.search_calls[-1] == 16
    assert legacy.keyword_calls[-1] == 16


def test_knowledge_connector_and_retrieval_metrics() -> None:
    metrics = Metrics()
    kb = KnowledgeBase(
        MemoryIndex(),
        HashEmbedder(8),
        trace=False,
        metrics=metrics,
    )
    kb.ingest(
        [Document.from_markdown(uri="docs/a.md", text="# A\n\nmetric document")],
        source_id="docs",
    )
    hits = kb.search("metric", top_k=2, hybrid=True)
    assert hits
    asyncio.run(
        kb.aingest_connector(
            InMemoryConnector({"docs/b.md": "# B\n\nconnector body"}, source_id="mem")
        )
    )

    class BrokenConnector:
        source_id = "broken"

        async def fetch(self) -> list[Any]:
            raise RuntimeError("connector down")

    with pytest.raises(RuntimeError, match="connector down"):
        asyncio.run(kb.aingest_connector(BrokenConnector()))

    text = metrics.render_prometheus()
    assert (
        'langtyped_knowledge_connector_total{connector="InMemoryConnector",outcome="success"} 1'
        in text
    )
    assert (
        'langtyped_knowledge_connector_total{connector="BrokenConnector",outcome="error"} 1'
        in text
    )
    assert "langtyped_knowledge_connector_duration_seconds_count" in text
    assert "langtyped_knowledge_retrieval_duration_seconds_count" in text
    snapshot = metrics.snapshot()
    assert (
        snapshot["langtyped_knowledge_retrieval_duration_seconds"]["hybrid=true"][
            "count"
        ]
        == 1
    )


def test_mcp_stateful_http_client_metadata_e2e() -> None:
    pytest.importorskip("mcp.server.fastmcp")
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.types import Implementation

    from langtyped.mcp import build_mcp_http_app
    from langtyped.tools import tool

    @tool
    def info() -> str:
        """Return ok."""
        return "ok"

    store = TraceStore(":memory:")
    server = create_mcp_server(
        [info],
        name="stateful-mcp",
        tracing=MCPTraceConfig(tracer=Tracer(store)),
    )
    app = build_mcp_http_app(
        server,
        path="/mcp",
        stateless_http=False,
        auth=lambda token: {"uid": "u1"} if token == "good" else None,
    )

    async def run() -> None:
        raw_app = app.app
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
                ClientSession(
                    read_stream,
                    write_stream,
                    client_info=Implementation(name="stateful-test", version="1.2.3"),
                ) as session,
            ):
                await session.initialize()
                result = await session.call_tool("info", {})
                assert result.content[0].text == "ok"

    asyncio.run(run())
    detail = store.get_trace(store.list_traces(limit=1)[0]["id"])
    assert detail is not None
    metadata = detail["metadata"]
    assert metadata["mcp_client_name"] == "stateful-test"
    assert metadata["mcp_client_version"] == "1.2.3"
    assert metadata["mcp_protocol_version"]
    assert metadata["mcp_session_id"]
