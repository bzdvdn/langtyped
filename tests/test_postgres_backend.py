from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any, TypedDict

import pytest
from fastapi.testclient import TestClient
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import ChatAssistant, TraceColumn, TypedGraph, ask, assistant_state
from langtyped.chat import PostgresSessionStore, open_session_store
from langtyped.graph import verify_provenance
from langtyped.knowledge import PostgresKnowledgeState
from langtyped.postgres import (
    PostgresProvenanceStore,
    PostgresTraceStore,
    apostgres_checkpointer,
    postgres_checkpointer,
)
from langtyped.tracing import open_trace_store
from langtyped.web import create_trace_router

DSN = os.environ.get("LANGTYPED_POSTGRES_DSN", "")
pytestmark = pytest.mark.skipif(
    not DSN,
    reason="set LANGTYPED_POSTGRES_DSN to run PostgreSQL backend tests",
)


@pytest.fixture
def schema() -> Any:
    name = f"fa_test_{uuid.uuid4().hex[:10]}"
    yield name
    import psycopg

    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')


class Question(BaseModel):
    text: str


class ApprovalRequestModel(BaseModel):
    title: str


class ApprovalDecisionModel(BaseModel):
    approved: bool
    note: str = ""


class Answer(BaseModel):
    text: str


@assistant_state(provenance_limit=20)
class ChatState(TypedDict, total=False):
    question: Question
    reply: Answer


def _chat_graph() -> TypedGraph:
    tg = TypedGraph(ChatState)

    @tg.typed_node
    def handle(question: Question) -> Answer:
        if question.text.startswith("approve"):
            decision = ask(
                ApprovalRequestModel(title="Approve deploy?"),
                response_model=ApprovalDecisionModel,
                kind="approval",
            )
            return Answer(text=f"{question.text}:{decision.approved}:{decision.note}")
        return Answer(text="echo:" + question.text)

    tg.add_edge(START, "handle").add_edge("handle", END)
    return tg


def test_postgres_provenance_store_and_sidecar(schema: str) -> None:
    store = PostgresProvenanceStore(DSN, schema=schema, table_prefix="")
    try:

        @assistant_state(provenance="sidecar", provenance_store=store, outbox=False)
        class SidecarState(TypedDict, total=False):
            question: Question
            reply: Answer

        tg = TypedGraph(SidecarState)

        @tg.typed_node
        def handle(question: Question) -> Answer:
            return Answer(text="sidecar:" + question.text)

        tg.add_edge(START, "handle").add_edge("handle", END)
        state = tg.compile().invoke({"question": {"text": "hi"}})
        assert state["reply"] == Answer(text="sidecar:hi")
        assert verify_provenance(state, SidecarState, Answer) is True

        record = {"id": "pg:n1", "node": "n1", "inputs": [], "outputs": []}
        store.put_record(record, thread_id="t1")
        store.put_record(record)
        assert store.get_record("pg:n1") == record
        assert store.get_record("missing") is None
        assert store.get_records(["pg:n1", "missing"]) == {"pg:n1": record}
        with pytest.raises(ValueError, match="non-empty id"):
            store.put_record({"node": "bad"})
        with pytest.raises(ValueError, match="requires"):
            store.prune()
        with pytest.raises(ValueError, match="max_age_days"):
            store.prune(max_age_days=0)
        with pytest.raises(ValueError, match="keep_last"):
            store.prune(keep_last=-1)
        assert store.prune(max_age_days=30) >= 0
    finally:
        store.close()


def test_postgres_knowledge_state_contract(schema: str) -> None:
    from langtyped.knowledge import SyncJob

    state = PostgresKnowledgeState(DSN, schema=schema, table_prefix="kb_")
    try:
        state.set_metadata({"embedder": "hash:8"})
        assert state.metadata() == {"embedder": "hash:8"}
        state.delete_metadata(["embedder"])
        assert state.metadata() == {}
        state.set_listing_fingerprints("docs", {"a.md": "fp-a", "b.md": "fp-b"})
        assert state.listing_fingerprints("docs") == {"a.md": "fp-a", "b.md": "fp-b"}
        assert state.source_ids() == ["docs"]
        job = SyncJob(
            job_id="job-1",
            source_id="docs",
            connector="MemoryConnector",
            status="success",
            started_at="2026-01-01T00:00:00+00:00",
            finished_at="2026-01-01T00:00:01+00:00",
            duration_ms=1.0,
            documents=2,
            chunks=2,
        )
        state.record_job(job)
        assert [item.job_id for item in state.list_jobs("docs")] == ["job-1"]
        state.delete_source("docs")
        assert state.listing_fingerprints("docs") == {}
        assert state.list_jobs("docs") == []
        state.set_metadata({"x": "y"})
        state.reset()
        assert state.metadata() == {}
    finally:
        state.close()


def test_postgres_trace_store_contract(schema: str) -> None:
    store = PostgresTraceStore(DSN, schema=schema, table_prefix="")
    try:
        first = store.create_trace(
            "support-chat",
            {"question": "refund"},
            thread_id="thread-1",
            metadata={"session_id": "sess-1"},
        )
        store.add_span(
            first,
            "llm",
            kind="llm",
            input={"q": "refund"},
            output={"a": "30 days"},
            metadata={"token_usage": {"total_tokens": 12}, "cost_usd": 0.02},
        )
        store.add_span(first, "tool", kind="tool", output={"ok": True})
        store.finish_trace(
            first,
            output={"reply": "within 30 days"},
            duration_ms=12.5,
            metadata={"extra": "x"},
        )
        second = store.create_trace(
            "devops",
            {"question": "pods"},
            thread_id="thread-2",
            metadata={"session_id": "sess-2"},
        )
        store.add_span(second, "kubectl", kind="tool", error="boom", status="error")
        store.finish_trace(second, status="error", error="failed", duration_ms=7.0)

        assert store.count_traces() == 2
        assert store.tag_trace(first, "review", "check") is True
        assert store.tag_trace("missing", "review") is False
        assert store.tag_traces([first, second, "missing"], "bulk") == 2
        assert store.list_tags(first)[0]["tag"] == "review"
        assert {item["tag"] for item in store.list_tag_vocabulary()} == {
            "review",
            "bulk",
        }
        assert store.untag_traces([first, second], "bulk") == 2
        assert store.remove_tag(first, "review") is True
        assert store.remove_tag(first, "review") is False

        page = store.query_traces(limit=10)
        assert page["total"] == 2
        assert page["stats"]["traces"] == 2
        assert page["stats"]["errors"] == 1
        assert page["stats"]["llm_spans"] == 1
        assert page["stats"]["tool_spans"] == 2
        assert page["stats"]["tokens"] == 12
        assert page["stats"]["cost_usd"] == pytest.approx(0.02)
        assert page["items"][0]["session_id"] == "sess-2"

        assert store.query_traces(status="error")["total"] == 1
        assert store.query_traces(name="support")["total"] == 1
        assert store.query_traces(query="boom")["total"] == 1
        assert store.query_traces(kind="llm")["total"] == 1
        assert store.query_traces(thread_id="thread-1")["total"] == 1
        assert store.query_traces(session_id="sess-1")["total"] == 1
        assert (
            store.query_traces(sort="duration_ms", order="asc")["items"][0]["id"]
            == second
        )
        with pytest.raises(ValueError, match="limit"):
            store.query_traces(limit=0)
        with pytest.raises(ValueError, match="order"):
            store.query_traces(order="sideways")
        with pytest.raises(ValueError, match="sort"):
            store.query_traces(sort="bad")

        sessions = store.sessions()
        assert sessions["total"] == 2
        assert {item["session_id"] for item in sessions["items"]} == {
            "sess-1",
            "sess-2",
        }
        assert store.sessions(query="sess-1")["total"] == 1

        with_columns = store.query_traces(
            limit=10,
            columns=[
                TraceColumn(label="Reply", field="reply"),
                TraceColumn(label="Tool", kind="tool", field="ok"),
            ],
        )
        by_id = {item["id"]: item for item in with_columns["items"]}
        assert by_id[first]["fields"]["Reply"] == "within 30 days"
        assert by_id[first]["fields"]["Tool"] == "true"
        assert store.field_values(
            first, [TraceColumn(label="Reply", field="reply")]
        ) == {"Reply": "within 30 days"}
        assert store.field_values("missing", [TraceColumn(label="X", field="x")]) == {}

        trace = store.get_trace(first)
        assert trace is not None
        assert trace["input"] == {"question": "refund"}
        assert trace["output"] == {"reply": "within 30 days"}
        assert trace["metadata"]["session_id"] == "sess-1"
        assert trace["span_total"] == 2
        assert trace["tool_spans"] == 1 and trace["llm_spans"] == 1
        assert [span["name"] for span in trace["spans"]] == ["llm", "tool"]
        assert (
            store.get_trace(first, span_limit=1, span_offset=1)["spans"][0]["name"]
            == "tool"
        )
        assert store.get_trace("missing") is None
        with pytest.raises(ValueError, match="span_limit"):
            store.get_trace(first, span_limit=-1)

        assert store.delete_session("sess-2") == 1
        assert store.count_traces() == 1
        assert store.prune(keep_last=1) == 0
        third = store.create_trace("third")
        store.finish_trace(third)
        assert store.prune(keep_last=1) == 1
        assert store.count_traces() == 1
        assert store.delete_trace(str(third)) is True
        assert store.delete_trace(str(third)) is False
        with pytest.raises(ValueError, match="max_age_days or keep_last"):
            store.prune()
        with pytest.raises(ValueError, match="max_age_days"):
            store.prune(max_age_days=-1)
    finally:
        store.close()
        store.close()  # idempotent


def test_postgres_trace_search_cursor_facets_and_saved_views(schema: str) -> None:
    store = PostgresTraceStore(DSN, schema=schema, table_prefix="")
    try:
        first = store.create_trace(
            "alpha",
            {"question": "hello"},
            thread_id="t1",
            metadata={"session_id": "sess-a"},
        )
        store.add_span(first, "lookup-tool", kind="tool", output={"ok": True})
        store.finish_trace(first, status="success", duration_ms=10)
        second = store.create_trace("beta", {"question": "second"}, thread_id="t2")
        store.add_span(second, "broken-tool", kind="tool", status="error", error="boom")
        store.finish_trace(second, status="error", error="failed", duration_ms=20)
        store.tag_trace(first, "review")

        assert store.query_traces(query="broken-tool")["total"] == 1
        assert store.query_traces(query="boom")["items"][0]["id"] == second
        assert store.query_traces(query="no-such-text")["total"] == 0

        page1 = store.query_traces(limit=1)
        assert page1["next_cursor"]
        page2 = store.query_traces(limit=1, cursor=page1["next_cursor"])
        assert page2["next_cursor"] is None
        ids = [item["id"] for item in page1["items"] + page2["items"]]
        assert len(set(ids)) == 2
        with pytest.raises(ValueError, match="invalid cursor"):
            store.query_traces(cursor="bad")
        with pytest.raises(ValueError, match="does not match"):
            store.query_traces(sort="name", cursor=page1["next_cursor"])

        facets = store.facets()
        assert facets["total"] == 2
        assert {item["value"]: item["count"] for item in facets["statuses"]} == {
            "success": 1,
            "error": 1,
        }
        assert {item["tag"]: item["count"] for item in facets["tags"]} == {"review": 1}

        view = store.save_saved_view("Errors", {"status": "error"})
        assert view["params"] == {"status": "error"}
        updated = store.save_saved_view(
            "Errors 2", {"status": "error", "q": "boom"}, view_id=view["id"]
        )
        assert updated["id"] == view["id"]
        assert [item["name"] for item in store.list_saved_views()] == ["Errors 2"]
        assert store.delete_saved_view(view["id"]) is True
        assert store.delete_saved_view(view["id"]) is False
        with pytest.raises(ValueError, match="empty"):
            store.save_saved_view(" ")
    finally:
        store.close()


def test_postgres_open_helpers_and_trace_router(schema: str) -> None:
    store = open_trace_store(DSN, schema=schema, table_prefix="api_")
    assert isinstance(store, PostgresTraceStore)
    session_store = open_session_store(DSN, schema=schema, table_prefix="api_")
    assert isinstance(session_store, PostgresSessionStore)
    try:
        trace_id = store.create_trace("web", {"q": "hi"})
        store.finish_trace(trace_id, output={"ok": True})
        from fastapi import FastAPI

        app = FastAPI()
        app.include_router(create_trace_router(store))
        with TestClient(app) as client:
            assert client.get("/api/traces").json()["total"] == 1
            assert client.get("/traces").status_code == 200
            assert client.get(f"/api/traces/{trace_id}").json()["output"] == {
                "ok": True
            }
    finally:
        store.close()
        session_store.close()
    with pytest.raises(TypeError, match="PostgreSQL options"):
        open_trace_store(":memory:", schema="bad")


def test_postgres_session_store_and_pending_roundtrip(schema: str) -> None:
    store = PostgresSessionStore(DSN, schema=schema, table_prefix="")
    try:
        store.append("s1", {"role": "user", "text": "hello"})
        store.append("s1", {"role": "assistant", "text": "hi", "trace_id": "t1"})
        assert store.history("s1") == [
            {"role": "user", "text": "hello"},
            {"role": "assistant", "text": "hi", "trace_id": "t1"},
        ]
        store.save_pending(
            "thread-1",
            {"kind": "approval", "request": {"title": "ok?"}, "session_id": "s1"},
        )
        assert store.load_pending("thread-1")["kind"] == "approval"
        listed = store.list_pending()
        assert len(listed) == 1
        assert listed[0]["thread_id"] == "thread-1"
        assert listed[0]["kind"] == "approval"
        assert store.list_pending("s1")[0]["thread_id"] == "thread-1"
        assert store.list_pending("other") == []
        store.save_pending(
            "thread-1",
            {"kind": "clarify", "request": {"question": "q?"}, "session_id": "s1"},
        )
        assert store.load_pending("thread-1")["kind"] == "clarify"
        store.delete_pending("thread-1")
        assert store.load_pending("thread-1") is None
        store.save_pending(
            "thread-2",
            {"kind": "approval", "request": {}, "session_id": "s1"},
        )
        assert store.list_pending("s1")[0]["thread_id"] == "thread-2"
        store.clear("s1")
        assert store.history("s1") == []
        assert store.load_pending("thread-2") is None
        assert store.list_pending() == []
    finally:
        store.close()


def test_postgres_checkpointer_helpers_and_restart_hitl(schema: str) -> None:
    with postgres_checkpointer(DSN, setup=True) as sync_saver:
        assert sync_saver is not None

    async def scenario() -> None:
        tg = _chat_graph()
        async with apostgres_checkpointer(DSN, setup=True) as saver:
            trace_store = PostgresTraceStore(DSN, schema=schema, table_prefix="")
            session_store = PostgresSessionStore(DSN, schema=schema, table_prefix="")
            assistant = ChatAssistant.from_typed_graph(
                tg,
                checkpointer=saver,
                input_builder=lambda turn: {"question": Question(text=turn.message)},
                trace_store=trace_store,
                session_store=session_store,
                trace_name="pg",
            )
            events = [event async for event in assistant.stream("approve deploy", "s1")]
            approval = next(event for event in events if event.kind == "approval")
            thread_id = approval.data["thread_id"]
            assert assistant.pending_kind(thread_id) == "approval"
            assistant.close()

        # New process/connection: session history + pending HITL restored from Postgres.
        async with apostgres_checkpointer(DSN, setup=False) as saver2:
            trace_store2 = PostgresTraceStore(DSN, schema=schema, table_prefix="")
            session_store2 = PostgresSessionStore(DSN, schema=schema, table_prefix="")
            assistant2 = ChatAssistant.from_typed_graph(
                tg,
                checkpointer=saver2,
                input_builder=lambda turn: {"question": Question(text=turn.message)},
                trace_store=trace_store2,
                session_store=session_store2,
                trace_name="pg",
            )
            assert assistant2.pending_kind(thread_id) == "approval"
            assert assistant2.has_pending(thread_id) is True
            resumed = [
                event
                async for event in assistant2.answer(
                    thread_id, approved=True, note="ok"
                )
            ]
            reply = next(event for event in resumed if event.kind == "reply")
            assert reply.data["reply"]["text"] == "approve deploy:True:ok"
            history = assistant2.history("s1")
            assert [item["role"] for item in history] == ["user", "user", "assistant"]
            assert history[0]["text"] == "approve deploy"
            assert history[-1]["text"] == "approve deploy:True:ok"
            assert assistant2.pending_kind(thread_id) is None
            assert assistant2.store.count_traces() >= 1
            assistant2.close()

    asyncio.run(scenario())
