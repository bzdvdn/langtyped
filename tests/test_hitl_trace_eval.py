from __future__ import annotations

import asyncio
import json
from typing import Any, TypedDict

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import ChatAssistant, TraceStore, TypedGraph, ask, assistant_state
from langtyped.chat import InMemorySessionStore
from langtyped.evals import load_cases, load_trace_case, trace_to_case
from langtyped.evals.cli import main as eval_main
from langtyped.web import create_trace_router


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class Approval(BaseModel):
    question: str


class Decision(BaseModel):
    approved: bool
    note: str = ""


def _hitl_assistant() -> tuple[ChatAssistant, InMemorySessionStore]:
    @assistant_state(provenance=False, outbox=False)
    class HitlState(TypedDict, total=False):
        question: Question
        reply: Answer

    tg = TypedGraph(HitlState)

    @tg.typed_node
    def handle(question: Question) -> Answer:
        decision = ask(
            Approval(question="Approve " + question.text + "?"),
            response_model=Decision,
            kind="approval",
        )
        return Answer(text=f"{question.text}:{decision.approved}:{decision.note}")

    tg.add_edge(START, "handle").add_edge("handle", END)
    store = InMemorySessionStore()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_model=Question,
        output_field="reply",
        session_store=store,
    )
    return assistant, store


def test_session_store_pending_listing_and_clear() -> None:
    store = InMemorySessionStore()
    store.save_pending(
        "t1", {"kind": "approval", "session_id": "s1", "request": {"title": "ok?"}}
    )
    store.save_pending(
        "t2", {"kind": "clarify", "session_id": "s2", "request": {"question": "q?"}}
    )
    items = store.list_pending()
    assert {item["thread_id"] for item in items} == {"t1", "t2"}
    assert all(item["created_at"] for item in items)
    only_s1 = store.list_pending("s1")
    assert len(only_s1) == 1 and only_s1[0]["kind"] == "approval"
    store.clear("s1")
    assert store.load_pending("t1") is None
    assert [item["thread_id"] for item in store.list_pending()] == ["t2"]
    store.delete_pending("t2")
    assert store.list_pending() == []


def test_chat_assistant_pending_questions_inbox_and_answer() -> None:
    assistant, _store = _hitl_assistant()
    try:
        first = asyncio.run(assistant.invoke("ship", "sess-a"))
        assert first.kind == "approval"
        pending = assistant.pending_questions()
        assert len(pending) == 1
        item = pending[0]
        assert item["thread_id"] == first.data["thread_id"]
        assert item["session_id"] == "sess-a"
        assert item["kind"] == "approval"
        assert item["request"] == {"question": "Approve ship?"}
        assert item["message"] == "ship"
        assert assistant.pending_questions("other") == []

        async def answer() -> list[Any]:
            return [
                event
                async for event in assistant.answer(
                    item["thread_id"], approved=True, note="lgtm"
                )
            ]

        events = asyncio.run(answer())
        assert events and events[-1].kind == "reply"
        assert events[-1].data["reply"]["text"] == "ship:True:lgtm"
        assert assistant.pending_questions() == []
    finally:
        assistant.close()


def test_trace_router_hitl_inbox_api_and_page() -> None:
    class FakeAssistant:
        def pending_questions(
            self, session_id: str | None = None
        ) -> list[dict[str, Any]]:
            items = [
                {
                    "thread_id": "t1",
                    "session_id": "s1",
                    "kind": "approval",
                    "request": {"title": "Deploy?"},
                    "message": "deploy",
                    "created_at": "2026-01-01T00:00:00+00:00",
                },
                {
                    "thread_id": "t2",
                    "session_id": "s2",
                    "kind": "clarify",
                    "request": {"question": "Which env?"},
                    "created_at": "2026-01-01T00:01:00+00:00",
                },
            ]
            if session_id is not None:
                return [item for item in items if item["session_id"] == session_id]
            return items

    store = TraceStore(":memory:")
    app = FastAPI()
    app.include_router(create_trace_router(store, assistant=FakeAssistant()))
    try:
        with TestClient(app) as client:
            payload = client.get("/api/hitl").json()
            assert payload["available"] is True and payload["total"] == 2
            assert [item["thread_id"] for item in payload["items"]] == ["t1", "t2"]
            filtered = client.get("/api/hitl?session_id=s2").json()
            assert filtered["total"] == 1
            assert filtered["items"][0]["kind"] == "clarify"
            page = client.get("/hitl")
            assert page.status_code == 200
            assert "HITL inbox" in page.text
            assert "api/hitl" in page.text
            assert "HITL inbox" not in client.get("/traces").text
    finally:
        store.close()

    store2 = TraceStore(":memory:")
    app2 = FastAPI()
    app2.include_router(create_trace_router(store2))
    try:
        with TestClient(app2) as client:
            payload = client.get("/api/hitl").json()
            assert payload == {"items": [], "total": 0, "available": False}
            assert client.get("/hitl").status_code == 200
    finally:
        store2.close()


def test_trace_to_case_selectors_tags_and_cli(tmp_path: Any, capsys: Any) -> None:
    db = tmp_path / "traces.db"
    store = TraceStore(db)
    trace_id = store.create_trace(
        "support",
        {"question": {"text": "refund?"}, "meta": {"v": 1}},
        thread_id="thread-1",
        metadata={"session_id": "sess-9"},
    )
    store.add_span(trace_id, "answer", kind="node", input={"q": "refund?"})
    store.tag_trace(trace_id, "golden", "known good")
    store.finish_trace(
        trace_id,
        output={"answer": {"text": "within 30 days"}, "state_hash": "abc"},
        duration_ms=12.5,
    )
    store.close()

    reopened = TraceStore(db)
    try:
        trace = reopened.get_trace(trace_id)
        assert trace is not None
        case = trace_to_case(trace)
        assert case.id == f"trace-{trace_id[:8]}"
        assert case.input == {"question": {"text": "refund?"}, "meta": {"v": 1}}
        assert case.expected == {
            "answer": {"text": "within 30 days"},
            "state_hash": "abc",
        }
        assert case.tags == ("golden",)
        assert case.metadata["trace_id"] == trace_id
        assert case.metadata["session_id"] == "sess-9"
        assert case.metadata["source"] == "trace"

        selected = trace_to_case(
            trace,
            case_id="refund-case",
            input_selector="question",
            expected_selector="answer",
            tags=["regression", "golden"],
            metadata={"owner": "qa"},
        )
        assert selected.id == "refund-case"
        assert selected.input == {"text": "refund?"}
        assert selected.expected == {"text": "within 30 days"}
        assert selected.tags == ("golden", "regression")
        assert selected.metadata["owner"] == "qa"
    finally:
        reopened.close()

    loaded = load_trace_case(db, trace_id, case_id="loaded")
    assert loaded.id == "loaded" and loaded.tags == ("golden",)
    with pytest.raises(KeyError, match="trace not found"):
        load_trace_case(db, "missing")

    out = tmp_path / "cases.json"
    assert (
        eval_main(
            [
                "case-from-trace",
                "--db",
                str(db),
                "--trace-id",
                trace_id,
                "--out",
                str(out),
                "--case-id",
                "from-cli",
                "--tag",
                "cli-tag",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["id"] == "from-cli" and "cli-tag" in payload["tags"]
    cases = load_cases(out)
    assert len(cases) == 1 and cases[0].id == "from-cli"
    # Re-running updates the same case id instead of duplicating it.
    assert (
        eval_main(
            [
                "case-from-trace",
                "--db",
                str(db),
                "--trace-id",
                trace_id,
                "--out",
                str(out),
                "--case-id",
                "from-cli",
            ]
        )
        == 0
    )
    assert len(load_cases(out)) == 1
    # Without --out prints a human summary.
    assert eval_main(["case-from-trace", "--db", str(db), "--trace-id", trace_id]) == 0
    assert "case trace-" in capsys.readouterr().out
    assert eval_main(["case-from-trace", "--db", str(db), "--trace-id", "missing"]) == 2
    assert "trace not found" in capsys.readouterr().err
