from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import TypedDict

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import TraceColumn, TypedGraph, assistant_state
from langtyped.chat import ChatAssistant
from langtyped.knowledge import (
    HashEmbedder,
    KnowledgeBase,
    MemoryIndex,
    SectionsChunker,
)
from langtyped.outbox import Outbox
from langtyped.web import create_chat_app


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


@assistant_state(provenance_limit=10, outbox=True)
class State(TypedDict, total=False):
    question: Question
    reply: Answer


def _graph() -> tuple[TypedGraph, list[str]]:
    dispatched: list[str] = []
    tg = TypedGraph(State)

    @tg.typed_node
    def answer(question: Question, outbox: Outbox) -> Answer:
        outbox.act(
            "notify", key=f"answer:{question.text}", payload={"q": question.text}
        )
        return Answer(text="A:" + question.text)

    tg.register_dispatcher("notify", lambda action: dispatched.append(action.key))
    tg.add_edge(START, "answer").add_edge("answer", END)
    return tg, dispatched


def _events(text: str) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                events.append(json.loads(line[5:].strip()))
    return events


def test_from_typed_graph_compiles_derives_schema_and_drains_outbox() -> None:
    tg, dispatched = _graph()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        trace_name="helper",
        trace_store=":memory:",
    )
    try:
        assert assistant.typed_graph is tg
        assert assistant.state_schema is State
        assert assistant.graph is not tg
        assert assistant.graph.checkpointer is not None
        event = asyncio.run(assistant.invoke("hi", session_id="s1"))
        assert event.kind == "reply"
        assert event.data["reply"]["text"] == "A:hi"
        assert dispatched == ["answer:hi"]
        assert event.data["state_hash"]
        assert event.data["provenance_records"] >= 1
        assert assistant.trace_name == "helper"
    finally:
        assistant.close()


def test_from_typed_graph_input_model_inference_and_validation() -> None:
    tg, _dispatched = _graph()
    assistant = ChatAssistant.from_typed_graph(tg, input_model=Question)
    try:
        event = asyncio.run(assistant.invoke("inferred"))
        assert event.data["reply"]["text"] == "A:inferred"
    finally:
        assistant.close()

    class AmbiguousState(TypedDict, total=False):
        first: Question
        second: Question
        reply: Answer

    tg2 = TypedGraph(AmbiguousState)

    @tg2.typed_node
    def answer2(first: Question) -> Answer:
        return Answer(text="first:" + first.text)

    tg2.add_edge(START, "answer2").add_edge("answer2", END)
    with pytest.raises(ValueError, match="several state fields"):
        ChatAssistant.from_typed_graph(tg2, input_model=Question)
    with pytest.raises(ValueError, match="no field"):
        ChatAssistant.from_typed_graph(tg2, input_model=Question, input_field="missing")
    chosen = ChatAssistant.from_typed_graph(
        tg2, input_model=Question, input_field="first"
    )
    try:
        event = asyncio.run(chosen.invoke("ok"))
        assert event.data["reply"]["text"] == "first:ok"
    finally:
        chosen.close()

    with pytest.raises(ValueError, match="input_builder.*or input_model"):
        ChatAssistant.from_typed_graph(tg)
    with pytest.raises(ValueError, match="either input_builder"):
        ChatAssistant.from_typed_graph(
            tg,
            input_builder=lambda turn: {},
            input_model=Question,
        )
    with pytest.raises(TypeError, match="TypedGraph-like"):
        ChatAssistant.from_typed_graph(object(), input_model=Question)


def test_create_chat_app_composes_routers_static_and_lifecycle(tmp_path: Path) -> None:
    tg, _dispatched = _graph()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        trace_store=":memory:",
    )
    kb = KnowledgeBase(
        MemoryIndex(),
        HashEmbedder(32),
        chunker=SectionsChunker(max_tokens=60, overlap=5),
    )
    kb.add_markdown("# Refund\n\nWithin 30 days.", uri="docs/refund.md")
    closed: list[str] = []
    custom = APIRouter()

    @custom.get("/api/custom")
    def custom_route() -> dict[str, str]:
        return {"ok": "yes"}

    (tmp_path / "index.html").write_text("<h1>chat frontend</h1>", encoding="utf-8")
    app = create_chat_app(
        assistant,
        title="Helper Chat",
        static_dir=tmp_path,
        trace_columns=[TraceColumn(label="Reply", field="reply", direction="output")],
        knowledge=kb,
        extra_routers=[custom],
        on_close=lambda: closed.append("closed"),
    )
    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"ok": True}
        assert client.get("/api/custom").json() == {"ok": "yes"}
        assert "chat frontend" in client.get("/").text
        assert client.get("/traces").status_code == 200
        assert client.get("/knowledge").status_code == 200
        status = client.get("/api/knowledge/status").json()
        assert status["total_sources"] == 1
        response = client.post(
            "/api/chat",
            json={"message": "hello", "session_id": "helper-session"},
        )
        assert response.status_code == 200
        reply = next(e for e in _events(response.text) if e["kind"] == "reply")
        data = reply["data"]
        assert data["reply"]["text"] == "A:hello"
        trace = client.get("/api/traces/" + data["trace_id"]).json()
        assert trace["fields"]["Reply"] == "A:hello"
    assert closed == ["closed"]
    assert assistant._closed is True


def test_create_chat_app_basic_auth_protects_dashboards(tmp_path: Path) -> None:
    tg, _dispatched = _graph()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
    )
    app = create_chat_app(
        assistant,
        title="Secured",
        username="admin",
        password="secret",
    )
    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"ok": True}
        assert client.get("/api/traces").status_code == 401
        assert client.get("/traces").status_code == 401
        assert client.get("/api/knowledge/status").status_code == 404
        assert client.get("/api/traces", auth=("admin", "secret")).status_code == 200
