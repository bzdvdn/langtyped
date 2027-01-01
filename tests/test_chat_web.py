from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated, Any, TypedDict

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import TypedGraph, ask
from langtyped.chat import ChatAssistant, ChatEvent
from langtyped.state import bounded_provenance_reducer
from langtyped.streaming import emit
from langtyped.tracing import Tracer, TraceStore
from langtyped.web import (
    ChatRoutes,
    create_chat_router,
    create_dashboard_app,
    create_trace_router,
)


class Question(BaseModel):
    text: str


class ClarifyRequest(BaseModel):
    question: str


class ClarifyReply(BaseModel):
    text: str


class ApprovalRequest(BaseModel):
    title: str


class ApprovalDecision(BaseModel):
    approved: bool
    note: str = ""


class Final(BaseModel):
    text: str


class State(TypedDict, total=False):
    question: Question
    reply: Final
    __langtyped_provenance__: Annotated[
        list[dict[str, Any]], bounded_provenance_reducer(20)
    ]


def _handle(question: Question) -> Final:
    emit({"stage": "work", "label": "Working"})
    text = question.text
    if text.startswith("ask"):
        answer = ask(
            ClarifyRequest(question="Which namespace?"),
            response_model=ClarifyReply,
            kind="clarify",
        )
        return Final(text=f"{text}:{answer.text}")
    if text.startswith("approve"):
        decision = ask(
            ApprovalRequest(title="Approve deploy?"),
            response_model=ApprovalDecision,
            kind="approval",
        )
        return Final(
            text=f"{text}:{decision.approved}:{decision.note}",
        )
    return Final(text=f"echo:{text}")


def _assistant(*, trace_store: str = ":memory:") -> ChatAssistant:
    typed_graph = TypedGraph(State)
    typed_graph.typed_node(_handle)
    typed_graph.add_edge(START, "_handle").add_edge("_handle", END)
    compiled = typed_graph.compile(checkpointer=InMemorySaver())
    return ChatAssistant(
        compiled,
        typed_graph=typed_graph,
        state_schema=State,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        trace_store=trace_store,
        trace_name="unit",
    )


def _collect(events: AsyncIterator[ChatEvent]) -> list[ChatEvent]:
    async def run() -> list[ChatEvent]:
        return [event async for event in events]

    return asyncio.run(run())


def _parse_sse(text: str) -> list[dict[str, Any]]:
    import json

    result: list[dict[str, Any]] = []
    for block in text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                result.append(json.loads(line[5:].strip()))
    return result


def _kind(events: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    return next(event for event in events if event["kind"] == kind)


def test_chat_assistant_is_transport_independent_without_fastapi() -> None:
    assistant = _assistant()
    try:
        events = _collect(assistant.stream("hello", "s1"))
        assert [event.kind for event in events] == ["stage", "reply"]
        reply = events[-1]
        assert reply.data["reply"]["text"] == "echo:hello"
        assert reply.data["state_hash"]
        assert reply.data["provenance_records"] >= 1
        assert reply.data["trace_id"]
        assert assistant.history("s1") == [
            {"role": "user", "text": "hello"},
            {
                "role": "assistant",
                "text": "echo:hello",
                "kind": "text",
                "trace_id": reply.data["trace_id"],
            },
        ]
        terminal = asyncio.run(assistant.invoke("second", "s1"))
        assert terminal.kind == "reply"
        assert terminal.data["reply"]["text"] == "echo:second"
        assert [item["role"] for item in assistant.history("s1")] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]

        events = _collect(assistant.stream("ask me", "s2", request={"user": "alice"}))
        question = next(event for event in events if event.kind == "question")
        assert question.message == "Which namespace?"
        thread_id = question.data["thread_id"]
        assert assistant.has_pending(thread_id)
        assert assistant.pending_kind(thread_id) == "clarify"
        with pytest.raises(PermissionError):
            assistant.answer(thread_id, text="prod", request={"user": "bob"})
        with pytest.raises(PermissionError):
            assistant.answer(thread_id, text="prod")
        with pytest.raises(ValueError, match="non-empty"):
            assistant.answer(thread_id, text="   ", request={"user": "alice"})
        resumed = _collect(
            assistant.answer(thread_id, text="prod", request={"user": "alice"})
        )
        assert resumed[-1].data["reply"]["text"] == "ask me:prod"
        assert not assistant.has_pending(thread_id)

        events = _collect(assistant.stream("approve it", "s3"))
        approval = next(event for event in events if event.kind == "approval")
        assert approval.message == "Approve deploy?"
        with pytest.raises(ValueError, match="approved"):
            assistant.answer(approval.data["thread_id"])
        declared = _collect(
            assistant.answer(approval.data["thread_id"], approved=False, note="freeze")
        )
        assert declared[-1].data["reply"]["text"] == "approve it:False:freeze"
        assert assistant.pending_kind(approval.data["thread_id"]) is None

        assistant.clear("s1")
        assert assistant.history("s1") == []
        events = _collect(assistant.stream("ask me", "s4"))
        question = next(event for event in events if event.kind == "question")
        thread_id = question.data["thread_id"]
        assistant.clear("s4")
        assert not assistant.has_pending(thread_id)
    finally:
        assistant.close()


def test_chat_router_custom_routes_request_factory_and_validation() -> None:
    assistant = _assistant()

    async def request_factory(request: Any) -> dict[str, str]:
        return {"user": request.headers.get("X-User", "alice")}

    app = FastAPI()
    app.include_router(
        create_chat_router(
            assistant,
            prefix="/v1",
            request_factory=request_factory,
            routes=ChatRoutes(
                stream="/send",
                answer="/resume",
                history="/history/{session_id}",
                clear="/session/{session_id}",
                clear_method="POST",
                health="/ping",
            ),
        )
    )
    with TestClient(app) as client:
        assert client.get("/v1/ping").json() == {"ok": True}
        assert (
            client.post(
                "/v1/send", json={"message": "   ", "session_id": "x"}
            ).status_code
            == 400
        )
        assert client.post("/v1/send", json={}).status_code == 422

        response = client.post(
            "/v1/send",
            json={"message": "ask me", "session_id": "s1"},
            headers={"X-User": "alice"},
        )
        events = _parse_sse(response.text)
        question = _kind(events, "question")
        thread_id = question["data"]["thread_id"]

        forbidden = client.post(
            "/v1/resume",
            json={"thread_id": thread_id, "text": "prod"},
            headers={"X-User": "bob"},
        )
        assert forbidden.status_code == 403
        missing_text = client.post(
            "/v1/resume",
            json={"thread_id": thread_id, "text": " "},
            headers={"X-User": "alice"},
        )
        assert missing_text.status_code == 400
        missing = client.post(
            "/v1/resume",
            json={"thread_id": "nope", "text": "prod"},
            headers={"X-User": "alice"},
        )
        assert missing.status_code == 404
        resumed = client.post(
            "/v1/resume",
            json={"thread_id": thread_id, "text": "prod"},
            headers={"X-User": "alice"},
        )
        assert _kind(_parse_sse(resumed.text), "reply")["data"]["reply"]["text"] == (
            "ask me:prod"
        )
        history = client.get("/v1/history/s1", headers={"X-User": "alice"}).json()
        assert history["session_id"] == "s1"
        assert history["messages"][0] == {"role": "user", "text": "ask me"}
        assert client.post("/v1/session/s1").json() == {"ok": True}
        assert client.get("/v1/history/s1").json()["messages"] == []

        approval_read = client.post(
            "/v1/send", json={"message": "approve it", "session_id": "s2"}
        )
        approval = _kind(_parse_sse(approval_read.text), "approval")
        bad_approval = client.post(
            "/v1/resume",
            json={"thread_id": approval["data"]["thread_id"], "approved": "yes"},
        )
        assert bad_approval.status_code == 422
        missing_approval = client.post(
            "/v1/resume", json={"thread_id": approval["data"]["thread_id"]}
        )
        assert missing_approval.status_code == 400
    assistant.close()


def test_chat_router_defaults_and_without_health() -> None:
    assistant = _assistant()
    app = FastAPI()
    app.include_router(create_chat_router(assistant, with_health=False))
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 404
        response = client.post(
            "/api/chat", json={"message": "hello", "session_id": "s1"}
        )
        assert _kind(_parse_sse(response.text), "reply")["data"]["reply"]["text"] == (
            "echo:hello"
        )
        assert (
            client.get("/api/history?session_id=s1").json()["messages"][0]["text"]
            == "hello"
        )
        assert client.request("DELETE", "/api/session?session_id=s1").json() == {
            "ok": True
        }
        assert client.get("/api/history?session_id=s1").json()["messages"] == []
    assistant.close()


def test_trace_router_basic_auth_and_dashboard_root_redirect() -> None:
    store = TraceStore(":memory:")
    tracer = Tracer(store)
    with tracer.trace("demo", {"x": 1}) as active:
        active.set_output({"ok": True})

    app = FastAPI()
    app.include_router(create_trace_router(store, username="admin", password="secret"))
    with TestClient(app) as client:
        assert client.get("/api/traces").status_code == 401
        assert client.get("/traces").status_code == 401
        ok = client.get("/api/traces", auth=("admin", "secret"))
        assert ok.status_code == 200
        assert ok.json()["total"] == 1
        assert len(ok.json()["items"]) == 1
        assert client.get("/traces", auth=("admin", "secret")).status_code == 200
        assert client.get("/api/traces", auth=("admin", "wrong")).status_code == 401

    with pytest.raises(ValueError, match="together"):
        create_trace_router(store, username="admin")

    dashboard = create_dashboard_app(store)
    with TestClient(dashboard, follow_redirects=False) as client:
        redirect = client.get("/")
        assert redirect.status_code == 307
        assert redirect.headers["location"] == "/traces"
        assert client.get("/traces").status_code == 200
    store.close()
