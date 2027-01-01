from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, TypedDict

import pytest
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import Depends as GraphDepends
from langtyped import TypedGraph, ask, assistant_state
from langtyped.chat import ChatAssistant
from langtyped.tracing import TraceStore
from langtyped.web import (
    LangtypedIntegration,
    compose_lifespan,
    create_contracts_router,
    create_trace_router,
)


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class Approval(BaseModel):
    title: str


class Decision(BaseModel):
    approved: bool


class RequestDB:
    def __init__(self, label: str) -> None:
        self.label = label


class State(TypedDict, total=False):
    question: Question
    answer: Answer


def get_db() -> RequestDB:
    return RequestDB("provider-default")


def build_graph() -> TypedGraph:
    @assistant_state(provenance=False, outbox=False)
    class ChatState(TypedDict, total=False):
        question: Question
        answer: Answer

    tg = TypedGraph(ChatState)

    @tg.node
    def handle(
        question: Question,
        db: Annotated[RequestDB, GraphDepends(get_db)],
    ) -> Answer:
        if question.text.startswith("approve"):
            decision = ask(
                Approval(title="Approve?"),
                response_model=Decision,
                kind="approval",
            )
            return Answer(text=f"{question.text}:{db.label}:{decision.approved}")
        return Answer(text=f"{question.text}:{db.label}")

    tg.chain(START, "handle", END)
    return tg


def _sse_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        if line.startswith("data: "):
            events.append(json.loads(line[6:]))
    return events


def _build_host_app() -> tuple[FastAPI, ChatAssistant, LangtypedIntegration, list[int]]:
    tg = build_graph()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_model=Question,
        output_field="answer",
        trace_store=":memory:",
    )
    request_counter = [0]

    async def require_user(request: Request) -> None:
        if request.headers.get("authorization") != "Bearer demo-user":
            raise HTTPException(status_code=401, detail="unauthorized")
        request.state.user = "alice"

    def attach_db(request: Request) -> None:
        request_counter[0] += 1
        request.state.db = RequestDB(f"request-{request_counter[0]}")

    async def require_admin(request: Request) -> None:
        if request.headers.get("x-admin-token") != "admin":
            raise HTTPException(status_code=403, detail="admin only")

    integration = LangtypedIntegration(
        assistant,
        chat_prefix="/api/support",
        admin_prefix="/ops/langtyped",
        chat_dependencies=[Depends(require_user), Depends(attach_db)],
        admin_dependencies=[Depends(require_admin)],
        request_factory=lambda request: {"user": request.state.user},
        request_overrides=lambda request: {RequestDB: request.state.db},
    )
    events: list[str] = []

    @asynccontextmanager
    async def host_lifespan(app: FastAPI) -> AsyncIterator[None]:
        events.append("host-start")
        app.state.host_started = True
        try:
            yield
        finally:
            events.append("host-stop")
            app.state.host_stopped = True

    app = FastAPI(
        title="Existing Host",
        lifespan=compose_lifespan(host_lifespan, integration),
    )

    @app.get("/")
    async def host_root() -> dict[str, bool]:
        return {"host": True}

    @app.get("/api/chat")
    async def host_chat() -> dict[str, bool]:
        return {"host_chat": True}

    app.include_router(integration.router)
    app.state.host_events = events
    return app, assistant, integration, request_counter


def test_embedding_in_existing_fastapi_app() -> None:
    app, assistant, integration, counter = _build_host_app()
    assert integration.chat_router is not None
    assert integration.trace_router is not None
    assert integration.contracts_router is not None
    assert set(integration.routers) >= {"chat", "trace", "contracts"}
    assert integration.router is not None
    with TestClient(app) as client:
        assert app.state.host_started is True
        assert client.get("/").json() == {"host": True}
        assert client.get("/api/chat").json() == {"host_chat": True}
        docs = client.get("/docs")
        assert docs.status_code == 200 and "Existing Host" in docs.text

        # Chat routes are protected by host FastAPI dependencies and prefixed.
        assert (
            client.post("/api/support/chat", json={"message": "hello"}).status_code
            == 401
        )
        headers = {"Authorization": "Bearer demo-user"}
        reply = client.post(
            "/api/support/chat",
            headers=headers,
            json={"message": "hello", "session_id": "s1"},
        )
        assert reply.status_code == 200
        assert "hello:request-1" in reply.text
        assert "provider-default" not in reply.text
        assert counter == [1]

        # Per-request DB override is also applied to HITL answer turns.
        first = client.post(
            "/api/support/chat",
            headers=headers,
            json={"message": "approve thing", "session_id": "s2"},
        )
        events = _sse_events(first.text)
        approval = next(event for event in events if event["kind"] == "approval")
        thread_id = approval["data"]["thread_id"]
        answer = client.post(
            "/api/support/answer",
            headers=headers,
            json={"thread_id": thread_id, "approved": True},
        )
        assert answer.status_code == 200
        assert "approve thing:request-3:True" in answer.text
        assert "provider-default" not in answer.text
        assert counter == [3]

        # Chat routes not exposed without dependency auth; admin routes separate.
        assert client.get("/ops/langtyped/api/contracts").status_code == 403
        admin = {"X-Admin-Token": "admin"}
        contracts = client.get("/ops/langtyped/api/contracts", headers=admin)
        assert contracts.status_code == 200
        assert contracts.json()["available"] is True
        assert contracts.json()["name"] == "ChatState"
        contracts_page = client.get("/ops/langtyped/contracts/", headers=admin)
        assert contracts_page.status_code == 200
        assert "Contracts" in contracts_page.text
        traces = client.get("/ops/langtyped/traces", headers=admin)
        assert traces.status_code == 200
        assert 'href="/ops/langtyped/contracts/"' in traces.text
        hitl = client.get("/ops/langtyped/api/hitl", headers=admin)
        assert hitl.status_code == 200 and hitl.json()["available"] is True
    assert app.state.host_stopped is True
    assert app.state.host_events == ["host-start", "host-stop"]
    assert assistant._closed is True
    assert integration._closed is True
    integration.close()


def test_standalone_contracts_router_custom_paths_and_auth() -> None:
    tg = build_graph()
    app = FastAPI()
    app.include_router(
        create_contracts_router(
            tg,
            prefix="/ops",
            page_path="/schema",
            api_path="/api/schema",
            username="admin",
            password="secret",
        )
    )
    with TestClient(app) as client:
        assert client.get("/ops/api/schema").status_code == 401
        payload = client.get("/ops/api/schema", auth=("admin", "secret"))
        assert payload.status_code == 200
        assert payload.json()["available"] is True
        assert payload.json()["name"] == "ChatState"
        page = client.get("/ops/schema/", auth=("admin", "secret"))
        assert page.status_code == 200
        assert "Contracts" in page.text
        assert 'const API = "/api/schema";' in page.text
        assert client.get("/ops/schema", auth=("admin", "secret")).status_code == 200
    with pytest.raises(ValueError, match="together"):
        create_contracts_router(tg, username="admin")
    with pytest.raises(ValueError, match="requires an assistant"):
        LangtypedIntegration(include_chat=True)
    with pytest.raises(ValueError, match="requires trace_store"):
        LangtypedIntegration(
            include_chat=False, include_trace=True, include_contracts=False
        )


def test_trace_router_hides_contracts_link_when_not_mounted_and_legacy_still_works() -> (
    None
):
    tg = build_graph()
    store = TraceStore(":memory:")
    app = FastAPI()
    app.include_router(create_trace_router(store))
    try:
        with TestClient(app) as client:
            page = client.get("/traces").text
            assert "Contracts" not in page
    finally:
        store.close()

    store2 = TraceStore(":memory:")
    app2 = FastAPI()
    app2.include_router(create_trace_router(store2, contracts=tg))
    try:
        with TestClient(app2) as client:
            assert client.get("/api/contracts").json()["available"] is True
            page = client.get("/traces").text
            assert 'href="/contracts/"' in page
            assert client.get("/contracts/").status_code == 200
    finally:
        store2.close()


def test_multiple_integrations_and_selective_routers_in_one_app() -> None:
    app = FastAPI(title="Multi")
    answers: list[LangtypedIntegration] = []
    for prefix in ("/a", "/b"):
        tg = build_graph()
        assistant = ChatAssistant.from_typed_graph(
            tg,
            input_model=Question,
            output_field="answer",
            trace_store=":memory:",
        )
        integration = LangtypedIntegration(
            assistant,
            chat_prefix=f"{prefix}/chat",
            admin_prefix=prefix,
        )
        answers.append(integration)
        app.include_router(integration.router)

    # Selective integration: contracts only, existing trace store, no assistant.
    store = TraceStore(":memory:")
    contracts_only = LangtypedIntegration(
        None,
        include_chat=False,
        include_trace=False,
        admin_prefix="/only",
        contracts=tg,
    )
    assert contracts_only.chat_router is None
    assert contracts_only.trace_router is None
    assert contracts_only.contracts_router is not None
    app.include_router(contracts_only.router)

    try:
        with TestClient(app) as client:
            assert client.get("/a/api/contracts").json()["name"] == "ChatState"
            assert client.get("/b/api/contracts").json()["name"] == "ChatState"
            assert client.get("/only/api/contracts").json()["name"] == "ChatState"
            assert (
                client.post("/a/chat/chat", json={"message": "one"}).status_code == 200
            )
            assert (
                client.post("/b/chat/chat", json={"message": "two"}).status_code == 200
            )
            schema = app.openapi()
            assert "/a/api/contracts" in schema["paths"]
            assert "/b/api/contracts" in schema["paths"]
            assert "/only/api/contracts" in schema["paths"]
    finally:
        for integration in answers:
            integration.close()
        store.close()
        contracts_only.close()


def test_existing_fastapi_example_app() -> None:
    from examples.existing_fastapi.app import build_app

    app = build_app(trace_store=":memory:")
    with TestClient(app) as client:
        assert client.get("/").json()["app"] == "host"
        assert client.get("/api/host/ping").json() == {"host": True}
        assert client.get("/docs").status_code == 200
        assert (
            client.post("/api/support/chat", json={"message": "hi"}).status_code == 401
        )
        response = client.post(
            "/api/support/chat",
            headers={"Authorization": "Bearer demo-user"},
            json={"message": "hi", "session_id": "s1"},
        )
        assert response.status_code == 200
        assert "hi [request-" in response.text
        assert client.get("/ops/langtyped/api/contracts").status_code == 403
        admin = {"X-Admin-Token": "demo-admin"}
        assert (
            client.get("/ops/langtyped/api/contracts", headers=admin).json()[
                "available"
            ]
            is True
        )
        page = client.get("/ops/langtyped/contracts/", headers=admin)
        assert page.status_code == 200 and "Contracts" in page.text
    assert app.state.host_stopped is True
