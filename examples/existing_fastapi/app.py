"""Embed langtyped chat/contracts/traces into an existing FastAPI application."""

from __future__ import annotations

import argparse
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, TypedDict

from fastapi import Depends, FastAPI, HTTPException, Request
from langgraph.graph import END, START
from pydantic import BaseModel

from langtyped import Depends as GraphDepends
from langtyped import TypedGraph, assistant_state
from langtyped.chat import ChatAssistant
from langtyped.web import LangtypedIntegration, compose_lifespan
from langtyped.web.common import install_security_headers


class Question(BaseModel):
    text: str


class Answer(BaseModel):
    text: str


class RequestDB:
    def __init__(self, label: str) -> None:
        self.label = label


class State(TypedDict, total=False):
    question: Question
    answer: Answer


def get_db() -> RequestDB:
    """Default provider value; overridden per HTTP request via FastAPI Depends."""
    return RequestDB("default")


def build_graph() -> TypedGraph:
    @assistant_state(provenance=False, outbox=False)
    class ChatState(TypedDict, total=False):
        question: Question
        answer: Answer

    tg = TypedGraph(ChatState)

    @tg.node
    def answer(
        question: Question,
        db: Annotated[RequestDB, GraphDepends(get_db)],
    ) -> Answer:
        return Answer(text=f"{question.text} [{db.label}]")

    tg.chain(START, "answer", END)
    return tg


async def require_user(request: Request) -> None:
    if request.headers.get("authorization") != "Bearer demo-user":
        raise HTTPException(
            status_code=401,
            detail="Use Authorization: Bearer demo-user",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.user = "demo-user"


def attach_request_db(request: Request) -> None:
    request.state.db = RequestDB(f"request-{uuid.uuid4().hex[:6]}")


async def require_admin(request: Request) -> None:
    if request.headers.get("x-admin-token") != "demo-admin":
        raise HTTPException(status_code=403, detail="Admin token required")


def build_app(*, trace_store: Any = ":memory:") -> FastAPI:
    tg = build_graph()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_model=Question,
        output_field="answer",
        trace_store=trace_store,
    )
    integration = LangtypedIntegration(
        assistant,
        chat_prefix="/api/support",
        admin_prefix="/ops/langtyped",
        chat_dependencies=[Depends(require_user), Depends(attach_request_db)],
        admin_dependencies=[Depends(require_admin)],
        request_factory=lambda request: {"user": getattr(request.state, "user", "")},
        request_overrides=lambda request: {
            RequestDB: getattr(request.state, "db", get_db())
        },
    )

    @asynccontextmanager
    async def host_lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.host_started = True
        try:
            yield
        finally:
            app.state.host_stopped = True

    app = FastAPI(
        title="Existing Host App",
        version="1.0.0",
        lifespan=compose_lifespan(host_lifespan, integration),
    )
    install_security_headers(app)

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"app": "host", "docs": "/docs"}

    @app.get("/api/host/ping")
    async def host_ping() -> dict[str, bool]:
        return {"host": True}

    app.include_router(integration.router)
    app.state.integration = integration
    app.state.assistant = assistant
    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Existing FastAPI app demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--traces-db", default=":memory:")
    args = parser.parse_args(argv)
    app = build_app(trace_store=args.traces_db)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=3,
    )


if __name__ == "__main__":
    main()
