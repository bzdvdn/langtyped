"""Stage 07 — embed chat, contracts and traces into an existing FastAPI app."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from langtyped import ChatAssistant
from langtyped.web import LangtypedIntegration, compose_lifespan

from .common import Question, build_typed_graph


def build_app() -> FastAPI:
    tg = build_typed_graph()
    assistant = ChatAssistant.from_typed_graph(
        tg,
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        output_field="answer",
        trace_store=":memory:",
        trace_name="tour-embed",
    )
    integration = LangtypedIntegration(
        assistant,
        contracts=tg,
        chat_prefix="/api/support",
        admin_prefix="/ops/langtyped",
    )

    @asynccontextmanager
    async def host_lifespan(_app: FastAPI) -> Any:
        try:
            yield
        finally:
            pass

    app = FastAPI(
        title="Tour Host App",
        lifespan=compose_lifespan(host_lifespan, integration),
    )

    @app.get("/api/host/ping")
    def host_ping() -> dict[str, bool]:
        return {"host": True}

    app.include_router(integration.router)
    return app


def run() -> dict[str, Any]:
    app = build_app()
    with TestClient(app) as client:
        host = client.get("/api/host/ping").json()
        health = client.get("/api/support/health").json()
        contracts = client.get("/ops/langtyped/api/contracts").json()
        response = client.post(
            "/api/support/chat",
            json={"message": "hello FastAPI", "session_id": "tour-7"},
        )
        result = {
            "host": host,
            "chat_health": health,
            "contracts": contracts.get("name"),
            "chat_status": response.status_code,
            "reply_present": "A:hello FastAPI" in response.text,
        }
        print(f"host ping:  {host}")
        print(f"chat:       {health}")
        print(f"contracts:  {contracts.get('name')}")
        print(
            f"chat turn:  status={response.status_code} reply={'A:hello FastAPI' in response.text}"
        )
        return result


if __name__ == "__main__":
    run()
