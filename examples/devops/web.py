"""FastAPI transport for the DevOps assistant example."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from langtyped.web import create_chat_router, create_trace_router
from langtyped.web.common import install_security_headers

from .assistant import build_components
from .columns import DEVOPS_TRACE_COLUMNS
from .llm import LLMClient
from .policy import USERS

WEB_DIR = Path(__file__).parent / "web"


def _request_user(request: Request) -> dict[str, str]:
    user = request.headers.get("X-User") or "admin1"
    if user not in USERS:
        raise HTTPException(
            status_code=401,
            detail={"error": "unknown user", "user": user},
        )
    return {"user": user}


def create_app(
    *,
    trace_store: str | None = None,
    traces_db: str = "devops_traces.db",
    offline: bool = False,
    llm: LLMClient | None = None,
    env_file: str | Path | None = None,
) -> FastAPI:
    assistant, memory, llm_client = build_components(
        trace_store if trace_store is not None else traces_db,
        offline=offline,
        llm=llm,
        env_file=env_file,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        try:
            yield
        finally:
            assistant.close()

    app = FastAPI(title="DevOps Assistant", lifespan=lifespan)
    install_security_headers(app)

    @app.get("/api/users")
    def users() -> dict[str, Any]:
        return {
            "users": [
                {"username": user.username, "role": user.role}
                for user in USERS.values()
            ]
        }

    @app.get("/api/config")
    def config() -> dict[str, Any]:
        return {"llm": llm_client.status()}

    @app.get("/api/notes")
    def notes(
        x_user: str | None = Header(default=None, alias="X-User"),
    ) -> dict[str, Any]:
        user = x_user or "admin1"
        if user not in USERS:
            raise HTTPException(
                status_code=401, detail={"error": "unknown user", "user": user}
            )
        return {"entries": memory.entries(user)}

    app.include_router(create_chat_router(assistant, request_factory=_request_user))
    app.include_router(
        create_trace_router(
            assistant.store,
            columns=DEVOPS_TRACE_COLUMNS,
            assistant=assistant,
            contracts=assistant.typed_graph,
        )
    )
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="DevOps assistant web console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--traces-db", default="devops_traces.db")
    parser.add_argument(
        "--env-file",
        default=None,
        help="Path to a .env file (default: .env in cwd, then examples/devops/.env)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable the LLM even if API keys are configured",
    )
    parser.add_argument(
        "--timeout-graceful-shutdown",
        type=int,
        default=3,
        help="Seconds to wait for open SSE/HTTP connections on shutdown (default: 3)",
    )
    args = parser.parse_args(argv)
    try:
        app = create_app(
            traces_db=args.traces_db,
            offline=args.offline,
            env_file=args.env_file,
        )
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=args.timeout_graceful_shutdown,
    )


__all__ = ["build_components", "create_app", "main"]
