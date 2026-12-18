"""FastAPI chat console for the RAG assistant (SSE + citations + traces)."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models.chat_models import BaseChatModel

from fast_assistant import KnowledgeBase
from fast_assistant.web import (
    create_chat_router,
    create_knowledge_router,
    create_trace_router,
)
from fast_assistant.web.common import install_security_headers

from .assistant import build_demo_kb, build_rag_assistant

WEB_DIR = Path(__file__).parent / "web"


def create_app(
    *,
    kb: KnowledgeBase | None = None,
    model: BaseChatModel | None = None,
    trace_store: str | None = None,
    traces_db: str = "knowledge_rag_traces.db",
) -> FastAPI:
    owns_kb = kb is None
    knowledge = kb or build_demo_kb()
    assistant = build_rag_assistant(
        knowledge,
        model=model,
        trace_store=trace_store if trace_store is not None else traces_db,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        try:
            yield
        finally:
            assistant.close()
            if owns_kb:
                knowledge.close()

    app = FastAPI(title="fast_assistant Knowledge RAG", lifespan=lifespan)
    install_security_headers(app)
    app.include_router(create_chat_router(assistant))
    app.include_router(create_trace_router(assistant.store))
    app.include_router(create_knowledge_router(knowledge))
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Knowledge RAG chat console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--traces-db", default="knowledge_rag_traces.db")
    args = parser.parse_args(argv)
    app = create_app(traces_db=args.traces_db)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
