"""FastAPI chat console for the RAG assistant (SSE + citations + traces)."""

from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI
from langchain_core.language_models.chat_models import BaseChatModel

from langtyped.knowledge import KnowledgeBase
from langtyped.web import create_chat_app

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
    return create_chat_app(
        assistant,
        title="langtyped Knowledge RAG",
        static_dir=WEB_DIR,
        knowledge=knowledge,
        on_close=knowledge.close if owns_kb else None,
    )


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Knowledge RAG chat console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--traces-db", default="knowledge_rag_traces.db")
    parser.add_argument(
        "--timeout-graceful-shutdown",
        type=int,
        default=3,
        help="Seconds to wait for open SSE/HTTP connections on shutdown (default: 3)",
    )
    args = parser.parse_args(argv)
    app = create_app(traces_db=args.traces_db)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        timeout_graceful_shutdown=args.timeout_graceful_shutdown,
    )


if __name__ == "__main__":
    main()
