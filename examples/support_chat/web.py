"""FastAPI app for the Northstar support chat example."""

from __future__ import annotations

import argparse
from pathlib import Path

from fastapi import FastAPI

from langtyped import TraceColumn
from langtyped.chat import ChatAssistant
from langtyped.web import create_chat_app

from .graph import build_support_typed_graph
from .models import Question

WEB_DIR = Path(__file__).parent / "web"


def build_assistant(trace_store: str = ":memory:") -> ChatAssistant:
    return ChatAssistant.from_typed_graph(
        build_support_typed_graph(),
        input_builder=lambda turn: {"question": Question(text=turn.message)},
        trace_name="support",
        trace_store=trace_store,
    )


def create_app(
    *,
    trace_store: str | None = None,
    traces_db: str = "support_traces.db",
) -> FastAPI:
    assistant = build_assistant(trace_store if trace_store is not None else traces_db)
    return create_chat_app(
        assistant,
        title="Northstar Support",
        static_dir=WEB_DIR,
        trace_columns=[
            TraceColumn(
                label="Question",
                span="fetch_order",
                field="question.text",
                direction="input",
                index=0,
                scope="session",
            ),
            TraceColumn(
                label="Order",
                span="fetch_order",
                field="order_id",
                direction="output",
                index=0,
                scope="session",
            ),
            TraceColumn(label="Reply", field="reply", direction="output"),
        ],
    )


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Support chat web console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--traces-db", default="support_traces.db")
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
