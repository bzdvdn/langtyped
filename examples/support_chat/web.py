"""FastAPI app for the Northstar support chat example."""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import InMemorySaver

from fast_assistant import TraceColumn
from fast_assistant.chat import ChatAssistant
from fast_assistant.web import create_chat_router, create_trace_router
from fast_assistant.web.common import install_security_headers

from .graph import SupportState, build_support_typed_graph
from .models import Question

WEB_DIR = Path(__file__).parent / "web"


def build_assistant(trace_store: str = ":memory:") -> ChatAssistant:
    typed_graph = build_support_typed_graph()
    compiled = typed_graph.compile(checkpointer=InMemorySaver())
    return ChatAssistant(
        compiled,
        typed_graph=typed_graph,
        state_schema=SupportState,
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

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        try:
            yield
        finally:
            assistant.close()

    app = FastAPI(title="Northstar Support", lifespan=lifespan)
    install_security_headers(app)
    app.include_router(create_chat_router(assistant))
    app.include_router(
        create_trace_router(
            assistant.store,
            columns=[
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
    )
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Support chat web console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--traces-db", default="support_traces.db")
    args = parser.parse_args(argv)
    app = create_app(traces_db=args.traces_db)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
