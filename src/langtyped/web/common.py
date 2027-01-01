"""Shared FastAPI-agnostic request models and helpers for web routers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, StrictBool

from ..chat import ChatEvent
from ..tracing.serialize import to_jsonable


@dataclass(frozen=True)
class ChatRoutes:
    """Relative route paths and wire-field names used by ``create_chat_router``."""

    stream: str = "/chat"
    answer: str = "/answer"
    history: str = "/history"
    clear: str = "/session"
    clear_method: str = "DELETE"
    health: str | None = "/health"
    chat: str | None = None
    message_field: str = "message"
    session_id_field: str = "session_id"
    default_session_id: str = "demo"
    chat_message_field: str | None = None
    stream_message_field: str | None = None


@dataclass(frozen=True)
class SseFrame:
    """One configurable SSE frame (named event, JSON-safe payload, optional id)."""

    data: Any = None
    event: str | None = None
    id: str | None = None
    retry: int | None = None
    raw: bool = False

    def to_sse(self) -> str:
        if self.raw:
            data_text = str(self.data if self.data is not None else "")
        else:
            data_text = json.dumps(
                to_jsonable(self.data), ensure_ascii=False, default=str
            )
        lines: list[str] = []
        if self.event:
            lines.append(f"event: {self.event}")
        if self.id is not None:
            lines.append(f"id: {self.id}")
        if self.retry is not None:
            lines.append(f"retry: {int(self.retry)}")
        for line in data_text.splitlines() or [""]:
            lines.append(f"data: {line}")
        return "\n".join(lines) + "\n\n"


class ChatMessage(BaseModel):
    message: str = Field(min_length=1)
    session_id: str = "demo"


class ChatAnswer(BaseModel):
    thread_id: str = Field(min_length=1)
    approved: StrictBool | None = None
    text: str = ""
    note: str = ""
    value: Any = None


class ChatHistoryResponse(BaseModel):
    session_id: str
    messages: list[dict[str, Any]]


class HealthResponse(BaseModel):
    ok: bool = True


class OkResponse(BaseModel):
    ok: bool = True


def sse_frame(event: ChatEvent) -> str:
    """Encode one chat event as the default unnamed SSE ``data:`` frame."""
    return f"data: {event.model_dump_json()}\n\n"


def format_sse_frame(frame: SseFrame | str) -> str:
    if isinstance(frame, SseFrame):
        return frame.to_sse()
    return frame if frame.endswith("\n\n") else frame + "\n\n"


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
        "connect-src 'self'"
    ),
}


class _SecurityHeadersMiddleware:
    """ASGI middleware adding default security headers when absent."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Any) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                present = {key.lower() for key, _ in headers}
                for key, value in SECURITY_HEADERS.items():
                    if key.lower().encode("ascii") not in present:
                        headers.append(
                            (key.lower().encode("ascii"), value.encode("ascii"))
                        )
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


def install_security_headers(app: Any) -> Any:
    """Attach default security headers to every response of a FastAPI app."""
    app.add_middleware(_SecurityHeadersMiddleware)
    return app


__all__ = [
    "ChatAnswer",
    "ChatHistoryResponse",
    "ChatMessage",
    "ChatRoutes",
    "HealthResponse",
    "OkResponse",
    "SECURITY_HEADERS",
    "SseFrame",
    "format_sse_frame",
    "install_security_headers",
    "sse_frame",
]
