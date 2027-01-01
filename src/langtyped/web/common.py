"""Shared FastAPI-agnostic request models and helpers for web routers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, StrictBool

from ..chat import ChatEvent


@dataclass(frozen=True)
class ChatRoutes:
    """Relative route paths used by ``create_chat_router``."""

    stream: str = "/chat"
    answer: str = "/answer"
    history: str = "/history"
    clear: str = "/session"
    clear_method: str = "DELETE"
    health: str | None = "/health"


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
    """Encode one chat event as an SSE ``data:`` frame."""
    return f"data: {event.model_dump_json()}\n\n"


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
    "install_security_headers",
    "sse_frame",
]
