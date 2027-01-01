"""FastAPI router for ChatAssistant (SSE chat, HITL answers, history)."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .._extras import require_extra
from ..chat import ChatAssistant, ChatEvent
from .common import (
    ChatAnswer,
    ChatHistoryResponse,
    ChatMessage,
    ChatRoutes,
    HealthResponse,
    OkResponse,
    sse_frame,
)

if TYPE_CHECKING:
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse, StreamingResponse

RequestFactory = Callable[["Request"], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]


def create_chat_router(
    assistant: ChatAssistant,
    *,
    prefix: str = "/api",
    routes: ChatRoutes | Mapping[str, Any] | None = None,
    with_health: bool = True,
    request_factory: RequestFactory | None = None,
    request_overrides: RequestFactory | None = None,
) -> APIRouter:
    """Build a pluggable FastAPI router over a :class:`ChatAssistant`.

    Default endpoints (with ``prefix="/api"``):
    ``POST /api/chat`` (SSE), ``POST /api/answer`` (SSE HITL resume),
    ``GET /api/history``, ``DELETE /api/session``, ``GET /api/health``.
    """
    require_extra("web.create_chat_router", "fastapi", "web")
    from fastapi import APIRouter, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    globals().setdefault("Request", Request)
    globals().setdefault("JSONResponse", JSONResponse)
    globals().setdefault("StreamingResponse", StreamingResponse)

    if isinstance(routes, ChatRoutes):
        cfg = routes
    elif routes is not None:
        cfg = ChatRoutes(**dict(routes))
    else:
        cfg = ChatRoutes()
    if not with_health:
        cfg = replace(cfg, health=None)
    if cfg.clear_method not in ("DELETE", "POST"):
        raise ValueError("ChatRoutes.clear_method must be 'DELETE' or 'POST'")

    async def turn_request(request: Any) -> Mapping[str, Any] | None:
        if request_factory is None:
            return None
        value = request_factory(request)
        if inspect.isawaitable(value):
            value = await value
        return value

    async def turn_overrides(request: Any) -> Mapping[Any, Any] | None:
        if request_overrides is None:
            return None
        value = request_overrides(request)
        if inspect.isawaitable(value):
            value = await value
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise TypeError(
                "request_overrides must return a Mapping or None, got "
                f"{type(value).__name__}"
            )
        return dict(value)

    def streaming(events: AsyncIterator[ChatEvent]) -> StreamingResponse:
        async def frames() -> AsyncIterator[str]:
            try:
                async for event in events:
                    yield sse_frame(event)
            except Exception as exc:  # pragma: no cover - defensive frame path
                yield sse_frame(ChatEvent(kind="error", message=str(exc)))

        return StreamingResponse(
            frames(),
            media_type="text/event-stream; charset=utf-8",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    router = APIRouter(prefix=prefix)

    if cfg.health is not None:

        @router.get(
            cfg.health,
            response_model=HealthResponse,
            tags=["Chat"],
            summary="Chat health check",
        )
        async def health() -> HealthResponse:
            return HealthResponse(ok=True)

    @router.post(
        cfg.stream,
        tags=["Chat"],
        summary="Send a chat message (SSE)",
        responses={
            200: {
                "description": "Server-sent stream of ChatEvent data frames",
                "content": {"text/event-stream": {}},
            },
            400: {"description": "Invalid message or session state"},
        },
    )
    async def chat_stream(
        req: ChatMessage,
        request: Request,
    ) -> StreamingResponse:
        mapping = await turn_request(request)
        overrides = await turn_overrides(request)
        if not req.message.strip():
            raise HTTPException(
                status_code=400,
                detail={"error": "'message' must be a non-empty string"},
            )
        try:
            events = assistant.stream(
                req.message,
                req.session_id or "demo",
                request=mapping,
                overrides=overrides,
            )
        except (ValueError, PermissionError) as exc:
            status = 403 if isinstance(exc, PermissionError) else 400
            raise HTTPException(status_code=status, detail={"error": str(exc)}) from exc
        return streaming(events)

    @router.post(
        cfg.answer,
        tags=["Chat"],
        summary="Resume a pending HITL question/approval (SSE)",
        responses={
            200: {
                "description": "Server-sent stream of ChatEvent data frames",
                "content": {"text/event-stream": {}},
            },
            404: {"description": "No pending question for thread_id"},
        },
    )
    async def chat_answer(
        req: ChatAnswer,
        request: Request,
    ) -> StreamingResponse:
        mapping = await turn_request(request)
        overrides = await turn_overrides(request)
        kind = assistant.pending_kind(req.thread_id)
        if kind is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "no pending question", "thread_id": req.thread_id},
            )
        if kind == "approval" and req.approved is None:
            raise HTTPException(
                status_code=400,
                detail={"error": "approval answer requires approved=true|false"},
            )
        if (
            kind != "approval"
            and "value" not in req.model_fields_set
            and not req.text.strip()
        ):
            raise HTTPException(
                status_code=400,
                detail={"error": "clarification answer requires non-empty text"},
            )
        kwargs: dict[str, Any] = {
            "approved": req.approved,
            "text": req.text,
            "note": req.note,
            "request": mapping,
        }
        if "value" in req.model_fields_set:
            kwargs["value"] = req.value
        try:
            events = assistant.answer(req.thread_id, overrides=overrides, **kwargs)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail={"error": str(exc)}) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail={"error": str(exc)}) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail={"error": str(exc)}) from exc
        return streaming(events)

    if "{session_id}" in cfg.history:

        @router.get(
            cfg.history,
            response_model=ChatHistoryResponse,
            tags=["Chat"],
            summary="Get session history",
        )
        async def history_path(session_id: str) -> JSONResponse:
            return JSONResponse(
                {"session_id": session_id, "messages": assistant.history(session_id)}
            )

    else:

        @router.get(
            cfg.history,
            response_model=ChatHistoryResponse,
            tags=["Chat"],
            summary="Get session history",
        )
        async def history_query(session_id: str = "demo") -> JSONResponse:
            return JSONResponse(
                {"session_id": session_id, "messages": assistant.history(session_id)}
            )

    async def _clear(session_id: str) -> OkResponse:
        if session_id:
            assistant.clear(session_id)
        return OkResponse(ok=True)

    if "{session_id}" in cfg.clear:

        @router.api_route(
            cfg.clear,
            methods=[cfg.clear_method],
            response_model=OkResponse,
            tags=["Chat"],
            summary="Clear a session",
        )
        async def clear_path(session_id: str) -> OkResponse:
            return await _clear(session_id)

    else:

        @router.api_route(
            cfg.clear,
            methods=[cfg.clear_method],
            response_model=OkResponse,
            tags=["Chat"],
            summary="Clear a session",
        )
        async def clear_query(session_id: str = "") -> OkResponse:
            return await _clear(session_id)

    return router


__all__ = ["ChatRoutes", "create_chat_router"]
