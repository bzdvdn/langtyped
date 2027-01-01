"""FastAPI router for ChatAssistant (SSE/JSON chat, HITL answers, history)."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .._extras import require_extra
from ..chat import ChatAssistant, ChatEvent
from .common import (
    ChatAnswer,
    ChatMessage,
    ChatRoutes,
    HealthResponse,
    OkResponse,
    SseFrame,
    format_sse_frame,
    sse_frame,
)

if TYPE_CHECKING:
    from fastapi import APIRouter, Request
    from fastapi.responses import JSONResponse, StreamingResponse

RequestFactory = Callable[["Request"], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]
SseEncoder = Callable[[ChatEvent], SseFrame | Sequence[SseFrame] | str | None]
HistoryProjector = Callable[[str, list[dict[str, Any]]], Any]
JSONBuilder = Callable[[ChatEvent, str], Any]


def _request_model(cfg: ChatRoutes, message_field: str) -> Any:
    if (
        message_field == "message"
        and cfg.session_id_field == "session_id"
        and cfg.default_session_id == "demo"
    ):
        return ChatMessage
    from pydantic import Field, create_model

    return create_model(  # type: ignore[call-overload]
        "ChatMessage",
        **{
            message_field: (str, Field(min_length=1)),
            cfg.session_id_field: (str, cfg.default_session_id),
        },
    )


def _validate_wire_fields(cfg: ChatRoutes) -> None:
    for label, value in (
        ("message_field", cfg.message_field),
        ("session_id_field", cfg.session_id_field),
        ("chat_message_field", cfg.chat_message_field or cfg.message_field),
        ("stream_message_field", cfg.stream_message_field or cfg.message_field),
    ):
        if not isinstance(value, str) or not value.isidentifier():
            raise ValueError(f"ChatRoutes {label} must be a Python identifier")
    if (
        not isinstance(cfg.default_session_id, str)
        or not cfg.default_session_id.strip()
    ):
        raise ValueError("ChatRoutes default_session_id must be a non-empty string")


def create_chat_router(
    assistant: ChatAssistant,
    *,
    prefix: str = "/api",
    routes: ChatRoutes | Mapping[str, Any] | None = None,
    with_health: bool = True,
    request_factory: RequestFactory | None = None,
    request_overrides: RequestFactory | None = None,
    sse_encoder: SseEncoder | None = None,
    history_projector: HistoryProjector | None = None,
    json_builder: JSONBuilder | None = None,
) -> APIRouter:
    """Build a pluggable FastAPI router over a :class:`ChatAssistant`.

    Default endpoints (with ``prefix="/api"``):
    ``POST /api/chat`` (SSE), ``POST /api/answer`` (SSE HITL resume),
    ``GET /api/history``, ``DELETE /api/session``, ``GET /api/health``.

    Optional transport hooks:

    - ``ChatRoutes.chat`` adds a JSON chat endpoint;
    - ``ChatRoutes.message_field`` / ``session_id_field`` rename wire fields;
    - ``sse_encoder`` maps a ``ChatEvent`` to one/many named SSE frames
      (return ``SseFrame(event="status", data={...})`` etc.);
    - ``json_builder`` projects the terminal event for JSON responses;
    - ``history_projector`` projects ``assistant.history(...)`` for the
      history endpoint (including stored assistant metadata/contracts).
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
    if cfg.chat is not None and cfg.chat == cfg.stream:
        raise ValueError("ChatRoutes.chat and ChatRoutes.stream must be different")
    if cfg.message_field == cfg.session_id_field:
        raise ValueError("ChatRoutes message_field and session_id_field must differ")
    _validate_wire_fields(cfg)
    stream_message_field = cfg.stream_message_field or cfg.message_field
    chat_message_field = cfg.chat_message_field or cfg.message_field
    if (
        stream_message_field == cfg.session_id_field
        or chat_message_field == cfg.session_id_field
    ):
        raise ValueError("ChatRoutes message fields and session_id_field must differ")
    stream_request_model = _request_model(cfg, stream_message_field)
    chat_request_model = _request_model(cfg, chat_message_field)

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

    def encode_event(event: ChatEvent) -> list[SseFrame | str]:
        if sse_encoder is None:
            return [sse_frame(event)]
        mapped = sse_encoder(event)
        if mapped is None:
            return []
        if isinstance(mapped, (SseFrame, str)):
            return [mapped]
        return list(mapped)

    def streaming(events: AsyncIterator[ChatEvent]) -> StreamingResponse:
        async def frames() -> AsyncIterator[str]:
            try:
                async for event in events:
                    for frame in encode_event(event):
                        yield format_sse_frame(frame)
            except Exception as exc:  # pragma: no cover - defensive frame path
                error_event = ChatEvent(kind="error", message=str(exc))
                for frame in encode_event(error_event):
                    yield format_sse_frame(frame)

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

    async def chat_stream(
        request: Request,
        body: Any,
    ) -> StreamingResponse:
        mapping = await turn_request(request)
        overrides = await turn_overrides(request)
        message = str(getattr(body, stream_message_field, "") or "")
        session_id = str(
            getattr(body, cfg.session_id_field, "") or cfg.default_session_id
        )
        if not message.strip():
            raise HTTPException(
                status_code=400,
                detail={
                    "error": f"'{stream_message_field}' must be a non-empty string"
                },
            )
        try:
            events = assistant.stream(
                message,
                session_id,
                request=mapping,
                overrides=overrides,
            )
        except (ValueError, PermissionError) as exc:
            status = 403 if isinstance(exc, PermissionError) else 400
            raise HTTPException(status_code=status, detail={"error": str(exc)}) from exc
        return streaming(events)

    chat_stream.__annotations__["body"] = stream_request_model
    router.post(
        cfg.stream,
        tags=["Chat"],
        summary="Send a chat message (SSE)",
        responses={
            200: {
                "description": "Server-sent stream of Chat events",
                "content": {"text/event-stream": {}},
            },
            400: {"description": "Invalid message or session state"},
        },
    )(chat_stream)

    if cfg.chat is not None:

        async def chat_json(request: Request, body: Any) -> JSONResponse:
            mapping = await turn_request(request)
            overrides = await turn_overrides(request)
            message = str(getattr(body, chat_message_field, "") or "")
            session_id = str(
                getattr(body, cfg.session_id_field, "") or cfg.default_session_id
            )
            if not message.strip():
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": f"'{chat_message_field}' must be a non-empty string"
                    },
                )
            try:
                event = await assistant.invoke(
                    message,
                    session_id,
                    request=mapping,
                    overrides=overrides,
                )
            except (ValueError, PermissionError) as exc:
                status = 403 if isinstance(exc, PermissionError) else 400
                raise HTTPException(
                    status_code=status, detail={"error": str(exc)}
                ) from exc
            payload = (
                json_builder(event, session_id)
                if json_builder is not None
                else event.model_dump(mode="json")
            )
            if inspect.isawaitable(payload):
                payload = await payload
            return JSONResponse(payload)

        chat_json.__annotations__["body"] = chat_request_model
        router.post(
            cfg.chat,
            tags=["Chat"],
            summary="Send a chat message (JSON)",
        )(chat_json)

    @router.post(
        cfg.answer,
        tags=["Chat"],
        summary="Resume a pending HITL question/approval (SSE)",
        responses={
            200: {
                "description": "Server-sent stream of Chat events",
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

    def history_payload(session_id: str) -> Any:
        messages = assistant.history(session_id)
        if history_projector is not None:
            return history_projector(session_id, messages)
        return {"session_id": session_id, "messages": messages}

    if "{session_id}" in cfg.history:

        @router.get(
            cfg.history,
            tags=["Chat"],
            summary="Get session history",
        )
        async def history_path(session_id: str, request: Request) -> JSONResponse:
            payload = history_payload(session_id)
            if inspect.isawaitable(payload):
                payload = await payload
            return JSONResponse(payload)

    else:

        @router.get(
            cfg.history,
            tags=["Chat"],
            summary="Get session history",
        )
        async def history_query(
            request: Request, session_id: str = "demo"
        ) -> JSONResponse:
            payload = history_payload(session_id)
            if inspect.isawaitable(payload):
                payload = await payload
            return JSONResponse(payload)

    async def _clear(session_id: str, request: Request) -> OkResponse:
        mapping = await turn_request(request)
        if session_id:
            aclear = getattr(assistant, "aclear", None)
            if callable(aclear):
                await aclear(session_id, request=mapping)
            else:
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
        async def clear_path(session_id: str, request: Request) -> OkResponse:
            return await _clear(session_id, request)

    else:

        @router.api_route(
            cfg.clear,
            methods=[cfg.clear_method],
            response_model=OkResponse,
            tags=["Chat"],
            summary="Clear a session",
        )
        async def clear_query(request: Request, session_id: str = "") -> OkResponse:
            return await _clear(session_id, request)

    return router


__all__ = ["ChatRoutes", "create_chat_router"]
