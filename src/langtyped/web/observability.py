"""Request-scoped logging middleware, readiness and metrics router helpers."""

from __future__ import annotations

from typing import Any

from ..logging import (
    bind_request_fields,
    current_request_fields,
    reset_request_fields,
    set_request_fields,
)
from ..metrics import Metrics, create_metrics_router


def _header(headers: Any, name: str) -> str:
    target = name.lower()
    target_bytes = target.encode("ascii")
    for key, value in headers or []:
        if isinstance(key, (bytes, bytearray)):
            matched = bytes(key).lower() == target_bytes
        else:
            matched = str(key).lower() == target
        if matched:
            if isinstance(value, (bytes, bytearray)):
                return bytes(value).decode("latin-1")
            return str(value)
    return ""


def _trace_id_from_headers(headers: Any) -> str:
    traceparent = _header(headers, "traceparent").strip()
    if traceparent:
        parts = traceparent.split("-")
        if len(parts) >= 3 and len(parts[1]) == 32:
            trace_id = parts[1].lower()
            if all(char in "0123456789abcdef" for char in trace_id):
                return trace_id
    return _header(headers, "x-trace-id").strip()[:128]


class RequestContextMiddleware:
    """Pure ASGI middleware binding request/trace ids into log context.

    Reads ``X-Request-Id`` (generated if absent), W3C ``traceparent`` or
    ``X-Trace-Id``, propagates request id in the response header, and exposes
    the fields to ``langtyped.logging`` formatters for the request's logs.
    """

    def __init__(self, app: Any) -> None:
        import uuid

        self.app = app
        self._uuid = uuid

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = scope.get("headers") or []
        request_id = (
            _header(headers, "x-request-id").strip()[:128] or self._uuid.uuid4().hex
        )
        trace_id = _trace_id_from_headers(headers) or request_id
        fields: dict[str, Any] = {
            "request_id": request_id,
            "trace_id": trace_id,
        }
        user_id = _header(headers, "x-user-id").strip()
        if user_id:
            fields["uid"] = user_id
        user_agent = _header(headers, "user-agent").strip()
        if user_agent:
            fields["user_agent"] = user_agent
        version = _header(headers, "x-client-version").strip()
        if version:
            fields["desktop_client_version"] = version
        token = set_request_fields(**fields)

        async def send_with_request_id(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                response_headers = list(message.get("headers") or [])
                present = {key.lower() for key, _value in response_headers}
                if b"x-request-id" not in present:
                    response_headers.append(
                        (b"x-request-id", request_id.encode("latin-1"))
                    )
                message["headers"] = response_headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            reset_request_fields(token)


def create_readiness_router(
    assistant: Any,
    *,
    path: str = "/ready",
    prefix: str = "",
) -> Any:
    """Build a router exposing ``GET /ready`` with active-run count only."""
    from .._extras import require_extra

    require_extra("web.create_readiness_router", "fastapi", "web")
    from fastapi import APIRouter

    router = APIRouter(prefix=prefix, tags=["System"])

    @router.get(path)
    async def ready() -> dict[str, Any]:
        active = assistant.active_runs()
        return {"status": "ok", "active_runs": len(active)}

    return router


__all__ = [
    "Metrics",
    "RequestContextMiddleware",
    "bind_request_fields",
    "create_metrics_router",
    "create_readiness_router",
    "current_request_fields",
    "reset_request_fields",
    "set_request_fields",
]
