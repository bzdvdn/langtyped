"""FastMCP request context and metadata propagation helpers."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from .tracing import MCPRequestInfo

_CURRENT_CONTEXT: ContextVar[Any | None] = ContextVar(
    "langtyped_mcp_context", default=None
)
_CURRENT_REQUEST_INFO: ContextVar[MCPRequestInfo | None] = ContextVar(
    "langtyped_mcp_request_info", default=None
)


def current_mcp_context() -> Any | None:
    """The FastMCP ``Context`` for the current tool call, when available."""
    return _CURRENT_CONTEXT.get()


def current_mcp_request_info() -> MCPRequestInfo | None:
    """Protocol metadata extracted from the current FastMCP request context."""
    return _CURRENT_REQUEST_INFO.get()


@contextmanager
def bind_mcp_context(
    context: Any = None, request_info: MCPRequestInfo | None = None
) -> Generator[None, None, None]:
    """Bind a FastMCP context/request-info pair for direct tool calls or tests."""
    context_token = _CURRENT_CONTEXT.set(context)
    info_token = _CURRENT_REQUEST_INFO.set(request_info)
    try:
        yield
    finally:
        _CURRENT_REQUEST_INFO.reset(info_token)
        _CURRENT_CONTEXT.reset(context_token)


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    try:
        return getattr(obj, name, default)
    except Exception:  # noqa: BLE001 - context properties may require a live request
        return default


def _header_value(headers: Any, name: str) -> str:
    if headers is None:
        return ""
    try:
        value = headers.get(name)
    except Exception:  # noqa: BLE001
        value = None
    if value is None:
        lower = name.lower()
        items = getattr(headers, "items", None)
        if callable(items):
            for key, item in items():
                if str(key).lower() == lower:
                    return str(item)
        return ""
    return str(value)


def request_info_from_context(context: Any, tool: str = "") -> MCPRequestInfo:
    """Extract protocol/session metadata from a FastMCP ``Context`` safely."""
    if context is None:
        return MCPRequestInfo(tool=tool)
    request_id = _safe_getattr(context, "request_id", "")
    request_context = _safe_getattr(context, "request_context", None)
    session = _safe_getattr(request_context, "session", None)
    client_params = _safe_getattr(session, "client_params", None)
    client_info = _safe_getattr(client_params, "clientInfo", None)
    protocol_version = str(_safe_getattr(client_params, "protocolVersion", "") or "")
    client_name = str(
        _safe_getattr(client_info, "name", "")
        or _safe_getattr(client_info, "title", "")
        or ""
    )
    client_version = str(_safe_getattr(client_info, "version", "") or "")
    request = _safe_getattr(request_context, "request", None)
    headers = _safe_getattr(request, "headers", None)
    if not protocol_version:
        protocol_version = _header_value(headers, "mcp-protocol-version")
    session_id = _header_value(headers, "mcp-session-id")
    if not session_id:
        for attr in ("session_id", "_session_id"):
            value = _safe_getattr(session, attr, None)
            if isinstance(value, str) and value:
                session_id = value
                break
    if not session_id:
        client_id = _safe_getattr(context, "client_id", None)
        if isinstance(client_id, str):
            session_id = client_id
    transport = ""
    if request is not None:
        scope = _safe_getattr(request, "scope", None)
        if isinstance(scope, Mapping):
            scope_type = scope.get("type")
            if scope_type == "http":
                transport = "streamable-http"
            elif scope_type == "websocket":
                transport = "websocket"
            elif isinstance(scope_type, str) and scope_type:
                transport = str(scope_type)
        if not transport:
            transport = "http"
    elif session is not None:
        transport = "direct"
    return MCPRequestInfo(
        tool=tool,
        request_id=str(request_id or ""),
        transport=transport,
        protocol_version=protocol_version,
        client_name=client_name,
        client_version=client_version,
        session_id=session_id,
    )


__all__ = [
    "bind_mcp_context",
    "current_mcp_context",
    "current_mcp_request_info",
    "request_info_from_context",
]
