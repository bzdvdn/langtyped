"""Optional FastAPI routers: chat assistant + trace dashboard."""

from __future__ import annotations

from .chat import create_chat_router
from .chat_app import create_chat_app
from .common import (
    ChatAnswer,
    ChatMessage,
    ChatRoutes,
    SseFrame,
    format_sse_frame,
    sse_frame,
)
from .contracts import create_contracts_router
from .integration import LangtypedIntegration, compose_lifespan
from .knowledge import create_knowledge_router
from .observability import (
    RequestContextMiddleware,
    create_readiness_router,
)
from .trace import create_dashboard_app, create_trace_router, serve_dashboard

__all__ = [
    "ChatAnswer",
    "ChatMessage",
    "ChatRoutes",
    "LangtypedIntegration",
    "RequestContextMiddleware",
    "SseFrame",
    "compose_lifespan",
    "create_chat_app",
    "create_chat_router",
    "create_contracts_router",
    "create_dashboard_app",
    "create_knowledge_router",
    "create_readiness_router",
    "create_trace_router",
    "format_sse_frame",
    "serve_dashboard",
    "sse_frame",
]
