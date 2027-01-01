"""Convenience FastAPI app composition for ChatAssistant + dashboards."""

from __future__ import annotations

import html
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .._extras import require_extra
from ..chat import ChatAssistant
from ..tracing.columns import TraceColumn
from ._render import load_styles, load_template, render_template
from .chat import create_chat_router
from .common import ChatRoutes, install_security_headers
from .knowledge import create_knowledge_router
from .observability import (
    RequestContextMiddleware,
    create_metrics_router,
    create_readiness_router,
)
from .trace import create_trace_router

if TYPE_CHECKING:
    from fastapi import FastAPI


def create_chat_app(
    assistant: ChatAssistant,
    *,
    title: str = "langtyped chat",
    static_dir: str | Path | None = None,
    trace_columns: Sequence[TraceColumn] | None = None,
    knowledge: Any | None = None,
    knowledge_connectors: Mapping[str, Any] | None = None,
    knowledge_sync: Mapping[str, Callable[[], Any]] | None = None,
    username: str | None = None,
    password: str | None = None,
    chat_prefix: str = "/api",
    chat_routes: ChatRoutes | Mapping[str, Any] | None = None,
    request_factory: Any | None = None,
    request_overrides: Any | None = None,
    sse_encoder: Any | None = None,
    history_projector: Any | None = None,
    json_builder: Any | None = None,
    with_health: bool = True,
    trace_prefix: str = "",
    knowledge_prefix: str = "",
    extra_routers: Sequence[Any] | None = None,
    on_close: Callable[[], Any] | None = None,
    contracts: Any | None = None,
    chat_ui: bool = True,
    metrics: Any | None = None,
    metrics_path: str = "/metrics",
    include_readiness: bool = True,
) -> FastAPI:
    """Compose a standard FastAPI app around a :class:`ChatAssistant`.

    Includes ``create_chat_router``, ``create_trace_router``, optional
    ``create_knowledge_router(knowledge, ...)``, security headers and a lifespan
    that closes the assistant (and calls ``on_close`` if provided). Optional
    ``static_dir`` mounts an app-owned frontend with ``StaticFiles`` at ``/``;
    custom routes/routers can be added via ``extra_routers=``. ``username`` /
    ``password`` protect trace and knowledge routers with HTTP Basic auth;
    chat auth remains the app's ``request_factory`` responsibility.
    """
    require_extra("web.create_chat_app", "fastapi", "web")
    from fastapi import FastAPI, Request
    from fastapi.responses import HTMLResponse
    from fastapi.staticfiles import StaticFiles

    globals().setdefault("Request", Request)
    globals().setdefault("HTMLResponse", HTMLResponse)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> Any:
        try:
            yield
        finally:
            assistant.close()
            if on_close is not None:
                result = on_close()
                if inspect.isawaitable(result):
                    await result

    app = FastAPI(title=title, lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)
    install_security_headers(app)
    contract_provider = (
        contracts if contracts is not None else getattr(assistant, "typed_graph", None)
    )
    if static_dir is None and chat_ui:
        chat_template = load_template("chat.html")
        styles = load_styles()
        chat_prefix_json = json.dumps(chat_prefix).replace("</", "<\\/")
        trace_prefix_json = json.dumps(trace_prefix).replace("</", "<\\/")
        title_html = html.escape(title)

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        async def chat_page(request: Request) -> HTMLResponse:
            base = str(request.scope.get("root_path", "") or "").rstrip("/")
            return HTMLResponse(
                render_template(
                    chat_template,
                    styles,
                    base,
                    show_contracts=contract_provider is not None,
                    extra={
                        "TITLE_HTML": title_html,
                        "CHAT_PREFIX_JSON": chat_prefix_json,
                        "TRACE_PREFIX_JSON": trace_prefix_json,
                    },
                )
            )

    if include_readiness:
        app.include_router(
            create_readiness_router(assistant, path="/ready", prefix=chat_prefix)
        )
    if metrics is not None:
        app.include_router(create_metrics_router(metrics, path=metrics_path))
    app.include_router(
        create_chat_router(
            assistant,
            prefix=chat_prefix,
            routes=chat_routes,
            with_health=with_health,
            request_factory=request_factory,
            request_overrides=request_overrides,
            sse_encoder=sse_encoder,
            history_projector=history_projector,
            json_builder=json_builder,
        )
    )
    app.include_router(
        create_trace_router(
            assistant.store,
            username=username,
            password=password,
            prefix=trace_prefix,
            columns=trace_columns,
            assistant=assistant,
            contracts=contract_provider,
        )
    )
    if knowledge is not None:
        app.include_router(
            create_knowledge_router(
                knowledge,
                connectors=knowledge_connectors,
                sync=knowledge_sync,
                username=username,
                password=password,
                prefix=knowledge_prefix,
            )
        )
    for router in extra_routers or ():
        app.include_router(router)
    if static_dir is not None:
        app.mount(
            "/",
            StaticFiles(directory=str(static_dir), html=True),
            name="web",
        )
    return app


__all__ = ["create_chat_app"]
