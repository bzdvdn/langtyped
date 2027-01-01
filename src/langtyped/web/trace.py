"""FastAPI router for the trace dashboard and JSON API."""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from .._extras import require_extra
from ..tracing.columns import TraceColumn
from ..tracing.postgres import PostgresTraceStore
from ..tracing.store import TraceStore, open_trace_store
from ._render import load_styles, load_template, mount_base, render_template
from .common import install_security_headers
from .contracts import add_contracts_routes, resolve_contracts

if TYPE_CHECKING:
    from fastapi import APIRouter

_SORT_PATTERN = "^(started_at|finished_at|duration_ms|name|status|span_count)$"


class TraceTagBody(BaseModel):
    tag: str = Field(min_length=1, max_length=64)
    note: str = Field(default="", max_length=2000)


class BulkTagBody(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=500)
    tag: str = Field(min_length=1, max_length=64)
    note: str = Field(default="", max_length=2000)


class BulkUntagBody(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=500)
    tag: str = Field(min_length=1, max_length=64)


class SavedViewBody(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    params: dict[str, Any] = Field(default_factory=dict)
    id: str | None = Field(default=None, max_length=64)


# Backward-compatible aliases for internal helpers.
_mount_base = mount_base
_render_template = render_template
_resolve_contracts = resolve_contracts


def create_trace_router(
    store: TraceStore | PostgresTraceStore | str | Path,
    *,
    username: str | None = None,
    password: str | None = None,
    prefix: str = "",
    export_limit: int = 500,
    max_detail_spans: int = 500,
    sse_poll_interval: float = 0.5,
    sse_heartbeat_interval: float = 15.0,
    columns: Sequence[TraceColumn] | None = None,
    assistant: Any | None = None,
    contracts: Any | None = None,
    include_contracts: bool = True,
    show_contracts_link: bool | None = None,
) -> APIRouter:
    """Build a pluggable FastAPI trace dashboard router.

    JSON API: ``GET /api/traces`` (filterable; offset or keyset ``cursor``,
    returns ``items/total/stats/next_cursor``), ``GET /api/facets``,
    ``GET/POST /api/saved-views``, ``GET /api/traces/compare?ids=...``,
    ``GET /api/traces/export``, ``GET/DELETE /api/traces/{id}``, tag endpoints
    (``/api/traces/{id}/tags``, ``/api/tags``), sessions (``/api/sessions``),
    ``POST /api/prune`` and SSE ``GET /api/events``, plus ``GET /api/hitl``
    when ``assistant=`` is provided (pending HITL questions) and
    ``GET /api/contracts`` when ``contracts=`` is provided (a ``TypedGraph``
    exposing ``contracts()``, a callable or a mapping). UI pages: ``/traces``,
    ``/traces/{id}``, ``/sessions``, ``/hitl`` and ``/contracts/``. Optional
    HTTP Basic auth protects every endpoint and page.

    ``prefix`` mounts API/pages under a router prefix (relative links in the UI
    follow it); UI links also respect an outer ``include_router(prefix=...)``
    and ASGI ``root_path`` for reverse proxies.
    """
    require_extra("web.create_trace_router", "fastapi", "web")
    from fastapi import APIRouter, Depends, HTTPException, Query, Request
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
    from fastapi.security import HTTPBasic, HTTPBasicCredentials
    from starlette.concurrency import run_in_threadpool

    globals().setdefault("Request", Request)
    globals().setdefault("HTMLResponse", HTMLResponse)
    globals().setdefault("StreamingResponse", StreamingResponse)

    if (username is None) != (password is None):
        raise ValueError("username and password must be provided together")
    if export_limit < 1:
        raise ValueError("export_limit must be >= 1")
    if max_detail_spans < 1:
        raise ValueError("max_detail_spans must be >= 1")
    if sse_poll_interval <= 0:
        raise ValueError("sse_poll_interval must be > 0")
    if sse_heartbeat_interval <= 0:
        raise ValueError("sse_heartbeat_interval must be > 0")
    configured_columns = tuple(columns or ())
    labels = [column.label for column in configured_columns]
    if len(set(labels)) != len(labels):
        raise ValueError("TraceColumn labels must be unique")

    trace_store = open_trace_store(store)
    templates = {
        name: load_template(name)
        for name in (
            "traces.html",
            "trace_detail.html",
            "sessions.html",
            "hitl.html",
        )
    }
    styles = load_styles()
    contracts_link_visible = (
        show_contracts_link
        if show_contracts_link is not None
        else (contracts is not None and include_contracts)
    )

    dependencies: list[Any] = []
    if username is not None and password is not None:
        security = HTTPBasic(auto_error=False)
        expected_user = username
        expected_pass = password

        def check_auth(
            credentials: HTTPBasicCredentials | None = Depends(security),  # noqa: B008
        ) -> None:
            if credentials is None or not (
                secrets.compare_digest(credentials.username, expected_user)
                and secrets.compare_digest(credentials.password, expected_pass)
            ):
                raise HTTPException(
                    status_code=401,
                    detail="Unauthorized",
                    headers={"WWW-Authenticate": "Basic"},
                )

        dependencies = [Depends(check_auth)]

    router = APIRouter(prefix=prefix, dependencies=dependencies)

    async def _call(fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        return await run_in_threadpool(fn, *args, **kwargs)

    async def _require_trace(trace_id: str) -> None:
        trace = await _call(trace_store.get_trace, trace_id, span_limit=0)
        if trace is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "trace not found", "id": trace_id},
            )

    @router.get("/api/traces", tags=["Traces"], summary="List traces")
    async def list_traces(
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        cursor: str | None = None,
        status: str | None = None,
        name: str | None = None,
        q: str | None = None,
        kind: str | None = None,
        thread_id: str | None = None,
        session_id: str | None = None,
        tag: str | None = None,
        scope: str | None = None,
        sort: str = Query(default="started_at", pattern=_SORT_PATTERN),
        order: str = Query(default="desc", pattern="^(asc|desc)$"),
    ) -> dict[str, Any]:
        try:
            result: dict[str, Any] = await _call(
                trace_store.query_traces,
                limit=limit,
                offset=offset,
                cursor=cursor,
                status=status,
                name=name,
                query=q,
                kind=kind,
                thread_id=thread_id,
                session_id=session_id,
                tag=tag,
                scope=scope,
                sort=sort,
                order=order,
                columns=configured_columns or None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result

    @router.get("/api/facets", tags=["Traces"], summary="Filter facet counts")
    async def list_facets() -> dict[str, Any]:
        return dict(await _call(trace_store.facets))

    @router.get(
        "/api/saved-views", tags=["Saved views"], summary="List saved trace views"
    )
    async def list_saved_views() -> dict[str, Any]:
        items = await _call(trace_store.list_saved_views)
        return {"items": items, "total": len(items)}

    @router.post(
        "/api/saved-views",
        tags=["Saved views"],
        summary="Create or update a saved view",
    )
    async def save_saved_view(body: SavedViewBody) -> dict[str, Any]:
        try:
            return dict(
                await _call(
                    trace_store.save_saved_view,
                    body.name,
                    body.params,
                    view_id=body.id,
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete(
        "/api/saved-views/{view_id}",
        tags=["Saved views"],
        summary="Delete a saved view",
    )
    async def delete_saved_view(view_id: str) -> dict[str, Any]:
        deleted = await _call(trace_store.delete_saved_view, view_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail={"error": "saved view not found", "id": view_id},
            )
        return {"deleted": True, "id": view_id}

    @router.get(
        "/api/columns", tags=["Traces"], summary="List configured trace columns"
    )
    async def list_columns() -> dict[str, Any]:
        items = [
            {
                "label": column.label,
                "field": column.field,
                "span": column.span,
                "kind": column.kind,
                "direction": column.direction,
                "scope": column.scope,
                "agent": column.agent,
                "type": column.type_name(),
            }
            for column in configured_columns
        ]
        return {"items": items, "total": len(items)}

    @router.get(
        "/api/traces/export",
        response_model=None,
        tags=["Traces"],
        summary="Export filtered full traces as JSON",
    )
    async def export_traces(
        limit: int = Query(default=200, ge=1, le=1000),
        status: str | None = None,
        name: str | None = None,
        q: str | None = None,
        kind: str | None = None,
        thread_id: str | None = None,
        session_id: str | None = None,
        tag: str | None = None,
        scope: str | None = None,
        sort: str = Query(default="started_at", pattern=_SORT_PATTERN),
        order: str = Query(default="desc", pattern="^(asc|desc)$"),
    ) -> JSONResponse:
        effective_limit = min(limit, export_limit)

        def _build() -> dict[str, Any]:
            page = trace_store.query_traces(
                limit=effective_limit,
                offset=0,
                status=status,
                name=name,
                query=q,
                kind=kind,
                thread_id=thread_id,
                session_id=session_id,
                tag=tag,
                scope=scope,
                sort=sort,
                order=order,
                columns=configured_columns or None,
            )
            items: list[dict[str, Any]] = []
            for row in page["items"]:
                trace = trace_store.get_trace(str(row["id"]))
                if trace is not None:
                    if configured_columns:
                        trace["fields"] = row.get("fields", {})
                    items.append(trace)
            return {
                "exported_at": datetime.now(UTC).isoformat(),
                "filters": {
                    "status": status,
                    "name": name,
                    "q": q,
                    "kind": kind,
                    "thread_id": thread_id,
                    "session_id": session_id,
                    "tag": tag,
                    "scope": scope,
                    "sort": sort,
                    "order": order,
                },
                "count": len(items),
                "total": page["total"],
                "stats": page["stats"],
                "items": items,
            }

        payload = await _call(_build)
        return JSONResponse(
            content=payload,
            headers={
                "Content-Disposition": 'attachment; filename="langtyped-traces.json"'
            },
        )

    @router.get(
        "/api/traces/compare", tags=["Traces"], summary="Compare two to four traces"
    )
    async def compare_traces(ids: str = Query(..., min_length=1)) -> dict[str, Any]:
        trace_ids = [part.strip() for part in ids.split(",") if part.strip()]
        trace_ids = list(dict.fromkeys(trace_ids))
        if len(trace_ids) < 2:
            raise HTTPException(
                status_code=400,
                detail={"error": "compare requires at least two trace ids"},
            )
        if len(trace_ids) > 4:
            raise HTTPException(
                status_code=400,
                detail={"error": "compare supports at most four trace ids"},
            )
        traces: list[dict[str, Any]] = []
        for trace_id in trace_ids:
            trace: dict[str, Any] | None = await _call(trace_store.get_trace, trace_id)
            if trace is None:
                raise HTTPException(
                    status_code=404,
                    detail={"error": "trace not found", "id": trace_id},
                )
            if configured_columns:
                trace["fields"] = await _call(
                    trace_store.field_values, trace_id, configured_columns
                )
            traces.append(trace)
        return {"items": traces, "total": len(traces)}

    @router.post("/api/traces/tags", tags=["Review"], summary="Bulk tag traces")
    async def bulk_tag(body: BulkTagBody) -> dict[str, Any]:
        tag = body.tag.strip()
        if not tag:
            raise HTTPException(
                status_code=400, detail={"error": "tag must not be empty"}
            )
        note = body.note.strip()
        tagged = await _call(trace_store.tag_traces, body.run_ids, tag, note)
        if tagged == 0:
            raise HTTPException(status_code=404, detail={"error": "no matching traces"})
        return {"tagged": tagged, "tag": tag, "note": note}

    @router.post(
        "/api/traces/tags/remove", tags=["Review"], summary="Bulk untag traces"
    )
    async def bulk_untag(body: BulkUntagBody) -> dict[str, Any]:
        tag = body.tag.strip()
        if not tag:
            raise HTTPException(
                status_code=400, detail={"error": "tag must not be empty"}
            )
        untagged = await _call(trace_store.untag_traces, body.run_ids, tag)
        return {"untagged": untagged, "tag": tag}

    @router.get(
        "/api/traces/{trace_id}", tags=["Traces"], summary="Get one trace with spans"
    )
    async def get_trace(
        trace_id: str,
        span_limit: int = Query(default=max_detail_spans, ge=0, le=5000),
        span_offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        trace: dict[str, Any] | None = await _call(
            trace_store.get_trace,
            trace_id,
            span_limit=span_limit,
            span_offset=span_offset,
        )
        if trace is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "trace not found", "id": trace_id},
            )
        if configured_columns:
            trace["fields"] = await _call(
                trace_store.field_values, trace_id, configured_columns
            )
        return trace

    @router.get(
        "/api/traces/{trace_id}/tags", tags=["Review"], summary="List trace tags"
    )
    async def get_trace_tags(trace_id: str) -> dict[str, Any]:
        await _require_trace(trace_id)
        items = await _call(trace_store.list_tags, trace_id)
        return {"trace_id": trace_id, "items": items}

    @router.post(
        "/api/traces/{trace_id}/tags",
        tags=["Review"],
        summary="Add or update a trace tag",
    )
    async def add_trace_tag(trace_id: str, body: TraceTagBody) -> dict[str, Any]:
        tag = body.tag.strip()
        if not tag:
            raise HTTPException(
                status_code=400, detail={"error": "tag must not be empty"}
            )
        note = body.note.strip()
        tagged = await _call(trace_store.tag_trace, trace_id, tag, note)
        if not tagged:
            raise HTTPException(
                status_code=404,
                detail={"error": "trace not found", "id": trace_id},
            )
        return {"tagged": True, "trace_id": trace_id, "tag": tag, "note": note}

    @router.delete(
        "/api/traces/{trace_id}/tags/{tag:path}",
        tags=["Review"],
        summary="Remove a trace tag",
    )
    async def remove_trace_tag(trace_id: str, tag: str) -> dict[str, Any]:
        await _require_trace(trace_id)
        removed = await _call(trace_store.remove_tag, trace_id, tag)
        return {"untagged": 1 if removed else 0, "tag": tag}

    @router.get("/api/tags", tags=["Review"], summary="List tag vocabulary")
    async def list_tags() -> dict[str, Any]:
        items = await _call(trace_store.list_tag_vocabulary)
        return {"items": items, "total": len(items)}

    @router.get("/api/sessions", tags=["Sessions"], summary="List sessions")
    async def list_sessions(
        q: str | None = None,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        result: dict[str, Any] = await _call(
            trace_store.sessions, query=q, limit=limit, offset=offset
        )
        return result

    @router.delete(
        "/api/sessions/{session_id}",
        tags=["Sessions"],
        summary="Delete a session and its traces",
    )
    async def delete_session(session_id: str) -> dict[str, Any]:
        deleted = await _call(trace_store.delete_session, session_id)
        if deleted == 0:
            raise HTTPException(
                status_code=404,
                detail={"error": "session not found", "session_id": session_id},
            )
        return {"deleted": deleted, "session_id": session_id}

    @router.delete("/api/traces/{trace_id}", tags=["Traces"], summary="Delete a trace")
    async def delete_trace(trace_id: str) -> dict[str, Any]:
        deleted = await _call(trace_store.delete_trace, trace_id)
        if not deleted:
            raise HTTPException(
                status_code=404,
                detail={"error": "trace not found", "id": trace_id},
            )
        return {"deleted": True, "id": trace_id}

    @router.post("/api/prune", tags=["Traces"], summary="Prune old traces")
    async def prune(
        max_age_days: float | None = None,
        keep_last: int | None = None,
    ) -> dict[str, int]:
        try:
            deleted = await _call(
                trace_store.prune, max_age_days=max_age_days, keep_last=keep_last
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"deleted": deleted}

    @router.get(
        "/api/events", tags=["Traces"], summary="Live trace change stream (SSE)"
    )
    async def events(request: Request) -> StreamingResponse:
        async def stream() -> Any:
            last_key: Any = None
            last_emit = time.monotonic()
            try:
                while not await request.is_disconnected():
                    page = await _call(trace_store.query_traces, limit=50)
                    recent = page["items"]
                    key = tuple(
                        (
                            item.get("id"),
                            item.get("status"),
                            item.get("finished_at"),
                            item.get("span_count"),
                        )
                        for item in recent
                    )
                    if key != last_key:
                        last_key = key
                        payload = json.dumps(
                            {
                                "changed": True,
                                "latest": recent[0] if recent else None,
                                "total": page["total"],
                                "stats": page["stats"],
                            },
                            ensure_ascii=False,
                            default=str,
                        )
                        yield f"data: {payload}\n\n"
                        last_emit = time.monotonic()
                    elif time.monotonic() - last_emit >= sse_heartbeat_interval:
                        yield ": ping\n\n"
                        last_emit = time.monotonic()
                    await asyncio.sleep(sse_poll_interval)
            except (asyncio.CancelledError, ConnectionError):
                return

        return StreamingResponse(
            stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.get("/api/hitl", tags=["HITL"], summary="List pending HITL questions (API)")
    async def list_hitl(session_id: str | None = None) -> dict[str, Any]:
        pending_questions = getattr(assistant, "pending_questions", None)
        if not callable(pending_questions):
            return {"items": [], "total": 0, "available": False}
        items = await _call(pending_questions, session_id)
        return {"items": items, "total": len(items), "available": True}

    @router.get("/hitl", response_class=HTMLResponse)
    async def hitl_page(request: Request) -> HTMLResponse:
        base = _mount_base(request, "/hitl")
        return HTMLResponse(
            _render_template(
                templates["hitl.html"],
                styles,
                base,
                show_contracts=contracts_link_visible,
            )
        )

    @router.get("/sessions", response_class=HTMLResponse)
    async def sessions_page(request: Request) -> HTMLResponse:
        base = _mount_base(request, "/sessions")
        return HTMLResponse(
            _render_template(
                templates["sessions.html"],
                styles,
                base,
                show_contracts=contracts_link_visible,
            )
        )

    @router.get("/traces", response_class=HTMLResponse)
    async def traces_page(request: Request) -> HTMLResponse:
        base = _mount_base(request, "/traces")
        return HTMLResponse(
            _render_template(
                templates["traces.html"],
                styles,
                base,
                show_contracts=contracts_link_visible,
            )
        )

    @router.get("/traces/{trace_id}", response_class=HTMLResponse)
    async def trace_page(trace_id: str, request: Request) -> HTMLResponse:
        await _require_trace(trace_id)
        base = _mount_base(request, "/traces")
        page = _render_template(
            templates["trace_detail.html"],
            styles,
            base,
            show_contracts=contracts_link_visible,
        )
        safe_id = json.dumps(trace_id).replace("</", "<\\/")
        return HTMLResponse(page.replace("__TRACE_ID_JSON__", safe_id))

    if contracts is not None and include_contracts:
        add_contracts_routes(router, contracts)

    return router


def create_dashboard_app(
    store: TraceStore | PostgresTraceStore | str | Path,
    *,
    username: str | None = None,
    password: str | None = None,
    prune_days: float | None = None,
    keep_last: int | None = None,
    columns: Sequence[TraceColumn] | None = None,
    knowledge: Any | None = None,
    knowledge_connectors: Mapping[str, Any] | None = None,
    knowledge_sync: Mapping[str, Callable[[], Any]] | None = None,
    assistant: Any | None = None,
    contracts: Any | None = None,
    root_page: str = "/traces",
) -> Any:
    """Standalone FastAPI trace-dashboard app (used by the CLI)."""
    require_extra("web.create_dashboard_app", "fastapi", "web")
    from fastapi import FastAPI, Request
    from fastapi.responses import RedirectResponse

    globals().setdefault("Request", Request)
    trace_store = open_trace_store(store)
    if prune_days is not None or keep_last is not None:
        trace_store.prune(max_age_days=prune_days, keep_last=keep_last)
    app = FastAPI(title="langtyped traces", version="0.1.0")
    install_security_headers(app)
    app.include_router(
        create_trace_router(
            trace_store,
            username=username,
            password=password,
            columns=columns,
            assistant=assistant,
            contracts=contracts
            if contracts is not None
            else getattr(assistant, "typed_graph", None),
        )
    )
    if knowledge is not None:
        from .knowledge import create_knowledge_router

        app.include_router(
            create_knowledge_router(
                knowledge,
                connectors=knowledge_connectors,
                sync=knowledge_sync,
                username=username,
                password=password,
            )
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "traces": trace_store.count_traces()}

    @app.get("/", include_in_schema=False)
    async def root(request: Request) -> RedirectResponse:
        prefix = str(request.scope.get("root_path", "") or "").rstrip("/")
        page = root_page if root_page.startswith("/") else f"/{root_page}"
        return RedirectResponse(url=f"{prefix}{page}")

    if knowledge is None:

        @app.get("/knowledge", include_in_schema=False)
        async def knowledge_unconfigured(request: Request) -> RedirectResponse:
            prefix = str(request.scope.get("root_path", "") or "").rstrip("/")
            return RedirectResponse(url=f"{prefix}/traces")

    return app


def serve_dashboard(
    store: TraceStore | PostgresTraceStore | str | Path = "langtyped_traces.db",
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    username: str | None = None,
    password: str | None = None,
    prune_days: float | None = None,
    keep_last: int | None = None,
    timeout_graceful_shutdown: int | None = 3,
) -> None:
    """Run the FastAPI trace dashboard with uvicorn.

    ``timeout_graceful_shutdown`` bounds shutdown when browsers keep SSE
    connections (``/api/events``) or streaming responses open.
    """
    require_extra("serve_dashboard", "uvicorn", "web")
    import uvicorn

    app = create_dashboard_app(
        store,
        username=username,
        password=password,
        prune_days=prune_days,
        keep_last=keep_last,
    )
    uvicorn.run(
        app,
        host=host,
        port=port,
        timeout_graceful_shutdown=timeout_graceful_shutdown,
    )


__all__ = ["create_dashboard_app", "create_trace_router", "serve_dashboard"]
