"""FastAPI router and HTML page for the knowledge/RAG dashboard."""

from __future__ import annotations

import html
import inspect
import json
import secrets
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from .._extras import require_extra
from ..knowledge import (
    ConfigError,
    IngestReport,
    KnowledgeBase,
    SourceError,
    format_context,
)

if TYPE_CHECKING:
    from fastapi import APIRouter

_TEMPLATE_DIR = Path(__file__).parent / "templates"


class KnowledgeSyncBody(BaseModel):
    source_id: str | None = None


def _mount_base(request: Any, marker: str) -> str:
    root_path = str(request.scope.get("root_path", "") or "")
    path = str(request.url.path)
    index = path.rfind(marker)
    prefix = path[:index] if index > 0 else ""
    return (root_path + prefix).rstrip("/")


def _render_template(template: str, styles: str, base: str) -> str:
    safe_base = html.escape(base, quote=True)
    js_base = json.dumps(base).replace("</", "<\\/")
    return (
        template.replace("__STYLES__", styles)
        .replace("__BASE_JSON__", js_base)
        .replace("__BASE__", safe_base)
    )


def create_knowledge_router(
    knowledge: KnowledgeBase,
    *,
    connectors: Mapping[str, Any] | None = None,
    sync: Mapping[str, Callable[[], Any]] | None = None,
    username: str | None = None,
    password: str | None = None,
    prefix: str = "",
    max_top_k: int = 50,
    max_context_chars: int = 4000,
) -> APIRouter:
    """Build a FastAPI knowledge status/search/sync router + ``/knowledge`` page.

    API: ``GET /api/knowledge/status``, ``GET /api/knowledge/search``,
    ``POST /api/knowledge/sync`` (one source or all configured),
    ``DELETE /api/knowledge/sources/{source_id}``. Pass ``connectors``
    (``{source_id: Connector}``) and/or ``sync`` (``{source_id: callable}``)
    to enable sync/reindex buttons; handlers may be sync or async and return an
    ``IngestReport``/mapping. Optional HTTP Basic auth matches the trace router.
    """
    require_extra("web.create_knowledge_router", "fastapi", "web")
    from fastapi import APIRouter, Depends, HTTPException, Query, Request
    from fastapi.responses import HTMLResponse
    from fastapi.security import HTTPBasic, HTTPBasicCredentials
    from starlette.concurrency import run_in_threadpool

    globals().setdefault("Request", Request)
    globals().setdefault("HTMLResponse", HTMLResponse)

    if (username is None) != (password is None):
        raise ValueError("username and password must be provided together")
    if max_top_k < 1:
        raise ValueError("max_top_k must be >= 1")
    if max_context_chars < 1:
        raise ValueError("max_context_chars must be >= 1")
    connector_map = dict(connectors or {})
    sync_map = dict(sync or {})
    overlap = set(connector_map) & set(sync_map)
    if overlap:
        raise ValueError(
            f"source configured in both connectors and sync: {sorted(overlap)!r}"
        )
    syncable_sources = sorted(set(connector_map) | set(sync_map))

    templates = {
        "knowledge.html": (_TEMPLATE_DIR / "knowledge.html").read_text(encoding="utf-8")
    }
    styles = (_TEMPLATE_DIR / "traces.css").read_text(encoding="utf-8")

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

    def _status_payload() -> dict[str, Any]:
        sources: list[dict[str, Any]] = []
        for item in knowledge.sources():
            source = dict(item)
            source["syncable"] = source.get("source_id") in syncable_sources
            sources.append(source)
        get_metadata = getattr(knowledge.index, "metadata", None)
        metadata: dict[str, str] = (
            {str(k): str(v) for k, v in dict(get_metadata()).items()}
            if callable(get_metadata)
            else {}
        )
        backend = str(
            getattr(knowledge.index, "backend", type(knowledge.index).__name__)
        )
        return {
            "sources": sources,
            "total_sources": len(sources),
            "documents": sum(int(item.get("documents") or 0) for item in sources),
            "chunks": knowledge.count(),
            "syncable": syncable_sources,
            "index": {
                "backend": backend,
                "class": type(knowledge.index).__name__,
                "metadata": metadata,
            },
            "embedder": metadata.get("embedder"),
            "chunker": metadata.get("chunker"),
        }

    async def _run_sync(source: str) -> dict[str, Any]:
        if source in connector_map:
            report = await knowledge.aingest_connector(
                connector_map[source], source_id=source
            )
            return report.to_dict()
        handler = sync_map.get(source)
        if handler is None:
            raise HTTPException(
                status_code=404,
                detail={"error": "source is not syncable", "source_id": source},
            )
        started_at = datetime.now(UTC).isoformat()
        started_perf = time.perf_counter()
        try:
            if inspect.iscoroutinefunction(handler):
                result = await handler()
            else:
                result = await run_in_threadpool(handler)
                if inspect.isawaitable(result):
                    result = await result
        except ImportError:
            raise
        except Exception as exc:
            knowledge.record_sync_job(
                source,
                "sync_handler",
                None,
                started_at,
                started_perf,
                error=exc,
            )
            raise
        handler_report: IngestReport | None = None
        if isinstance(result, IngestReport):
            handler_report = result
            payload = result.to_dict()
        elif isinstance(result, Mapping):
            mapping: dict[str, Any] = {str(key): value for key, value in result.items()}
            handler_report = IngestReport(
                source_id=source,
                documents=int(mapping.get("documents") or 0),
                chunks=int(mapping.get("chunks") or 0),
                changed=int(mapping.get("changed") or 0),
                skipped=int(mapping.get("skipped") or 0),
                deleted=int(mapping.get("deleted") or 0),
                deleted_documents=int(mapping.get("deleted_documents") or 0),
                duration_ms=float(mapping.get("duration_ms") or 0.0),
            )
            payload = mapping
        else:
            payload = {"result": result}
        knowledge.record_sync_job(
            source, "sync_handler", handler_report, started_at, started_perf
        )
        return payload

    @router.get("/api/knowledge/status")
    async def knowledge_status() -> dict[str, Any]:
        payload: dict[str, Any] = await _call(_status_payload)
        return payload

    @router.get("/api/knowledge/jobs")
    async def knowledge_jobs(
        source_id: str | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        jobs = await _call(knowledge.sync_jobs, source_id, limit=limit)
        items = [job.to_dict() for job in jobs]
        return {"items": items, "total": len(items)}

    @router.get("/api/knowledge/search")
    async def knowledge_search(
        q: str = Query(default="", max_length=2000),
        top_k: int = Query(default=5, ge=1, le=max_top_k),
        source_id: str | None = None,
        hybrid: bool = True,
    ) -> dict[str, Any]:
        query_text = q.strip()
        if not query_text:
            raise HTTPException(
                status_code=400, detail={"error": "q must not be empty"}
            )
        try:
            hits = await _call(
                knowledge.search,
                query_text,
                top_k=top_k,
                hybrid=hybrid,
                source_id=source_id,
            )
        except ConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "query": query_text,
            "top_k": top_k,
            "hybrid": hybrid,
            "source_id": source_id,
            "count": len(hits),
            "hits": [
                {
                    "text": hit.text,
                    "source_uri": hit.source_uri,
                    "title": hit.title,
                    "heading": hit.heading,
                    "score": round(float(hit.score), 6),
                    "score_kind": hit.score_kind,
                    "chunk_id": hit.chunk_id,
                    "metadata": hit.metadata,
                }
                for hit in hits
            ],
            "context": format_context(hits, max_chars=max_context_chars),
        }

    @router.post("/api/knowledge/sync")
    async def knowledge_sync(body: KnowledgeSyncBody) -> dict[str, Any]:
        if body.source_id is not None:
            source = body.source_id.strip()
            if not source:
                raise HTTPException(
                    status_code=400, detail={"error": "source_id must not be empty"}
                )
            if source not in connector_map and source not in sync_map:
                raise HTTPException(
                    status_code=404,
                    detail={"error": "source is not syncable", "source_id": source},
                )
            try:
                report = await _run_sync(source)
            except ConfigError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except SourceError as exc:
                raise HTTPException(
                    status_code=502, detail={"error": str(exc), "source_id": source}
                ) from exc
            return {"source_id": source, "report": report}
        if not syncable_sources:
            raise HTTPException(
                status_code=400,
                detail={"error": "no connectors or sync handlers are configured"},
            )
        results: dict[str, Any] = {}
        for source in syncable_sources:
            try:
                results[source] = await _run_sync(source)
            except ConfigError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except SourceError as exc:
                raise HTTPException(
                    status_code=502, detail={"error": str(exc), "source_id": source}
                ) from exc
        return {"results": results}

    @router.delete("/api/knowledge/sources/{source_id:path}")
    async def knowledge_delete_source(source_id: str) -> dict[str, Any]:
        source = source_id.strip()
        if not source:
            raise HTTPException(
                status_code=400, detail={"error": "source_id must not be empty"}
            )
        deleted = await _call(knowledge.delete_source, source)
        if deleted == 0:
            raise HTTPException(
                status_code=404,
                detail={"error": "source not found", "source_id": source},
            )
        return {"deleted": deleted, "source_id": source}

    @router.get("/knowledge", response_class=HTMLResponse)
    async def knowledge_page(request: Request) -> HTMLResponse:
        base = _mount_base(request, "/knowledge")
        return HTMLResponse(_render_template(templates["knowledge.html"], styles, base))

    return router


__all__ = ["KnowledgeSyncBody", "create_knowledge_router"]
