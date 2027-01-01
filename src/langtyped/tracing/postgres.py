"""PostgreSQL trace store backend (optional ``postgres`` extra)."""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from .artifacts import build_artifact_flow
from .columns import TraceColumn, extract_columns
from .serialize import dumps_payload
from .store import (
    TraceStore,
    _decode_cursor,
    _encode_cursor,
    _parse_json,
    _search_terms,
    now_iso,
)

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_SESSION_EXPR = (
    "COALESCE(NULLIF(t.metadata_json->>'session_id', ''), NULLIF(t.thread_id, ''))"
)
_DELETE_SESSION_EXPR = (
    "COALESCE(NULLIF(metadata_json->>'session_id', ''), NULLIF(thread_id, ''))"
)
_TOKEN_SUM_PG = """
COALESCE(SUM(
    CASE
        WHEN jsonb_typeof(sp.metadata_json->'token_usage'->'total_tokens') = 'number'
            THEN (sp.metadata_json->'token_usage'->>'total_tokens')::double precision
        ELSE
            COALESCE(
                CASE
                    WHEN jsonb_typeof(sp.metadata_json->'token_usage'->'prompt_tokens') = 'number'
                        THEN (sp.metadata_json->'token_usage'->>'prompt_tokens')::double precision
                END, 0
            )
            + COALESCE(
                CASE
                    WHEN jsonb_typeof(sp.metadata_json->'token_usage'->'completion_tokens') = 'number'
                        THEN (sp.metadata_json->'token_usage'->>'completion_tokens')::double precision
                END, 0
            )
    END
), 0)
"""


def _validate_identifier(value: str, *, label: str, allow_empty: bool = False) -> str:
    if not value and allow_empty:
        return value
    if not _IDENTIFIER.match(value):
        raise ValueError(f"{label} must match [A-Za-z_][A-Za-z0-9_]* (got {value!r})")
    return value


def _jsonb(value: Any, *, max_chars: int = 4000) -> Any:
    from psycopg.types.json import Jsonb

    text = dumps_payload(value, max_chars=max_chars)
    return Jsonb(json.loads(text))


class PostgresTraceStore:
    """PostgreSQL backend with the same contract as SQLite :class:`TraceStore`.

    Requires the optional ``postgres`` extra (``psycopg``). Uses JSONB payloads,
    indexed session/status/tag lookups and the same return shapes as
    ``TraceStore`` so the FastAPI dashboard/router work unchanged. Pass
    ``schema="langtyped", table_prefix=""`` for a dedicated schema or keep
    the default ``table_prefix="langtyped_"`` in the public schema.
    """

    def __init__(
        self,
        dsn: str,
        *,
        schema: str | None = None,
        table_prefix: str = "langtyped_",
        setup: bool = True,
        max_runs: int | None = None,
        column_scan_limit: int | None = None,
        max_session_runs: int | None = None,
    ) -> None:
        if not dsn.strip():
            raise ValueError("PostgresTraceStore requires a non-empty DSN")
        if max_runs is not None and max_runs < 1:
            raise ValueError("max_runs must be >= 1 or None")
        if max_session_runs is not None and max_session_runs < 1:
            raise ValueError("max_session_runs must be >= 1 or None")
        if column_scan_limit is not None and column_scan_limit < 1:
            raise ValueError("column_scan_limit must be >= 1 or None")
        self.dsn = dsn
        self.max_runs = max_runs
        self.column_scan_limit = column_scan_limit
        self.max_session_runs = max_session_runs
        self.schema = _validate_identifier(schema, label="schema") if schema else None
        self.table_prefix = _validate_identifier(
            table_prefix, label="table_prefix", allow_empty=True
        )
        self._lock = threading.RLock()
        self._closed = False
        self._traces = self._table("traces")
        self._spans = self._table("spans")
        self._tags = self._table("trace_tags")
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "PostgresTraceStore requires optional dependency 'psycopg'; "
                "install with: pip install 'langtyped[postgres]'"
            ) from exc
        self._conn: Any = psycopg.connect(dsn, autocommit=True, row_factory=dict_row)
        if setup:
            self.setup()

    def _table(self, name: str) -> str:
        table = f"{self.table_prefix}{name}"
        if self.schema:
            return f'"{self.schema}"."{table}"'
        return f'"{table}"'

    def setup(self) -> None:
        """Create schema/tables/indexes if they do not exist."""
        with self._lock, self._conn.cursor() as cur:
            if self.schema:
                cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')
            cur.execute(
                f"""
                    CREATE TABLE IF NOT EXISTS {self._traces} (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        finished_at TEXT,
                        duration_ms DOUBLE PRECISION,
                        thread_id TEXT,
                        run_id TEXT,
                        input_json JSONB,
                        output_json JSONB,
                        error TEXT,
                        metadata_json JSONB
                    )
                    """
            )
            cur.execute(
                f"""
                    CREATE TABLE IF NOT EXISTS {self._spans} (
                        id TEXT PRIMARY KEY,
                        trace_id TEXT NOT NULL REFERENCES {self._traces}(id)
                            ON DELETE CASCADE,
                        parent_id TEXT,
                        name TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        status TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        finished_at TEXT,
                        duration_ms DOUBLE PRECISION,
                        input_json JSONB,
                        output_json JSONB,
                        error TEXT,
                        metadata_json JSONB
                    )
                    """
            )
            cur.execute(
                f"""
                    CREATE TABLE IF NOT EXISTS {self._tags} (
                        trace_id TEXT NOT NULL REFERENCES {self._traces}(id)
                            ON DELETE CASCADE,
                        tag TEXT NOT NULL,
                        note TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (trace_id, tag)
                    )
                    """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f'"{self.table_prefix}idx_spans_trace" '
                f"ON {self._spans}(trace_id, started_at)"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f'"{self.table_prefix}idx_traces_started" '
                f"ON {self._traces}(started_at DESC)"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f'"{self.table_prefix}idx_trace_tags_tag" '
                f"ON {self._tags}(tag)"
            )
            cur.execute(
                f"""
                    CREATE TABLE IF NOT EXISTS {self._table("saved_views")} (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        params_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f'"{self.table_prefix}idx_saved_views_updated" '
                f"ON {self._table('saved_views')}(updated_at DESC)"
            )
            search_expr = (
                "to_tsvector('simple', "
                "coalesce({alias}name,'') || ' ' || "
                "coalesce({alias}error,'') || ' ' || "
                "coalesce({alias}input_json::text,'') || ' ' || "
                "coalesce({alias}output_json::text,'') || ' ' || "
                "coalesce({alias}metadata_json::text,''))"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f'"{self.table_prefix}idx_traces_search" '
                f"ON {self._traces} USING GIN "
                f"({search_expr.format(alias='')})"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f'"{self.table_prefix}idx_spans_search" '
                f"ON {self._spans} USING GIN "
                f"({search_expr.format(alias='')})"
            )

    # ------------------------------------------------------------------ writes
    def create_trace(
        self,
        name: str,
        input: Any = None,
        *,
        thread_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        max_payload_chars: int = 4000,
        trace_id: str | None = None,
    ) -> str:
        import uuid

        trace_id = trace_id or uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                f"INSERT INTO {self._traces} "
                "(id, name, status, started_at, thread_id, run_id, "
                "input_json, metadata_json) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    trace_id,
                    name,
                    "running",
                    now_iso(),
                    thread_id,
                    run_id,
                    _jsonb(input, max_chars=max_payload_chars),
                    _jsonb(metadata or {}, max_chars=max_payload_chars),
                ),
            )
        if self.max_runs is not None:
            self.prune(keep_last=self.max_runs)
        return trace_id

    def finish_trace(
        self,
        trace_id: str,
        *,
        status: str = "success",
        output: Any = None,
        error: str | None = None,
        duration_ms: float | None = None,
        metadata: dict[str, Any] | None = None,
        max_payload_chars: int = 4000,
    ) -> None:
        finished_at = now_iso()
        with self._lock:
            row = self._conn.execute(
                f"SELECT metadata_json FROM {self._traces} WHERE id = %s",
                (trace_id,),
            ).fetchone()
            if row is None:
                return
            existing = _parse_json(row["metadata_json"]) or {}
            if isinstance(existing, dict) and metadata:
                existing = {**existing, **metadata}
            self._conn.execute(
                f"UPDATE {self._traces} SET status=%s, finished_at=%s, "
                "duration_ms=%s, output_json=%s, error=%s, metadata_json=%s "
                "WHERE id=%s",
                (
                    status,
                    finished_at,
                    duration_ms,
                    _jsonb(output, max_chars=max_payload_chars),
                    error,
                    _jsonb(existing, max_chars=max_payload_chars),
                    trace_id,
                ),
            )

    def add_span(
        self,
        trace_id: str,
        name: str,
        *,
        kind: str = "node",
        status: str = "success",
        started_at: str | None = None,
        finished_at: str | None = None,
        duration_ms: float | None = None,
        input: Any = None,
        output: Any = None,
        error: str | None = None,
        parent_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        max_payload_chars: int = 4000,
        span_id: str | None = None,
    ) -> str:
        import uuid

        span_id = span_id or uuid.uuid4().hex
        finished = finished_at or now_iso()
        with self._lock:
            self._conn.execute(
                f"INSERT INTO {self._spans} "
                "(id, trace_id, parent_id, name, kind, status, started_at, "
                "finished_at, duration_ms, input_json, output_json, error, "
                "metadata_json) VALUES "
                "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    span_id,
                    trace_id,
                    parent_id,
                    name,
                    kind,
                    status,
                    started_at or finished,
                    finished,
                    duration_ms,
                    _jsonb(input, max_chars=max_payload_chars),
                    _jsonb(output, max_chars=max_payload_chars),
                    error,
                    _jsonb(metadata or {}, max_chars=max_payload_chars),
                ),
            )
        return span_id

    def delete_trace(self, trace_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM {self._traces} WHERE id = %s", (trace_id,)
            )
            return bool(cursor.rowcount and cursor.rowcount > 0)

    def prune(
        self,
        *,
        max_age_days: float | None = None,
        keep_last: int | None = None,
    ) -> int:
        if max_age_days is None and keep_last is None:
            raise ValueError("prune() requires max_age_days or keep_last")
        if max_age_days is not None and (
            not math.isfinite(max_age_days) or max_age_days < 0
        ):
            raise ValueError("max_age_days must be finite and >= 0")
        if keep_last is not None and keep_last < 0:
            raise ValueError("keep_last must be >= 0")
        cutoff: str | None = None
        if max_age_days is not None:
            cutoff = (datetime.now(UTC) - timedelta(days=max_age_days)).isoformat()
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, started_at FROM {self._traces} "
                "ORDER BY started_at DESC, id DESC"
            ).fetchall()
            keep: set[str] = set()
            for index, row in enumerate(rows):
                if keep_last is not None and index >= keep_last:
                    continue
                if cutoff is not None and str(row["started_at"]) < cutoff:
                    continue
                keep.add(str(row["id"]))
            delete_ids = [str(row["id"]) for row in rows if row["id"] not in keep]
            if not delete_ids:
                return 0
            self._conn.execute(
                f"DELETE FROM {self._traces} WHERE id = ANY(%s)", (delete_ids,)
            )
            return len(delete_ids)

    # ------------------------------------------------------------------- reads
    def list_traces(
        self,
        limit: int = 50,
        *,
        offset: int = 0,
        cursor: str | None = None,
        status: str | None = None,
        name: str | None = None,
        query: str | None = None,
        kind: str | None = None,
        thread_id: str | None = None,
        session_id: str | None = None,
        tag: str | None = None,
        scope: str | None = None,
        sort: str = "started_at",
        order: str = "desc",
        columns: Sequence[TraceColumn] | None = None,
    ) -> list[dict[str, Any]]:
        result = self.query_traces(
            limit=limit,
            offset=offset,
            cursor=cursor,
            status=status,
            name=name,
            query=query,
            kind=kind,
            thread_id=thread_id,
            session_id=session_id,
            tag=tag,
            scope=scope,
            sort=sort,
            order=order,
            columns=columns,
        )
        return cast("list[dict[str, Any]]", result["items"])

    def _trace_filter(
        self,
        *,
        status: str | None = None,
        name: str | None = None,
        query: str | None = None,
        kind: str | None = None,
        thread_id: str | None = None,
        session_id: str | None = None,
        tag: str | None = None,
        scope: str | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("t.status = %s")
            params.append(status)
        if name:
            clauses.append("t.name ILIKE %s")
            params.append(f"%{name}%")
        if query:
            terms = _search_terms(query)
            if terms:
                tsquery = " & ".join(f"{term}:*" for term in terms)
                trace_doc = (
                    "to_tsvector('simple', "
                    "coalesce(t.name,'') || ' ' || coalesce(t.error,'') || ' ' || "
                    "coalesce(t.input_json::text,'') || ' ' || "
                    "coalesce(t.output_json::text,'') || ' ' || "
                    "coalesce(t.metadata_json::text,''))"
                )
                span_doc = (
                    "to_tsvector('simple', "
                    "coalesce(sq.name,'') || ' ' || coalesce(sq.error,'') || ' ' || "
                    "coalesce(sq.input_json::text,'') || ' ' || "
                    "coalesce(sq.output_json::text,'') || ' ' || "
                    "coalesce(sq.metadata_json::text,''))"
                )
                clauses.append(
                    f"({trace_doc} @@ to_tsquery('simple', %s) OR EXISTS ("
                    f"SELECT 1 FROM {self._spans} sq WHERE sq.trace_id = t.id "
                    f"AND {span_doc} @@ to_tsquery('simple', %s)))"
                )
                params.extend([tsquery, tsquery])
            else:
                like = f"%{query}%"
                clauses.append(
                    "(t.name ILIKE %s OR t.input_json::text ILIKE %s "
                    "OR t.output_json::text ILIKE %s OR t.error ILIKE %s OR EXISTS ("
                    f"SELECT 1 FROM {self._spans} sq WHERE sq.trace_id = t.id "
                    "AND (sq.name ILIKE %s OR sq.error ILIKE %s)))"
                )
                params.extend([like, like, like, like, like, like])
        if kind:
            clauses.append(
                f"EXISTS (SELECT 1 FROM {self._spans} s WHERE s.trace_id = t.id AND s.kind = %s)"
            )
            params.append(kind)
        if thread_id:
            clauses.append("t.thread_id = %s")
            params.append(thread_id)
        if session_id:
            clauses.append(f"({_SESSION_EXPR} = %s OR t.thread_id = %s)")
            params.extend([session_id, session_id])
        if tag:
            clauses.append(
                f"EXISTS (SELECT 1 FROM {self._tags} tt "
                "WHERE tt.trace_id = t.id AND tt.tag = %s)"
            )
            params.append(tag)
        if scope:
            clauses.append("t.metadata_json->>'scope' = %s")
            params.append(scope)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def _tags_for_traces(self, trace_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        if not trace_ids:
            return {}
        rows = self._conn.execute(
            f"SELECT trace_id, tag, note, created_at, updated_at FROM {self._tags} "
            "WHERE trace_id = ANY(%s) ORDER BY created_at ASC, tag ASC",
            (trace_ids,),
        ).fetchall()
        result: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            result.setdefault(str(row["trace_id"]), []).append(
                {
                    "tag": str(row["tag"]),
                    "note": str(row["note"]),
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )
        return result

    def _query_stats(self, where: str, params: list[Any], total: int) -> dict[str, Any]:
        row = self._conn.execute(
            f"""
            SELECT COUNT(*) AS traces,
                   COALESCE(SUM(CASE WHEN t.status='success' THEN 1 ELSE 0 END), 0) AS success,
                   COALESCE(SUM(CASE WHEN t.status='error' THEN 1 ELSE 0 END), 0) AS errors,
                   COALESCE(SUM(CASE WHEN t.status='running' THEN 1 ELSE 0 END), 0) AS running,
                   COALESCE(SUM(CASE WHEN t.status='interrupted' THEN 1 ELSE 0 END), 0) AS interrupted,
                   COALESCE(SUM(CASE WHEN t.status='cancelled' THEN 1 ELSE 0 END), 0) AS cancelled,
                   COALESCE(SUM(CASE WHEN t.status='timeout' THEN 1 ELSE 0 END), 0) AS timeout,
                   COALESCE(SUM(t.duration_ms), 0) AS duration_ms,
                   COALESCE(AVG(t.duration_ms), 0) AS avg_duration_ms
            FROM {self._traces} t {where}
            """,
            params,
        ).fetchone()
        span_row = self._conn.execute(
            f"""
            SELECT COUNT(*) AS spans,
                   COALESCE(SUM(CASE WHEN sp.status='error' THEN 1 ELSE 0 END), 0) AS error_spans,
                   COALESCE(SUM(CASE WHEN sp.kind='llm' THEN 1 ELSE 0 END), 0) AS llm_spans,
                   COALESCE(SUM(CASE WHEN sp.kind='tool' THEN 1 ELSE 0 END), 0) AS tool_spans,
                   {_TOKEN_SUM_PG} AS tokens,
                   COALESCE(SUM(
                       CASE
                           WHEN jsonb_typeof(sp.metadata_json->'cost_usd') = 'number'
                               THEN (sp.metadata_json->>'cost_usd')::double precision
                           ELSE 0
                       END
                   ), 0) AS cost_usd
            FROM {self._spans} sp JOIN {self._traces} t ON t.id = sp.trace_id {where}
            """,
            params,
        ).fetchone()
        assert row is not None and span_row is not None
        return {
            "traces": int(total),
            "success": int(row["success"]),
            "errors": int(row["errors"]),
            "running": int(row["running"]),
            "interrupted": int(row["interrupted"]),
            "cancelled": int(row["cancelled"]),
            "timeout": int(row["timeout"]),
            "duration_ms": round(float(row["duration_ms"] or 0.0), 1),
            "avg_duration_ms": round(float(row["avg_duration_ms"] or 0.0), 1),
            "spans": int(span_row["spans"] or 0),
            "error_spans": int(span_row["error_spans"] or 0),
            "llm_spans": int(span_row["llm_spans"] or 0),
            "tool_spans": int(span_row["tool_spans"] or 0),
            "tokens": int(span_row["tokens"] or 0),
            "cost_usd": round(float(span_row["cost_usd"] or 0.0), 6),
        }

    def query_traces(
        self,
        limit: int = 50,
        *,
        offset: int = 0,
        cursor: str | None = None,
        status: str | None = None,
        name: str | None = None,
        query: str | None = None,
        kind: str | None = None,
        thread_id: str | None = None,
        session_id: str | None = None,
        tag: str | None = None,
        scope: str | None = None,
        sort: str = "started_at",
        order: str = "desc",
        columns: Sequence[TraceColumn] | None = None,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        direction = order.lower()
        if direction not in {"asc", "desc"}:
            raise ValueError("order must be 'asc' or 'desc'")
        sort_columns = {
            "started_at": "t.started_at",
            "finished_at": "COALESCE(t.finished_at, t.started_at)",
            "duration_ms": "COALESCE(t.duration_ms, 0)",
            "name": "t.name",
            "status": "t.status",
            "span_count": (
                f"(SELECT COUNT(*) FROM {self._spans} s WHERE s.trace_id = t.id)"
            ),
        }
        sort_expr = sort_columns.get(sort)
        if sort_expr is None:
            raise ValueError(f"unsupported sort: {sort!r}")
        cursor_value: Any = None
        cursor_id: str | None = None
        if cursor is not None:
            decoded = _decode_cursor(cursor)
            if decoded.get("s") != sort or decoded.get("o") != direction:
                raise ValueError("cursor does not match sort/order")
            if "id" not in decoded or "v" not in decoded:
                raise ValueError("invalid cursor")
            cursor_value = decoded["v"]
            raw_id = decoded["id"]
            if not isinstance(raw_id, str):
                raise ValueError("invalid cursor")
            cursor_id = raw_id
        where, params = self._trace_filter(
            status=status,
            name=name,
            query=query,
            kind=kind,
            thread_id=thread_id,
            session_id=session_id,
            tag=tag,
            scope=scope,
        )
        row_where = where
        row_params = list(params)
        if cursor is not None:
            op = "<" if direction == "desc" else ">"
            key_clause = f"({sort_expr} {op} %s OR ({sort_expr} = %s AND t.id {op} %s))"
            row_where = f"{where} AND {key_clause}" if where else f"WHERE {key_clause}"
            row_params.extend([cursor_value, cursor_value, cursor_id])
        with self._lock:
            total_row = self._conn.execute(
                f"SELECT COUNT(*) AS n FROM {self._traces} t {where}", params
            ).fetchone()
            total = int(total_row["n"]) if total_row is not None else 0
            rows = self._conn.execute(
                f"""
                SELECT t.id, t.name, t.status, t.started_at, t.finished_at,
                       t.duration_ms, t.thread_id, t.run_id, t.error,
                       {_SESSION_EXPR} AS session_id,
                       t.metadata_json->>'scope' AS scope,
                       (SELECT COUNT(*) FROM {self._spans} s WHERE s.trace_id = t.id) AS span_count,
                       (SELECT COUNT(*) FROM {self._spans} s WHERE s.trace_id = t.id AND s.kind = 'llm') AS llm_spans,
                       (SELECT COUNT(*) FROM {self._spans} s WHERE s.trace_id = t.id AND s.kind = 'tool') AS tool_spans,
                       (SELECT {_TOKEN_SUM_PG} FROM {self._spans} sp WHERE sp.trace_id = t.id) AS tokens,
                       {sort_expr} AS __sort_value,
                       t.id AS __sort_id
                FROM {self._traces} t {row_where}
                ORDER BY {sort_expr} {direction.upper()}, t.id {direction.upper()}
                LIMIT %s OFFSET %s
                """,
                [
                    *row_params,
                    int(limit) + 1,
                    0 if cursor is not None else int(offset),
                ],
            ).fetchall()
            raw_items = [dict(row) for row in rows]
            has_more = len(raw_items) > int(limit)
            raw_items = raw_items[: int(limit)]
            next_cursor: str | None = None
            if has_more and raw_items:
                last = raw_items[-1]
                next_cursor = _encode_cursor(
                    {
                        "s": sort,
                        "o": direction,
                        "v": last.get("__sort_value"),
                        "id": str(last.get("__sort_id")),
                    }
                )
            items: list[dict[str, Any]] = []
            for raw_item in raw_items:
                item = dict(raw_item)
                item.pop("__sort_value", None)
                item.pop("__sort_id", None)
                items.append(item)
            tags_by_trace = self._tags_for_traces([str(item["id"]) for item in items])
            for item in items:
                item["tags"] = tags_by_trace.get(str(item["id"]), [])
                item["tokens"] = int(item.get("tokens") or 0)
                item["llm_spans"] = int(item.get("llm_spans") or 0)
                item["tool_spans"] = int(item.get("tool_spans") or 0)
            if columns:
                self._compute_fields_for_items_locked(items, columns)
            stats = self._query_stats(where, params, total)
        return {
            "items": items,
            "total": total,
            "limit": int(limit),
            "offset": int(offset),
            "next_cursor": next_cursor,
            "stats": stats,
        }

    def sessions(
        self,
        *,
        query: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        inner = (
            f"SELECT {_SESSION_EXPR} AS session_id, t.status, t.started_at, "
            "t.duration_ms, "
            f"(SELECT {_TOKEN_SUM_PG} FROM {self._spans} sp WHERE sp.trace_id = t.id) AS tokens "
            f"FROM {self._traces} t"
        )
        clauses = ["session_id IS NOT NULL", "session_id <> ''"]
        params: list[Any] = []
        if query:
            clauses.append("session_id ILIKE %s")
            params.append(f"%{query}%")
        where = " WHERE " + " AND ".join(clauses)
        with self._lock:
            total_row = self._conn.execute(
                f"SELECT COUNT(DISTINCT session_id) AS n FROM ({inner}){where}",
                params,
            ).fetchone()
            total = int(total_row["n"]) if total_row is not None else 0
            rows = self._conn.execute(
                f"""
                SELECT session_id, COUNT(*) AS trace_count,
                       COALESCE(SUM(CASE WHEN status='error' THEN 1 ELSE 0 END), 0) AS error_count,
                       MIN(started_at) AS started_at,
                       MAX(started_at) AS last_started_at,
                       COALESCE(SUM(duration_ms), 0) AS duration_ms,
                       COALESCE(SUM(tokens), 0) AS tokens
                FROM ({inner}){where}
                GROUP BY session_id
                ORDER BY last_started_at DESC, session_id ASC
                LIMIT %s OFFSET %s
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()
            items = [
                {
                    "session_id": str(row["session_id"]),
                    "trace_count": int(row["trace_count"]),
                    "error_count": int(row["error_count"]),
                    "started_at": row["started_at"],
                    "last_started_at": row["last_started_at"],
                    "duration_ms": round(float(row["duration_ms"] or 0.0), 1),
                    "tokens": int(row["tokens"] or 0),
                }
                for row in rows
            ]
        return {
            "items": items,
            "total": total,
            "limit": int(limit),
            "offset": int(offset),
        }

    def delete_session(self, session_id: str) -> int:
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM {self._traces} WHERE "
                f"{_DELETE_SESSION_EXPR} = %s OR thread_id = %s",
                (session_id, session_id),
            )
            return int(cursor.rowcount or 0)

    @staticmethod
    def _clean_tag(tag: str) -> str:
        return TraceStore._clean_tag(tag)

    def tag_trace(self, trace_id: str, tag: str, note: str = "") -> bool:
        clean = self._clean_tag(tag)
        created = now_iso()
        with self._lock:
            exists = self._conn.execute(
                f"SELECT 1 FROM {self._traces} WHERE id = %s", (trace_id,)
            ).fetchone()
            if exists is None:
                return False
            self._conn.execute(
                f"INSERT INTO {self._tags} "
                "(trace_id, tag, note, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (trace_id, tag) DO UPDATE SET "
                "note=excluded.note, updated_at=excluded.updated_at",
                (trace_id, clean, note, created, created),
            )
            return True

    def tag_traces(self, trace_ids: Sequence[str], tag: str, note: str = "") -> int:
        clean = self._clean_tag(tag)
        ids = list(dict.fromkeys(str(trace_id) for trace_id in trace_ids))
        if not ids:
            return 0
        created = now_iso()
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id FROM {self._traces} WHERE id = ANY(%s)", (ids,)
            ).fetchall()
            existing = [str(row["id"]) for row in rows]
            for trace_id in existing:
                self._conn.execute(
                    f"INSERT INTO {self._tags} "
                    "(trace_id, tag, note, created_at, updated_at) "
                    "VALUES (%s, %s, %s, %s, %s) "
                    "ON CONFLICT (trace_id, tag) DO UPDATE SET "
                    "note=excluded.note, updated_at=excluded.updated_at",
                    (trace_id, clean, note, created, created),
                )
            return len(existing)

    def untag_traces(self, trace_ids: Sequence[str], tag: str) -> int:
        clean = self._clean_tag(tag)
        ids = list(dict.fromkeys(str(trace_id) for trace_id in trace_ids))
        if not ids:
            return 0
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM {self._tags} WHERE tag = %s AND trace_id = ANY(%s)",
                (clean, ids),
            )
            return int(cursor.rowcount or 0)

    def remove_tag(self, trace_id: str, tag: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM {self._tags} WHERE trace_id = %s AND tag = %s",
                (trace_id, tag),
            )
            return bool(cursor.rowcount and cursor.rowcount > 0)

    def list_tags(self, trace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return self._tags_for_traces([trace_id]).get(trace_id, [])

    def list_tag_vocabulary(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT tag, COUNT(*) AS count FROM {self._tags} "
                "GROUP BY tag ORDER BY count DESC, tag ASC"
            ).fetchall()
        return [{"tag": str(row["tag"]), "count": int(row["count"])} for row in rows]

    def facets(self) -> dict[str, Any]:
        with self._lock:
            status_rows = self._conn.execute(
                f"SELECT status, COUNT(*) AS count FROM {self._traces} "
                "GROUP BY status ORDER BY count DESC, status ASC"
            ).fetchall()
            kind_rows = self._conn.execute(
                f"SELECT kind, COUNT(*) AS count FROM {self._spans} "
                "GROUP BY kind ORDER BY count DESC, kind ASC"
            ).fetchall()
            tags = self._conn.execute(
                f"SELECT tag, COUNT(*) AS count FROM {self._tags} "
                "GROUP BY tag ORDER BY count DESC, tag ASC"
            ).fetchall()
            total_row = self._conn.execute(
                f"SELECT COUNT(*) AS count FROM {self._traces}"
            ).fetchone()
        return {
            "total": int(total_row["count"]) if total_row is not None else 0,
            "statuses": [
                {"value": str(row["status"]), "count": int(row["count"])}
                for row in status_rows
            ],
            "kinds": [
                {"value": str(row["kind"]), "count": int(row["count"])}
                for row in kind_rows
            ],
            "tags": [
                {"tag": str(row["tag"]), "count": int(row["count"])} for row in tags
            ],
        }

    def save_saved_view(
        self,
        name: str,
        params: Mapping[str, Any] | None = None,
        *,
        view_id: str | None = None,
    ) -> dict[str, Any]:
        import uuid

        clean = name.strip()
        if not clean:
            raise ValueError("saved view name must not be empty")
        if len(clean) > 100:
            raise ValueError("saved view name must be at most 100 characters")
        view_params = dict(params or {})
        now = now_iso()
        vid = (view_id or "").strip() or uuid.uuid4().hex
        table = self._table("saved_views")
        with self._lock:
            existing = self._conn.execute(
                f"SELECT created_at FROM {table} WHERE id = %s", (vid,)
            ).fetchone()
            created = str(existing["created_at"]) if existing is not None else now
            self._conn.execute(
                f"INSERT INTO {table} "
                "(id, name, params_json, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (id) DO UPDATE SET name=excluded.name, "
                "params_json=excluded.params_json, updated_at=excluded.updated_at",
                (vid, clean, _jsonb(view_params, max_chars=20000), created, now),
            )
        return {
            "id": vid,
            "name": clean,
            "params": view_params,
            "created_at": created,
            "updated_at": now,
        }

    def list_saved_views(self) -> list[dict[str, Any]]:
        table = self._table("saved_views")
        with self._lock:
            rows = self._conn.execute(
                f"SELECT id, name, params_json, created_at, updated_at "
                f"FROM {table} ORDER BY updated_at DESC, name ASC"
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            params = _parse_json(row["params_json"])
            result.append(
                {
                    "id": str(row["id"]),
                    "name": str(row["name"]),
                    "params": params if isinstance(params, dict) else {},
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )
        return result

    def delete_saved_view(self, view_id: str) -> bool:
        table = self._table("saved_views")
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM {table} WHERE id = %s", (view_id,)
            )
            return bool(cursor.rowcount and cursor.rowcount > 0)

    def _load_trace_payloads(
        self, trace_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(str(trace_id) for trace_id in trace_ids))
        if not ids:
            return {}
        rows = self._conn.execute(
            f"SELECT id, input_json, output_json, metadata_json, thread_id, started_at "
            f"FROM {self._traces} WHERE id = ANY(%s)",
            (ids,),
        ).fetchall()
        payloads: dict[str, dict[str, Any]] = {}
        for row in rows:
            tid = str(row["id"])
            metadata = _parse_json(row["metadata_json"])
            payloads[tid] = {
                "id": tid,
                "input": _parse_json(row["input_json"]),
                "output": _parse_json(row["output_json"]),
                "metadata": metadata if isinstance(metadata, dict) else {},
                "thread_id": row["thread_id"],
                "started_at": row["started_at"],
            }
        return payloads

    def _load_span_payloads(
        self, trace_ids: Sequence[str]
    ) -> dict[str, list[dict[str, Any]]]:
        ids = list(dict.fromkeys(str(trace_id) for trace_id in trace_ids))
        if not ids:
            return {}
        rows = self._conn.execute(
            f"SELECT trace_id, name, kind, status, started_at, input_json, "
            f"output_json, metadata_json FROM {self._spans} "
            "WHERE trace_id = ANY(%s) ORDER BY started_at ASC, id ASC",
            (ids,),
        ).fetchall()
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(str(row["trace_id"]), []).append(
                {
                    "name": row["name"],
                    "kind": row["kind"],
                    "status": row["status"],
                    "started_at": row["started_at"],
                    "input": _parse_json(row["input_json"]),
                    "output": _parse_json(row["output_json"]),
                    "metadata": _parse_json(row["metadata_json"]) or {},
                }
            )
        return grouped

    def _session_trace_ids_locked(self, session_id: str) -> list[str]:
        rows = self._conn.execute(
            f"SELECT t.id FROM {self._traces} t WHERE {_SESSION_EXPR} = %s "
            "ORDER BY t.started_at ASC, t.id ASC",
            (session_id,),
        ).fetchall()
        return [str(row["id"]) for row in rows]

    def _session_entries_locked(
        self, session_id: str
    ) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
        ids = self._session_trace_ids_locked(session_id)
        payloads = self._load_trace_payloads(ids)
        spans = self._load_span_payloads(ids)
        return [(payloads[tid], spans.get(tid, [])) for tid in ids if tid in payloads]

    def _compute_fields_for_items_locked(
        self, items: Sequence[dict[str, Any]], columns: Sequence[TraceColumn]
    ) -> None:
        if not columns or not items:
            return
        trace_ids = [str(item["id"]) for item in items]
        trace_payloads = self._load_trace_payloads(trace_ids)
        spans_by_trace = self._load_span_payloads(trace_ids)
        needs_session = any(column.scope == "session" for column in columns)
        session_cache: dict[str, list[tuple[dict[str, Any], list[dict[str, Any]]]]] = {}
        for item in items:
            tid = str(item["id"])
            trace = trace_payloads.get(tid)
            if trace is None:
                item["fields"] = {column.label: column.default for column in columns}
                continue
            session_entries: (
                list[tuple[dict[str, Any], list[dict[str, Any]]]] | None
            ) = None
            if needs_session:
                sid = str(item.get("session_id") or "")
                if sid:
                    if sid not in session_cache:
                        session_cache[sid] = self._session_entries_locked(sid)
                    session_entries = session_cache[sid]
            item["fields"] = extract_columns(
                trace,
                spans_by_trace.get(tid, []),
                columns,
                session_entries=session_entries,
            )

    def field_values(
        self, trace_id: str, columns: Sequence[TraceColumn]
    ) -> dict[str, str]:
        if not columns:
            return {}
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_SESSION_EXPR} AS session_id FROM {self._traces} t "
                "WHERE t.id = %s",
                (trace_id,),
            ).fetchone()
            if row is None:
                return {}
            item: dict[str, Any] = {
                "id": trace_id,
                "session_id": row["session_id"] or "",
            }
            self._compute_fields_for_items_locked([item], columns)
            return cast("dict[str, str]", item.get("fields", {}))

    def get_trace(
        self,
        trace_id: str,
        *,
        span_limit: int | None = None,
        span_offset: int = 0,
    ) -> dict[str, Any] | None:
        if span_limit is not None and span_limit < 0:
            raise ValueError("span_limit must be >= 0")
        if span_offset < 0:
            raise ValueError("span_offset must be >= 0")
        with self._lock:
            row = self._conn.execute(
                f"SELECT * FROM {self._traces} WHERE id = %s", (trace_id,)
            ).fetchone()
            if row is None:
                return None
            total_row = self._conn.execute(
                f"SELECT COUNT(*) AS n, "
                "COALESCE(SUM(CASE WHEN kind = 'tool' THEN 1 ELSE 0 END), 0) AS tools, "
                "COALESCE(SUM(CASE WHEN kind = 'llm' THEN 1 ELSE 0 END), 0) AS llms "
                f"FROM {self._spans} WHERE trace_id = %s",
                (trace_id,),
            ).fetchone()
            span_total = int(total_row["n"]) if total_row is not None else 0
            tool_spans = int(total_row["tools"] or 0) if total_row is not None else 0
            llm_spans = int(total_row["llms"] or 0) if total_row is not None else 0
            span_sql = (
                f"SELECT * FROM {self._spans} WHERE trace_id = %s "
                "ORDER BY started_at ASC, id ASC"
            )
            span_params: list[Any] = [trace_id]
            if span_limit is not None:
                span_sql += " LIMIT %s OFFSET %s"
                span_params.extend([int(span_limit), int(span_offset)])
            span_rows = self._conn.execute(span_sql, span_params).fetchall()
            tags = self._tags_for_traces([trace_id]).get(trace_id, [])
        trace = TraceStore._decode_trace(dict(row), [dict(span) for span in span_rows])
        metadata = trace.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        session = metadata.get("session_id")
        trace["session_id"] = (
            str(session) if session else str(trace.get("thread_id") or "")
        )
        trace["tags"] = tags
        trace["span_total"] = span_total
        trace["tool_spans"] = tool_spans
        trace["llm_spans"] = llm_spans
        trace["artifact_flow"] = build_artifact_flow(trace["spans"])
        return trace

    def count_traces(self) -> int:
        with self._lock:
            row = self._conn.execute(
                f"SELECT COUNT(*) AS n FROM {self._traces}"
            ).fetchone()
        return int(row["n"]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def __enter__(self) -> PostgresTraceStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = ["PostgresTraceStore"]
