"""SQLite trace store: runs, spans, errors and payloads (zero extra deps)."""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import threading
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from .columns import TraceColumn, extract_columns
from .serialize import dumps_payload


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _parse_json(raw: Any) -> Any:
    if raw is None:
        return None
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


_SESSION_KEY_SQL = (
    "COALESCE(NULLIF(CASE WHEN json_valid(t.metadata_json) "
    "THEN json_extract(t.metadata_json, '$.session_id') ELSE NULL END, ''), "
    "NULLIF(t.thread_id, ''))"
)

_TOKEN_SUM_SQL = (
    "COALESCE(SUM(CASE WHEN json_valid(s.metadata_json) THEN "
    "COALESCE(CAST(json_extract(s.metadata_json, '$.token_usage.total_tokens') AS REAL), "
    "COALESCE(CAST(json_extract(s.metadata_json, '$.token_usage.prompt_tokens') AS REAL), 0) "
    "+ COALESCE(CAST(json_extract(s.metadata_json, '$.token_usage.completion_tokens') AS REAL), 0)) "
    "ELSE 0 END), 0)"
)

_SORT_COLUMNS = {
    "started_at": "t.started_at",
    "finished_at": "COALESCE(t.finished_at, t.started_at)",
    "duration_ms": "COALESCE(t.duration_ms, 0)",
    "name": "t.name",
    "status": "t.status",
    "span_count": "(SELECT COUNT(*) FROM spans s WHERE s.trace_id = t.id)",
}


class TraceStore:
    """Local-first SQLite store for traces and spans.

    Use ``:memory:`` for tests; a file path (default ``fast_assistant_traces.db``)
    for durable local tracing. Safe to share across threads.
    """

    def __init__(self, path: str | Path = "fast_assistant_traces.db") -> None:
        self.path = str(path)
        if self.path != ":memory:" and not self.path.startswith("file:"):
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(
            self.path,
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.path != ":memory:" and "mode=memory" not in self.path:
                with contextlib.suppress(sqlite3.Error):
                    self._conn.execute("PRAGMA journal_mode=WAL")
            with contextlib.suppress(sqlite3.Error):
                self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    duration_ms REAL,
                    thread_id TEXT,
                    run_id TEXT,
                    input_json TEXT,
                    output_json TEXT,
                    error TEXT,
                    metadata_json TEXT
                );
                CREATE TABLE IF NOT EXISTS spans (
                    id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL REFERENCES traces(id) ON DELETE CASCADE,
                    parent_id TEXT,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    duration_ms REAL,
                    input_json TEXT,
                    output_json TEXT,
                    error TEXT,
                    metadata_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_spans_trace
                    ON spans(trace_id, started_at);
                CREATE INDEX IF NOT EXISTS idx_traces_started
                    ON traces(started_at DESC);
                CREATE TABLE IF NOT EXISTS trace_tags (
                    trace_id TEXT NOT NULL REFERENCES traces(id) ON DELETE CASCADE,
                    tag TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (trace_id, tag)
                );
                CREATE INDEX IF NOT EXISTS idx_trace_tags_tag
                    ON trace_tags(tag);
                """
            )
            self._conn.commit()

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
    ) -> str:
        trace_id = uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                "INSERT INTO traces (id, name, status, started_at, thread_id, "
                "run_id, input_json, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trace_id,
                    name,
                    "running",
                    now_iso(),
                    thread_id,
                    run_id,
                    dumps_payload(input, max_chars=max_payload_chars),
                    dumps_payload(metadata or {}, max_chars=max_payload_chars),
                ),
            )
            self._conn.commit()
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
                "SELECT metadata_json FROM traces WHERE id = ?", (trace_id,)
            ).fetchone()
            if row is None:
                return
            existing_meta = _parse_json(row["metadata_json"]) or {}
            if isinstance(existing_meta, dict) and metadata:
                existing_meta = {**existing_meta, **metadata}
            self._conn.execute(
                "UPDATE traces SET status=?, finished_at=?, duration_ms=?, "
                "output_json=?, error=?, metadata_json=? WHERE id=?",
                (
                    status,
                    finished_at,
                    duration_ms,
                    dumps_payload(output, max_chars=max_payload_chars),
                    error,
                    dumps_payload(existing_meta, max_chars=max_payload_chars),
                    trace_id,
                ),
            )
            self._conn.commit()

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
        span_id = span_id or uuid.uuid4().hex
        finished = finished_at or now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO spans (id, trace_id, parent_id, name, kind, status, "
                "started_at, finished_at, duration_ms, input_json, output_json, "
                "error, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                    dumps_payload(input, max_chars=max_payload_chars),
                    dumps_payload(output, max_chars=max_payload_chars),
                    error,
                    dumps_payload(metadata or {}, max_chars=max_payload_chars),
                ),
            )
            self._conn.commit()
        return span_id

    def delete_trace(self, trace_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute("DELETE FROM traces WHERE id = ?", (trace_id,))
            self._conn.commit()
            return cursor.rowcount > 0

    def prune(
        self,
        *,
        max_age_days: float | None = None,
        keep_last: int | None = None,
    ) -> int:
        """Delete old traces (cascade spans); returns the number deleted.

        ``max_age_days`` drops traces older than the age; ``keep_last`` keeps
        only the newest N traces. When both are given a trace is kept only if
        it satisfies both rules. At least one rule is required.
        """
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
                "SELECT id, started_at FROM traces ORDER BY started_at DESC, rowid DESC"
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
            self._conn.executemany(
                "DELETE FROM traces WHERE id = ?",
                [(trace_id,) for trace_id in delete_ids],
            )
            self._conn.commit()
            return len(delete_ids)

    # ------------------------------------------------------------------- reads
    def list_traces(
        self,
        limit: int = 50,
        *,
        offset: int = 0,
        status: str | None = None,
        name: str | None = None,
        query: str | None = None,
        kind: str | None = None,
        thread_id: str | None = None,
        session_id: str | None = None,
        tag: str | None = None,
        sort: str = "started_at",
        order: str = "desc",
        columns: Sequence[TraceColumn] | None = None,
    ) -> list[dict[str, Any]]:
        result = self.query_traces(
            limit=limit,
            offset=offset,
            status=status,
            name=name,
            query=query,
            kind=kind,
            thread_id=thread_id,
            session_id=session_id,
            tag=tag,
            sort=sort,
            order=order,
            columns=columns,
        )
        return cast("list[dict[str, Any]]", result["items"])

    @staticmethod
    def _trace_filter(
        *,
        status: str | None = None,
        name: str | None = None,
        query: str | None = None,
        kind: str | None = None,
        thread_id: str | None = None,
        session_id: str | None = None,
        tag: str | None = None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("t.status = ?")
            params.append(status)
        if name:
            clauses.append("t.name LIKE ?")
            params.append(f"%{name}%")
        if query:
            like = f"%{query}%"
            clauses.append(
                "(t.name LIKE ? OR t.input_json LIKE ? OR t.output_json LIKE ? "
                "OR t.error LIKE ? OR EXISTS ("
                "SELECT 1 FROM spans sq WHERE sq.trace_id = t.id "
                "AND (sq.name LIKE ? OR sq.error LIKE ?)))"
            )
            params.extend([like, like, like, like, like, like])
        if kind:
            clauses.append(
                "EXISTS (SELECT 1 FROM spans s WHERE s.trace_id = t.id AND s.kind = ?)"
            )
            params.append(kind)
        if thread_id:
            clauses.append("t.thread_id = ?")
            params.append(thread_id)
        if session_id:
            clauses.append(f"({_SESSION_KEY_SQL} = ? OR t.thread_id = ?)")
            params.extend([session_id, session_id])
        if tag:
            clauses.append(
                "EXISTS (SELECT 1 FROM trace_tags tt "
                "WHERE tt.trace_id = t.id AND tt.tag = ?)"
            )
            params.append(tag)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, params

    def _tags_for_traces(self, trace_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        if not trace_ids:
            return {}
        placeholders = ",".join("?" for _ in trace_ids)
        rows = self._conn.execute(
            "SELECT trace_id, tag, note, created_at, updated_at FROM trace_tags "
            f"WHERE trace_id IN ({placeholders}) ORDER BY created_at ASC, tag ASC",
            tuple(trace_ids),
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
                   COALESCE(SUM(t.duration_ms), 0) AS duration_ms,
                   COALESCE(AVG(t.duration_ms), 0) AS avg_duration_ms
            FROM traces t {where}
            """,
            params,
        ).fetchone()
        span_row = self._conn.execute(
            f"""
            SELECT COUNT(*) AS spans,
                   COALESCE(SUM(CASE WHEN sp.status='error' THEN 1 ELSE 0 END), 0) AS error_spans,
                   COALESCE(SUM(CASE WHEN sp.kind='llm' THEN 1 ELSE 0 END), 0) AS llm_spans,
                   COALESCE(SUM(CASE WHEN sp.kind='tool' THEN 1 ELSE 0 END), 0) AS tool_spans,
                   COALESCE(SUM(
                       CASE WHEN json_valid(sp.metadata_json) THEN
                           COALESCE(
                               CAST(json_extract(sp.metadata_json, '$.token_usage.total_tokens') AS REAL),
                               COALESCE(CAST(json_extract(sp.metadata_json, '$.token_usage.prompt_tokens') AS REAL), 0)
                               + COALESCE(CAST(json_extract(sp.metadata_json, '$.token_usage.completion_tokens') AS REAL), 0)
                           )
                       ELSE 0 END
                   ), 0) AS tokens,
                   COALESCE(SUM(
                       CASE WHEN json_valid(sp.metadata_json) THEN
                           COALESCE(CAST(json_extract(sp.metadata_json, '$.cost_usd') AS REAL), 0)
                       ELSE 0 END
                   ), 0) AS cost_usd
            FROM spans sp JOIN traces t ON t.id = sp.trace_id {where}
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
        status: str | None = None,
        name: str | None = None,
        query: str | None = None,
        kind: str | None = None,
        thread_id: str | None = None,
        session_id: str | None = None,
        tag: str | None = None,
        sort: str = "started_at",
        order: str = "desc",
        columns: Sequence[TraceColumn] | None = None,
    ) -> dict[str, Any]:
        """Paginated trace query with filters and aggregate stats.

        Returns ``{"items", "total", "limit", "offset", "stats"}``. ``stats``
        covers every trace matching the filters (not just the current page).
        """
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        direction = order.lower()
        if direction not in {"asc", "desc"}:
            raise ValueError("order must be 'asc' or 'desc'")
        sort_expr = _SORT_COLUMNS.get(sort)
        if sort_expr is None:
            raise ValueError(f"unsupported sort: {sort!r}")
        where, params = self._trace_filter(
            status=status,
            name=name,
            query=query,
            kind=kind,
            thread_id=thread_id,
            session_id=session_id,
            tag=tag,
        )
        with self._lock:
            total_row = self._conn.execute(
                f"SELECT COUNT(*) AS n FROM traces t {where}", params
            ).fetchone()
            total = int(total_row["n"]) if total_row is not None else 0
            rows = self._conn.execute(
                f"""
                SELECT t.id, t.name, t.status, t.started_at, t.finished_at,
                       t.duration_ms, t.thread_id, t.run_id, t.error,
                       {_SESSION_KEY_SQL} AS session_id,
                       (SELECT COUNT(*) FROM spans s WHERE s.trace_id = t.id) AS span_count,
                       (SELECT COUNT(*) FROM spans s WHERE s.trace_id = t.id AND s.kind = 'llm') AS llm_spans,
                       (SELECT COUNT(*) FROM spans s WHERE s.trace_id = t.id AND s.kind = 'tool') AS tool_spans,
                       (SELECT {_TOKEN_SUM_SQL} FROM spans s WHERE s.trace_id = t.id) AS tokens
                FROM traces t {where}
                ORDER BY {sort_expr} {direction.upper()}, t.rowid {direction.upper()}
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()
            items = [dict(row) for row in rows]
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
            "stats": stats,
        }

    def sessions(
        self,
        *,
        query: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Group traces by session (trace metadata session_id or thread_id)."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        if offset < 0:
            raise ValueError("offset must be >= 0")
        inner = (
            f"SELECT {_SESSION_KEY_SQL} AS session_id, t.status, t.started_at, "
            "t.duration_ms, "
            f"(SELECT {_TOKEN_SUM_SQL} FROM spans s WHERE s.trace_id = t.id) AS tokens "
            "FROM traces t"
        )
        clauses = ["session_id IS NOT NULL", "session_id != ''"]
        params: list[Any] = []
        if query:
            clauses.append("session_id LIKE ?")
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
                LIMIT ? OFFSET ?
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
        """Delete all traces (and spans/tags) belonging to a session."""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT t.id FROM traces t WHERE {_SESSION_KEY_SQL} = ? OR t.thread_id = ?",
                (session_id, session_id),
            ).fetchall()
            ids = [str(row["id"]) for row in rows]
            if not ids:
                return 0
            placeholders = ",".join("?" for _ in ids)
            self._conn.execute(
                f"DELETE FROM traces WHERE id IN ({placeholders})", tuple(ids)
            )
            self._conn.commit()
            return len(ids)

    @staticmethod
    def _clean_tag(tag: str) -> str:
        clean = tag.strip()
        if not clean:
            raise ValueError("tag must not be empty")
        if len(clean) > 64:
            raise ValueError("tag must be at most 64 characters")
        return clean

    def tag_trace(self, trace_id: str, tag: str, note: str = "") -> bool:
        """Attach or update a review tag (with optional note) on a trace."""
        clean = self._clean_tag(tag)
        created = now_iso()
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM traces WHERE id = ?", (trace_id,)
            ).fetchone()
            if exists is None:
                return False
            self._conn.execute(
                "INSERT INTO trace_tags (trace_id, tag, note, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(trace_id, tag) DO UPDATE SET "
                "note=excluded.note, updated_at=excluded.updated_at",
                (trace_id, clean, note, created, created),
            )
            self._conn.commit()
            return True

    def tag_traces(self, trace_ids: Sequence[str], tag: str, note: str = "") -> int:
        """Bulk attach a review tag to existing traces; returns updated count."""
        clean = self._clean_tag(tag)
        ids = list(dict.fromkeys(str(trace_id) for trace_id in trace_ids))
        if not ids:
            return 0
        created = now_iso()
        with self._lock:
            placeholders = ",".join("?" for _ in ids)
            rows = self._conn.execute(
                f"SELECT id FROM traces WHERE id IN ({placeholders})", tuple(ids)
            ).fetchall()
            existing = [str(row["id"]) for row in rows]
            for trace_id in existing:
                self._conn.execute(
                    "INSERT INTO trace_tags (trace_id, tag, note, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(trace_id, tag) DO UPDATE SET "
                    "note=excluded.note, updated_at=excluded.updated_at",
                    (trace_id, clean, note, created, created),
                )
            self._conn.commit()
            return len(existing)

    def untag_traces(self, trace_ids: Sequence[str], tag: str) -> int:
        """Bulk remove a review tag from traces; returns removed assignment count."""
        clean = self._clean_tag(tag)
        ids = list(dict.fromkeys(str(trace_id) for trace_id in trace_ids))
        if not ids:
            return 0
        with self._lock:
            placeholders = ",".join("?" for _ in ids)
            cursor = self._conn.execute(
                f"DELETE FROM trace_tags WHERE tag = ? AND trace_id IN ({placeholders})",
                (clean, *ids),
            )
            self._conn.commit()
            return cursor.rowcount

    def remove_tag(self, trace_id: str, tag: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM trace_tags WHERE trace_id = ? AND tag = ?",
                (trace_id, tag),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def list_tags(self, trace_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return self._tags_for_traces([trace_id]).get(trace_id, [])

    def list_tag_vocabulary(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT tag, COUNT(*) AS count FROM trace_tags "
                "GROUP BY tag ORDER BY count DESC, tag ASC"
            ).fetchall()
        return [{"tag": str(row["tag"]), "count": int(row["count"])} for row in rows]

    def _load_trace_payloads(
        self, trace_ids: Sequence[str]
    ) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(str(trace_id) for trace_id in trace_ids))
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            "SELECT id, input_json, output_json, metadata_json, thread_id, started_at "
            f"FROM traces WHERE id IN ({placeholders})",
            tuple(ids),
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
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            "SELECT trace_id, name, kind, status, started_at, input_json, "
            "output_json, metadata_json FROM spans "
            f"WHERE trace_id IN ({placeholders}) ORDER BY started_at ASC, rowid ASC",
            tuple(ids),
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
            f"SELECT t.id FROM traces t WHERE {_SESSION_KEY_SQL} = ? "
            "ORDER BY t.started_at ASC, t.rowid ASC",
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
        """Resolve configured columns for one trace (used by detail/export)."""
        if not columns:
            return {}
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_SESSION_KEY_SQL} AS session_id FROM traces t WHERE t.id = ?",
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
                "SELECT * FROM traces WHERE id = ?", (trace_id,)
            ).fetchone()
            if row is None:
                return None
            total_row = self._conn.execute(
                "SELECT COUNT(*) AS n, "
                "COALESCE(SUM(CASE WHEN kind = 'tool' THEN 1 ELSE 0 END), 0) AS tools, "
                "COALESCE(SUM(CASE WHEN kind = 'llm' THEN 1 ELSE 0 END), 0) AS llms "
                "FROM spans WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
            span_total = int(total_row["n"]) if total_row is not None else 0
            tool_spans = int(total_row["tools"] or 0) if total_row is not None else 0
            llm_spans = int(total_row["llms"] or 0) if total_row is not None else 0
            span_sql = (
                "SELECT * FROM spans WHERE trace_id = ? "
                "ORDER BY started_at ASC, rowid ASC"
            )
            span_params: list[Any] = [trace_id]
            if span_limit is not None:
                span_sql += " LIMIT ? OFFSET ?"
                span_params.extend([int(span_limit), int(span_offset)])
            span_rows = self._conn.execute(span_sql, span_params).fetchall()
            tags = self._tags_for_traces([trace_id]).get(trace_id, [])
        trace = self._decode_trace(dict(row), [dict(span) for span in span_rows])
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
        return trace

    def count_traces(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS n FROM traces").fetchone()
        return int(row["n"]) if row is not None else 0

    @staticmethod
    def _decode_trace(
        row: dict[str, Any], spans: list[dict[str, Any]]
    ) -> dict[str, Any]:
        trace = dict(row)
        trace["input"] = _parse_json(trace.pop("input_json", None))
        trace["output"] = _parse_json(trace.pop("output_json", None))
        trace["metadata"] = _parse_json(trace.pop("metadata_json", None)) or {}
        decoded_spans: list[dict[str, Any]] = []
        for span in spans:
            item = dict(span)
            item["input"] = _parse_json(item.pop("input_json", None))
            item["output"] = _parse_json(item.pop("output_json", None))
            item["metadata"] = _parse_json(item.pop("metadata_json", None)) or {}
            decoded_spans.append(item)
        trace["spans"] = decoded_spans
        return trace

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def __enter__(self) -> TraceStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def is_trace_store(value: Any) -> bool:
    """Whether ``value`` looks like a trace-store backend instance."""
    return callable(getattr(value, "query_traces", None)) and callable(
        getattr(value, "add_span", None)
    )


def open_trace_store(
    store: Any = "fast_assistant_traces.db",
    *,
    setup: bool = True,
    **kwargs: Any,
) -> Any:
    """Resolve a SQLite path, PostgreSQL DSN or existing trace store instance.

    Strings starting with ``postgresql://`` or ``postgres://`` create a
    :class:`~fast_assistant.tracing.postgres.PostgresTraceStore` (requires the
    ``postgres`` extra); other paths create the SQLite :class:`TraceStore`.
    """
    if isinstance(store, TraceStore):
        return store
    if isinstance(store, (str, Path)):
        target = str(store)
        if target.startswith(("postgresql://", "postgres://")):
            from .postgres import PostgresTraceStore

            return PostgresTraceStore(target, setup=setup, **kwargs)
        if kwargs:
            raise TypeError("SQLite trace store does not accept PostgreSQL options")
        return TraceStore(store)
    if is_trace_store(store):
        return store
    raise TypeError(
        "trace store must be a SQLite path, PostgreSQL DSN or TraceStore-like "
        f"object, got {type(store).__name__}"
    )


def timer_start() -> float:
    return time.perf_counter()


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


__all__ = [
    "TraceStore",
    "elapsed_ms",
    "is_trace_store",
    "now_iso",
    "open_trace_store",
    "timer_start",
]
