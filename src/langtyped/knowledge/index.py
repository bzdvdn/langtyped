"""Vector indexes: in-memory and persistent SQLite with dense + BM25 search."""

from __future__ import annotations

import contextlib
import json
import math
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ._util import acl_allows, matches_filters, tokenize
from .errors import ConfigError, KnowledgeIndexError
from .models import Chunk, SearchHit, SyncJob, chunk_point_id
from .retrieval import cosine_similarity

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")


def _validate_vector(
    vector: Sequence[float], *, dimensions: int | None, backend: str
) -> tuple[float, ...]:
    try:
        values = tuple(float(value) for value in vector)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{backend} vector must contain finite numbers") from exc
    if not values:
        raise ConfigError(f"{backend} vector must not be empty")
    if any(not math.isfinite(value) for value in values):
        raise ConfigError(f"{backend} vector must contain finite numbers")
    if dimensions is not None and len(values) != dimensions:
        raise ConfigError(
            f"{backend} index is {dimensions}-dimensional, but a "
            f"{len(values)}-dimensional vector arrived"
        )
    return values


def _check_dimensions_locked(
    current: int | None, values: tuple[float, ...], *, backend: str
) -> int:
    if current is not None and len(values) != current:
        raise ConfigError(
            f"{backend} index is {current}-dimensional, but a "
            f"{len(values)}-dimensional vector arrived"
        )
    return len(values)


def bm25_scores(
    query_tokens: Sequence[str],
    documents: Sequence[Sequence[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """BM25 scores of ``query_tokens`` against tokenized documents."""
    n_docs = len(documents)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs
    doc_freqs = [Counter(doc) for doc in documents]
    doc_lens = [len(doc) for doc in documents]
    avg_len = sum(doc_lens) / n_docs if n_docs else 0.0
    unique_terms = set(query_tokens)
    doc_freq = {
        term: sum(1 for freqs in doc_freqs if term in freqs) for term in unique_terms
    }
    idf = {
        term: math.log((n_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5) + 1.0)
        for term in unique_terms
    }
    scores: list[float] = []
    for freqs, length in zip(doc_freqs, doc_lens, strict=True):
        score = 0.0
        norm_len = length / avg_len if avg_len else 1.0
        for term in unique_terms:
            frequency = freqs.get(term, 0)
            if frequency == 0:
                continue
            denominator = frequency + k1 * (1 - b + b * norm_len)
            score += idf[term] * (frequency * (k1 + 1)) / denominator
        scores.append(score)
    return scores


class Indexer(Protocol):
    """Persistent vector index contract (plus optional BM25 keyword search)."""

    def upsert(
        self,
        chunk: Chunk,
        vector: Sequence[float],
        *,
        source_id: str,
        document_hash: str,
    ) -> None: ...

    def upsert_batch(
        self,
        items: Sequence[tuple[Chunk, Sequence[float], str]],
        *,
        source_id: str,
    ) -> None: ...

    def reconcile(self, source_id: str, current: Mapping[str, str]) -> int: ...

    def search(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]: ...

    def keyword_search(
        self,
        text: str,
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]: ...

    def document_hashes(self, source_id: str) -> dict[str, str]: ...

    def delete_source(self, source_id: str) -> int: ...

    def count(self) -> int: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class _MemoryPoint:
    chunk: Chunk
    vector: tuple[float, ...]
    source_id: str
    document_hash: str


class MemoryIndex:
    """In-memory vector + BM25 index (useful for tests and small agents)."""

    backend = "memory"

    def __init__(self, *, dimensions: int | None = None) -> None:
        if dimensions is not None and dimensions < 1:
            raise ConfigError("dimensions must be >= 1")
        self._configured_dimensions = dimensions
        self.dimensions = dimensions
        self._points: dict[str, _MemoryPoint] = {}
        self._listing_fingerprints: dict[str, dict[str, str]] = {}
        self._metadata: dict[str, str] = {}
        self._jobs: list[SyncJob] = []
        self._lock = threading.RLock()

    def _dimension_for(self, values: tuple[float, ...]) -> int:
        current = self.dimensions
        if current is None and self._points:
            first = next(iter(self._points.values()))
            current = len(first.vector)
        checked = _check_dimensions_locked(current, values, backend="memory")
        if self.dimensions is None:
            self.dimensions = checked
        return checked

    def upsert(
        self,
        chunk: Chunk,
        vector: Sequence[float],
        *,
        source_id: str,
        document_hash: str,
    ) -> None:
        self.upsert_batch([(chunk, vector, document_hash)], source_id=source_id)

    def upsert_batch(
        self,
        items: Sequence[tuple[Chunk, Sequence[float], str]],
        *,
        source_id: str,
    ) -> None:
        if not source_id:
            raise ConfigError("source_id must not be empty")
        with self._lock:
            prepared: list[tuple[str, _MemoryPoint]] = []
            for chunk, vector, document_hash in items:
                values = _validate_vector(
                    vector, dimensions=self.dimensions, backend="memory"
                )
                self._dimension_for(values)
                prepared.append(
                    (
                        chunk_point_id(chunk),
                        _MemoryPoint(chunk, values, source_id, document_hash),
                    )
                )
            for point_id, point in prepared:
                self._points[point_id] = point

    def reconcile(self, source_id: str, current: Mapping[str, str]) -> int:
        removed = 0
        with self._lock:
            for point_id, point in list(self._points.items()):
                if point.source_id != source_id:
                    continue
                uri = point.chunk.source_uri
                if uri not in current or current[uri] != point.document_hash:
                    del self._points[point_id]
                    removed += 1
        return removed

    def delete_source(self, source_id: str) -> int:
        with self._lock:
            ids = [
                point_id
                for point_id, point in self._points.items()
                if point.source_id == source_id
            ]
            for point_id in ids:
                del self._points[point_id]
            self._listing_fingerprints.pop(source_id, None)
            self._jobs = [job for job in self._jobs if job.source_id != source_id]
            return len(ids)

    def listing_fingerprints(self, source_id: str) -> dict[str, str]:
        with self._lock:
            return dict(self._listing_fingerprints.get(source_id, {}))

    def set_listing_fingerprints(
        self, source_id: str, fingerprints: Mapping[str, str]
    ) -> None:
        if not source_id:
            raise ConfigError("source_id must not be empty")
        with self._lock:
            self._listing_fingerprints[source_id] = {
                str(uri): str(fingerprint) for uri, fingerprint in fingerprints.items()
            }

    def document_hashes(self, source_id: str) -> dict[str, str]:
        result: dict[str, str] = {}
        with self._lock:
            for point in self._points.values():
                if point.source_id == source_id:
                    result[point.chunk.source_uri] = point.document_hash
        return result

    def source_ids(self) -> list[str]:
        with self._lock:
            sources = {point.source_id for point in self._points.values()}
            sources.update(self._listing_fingerprints)
            return sorted(sources)

    def source_counts(self) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            for point in self._points.values():
                counts[point.source_id] = counts.get(point.source_id, 0) + 1
            return counts

    def point_ids(self, source_id: str | None = None) -> list[str]:
        with self._lock:
            return [
                point_id
                for point_id, point in self._points.items()
                if source_id is None or point.source_id == source_id
            ]

    def point_records(self, source_id: str) -> list[tuple[str, str, str]]:
        with self._lock:
            return [
                (point_id, point.chunk.source_uri, point.document_hash)
                for point_id, point in self._points.items()
                if point.source_id == source_id
            ]

    def metadata(self) -> dict[str, str]:
        with self._lock:
            return dict(self._metadata)

    def set_metadata(self, values: Mapping[str, str]) -> None:
        with self._lock:
            self._metadata.update(
                {str(key): str(value) for key, value in values.items()}
            )

    def delete_metadata(self, keys: Sequence[str]) -> None:
        with self._lock:
            for key in keys:
                self._metadata.pop(str(key), None)

    def reset(self) -> None:
        """Clear all points, listing fingerprints and metadata."""
        with self._lock:
            self._points.clear()
            self._listing_fingerprints.clear()
            self._metadata.clear()
            self._jobs.clear()
            self.dimensions = self._configured_dimensions

    def record_job(self, job: SyncJob) -> None:
        with self._lock:
            self._jobs.append(job)

    def list_jobs(
        self, source_id: str | None = None, *, limit: int = 50
    ) -> list[SyncJob]:
        if limit < 1:
            raise ConfigError("limit must be >= 1")
        with self._lock:
            jobs = [
                job
                for job in self._jobs
                if source_id is None or job.source_id == source_id
            ]
        return list(reversed(jobs))[:limit]

    def search(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        if top_k < 1:
            raise ConfigError("top_k must be >= 1")
        values = _validate_vector(vector, dimensions=self.dimensions, backend="memory")
        with self._lock:
            self._dimension_for(values)
            scored: list[tuple[float, _MemoryPoint]] = []
            for point in self._points.values():
                if source_id is not None and point.source_id != source_id:
                    continue
                if not matches_filters(point.chunk.metadata, filters):
                    continue
                if not acl_allows(point.chunk.metadata, principals):
                    continue
                score = cosine_similarity(values, point.vector)
                scored.append((score, point))
        scored.sort(
            key=lambda item: (-item[0], item[1].chunk.source_uri, item[1].chunk.text)
        )
        return [
            SearchHit(
                text=point.chunk.text,
                source_uri=point.chunk.source_uri,
                metadata=dict(point.chunk.metadata),
                score=float(score),
                dense_rank=rank,
                score_kind="dense",
            )
            for rank, (score, point) in enumerate(scored[:top_k], start=1)
        ]

    def keyword_search(
        self,
        text: str,
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        if top_k < 1:
            raise ConfigError("top_k must be >= 1")
        query_tokens = tokenize(text)
        if not query_tokens:
            return []
        with self._lock:
            candidates = [
                point
                for point in self._points.values()
                if (source_id is None or point.source_id == source_id)
                and matches_filters(point.chunk.metadata, filters)
                and acl_allows(point.chunk.metadata, principals)
            ]
        tokenized = [tokenize(point.chunk.text) for point in candidates]
        scores = bm25_scores(query_tokens, tokenized)
        ranked = [
            (score, point)
            for score, point in zip(scores, candidates, strict=True)
            if score > 0.0
        ]
        ranked.sort(
            key=lambda item: (-item[0], item[1].chunk.source_uri, item[1].chunk.text)
        )
        return [
            SearchHit(
                text=point.chunk.text,
                source_uri=point.chunk.source_uri,
                metadata=dict(point.chunk.metadata),
                score=float(score),
                keyword_rank=rank,
                score_kind="keyword",
            )
            for rank, (score, point) in enumerate(ranked[:top_k], start=1)
        ]

    def count(self) -> int:
        with self._lock:
            return len(self._points)

    def close(self) -> None:
        """No-op (kept for symmetric lifecycle with :class:`SqliteIndex`)."""


_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS points (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    document_hash TEXT NOT NULL,
    uri TEXT NOT NULL,
    text TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    vector_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_knowledge_points_source ON points(source_id);
CREATE TABLE IF NOT EXISTS listing_fingerprints (
    source_id TEXT NOT NULL,
    uri TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    PRIMARY KEY (source_id, uri)
);
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sync_jobs (
    job_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_knowledge_jobs_source ON sync_jobs(source_id, started_at);
"""


class SqliteIndex:
    """Persistent SQLite vector + BM25 index (zero external dependencies)."""

    backend = "sqlite"

    def __init__(
        self,
        path: str | Path = "knowledge.db",
        *,
        dimensions: int | None = None,
    ) -> None:
        if dimensions is not None and dimensions < 1:
            raise ConfigError("dimensions must be >= 1")
        self.path = str(path)
        if self.path != ":memory:" and not self.path.startswith("file:"):
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._configured_dimensions = dimensions
        self.dimensions = dimensions
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._closed = False

    def _conn(self) -> sqlite3.Connection:
        if self._closed:
            raise KnowledgeIndexError("knowledge index is closed")
        if self._connection is None:
            connection = sqlite3.connect(
                self.path, check_same_thread=False, timeout=30.0
            )
            connection.row_factory = sqlite3.Row
            connection.executescript(_SQLITE_SCHEMA)
            if self.path != ":memory:":
                try:
                    connection.execute("PRAGMA journal_mode=WAL")
                    connection.execute("PRAGMA busy_timeout=30000")
                except sqlite3.Error:
                    pass
            connection.commit()
            self._connection = connection
        return self._connection

    def _check_stored_dimensions(self, conn: sqlite3.Connection, size: int) -> None:
        row = conn.execute("SELECT vector_json FROM points LIMIT 1").fetchone()
        if row is not None:
            stored = len(json.loads(str(row["vector_json"])))
            if stored != size:
                raise ConfigError(
                    f"sqlite index is {stored}-dimensional, but a "
                    f"{size}-dimensional vector arrived"
                )

    def upsert(
        self,
        chunk: Chunk,
        vector: Sequence[float],
        *,
        source_id: str,
        document_hash: str,
    ) -> None:
        self.upsert_batch([(chunk, vector, document_hash)], source_id=source_id)

    def upsert_batch(
        self,
        items: Sequence[tuple[Chunk, Sequence[float], str]],
        *,
        source_id: str,
    ) -> None:
        if not source_id:
            raise ConfigError("source_id must not be empty")
        prepared: list[tuple[Any, ...]] = []
        with self._lock:
            conn = self._conn()
            for chunk, vector, document_hash in items:
                values = _validate_vector(
                    vector, dimensions=self.dimensions, backend="sqlite"
                )
                _check_dimensions_locked(self.dimensions, values, backend="sqlite")
                if self.dimensions is None:
                    self._check_stored_dimensions(conn, len(values))
                prepared.append(
                    (
                        chunk_point_id(chunk),
                        source_id,
                        document_hash,
                        chunk.source_uri,
                        chunk.text,
                        json.dumps(chunk.metadata, ensure_ascii=False),
                        json.dumps(list(values)),
                    )
                )
            if prepared:
                if self.dimensions is None:
                    self.dimensions = len(json.loads(str(prepared[0][6])))
                try:
                    conn.executemany(
                        """
                        INSERT INTO points
                            (id, source_id, document_hash, uri, text, metadata_json, vector_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            source_id = excluded.source_id,
                            document_hash = excluded.document_hash,
                            uri = excluded.uri,
                            text = excluded.text,
                            metadata_json = excluded.metadata_json,
                            vector_json = excluded.vector_json
                        """,
                        prepared,
                    )
                    conn.commit()
                except sqlite3.Error:
                    conn.rollback()
                    raise

    def reconcile(self, source_id: str, current: Mapping[str, str]) -> int:
        with self._lock:
            conn = self._conn()
            rows = conn.execute(
                "SELECT id, uri, document_hash FROM points WHERE source_id = ?",
                (source_id,),
            ).fetchall()
            stale = [
                str(row["id"])
                for row in rows
                if str(row["uri"]) not in current
                or current[str(row["uri"])] != str(row["document_hash"])
            ]
            if stale:
                conn.executemany(
                    "DELETE FROM points WHERE id = ?", [(pid,) for pid in stale]
                )
                conn.commit()
            return len(stale)

    def delete_source(self, source_id: str) -> int:
        with self._lock:
            conn = self._conn()
            cursor = conn.execute(
                "DELETE FROM points WHERE source_id = ?", (source_id,)
            )
            conn.execute(
                "DELETE FROM listing_fingerprints WHERE source_id = ?", (source_id,)
            )
            conn.execute("DELETE FROM sync_jobs WHERE source_id = ?", (source_id,))
            conn.commit()
            return int(cursor.rowcount)

    def listing_fingerprints(self, source_id: str) -> dict[str, str]:
        with self._lock:
            rows = (
                self._conn()
                .execute(
                    "SELECT uri, fingerprint FROM listing_fingerprints "
                    "WHERE source_id = ? ORDER BY uri ASC",
                    (source_id,),
                )
                .fetchall()
            )
        return {str(row["uri"]): str(row["fingerprint"]) for row in rows}

    def set_listing_fingerprints(
        self, source_id: str, fingerprints: Mapping[str, str]
    ) -> None:
        if not source_id:
            raise ConfigError("source_id must not be empty")
        items = [
            (source_id, str(uri), str(fingerprint))
            for uri, fingerprint in fingerprints.items()
        ]
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    "DELETE FROM listing_fingerprints WHERE source_id = ?",
                    (source_id,),
                )
                if items:
                    conn.executemany(
                        "INSERT INTO listing_fingerprints "
                        "(source_id, uri, fingerprint) VALUES (?, ?, ?)",
                        items,
                    )
                conn.commit()
            except sqlite3.Error:
                conn.rollback()
                raise

    def document_hashes(self, source_id: str) -> dict[str, str]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute(
                "SELECT uri, document_hash FROM points WHERE source_id = ? "
                "ORDER BY uri ASC, rowid ASC",
                (source_id,),
            ).fetchall()
        result: dict[str, str] = {}
        for row in rows:
            result[str(row["uri"])] = str(row["document_hash"])
        return result

    def source_ids(self) -> list[str]:
        with self._lock:
            conn = self._conn()
            rows = conn.execute(
                "SELECT source_id FROM points UNION "
                "SELECT source_id FROM listing_fingerprints ORDER BY source_id"
            ).fetchall()
        return [str(row["source_id"]) for row in rows]

    def source_counts(self) -> dict[str, int]:
        with self._lock:
            rows = (
                self._conn()
                .execute(
                    "SELECT source_id, COUNT(*) AS n FROM points GROUP BY source_id"
                )
                .fetchall()
            )
        return {str(row["source_id"]): int(row["n"]) for row in rows}

    def point_ids(self, source_id: str | None = None) -> list[str]:
        with self._lock:
            if source_id is None:
                rows = self._conn().execute("SELECT id FROM points").fetchall()
            else:
                rows = (
                    self._conn()
                    .execute("SELECT id FROM points WHERE source_id = ?", (source_id,))
                    .fetchall()
                )
        return [str(row["id"]) for row in rows]

    def point_records(self, source_id: str) -> list[tuple[str, str, str]]:
        with self._lock:
            rows = (
                self._conn()
                .execute(
                    "SELECT id, uri, document_hash FROM points WHERE source_id = ?",
                    (source_id,),
                )
                .fetchall()
            )
        return [
            (str(row["id"]), str(row["uri"]), str(row["document_hash"])) for row in rows
        ]

    def metadata(self) -> dict[str, str]:
        with self._lock:
            rows = (
                self._conn()
                .execute("SELECT key, value FROM metadata ORDER BY key ASC")
                .fetchall()
            )
        return {str(row["key"]): str(row["value"]) for row in rows}

    def set_metadata(self, values: Mapping[str, str]) -> None:
        items = [(str(key), str(value)) for key, value in values.items()]
        if not items:
            return
        with self._lock:
            conn = self._conn()
            try:
                conn.executemany(
                    "INSERT INTO metadata (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    items,
                )
                conn.commit()
            except sqlite3.Error:
                conn.rollback()
                raise

    def delete_metadata(self, keys: Sequence[str]) -> None:
        items = [(str(key),) for key in keys]
        if not items:
            return
        with self._lock:
            conn = self._conn()
            try:
                conn.executemany("DELETE FROM metadata WHERE key = ?", items)
                conn.commit()
            except sqlite3.Error:
                conn.rollback()
                raise

    def reset(self) -> None:
        """Clear all points, listing fingerprints and metadata."""
        with self._lock:
            conn = self._conn()
            try:
                conn.execute("DELETE FROM points")
                conn.execute("DELETE FROM listing_fingerprints")
                conn.execute("DELETE FROM metadata")
                conn.execute("DELETE FROM sync_jobs")
                conn.commit()
            except sqlite3.Error:
                conn.rollback()
                raise
            self.dimensions = self._configured_dimensions

    def record_job(self, job: SyncJob) -> None:
        payload = json.dumps(job.to_dict(), ensure_ascii=False)
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    "INSERT INTO sync_jobs "
                    "(job_id, source_id, started_at, status, payload_json) "
                    "VALUES (?, ?, ?, ?, ?) ON CONFLICT(job_id) DO UPDATE SET "
                    "source_id = excluded.source_id, started_at = excluded.started_at, "
                    "status = excluded.status, payload_json = excluded.payload_json",
                    (
                        job.job_id,
                        job.source_id,
                        job.started_at,
                        job.status,
                        payload,
                    ),
                )
                conn.commit()
            except sqlite3.Error:
                conn.rollback()
                raise

    def list_jobs(
        self, source_id: str | None = None, *, limit: int = 50
    ) -> list[SyncJob]:
        if limit < 1:
            raise ConfigError("limit must be >= 1")
        with self._lock:
            if source_id is None:
                rows = (
                    self._conn()
                    .execute(
                        "SELECT payload_json FROM sync_jobs "
                        "ORDER BY started_at DESC, rowid DESC LIMIT ?",
                        (limit,),
                    )
                    .fetchall()
                )
            else:
                rows = (
                    self._conn()
                    .execute(
                        "SELECT payload_json FROM sync_jobs WHERE source_id = ? "
                        "ORDER BY started_at DESC, rowid DESC LIMIT ?",
                        (source_id, limit),
                    )
                    .fetchall()
                )
        jobs: list[SyncJob] = []
        for row in rows:
            data = json.loads(str(row["payload_json"]))
            if not isinstance(data, dict):
                continue
            jobs.append(
                SyncJob(
                    job_id=str(data.get("job_id") or ""),
                    source_id=str(data.get("source_id") or ""),
                    connector=str(data.get("connector") or ""),
                    status=str(data.get("status") or ""),
                    started_at=str(data.get("started_at") or ""),
                    finished_at=str(data.get("finished_at") or ""),
                    duration_ms=float(data.get("duration_ms") or 0.0),
                    documents=int(data.get("documents") or 0),
                    chunks=int(data.get("chunks") or 0),
                    changed=int(data.get("changed") or 0),
                    skipped=int(data.get("skipped") or 0),
                    deleted=int(data.get("deleted") or 0),
                    deleted_documents=int(data.get("deleted_documents") or 0),
                    error=data.get("error"),
                )
            )
        return jobs

    def search(
        self,
        vector: Sequence[float],
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        if top_k < 1:
            raise ConfigError("top_k must be >= 1")
        values = _validate_vector(vector, dimensions=self.dimensions, backend="sqlite")
        with self._lock:
            conn = self._conn()
            _check_dimensions_locked(self.dimensions, values, backend="sqlite")
            if self.dimensions is None:
                self._check_stored_dimensions(conn, len(values))
                self.dimensions = len(values)
            query = "SELECT uri, text, metadata_json, vector_json FROM points"
            params: tuple[Any, ...] = ()
            if source_id is not None:
                query += " WHERE source_id = ?"
                params = (source_id,)
            rows = conn.execute(query, params).fetchall()
        scored: list[tuple[float, str, str, dict[str, Any]]] = []
        for row in rows:
            metadata = json.loads(str(row["metadata_json"]))
            if not matches_filters(metadata, filters):
                continue
            if not acl_allows(metadata, principals):
                continue
            stored_vector = json.loads(str(row["vector_json"]))
            if len(stored_vector) != len(values):
                raise ConfigError("stored vector has wrong dimensions")
            scored.append(
                (
                    cosine_similarity(values, stored_vector),
                    str(row["text"]),
                    str(row["uri"]),
                    metadata,
                )
            )
        scored.sort(key=lambda item: (-item[0], item[2], item[1]))
        return [
            SearchHit(
                text=text,
                source_uri=uri,
                metadata=metadata,
                score=float(score),
                dense_rank=rank,
                score_kind="dense",
            )
            for rank, (score, text, uri, metadata) in enumerate(scored[:top_k], start=1)
        ]

    def keyword_search(
        self,
        text: str,
        *,
        top_k: int = 5,
        filters: Mapping[str, Any] | None = None,
        source_id: str | None = None,
        principals: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        if top_k < 1:
            raise ConfigError("top_k must be >= 1")
        query_tokens = tokenize(text)
        if not query_tokens:
            return []
        with self._lock:
            conn = self._conn()
            query = "SELECT uri, text, metadata_json FROM points"
            params: tuple[Any, ...] = ()
            if source_id is not None:
                query += " WHERE source_id = ?"
                params = (source_id,)
            rows = conn.execute(query, params).fetchall()
        candidates: list[tuple[str, str, dict[str, Any]]] = []
        for row in rows:
            metadata = json.loads(str(row["metadata_json"]))
            if not matches_filters(metadata, filters):
                continue
            if not acl_allows(metadata, principals):
                continue
            candidates.append((str(row["text"]), str(row["uri"]), metadata))
        scores = bm25_scores(
            query_tokens, [tokenize(candidate[0]) for candidate in candidates]
        )
        ranked = [
            (score, candidate)
            for score, candidate in zip(scores, candidates, strict=True)
            if score > 0.0
        ]
        ranked.sort(key=lambda item: (-item[0], item[1][1], item[1][0]))
        return [
            SearchHit(
                text=text_value,
                source_uri=uri,
                metadata=metadata,
                score=float(score),
                keyword_rank=rank,
                score_kind="keyword",
            )
            for rank, (score, (text_value, uri, metadata)) in enumerate(
                ranked[:top_k], start=1
            )
        ]

    def count(self) -> int:
        with self._lock:
            row = self._conn().execute("SELECT COUNT(*) FROM points").fetchone()
        return int(row[0]) if row is not None else 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> SqliteIndex:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class PostgresKnowledgeState:
    """Shared PostgreSQL sidecar state for remote indexes such as Qdrant.

    Stores embedder/chunker metadata, listing fingerprints and the sync-job
    journal in three tables (optional ``postgres`` extra). Pass an instance as
    ``QdrantIndex(..., state_index=PostgresKnowledgeState(dsn))`` or use
    ``state_path="postgresql://..."`` for multi-worker deployments.
    """

    def __init__(
        self,
        dsn: str,
        *,
        schema: str | None = None,
        table_prefix: str = "langtyped_knowledge_",
        setup: bool = True,
    ) -> None:
        if not dsn.strip():
            raise ValueError("PostgresKnowledgeState requires a non-empty DSN")
        if schema is not None and not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", schema):
            raise ValueError("schema must match [A-Za-z_][A-Za-z0-9_]*")
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", table_prefix):
            raise ValueError("table_prefix must match [A-Za-z_][A-Za-z0-9_]*")
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError(
                "PostgresKnowledgeState requires optional dependency 'psycopg'; "
                "install with: pip install 'langtyped[postgres]'"
            ) from exc
        self.dsn = dsn
        self.schema = schema
        self.table_prefix = table_prefix
        self._lock = threading.RLock()
        self._closed = False
        self._conn: Any = psycopg.connect(dsn, autocommit=True, row_factory=dict_row)
        self._metadata = self._table("metadata")
        self._listing = self._table("listing_fingerprints")
        self._jobs = self._table("sync_jobs")
        if setup:
            self.setup()

    def _table(self, name: str) -> str:
        table = f"{self.table_prefix}{name}"
        if self.schema:
            return f'"{self.schema}"."{table}"'
        return f'"{table}"'

    @contextlib.contextmanager
    def _transaction(self) -> Any:
        transaction = getattr(self._conn, "transaction", None)
        if callable(transaction):
            with transaction():
                yield
        else:  # pragma: no cover - minimal fake drivers
            yield

    def setup(self) -> None:
        with self._lock, self._transaction():
            if self.schema:
                self._conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')
            self._conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._metadata} (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._listing} (
                    source_id TEXT NOT NULL,
                    uri TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    PRIMARY KEY (source_id, uri)
                )
                """
            )
            self._conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._jobs} (
                    job_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            index_name = f"{self.table_prefix}idx_sync_jobs_source"
            index_target = (
                f'"{self.schema}"."{index_name}"' if self.schema else f'"{index_name}"'
            )
            self._conn.execute(
                f"CREATE INDEX IF NOT EXISTS {index_target} "
                f"ON {self._jobs}(source_id, started_at)"
            )

    def metadata(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT key, value FROM {self._metadata} ORDER BY key ASC"
            ).fetchall()
        return {str(row["key"]): str(row["value"]) for row in rows}

    def set_metadata(self, values: Mapping[str, str]) -> None:
        items = [(str(key), str(value)) for key, value in values.items()]
        if not items:
            return
        with self._lock, self._transaction():
            for key, value in items:
                self._conn.execute(
                    f"INSERT INTO {self._metadata} (key, value) VALUES (%s, %s) "
                    "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                    (key, value),
                )

    def delete_metadata(self, keys: Sequence[str]) -> None:
        items = [str(key) for key in keys]
        if not items:
            return
        with self._lock:
            self._conn.execute(
                f"DELETE FROM {self._metadata} WHERE key = ANY(%s)", (items,)
            )

    def listing_fingerprints(self, source_id: str) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT uri, fingerprint FROM {self._listing} "
                "WHERE source_id = %s ORDER BY uri ASC",
                (source_id,),
            ).fetchall()
        return {str(row["uri"]): str(row["fingerprint"]) for row in rows}

    def set_listing_fingerprints(
        self, source_id: str, fingerprints: Mapping[str, str]
    ) -> None:
        if not source_id:
            raise ConfigError("source_id must not be empty")
        items = [
            (source_id, str(uri), str(fingerprint))
            for uri, fingerprint in fingerprints.items()
        ]
        with self._lock, self._transaction():
            self._conn.execute(
                f"DELETE FROM {self._listing} WHERE source_id = %s", (source_id,)
            )
            for _source_id, uri, fingerprint in items:
                self._conn.execute(
                    f"INSERT INTO {self._listing} "
                    "(source_id, uri, fingerprint) VALUES (%s, %s, %s)",
                    (source_id, uri, fingerprint),
                )

    def record_job(self, job: SyncJob) -> None:
        payload = json.dumps(job.to_dict(), ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                f"INSERT INTO {self._jobs} "
                "(job_id, source_id, started_at, status, payload_json) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (job_id) DO UPDATE SET "
                "source_id = EXCLUDED.source_id, started_at = EXCLUDED.started_at, "
                "status = EXCLUDED.status, payload_json = EXCLUDED.payload_json",
                (job.job_id, job.source_id, job.started_at, job.status, payload),
            )

    def list_jobs(
        self, source_id: str | None = None, *, limit: int = 50
    ) -> list[SyncJob]:
        if limit < 1:
            raise ConfigError("limit must be >= 1")
        with self._lock:
            if source_id is None:
                rows = self._conn.execute(
                    f"SELECT payload_json FROM {self._jobs} "
                    "ORDER BY started_at DESC, job_id DESC LIMIT %s",
                    (limit,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT payload_json FROM {self._jobs} WHERE source_id = %s "
                    "ORDER BY started_at DESC, job_id DESC LIMIT %s",
                    (source_id, limit),
                ).fetchall()
        jobs: list[SyncJob] = []
        for row in rows:
            raw = row["payload_json"]
            try:
                data = json.loads(str(raw))
            except (TypeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            jobs.append(
                SyncJob(
                    job_id=str(data.get("job_id") or ""),
                    source_id=str(data.get("source_id") or ""),
                    connector=str(data.get("connector") or ""),
                    status=str(data.get("status") or ""),
                    started_at=str(data.get("started_at") or ""),
                    finished_at=str(data.get("finished_at") or ""),
                    duration_ms=float(data.get("duration_ms") or 0.0),
                    documents=int(data.get("documents") or 0),
                    chunks=int(data.get("chunks") or 0),
                    changed=int(data.get("changed") or 0),
                    skipped=int(data.get("skipped") or 0),
                    deleted=int(data.get("deleted") or 0),
                    deleted_documents=int(data.get("deleted_documents") or 0),
                    error=data.get("error"),
                )
            )
        return jobs

    def source_ids(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT DISTINCT source_id FROM {self._listing} ORDER BY source_id ASC"
            ).fetchall()
        return [str(row["source_id"]) for row in rows]

    def delete_source(self, source_id: str) -> int:
        with self._lock, self._transaction():
            listing = self._conn.execute(
                f"DELETE FROM {self._listing} WHERE source_id = %s", (source_id,)
            )
            self._conn.execute(
                f"DELETE FROM {self._jobs} WHERE source_id = %s", (source_id,)
            )
            return int(getattr(listing, "rowcount", 0) or 0)

    def reset(self) -> None:
        with self._lock, self._transaction():
            self._conn.execute(f"DELETE FROM {self._listing}")
            self._conn.execute(f"DELETE FROM {self._metadata}")
            self._conn.execute(f"DELETE FROM {self._jobs}")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def __enter__(self) -> PostgresKnowledgeState:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = [
    "Indexer",
    "MemoryIndex",
    "PostgresKnowledgeState",
    "SqliteIndex",
    "bm25_scores",
]
