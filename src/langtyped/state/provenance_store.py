"""Durable sidecar storage for content-addressed provenance records.

Sidecar mode keeps checkpoints small: nodes write deterministic derivation
records to a :class:`ProvenanceStore` and the graph state carries only a tiny
ledger of committed record heads. Records are content-addressed including their
parent heads, so retries and crashes before a checkpoint commit are safe:
orphan records are simply never referenced by a committed ledger.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..hashing import canonical_json


@runtime_checkable
class ProvenanceStore(Protocol):
    """Storage contract for sidecar provenance records."""

    def put_record(
        self, record: Mapping[str, Any], *, thread_id: str | None = None
    ) -> None: ...

    def get_record(self, record_id: str) -> dict[str, Any] | None: ...

    def get_records(self, record_ids: Iterable[str]) -> dict[str, dict[str, Any]]: ...

    def prune(
        self,
        *,
        max_age_days: float | None = None,
        keep_last: int | None = None,
    ) -> int: ...

    def close(self) -> None: ...


class ProvenanceSidecar:
    """Annotation metadata selecting sidecar provenance with a concrete store."""

    __slots__ = ("store",)

    def __init__(self, store: ProvenanceStore) -> None:
        self.store = store

    def __repr__(self) -> str:
        return f"ProvenanceSidecar({self.store!r})"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class SqliteProvenanceStore:
    """Local-first SQLite sidecar store (stdlib only, thread-safe)."""

    def __init__(self, path: str | Path = "langtyped_provenance.db") -> None:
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
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS provenance_records (
                    id TEXT PRIMARY KEY,
                    record_json TEXT NOT NULL,
                    thread_id TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_provenance_created
                    ON provenance_records(created_at);
                CREATE INDEX IF NOT EXISTS idx_provenance_thread
                    ON provenance_records(thread_id);
                """
            )
            self._conn.commit()

    def put_record(
        self, record: Mapping[str, Any], *, thread_id: str | None = None
    ) -> None:
        record_id = str(record.get("id") or "")
        if not record_id:
            raise ValueError("provenance record requires a non-empty id")
        payload = canonical_json(dict(record))
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO provenance_records "
                "(id, record_json, thread_id, created_at) VALUES (?, ?, ?, ?)",
                (record_id, payload, thread_id, _now_iso()),
            )
            self._conn.commit()

    @staticmethod
    def _decode(raw: Any) -> dict[str, Any] | None:
        if raw is None:
            return None
        try:
            decoded = json.loads(raw)
        except (TypeError, ValueError):
            return None
        return decoded if isinstance(decoded, dict) else None

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_json FROM provenance_records WHERE id = ?",
                (str(record_id),),
            ).fetchone()
        if row is None:
            return None
        return self._decode(row["record_json"])

    def get_records(self, record_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(str(record_id) for record_id in record_ids))
        found: dict[str, dict[str, Any]] = {}
        with self._lock:
            for start in range(0, len(ids), 400):
                batch = ids[start : start + 400]
                if not batch:
                    continue
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT id, record_json FROM provenance_records "
                    f"WHERE id IN ({placeholders})",
                    batch,
                ).fetchall()
                for row in rows:
                    record = self._decode(row["record_json"])
                    if record is not None:
                        found[str(row["id"])] = record
        return found

    def prune(
        self,
        *,
        max_age_days: float | None = None,
        keep_last: int | None = None,
    ) -> int:
        if max_age_days is None and keep_last is None:
            raise ValueError("prune() requires max_age_days or keep_last")
        if max_age_days is not None and max_age_days <= 0:
            raise ValueError("max_age_days must be > 0")
        if keep_last is not None and keep_last < 0:
            raise ValueError("keep_last must be >= 0")
        to_delete: set[str] = set()
        with self._lock:
            if max_age_days is not None:
                cutoff = (
                    datetime.now(UTC) - timedelta(days=float(max_age_days))
                ).isoformat()
                rows = self._conn.execute(
                    "SELECT id FROM provenance_records WHERE created_at < ?",
                    (cutoff,),
                ).fetchall()
                to_delete.update(str(row["id"]) for row in rows)
            if keep_last is not None:
                rows = self._conn.execute(
                    "SELECT id FROM provenance_records "
                    "ORDER BY created_at DESC, id DESC LIMIT -1 OFFSET ?",
                    (keep_last,),
                ).fetchall()
                to_delete.update(str(row["id"]) for row in rows)
            if to_delete:
                ids = sorted(to_delete)
                for start in range(0, len(ids), 400):
                    batch = ids[start : start + 400]
                    placeholders = ",".join("?" for _ in batch)
                    self._conn.execute(
                        f"DELETE FROM provenance_records WHERE id IN ({placeholders})",
                        batch,
                    )
                self._conn.commit()
        return len(to_delete)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def __enter__(self) -> SqliteProvenanceStore:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def open_provenance_store(
    store: ProvenanceStore | str | Path,
) -> ProvenanceStore:
    """Return a usable store; DSNs map to PostgreSQL, other strings to SQLite."""
    if isinstance(store, (str, Path)):
        text = str(store)
        if text.startswith(("postgresql://", "postgres://")):
            from .provenance_postgres import PostgresProvenanceStore

            return PostgresProvenanceStore(text)
        return SqliteProvenanceStore(text)
    if isinstance(store, ProvenanceStore):
        return store
    raise TypeError(
        "provenance_store must be a ProvenanceStore, SQLite path or PostgreSQL DSN"
    )


def load_sidecar_records(
    store: ProvenanceStore,
    heads: Iterable[str],
    *,
    strict: bool = True,
    max_records: int = 65536,
) -> list[dict[str, Any]]:
    """Load all sidecar records reachable from committed ``heads`` via parents."""
    pending = [str(head) for head in heads if str(head)]
    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    while pending:
        batch = list(dict.fromkeys(item for item in pending if item not in seen))
        pending = []
        if not batch:
            break
        found = store.get_records(batch)
        missing = [item for item in batch if item not in found]
        if missing and strict:
            raise KeyError(f"provenance record not found in store: {missing[0]}")
        for record_id in batch:
            record = found.get(record_id)
            if record is None:
                continue
            seen.add(record_id)
            records.append(record)
            if len(records) > max_records:
                raise ValueError(f"provenance graph exceeds max_records={max_records}")
            parents = record.get("parents") or []
            if isinstance(parents, (list, tuple)):
                pending.extend(
                    str(parent) for parent in parents if str(parent) not in seen
                )
    return records


__all__ = [
    "ProvenanceSidecar",
    "ProvenanceStore",
    "SqliteProvenanceStore",
    "load_sidecar_records",
    "open_provenance_store",
]
