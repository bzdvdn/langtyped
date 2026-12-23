"""PostgreSQL sidecar provenance store (optional ``postgres`` extra)."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_identifier(value: str, *, label: str, allow_empty: bool = False) -> str:
    if not value and allow_empty:
        return value
    if not _IDENTIFIER.match(value):
        raise ValueError(f"{label} must match [A-Za-z_][A-Za-z0-9_]* (got {value!r})")
    return value


class PostgresProvenanceStore:
    """PostgreSQL backend with the same contract as SQLite sidecar storage."""

    def __init__(
        self,
        dsn: str,
        *,
        schema: str | None = None,
        table_prefix: str = "langtyped_",
        setup: bool = True,
    ) -> None:
        if not dsn.strip():
            raise ValueError("PostgresProvenanceStore requires a non-empty DSN")
        self.dsn = dsn
        self.schema = _validate_identifier(schema, label="schema") if schema else None
        self.table_prefix = _validate_identifier(
            table_prefix, label="table_prefix", allow_empty=True
        )
        self._lock = threading.RLock()
        self._closed = False
        self._table_name = self._table("provenance_records")
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "PostgresProvenanceStore requires optional dependency 'psycopg'; "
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
        with self._lock, self._conn.cursor() as cur:
            if self.schema:
                cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table_name} (
                    id TEXT PRIMARY KEY,
                    record_json JSONB NOT NULL,
                    thread_id TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f"idx_{self.table_prefix}provenance_created "
                f"ON {self._table_name} (created_at)"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f"idx_{self.table_prefix}provenance_thread "
                f"ON {self._table_name} (thread_id)"
            )

    def put_record(
        self, record: Mapping[str, Any], *, thread_id: str | None = None
    ) -> None:
        record_id = str(record.get("id") or "")
        if not record_id:
            raise ValueError("provenance record requires a non-empty id")
        from psycopg.types.json import Jsonb

        payload = Jsonb(dict(record))
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {self._table_name}
                    (id, record_json, thread_id, created_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (record_id, payload, thread_id, datetime.now(UTC).isoformat()),
            )

    def get_record(self, record_id: str) -> dict[str, Any] | None:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                f"SELECT record_json FROM {self._table_name} WHERE id = %s",
                (str(record_id),),
            )
            row = cur.fetchone()
        if row is None:
            return None
        raw = row["record_json"]
        if isinstance(raw, str):
            import json

            raw = json.loads(raw)
        return dict(raw) if isinstance(raw, Mapping) else None

    def get_records(self, record_ids: Iterable[str]) -> dict[str, dict[str, Any]]:
        ids = list(dict.fromkeys(str(record_id) for record_id in record_ids))
        found: dict[str, dict[str, Any]] = {}
        if not ids:
            return found
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                f"SELECT id, record_json FROM {self._table_name} WHERE id = ANY(%s)",
                (ids,),
            )
            rows = cur.fetchall()
        for row in rows:
            raw = row["record_json"]
            if isinstance(raw, str):
                import json

                raw = json.loads(raw)
            if isinstance(raw, Mapping):
                found[str(row["id"])] = dict(raw)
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
        with self._lock, self._conn.cursor() as cur:
            if max_age_days is not None:
                cutoff = (
                    datetime.now(UTC) - timedelta(days=float(max_age_days))
                ).isoformat()
                cur.execute(
                    f"SELECT id FROM {self._table_name} WHERE created_at < %s",
                    (cutoff,),
                )
                to_delete.update(str(row["id"]) for row in cur.fetchall())
            if keep_last is not None:
                cur.execute(
                    f"SELECT id FROM {self._table_name} "
                    f"ORDER BY created_at DESC, id DESC OFFSET %s",
                    (keep_last,),
                )
                to_delete.update(str(row["id"]) for row in cur.fetchall())
            if to_delete:
                cur.execute(
                    f"DELETE FROM {self._table_name} WHERE id = ANY(%s)",
                    (sorted(to_delete),),
                )
        return len(to_delete)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def __enter__(self) -> PostgresProvenanceStore:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


__all__ = ["PostgresProvenanceStore"]
