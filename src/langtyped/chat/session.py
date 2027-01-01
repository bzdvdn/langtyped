"""Chat session/history stores: in-memory default and optional PostgreSQL."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@runtime_checkable
class ChatSessionStore(Protocol):
    """Persistence contract for chat messages and pending HITL questions."""

    def append(self, session_id: str, item: Mapping[str, Any]) -> None: ...

    def history(self, session_id: str) -> list[dict[str, Any]]: ...

    def clear(self, session_id: str) -> None: ...

    def save_pending(self, thread_id: str, pending: Mapping[str, Any]) -> None: ...

    def load_pending(self, thread_id: str) -> dict[str, Any] | None: ...

    def delete_pending(self, thread_id: str) -> None: ...

    def list_pending(self, session_id: str | None = None) -> list[dict[str, Any]]: ...

    def close(self) -> None: ...


class InMemorySessionStore:
    """Default per-process chat session store (previous ChatAssistant behavior)."""

    def __init__(
        self,
        *,
        max_history_items: int | None = None,
        pending_ttl_seconds: float | None = None,
    ) -> None:
        if max_history_items is not None and max_history_items < 1:
            raise ValueError("max_history_items must be >= 1 or None")
        if pending_ttl_seconds is not None and pending_ttl_seconds <= 0:
            raise ValueError("pending_ttl_seconds must be > 0 or None")
        self.max_history_items = max_history_items
        self.pending_ttl_seconds = pending_ttl_seconds
        self._messages: dict[str, list[dict[str, Any]]] = {}
        self._pending: dict[str, dict[str, Any]] = {}
        self._pending_created: dict[str, str] = {}
        self._lock = threading.RLock()

    def append(self, session_id: str, item: Mapping[str, Any]) -> None:
        with self._lock:
            messages = self._messages.setdefault(session_id, [])
            messages.append(dict(item))
            if (
                self.max_history_items is not None
                and len(messages) > self.max_history_items
            ):
                del messages[: len(messages) - self.max_history_items]

    def history(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._messages.get(session_id, [])]

    def replace_history(
        self, session_id: str, items: Sequence[Mapping[str, Any]]
    ) -> None:
        with self._lock:
            messages = [dict(item) for item in items]
            if (
                self.max_history_items is not None
                and len(messages) > self.max_history_items
            ):
                messages = messages[-self.max_history_items :]
            self._messages[session_id] = messages

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._messages.pop(session_id, None)
            stale = [
                thread_id
                for thread_id, pending in self._pending.items()
                if pending.get("session_id") == session_id
            ]
            for thread_id in stale:
                self._pending.pop(thread_id, None)
                self._pending_created.pop(thread_id, None)

    def _pending_expired_locked(
        self, thread_id: str, now: datetime | None = None
    ) -> bool:
        if self.pending_ttl_seconds is None:
            return False
        created = self._pending_created.get(thread_id)
        if not created:
            return False
        try:
            created_dt = datetime.fromisoformat(created)
        except ValueError:
            return False
        current = now or datetime.now(UTC)
        return (current - created_dt).total_seconds() > self.pending_ttl_seconds

    def _prune_expired_locked(self, now: datetime | None = None) -> int:
        stale = [
            thread_id
            for thread_id in self._pending
            if self._pending_expired_locked(thread_id, now)
        ]
        for thread_id in stale:
            self._pending.pop(thread_id, None)
            self._pending_created.pop(thread_id, None)
        return len(stale)

    def prune_pending(self, now: datetime | None = None) -> int:
        with self._lock:
            return self._prune_expired_locked(now)

    def save_pending(self, thread_id: str, pending: Mapping[str, Any]) -> None:
        with self._lock:
            self._prune_expired_locked()
            self._pending[thread_id] = dict(pending)
            self._pending_created[thread_id] = datetime.now(UTC).isoformat()

    def load_pending(self, thread_id: str) -> dict[str, Any] | None:
        with self._lock:
            if self._pending_expired_locked(thread_id):
                self._pending.pop(thread_id, None)
                self._pending_created.pop(thread_id, None)
                return None
            pending = self._pending.get(thread_id)
            return None if pending is None else dict(pending)

    def delete_pending(self, thread_id: str) -> None:
        with self._lock:
            self._pending.pop(thread_id, None)
            self._pending_created.pop(thread_id, None)

    def list_pending(self, session_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            self._prune_expired_locked()
            items: list[dict[str, Any]] = []
            for thread_id, pending in self._pending.items():
                record = dict(pending)
                if session_id is not None and record.get("session_id") != session_id:
                    continue
                item = {
                    "thread_id": thread_id,
                    **record,
                    "created_at": self._pending_created.get(thread_id, ""),
                }
                items.append(item)
            items.sort(
                key=lambda item: (
                    str(item.get("created_at", "")),
                    str(item["thread_id"]),
                ),
                reverse=True,
            )
            return items

    def close(self) -> None:
        """No-op (kept for symmetric lifecycle with persistent stores)."""


def _validate_identifier(value: str, *, label: str, allow_empty: bool = False) -> str:
    if not value and allow_empty:
        return value
    if not _IDENTIFIER.match(value):
        raise ValueError(f"{label} must match [A-Za-z_][A-Za-z0-9_]* (got {value!r})")
    return value


class PostgresSessionStore:
    """PostgreSQL-backed chat history and pending HITL state.

    Requires the optional ``postgres`` extra (``psycopg``). Tables are
    ``{prefix}chat_messages`` and ``{prefix}chat_pending`` in the optional
    schema (default: public schema, ``table_prefix="langtyped_"``).
    """

    def __init__(
        self,
        dsn: str,
        *,
        schema: str | None = None,
        table_prefix: str = "langtyped_",
        setup: bool = True,
        max_history_items: int | None = None,
        pending_ttl_seconds: float | None = None,
    ) -> None:
        if not dsn.strip():
            raise ValueError("PostgresSessionStore requires a non-empty DSN")
        if max_history_items is not None and max_history_items < 1:
            raise ValueError("max_history_items must be >= 1 or None")
        if pending_ttl_seconds is not None and pending_ttl_seconds <= 0:
            raise ValueError("pending_ttl_seconds must be > 0 or None")
        self.dsn = dsn
        self.max_history_items = max_history_items
        self.pending_ttl_seconds = pending_ttl_seconds
        self.schema = _validate_identifier(schema, label="schema") if schema else None
        self.table_prefix = _validate_identifier(
            table_prefix, label="table_prefix", allow_empty=True
        )
        self._lock = threading.RLock()
        self._closed = False
        self._messages = self._table("chat_messages")
        self._pending = self._table("chat_pending")
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "PostgresSessionStore requires optional dependency 'psycopg'; "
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
                CREATE TABLE IF NOT EXISTS {self._messages} (
                    seq BIGSERIAL PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    item_json JSONB NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f'"{self.table_prefix}idx_chat_messages_session" '
                f"ON {self._messages}(session_id, seq)"
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._pending} (
                    thread_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    pending_json JSONB NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS "
                f'"{self.table_prefix}idx_chat_pending_session" '
                f"ON {self._pending}(session_id)"
            )

    @staticmethod
    def _jsonb(value: Any) -> Any:
        from psycopg.types.json import Jsonb

        return Jsonb(json.loads(json.dumps(value, ensure_ascii=False, default=str)))

    @staticmethod
    def _now() -> str:
        from datetime import UTC, datetime

        return datetime.now(UTC).isoformat()

    def append(self, session_id: str, item: Mapping[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                f"INSERT INTO {self._messages} (session_id, item_json, created_at) "
                "VALUES (%s, %s, %s)",
                (session_id, self._jsonb(dict(item)), self._now()),
            )
            if self.max_history_items is not None:
                self._conn.execute(
                    f"DELETE FROM {self._messages} WHERE session_id = %s AND seq < ("
                    f"SELECT seq FROM {self._messages} WHERE session_id = %s "
                    "ORDER BY seq DESC LIMIT 1 OFFSET %s)",
                    (session_id, session_id, self.max_history_items - 1),
                )

    def history(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT item_json FROM {self._messages} WHERE session_id = %s "
                "ORDER BY seq ASC",
                (session_id,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = row["item_json"]
            if isinstance(item, str):
                try:
                    item = json.loads(item)
                except ValueError:
                    item = {}
            if isinstance(item, dict):
                result.append(dict(item))
        return result

    def replace_history(
        self, session_id: str, items: Sequence[Mapping[str, Any]]
    ) -> None:
        messages = [dict(item) for item in items]
        if (
            self.max_history_items is not None
            and len(messages) > self.max_history_items
        ):
            messages = messages[-self.max_history_items :]
        with self._lock:
            try:
                with self._conn.transaction():
                    self._conn.execute(
                        f"DELETE FROM {self._messages} WHERE session_id = %s",
                        (session_id,),
                    )
                    for item in messages:
                        self._conn.execute(
                            f"INSERT INTO {self._messages} "
                            "(session_id, item_json, created_at) "
                            "VALUES (%s, %s, %s)",
                            (session_id, self._jsonb(item), self._now()),
                        )
            except Exception:
                raise

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._conn.execute(
                f"DELETE FROM {self._messages} WHERE session_id = %s", (session_id,)
            )
            self._conn.execute(
                f"DELETE FROM {self._pending} WHERE session_id = %s", (session_id,)
            )

    def _pending_cutoff(self, now: datetime | None = None) -> str | None:
        if self.pending_ttl_seconds is None:
            return None
        current = now or datetime.now(UTC)
        from datetime import timedelta

        return (current - timedelta(seconds=self.pending_ttl_seconds)).isoformat()

    def prune_pending(self, now: datetime | None = None) -> int:
        cutoff = self._pending_cutoff(now)
        if cutoff is None:
            return 0
        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM {self._pending} WHERE created_at < %s",
                (cutoff,),
            )
            return int(cursor.rowcount or 0)

    def save_pending(self, thread_id: str, pending: Mapping[str, Any]) -> None:
        session_id = str(pending.get("session_id") or "")
        with self._lock:
            self.prune_pending()
            self._conn.execute(
                f"INSERT INTO {self._pending} "
                "(thread_id, session_id, pending_json, created_at) "
                "VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (thread_id) DO UPDATE SET "
                "session_id=excluded.session_id, "
                "pending_json=excluded.pending_json, "
                "created_at=excluded.created_at",
                (
                    thread_id,
                    session_id,
                    self._jsonb(dict(pending)),
                    self._now(),
                ),
            )

    def load_pending(self, thread_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT pending_json, created_at FROM {self._pending} "
                "WHERE thread_id = %s",
                (thread_id,),
            ).fetchone()
        if row is None:
            return None
        cutoff = self._pending_cutoff()
        if cutoff is not None and str(row.get("created_at") or "") < cutoff:
            self.delete_pending(thread_id)
            return None
        value = row["pending_json"]
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return None
        return dict(value) if isinstance(value, dict) else None

    def delete_pending(self, thread_id: str) -> None:
        with self._lock:
            self._conn.execute(
                f"DELETE FROM {self._pending} WHERE thread_id = %s", (thread_id,)
            )

    def list_pending(self, session_id: str | None = None) -> list[dict[str, Any]]:
        self.prune_pending()
        with self._lock:
            if session_id is None:
                rows = self._conn.execute(
                    f"SELECT thread_id, pending_json, created_at "
                    f"FROM {self._pending} ORDER BY created_at DESC, thread_id DESC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    f"SELECT thread_id, pending_json, created_at "
                    f"FROM {self._pending} WHERE session_id = %s "
                    f"ORDER BY created_at DESC, thread_id DESC",
                    (session_id,),
                ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            value = row["pending_json"]
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    value = {}
            if not isinstance(value, dict):
                continue
            items.append(
                {
                    "thread_id": str(row["thread_id"]),
                    **dict(value),
                    "created_at": str(row["created_at"]),
                }
            )
        return items

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def __enter__(self) -> PostgresSessionStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def open_session_store(
    store: Any = None,
    *,
    setup: bool = True,
    max_history_items: int | None = None,
    pending_ttl_seconds: float | None = None,
    **kwargs: Any,
) -> ChatSessionStore:
    """Resolve ``None``/existing store/PostgreSQL DSN to a ChatSessionStore."""
    if store is None:
        return InMemorySessionStore(
            max_history_items=max_history_items,
            pending_ttl_seconds=pending_ttl_seconds,
        )
    if isinstance(store, (str, Path)):
        target = str(store)
        if target.startswith(("postgresql://", "postgres://")):
            return PostgresSessionStore(
                target,
                setup=setup,
                max_history_items=max_history_items,
                pending_ttl_seconds=pending_ttl_seconds,
                **kwargs,
            )
        if kwargs or max_history_items is not None or pending_ttl_seconds is not None:
            raise TypeError("session_store string must be a PostgreSQL DSN")
        raise TypeError(
            "session_store string must be a postgresql:// or postgres:// DSN; "
            "pass a ChatSessionStore instance for custom backends"
        )
    if isinstance(store, ChatSessionStore):
        return store
    raise TypeError(
        "session_store must be a ChatSessionStore, PostgreSQL DSN or None, "
        f"got {type(store).__name__}"
    )


__all__ = [
    "ChatSessionStore",
    "InMemorySessionStore",
    "PostgresSessionStore",
    "open_session_store",
]
