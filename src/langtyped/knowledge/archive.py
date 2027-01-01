"""Full-document archive for exact reads and citation resolution.

The vector index stores chunks; this archive keeps complete ``Document``
objects (sections + metadata) by ``(source_id, uri)``. It is opt-in: pass
``archive=`` to :class:`~langtyped.knowledge.KnowledgeBase` and changed
documents are persisted during ingestion, with stale documents reconciled.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .errors import ConfigError
from .models import Document, Section

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_SQLITE_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS archived_documents (
        source_id  TEXT NOT NULL,
        uri        TEXT NOT NULL,
        title      TEXT NOT NULL,
        sections   TEXT NOT NULL,
        metadata   TEXT NOT NULL DEFAULT '{}',
        updated_at TEXT NOT NULL,
        PRIMARY KEY (source_id, uri)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS archived_documents_uri
        ON archived_documents(uri)
    """,
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _validate_schema(schema: str | None) -> str | None:
    if schema is None:
        return None
    if not _IDENTIFIER.match(schema):
        raise ValueError(f"schema must match [A-Za-z_][A-Za-z0-9_]* (got {schema!r})")
    return schema


def _row_to_document(row: Sequence[object]) -> Document:
    uri, title, raw_sections, *rest = row
    sections: tuple[Section, ...]
    if isinstance(raw_sections, str):
        try:
            values = json.loads(raw_sections)
        except json.JSONDecodeError:
            values = []
    elif isinstance(raw_sections, (list, tuple)):
        values = list(raw_sections)
    else:
        values = []
    sections = tuple(
        Section(**item) if isinstance(item, Mapping) else Section.model_validate(item)
        for item in values
        if isinstance(item, (Mapping, str))
    )
    raw_metadata = rest[0] if rest else None
    if isinstance(raw_metadata, str):
        try:
            metadata = json.loads(raw_metadata)
        except json.JSONDecodeError:
            metadata = {}
    elif isinstance(raw_metadata, Mapping):
        metadata = dict(raw_metadata)
    else:
        metadata = {}
    return Document(
        uri=str(uri),
        title=str(title),
        sections=sections,
        metadata=metadata if isinstance(metadata, dict) else {},
    )


@runtime_checkable
class DocumentArchive(Protocol):
    """Full extracted documents by ``(source_id, uri)``."""

    async def put(self, source_id: str, document: Document) -> None: ...

    async def get(
        self, uri: str, *, source_id: str | None = None
    ) -> Document | None: ...

    async def get_text(
        self, uri: str, *, source_id: str | None = None
    ) -> str | None: ...

    async def list_documents(self, source_id: str | None = None) -> list[Document]: ...

    async def reconcile(self, source_id: str, uris: Collection[str]) -> None: ...

    async def aclose(self) -> None: ...


class SqliteDocumentArchive:
    """A single-file SQLite archive; zero infrastructure, transactional writes."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else self.default_path()
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._ensure_schema()

    @staticmethod
    def default_path() -> Path:
        return Path(".langtyped") / "knowledge" / "documents.sqlite3"

    def _connect(self) -> sqlite3.Connection:
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.path), check_same_thread=False)
        connection.executescript(";".join(_SQLITE_SCHEMA))
        columns = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(archived_documents)")
        }
        if "metadata" not in columns:
            connection.execute(
                "ALTER TABLE archived_documents "
                "ADD COLUMN metadata TEXT NOT NULL DEFAULT '{}'"
            )
        return connection

    def _get_connection(self) -> sqlite3.Connection:
        with self._lock:
            if self._connection is None:
                self._connection = self._connect()
            return self._connection

    def _ensure_schema(self) -> None:
        self._get_connection()

    # ---------------------------------------------------------------- writes
    async def put(self, source_id: str, document: Document) -> None:
        await asyncio.to_thread(self.put_sync, source_id, document)

    def put_sync(self, source_id: str, document: Document) -> None:
        if not source_id.strip():
            raise ConfigError("archive source_id must not be empty")
        sections = json.dumps(
            [section.model_dump(mode="json") for section in document.sections],
            ensure_ascii=False,
        )
        metadata = json.dumps(document.metadata, ensure_ascii=False, default=str)
        connection = self._get_connection()
        with self._lock, connection:
            connection.execute(
                """
                INSERT INTO archived_documents
                    (source_id, uri, title, sections, metadata, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id, uri) DO UPDATE SET
                    title = excluded.title,
                    sections = excluded.sections,
                    metadata = excluded.metadata,
                    updated_at = excluded.updated_at
                """,
                (
                    source_id,
                    document.uri,
                    document.title,
                    sections,
                    metadata,
                    _now(),
                ),
            )

    async def put_many(self, source_id: str, documents: Sequence[Document]) -> None:
        await asyncio.to_thread(self.put_many_sync, source_id, list(documents))

    def put_many_sync(self, source_id: str, documents: Sequence[Document]) -> None:
        for document in documents:
            self.put_sync(source_id, document)

    async def reconcile(self, source_id: str, uris: Collection[str]) -> None:
        await asyncio.to_thread(self.reconcile_sync, source_id, set(uris))

    def reconcile_sync(self, source_id: str, uris: Collection[str]) -> None:
        connection = self._get_connection()
        keep = set(uris)
        with self._lock, connection:
            previous = {
                str(row[0])
                for row in connection.execute(
                    "SELECT uri FROM archived_documents WHERE source_id = ?",
                    (source_id,),
                )
            }
            for stale in previous - keep:
                connection.execute(
                    "DELETE FROM archived_documents WHERE source_id = ? AND uri = ?",
                    (source_id, stale),
                )

    async def delete(self, uri: str, *, source_id: str | None = None) -> bool:
        return await asyncio.to_thread(self.delete_sync, uri, source_id)

    def delete_sync(self, uri: str, source_id: str | None = None) -> bool:
        connection = self._get_connection()
        with self._lock, connection:
            if source_id is None:
                cursor = connection.execute(
                    "DELETE FROM archived_documents WHERE uri = ?", (uri,)
                )
            else:
                cursor = connection.execute(
                    "DELETE FROM archived_documents WHERE source_id = ? AND uri = ?",
                    (source_id, uri),
                )
            return bool(cursor.rowcount)

    # ----------------------------------------------------------------- reads
    async def get(self, uri: str, *, source_id: str | None = None) -> Document | None:
        return await asyncio.to_thread(self.get_sync, uri, source_id)

    def get_sync(self, uri: str, source_id: str | None = None) -> Document | None:
        connection = self._get_connection()
        with self._lock:
            if source_id is None:
                row = connection.execute(
                    "SELECT uri, title, sections, metadata "
                    "FROM archived_documents "
                    "WHERE uri = ? ORDER BY source_id LIMIT 1",
                    (uri,),
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT uri, title, sections, metadata "
                    "FROM archived_documents "
                    "WHERE source_id = ? AND uri = ?",
                    (source_id, uri),
                ).fetchone()
        return _row_to_document(row) if row is not None else None

    async def get_text(self, uri: str, *, source_id: str | None = None) -> str | None:
        document = await self.get(uri, source_id=source_id)
        return document.to_text() if document is not None else None

    def get_text_sync(self, uri: str, source_id: str | None = None) -> str | None:
        document = self.get_sync(uri, source_id)
        return document.to_text() if document is not None else None

    async def list_documents(self, source_id: str | None = None) -> list[Document]:
        return await asyncio.to_thread(self.list_documents_sync, source_id)

    def list_documents_sync(self, source_id: str | None = None) -> list[Document]:
        connection = self._get_connection()
        with self._lock:
            if source_id is None:
                rows = connection.execute(
                    "SELECT uri, title, sections, metadata "
                    "FROM archived_documents ORDER BY source_id, uri"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT uri, title, sections, metadata "
                    "FROM archived_documents WHERE source_id = ? ORDER BY uri",
                    (source_id,),
                ).fetchall()
        return [_row_to_document(row) for row in rows]

    async def count(self, source_id: str | None = None) -> int:
        connection = self._get_connection()
        with self._lock:
            if source_id is None:
                row = connection.execute(
                    "SELECT COUNT(*) FROM archived_documents"
                ).fetchone()
            else:
                row = connection.execute(
                    "SELECT COUNT(*) FROM archived_documents WHERE source_id = ?",
                    (source_id,),
                ).fetchone()
        return int(row[0]) if row is not None else 0

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close_sync)

    def close_sync(self) -> None:
        with self._lock:
            connection = self._connection
            self._connection = None
            if connection is not None:
                connection.close()

    def close(self) -> None:
        self.close_sync()

    def __enter__(self) -> SqliteDocumentArchive:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class InMemoryDocumentArchive:
    """Process-local archive useful for tests and single-process apps."""

    def __init__(self) -> None:
        self._documents: dict[tuple[str, str], Document] = {}
        self._lock = threading.RLock()

    async def put(self, source_id: str, document: Document) -> None:
        if not source_id.strip():
            raise ConfigError("archive source_id must not be empty")
        with self._lock:
            self._documents[(source_id, document.uri)] = document.model_copy(deep=True)

    async def get(self, uri: str, *, source_id: str | None = None) -> Document | None:
        with self._lock:
            if source_id is not None:
                value = self._documents.get((source_id, uri))
                return value.model_copy(deep=True) if value is not None else None
            for (_source, _uri), value in self._documents.items():
                if _uri == uri:
                    return value.model_copy(deep=True)
            return None

    async def get_text(self, uri: str, *, source_id: str | None = None) -> str | None:
        document = await self.get(uri, source_id=source_id)
        return document.to_text() if document is not None else None

    async def list_documents(self, source_id: str | None = None) -> list[Document]:
        with self._lock:
            items = [
                (source, uri, doc)
                for (source, uri), doc in self._documents.items()
                if source_id is None or source == source_id
            ]
        items.sort(key=lambda item: (item[0], item[1]))
        return [doc.model_copy(deep=True) for _source, _uri, doc in items]

    async def reconcile(self, source_id: str, uris: Collection[str]) -> None:
        keep = set(uris)
        with self._lock:
            for key in list(self._documents):
                if key[0] == source_id and key[1] not in keep:
                    del self._documents[key]

    async def delete(self, uri: str, *, source_id: str | None = None) -> bool:
        removed = False
        with self._lock:
            for key in list(self._documents):
                if key[1] == uri and (source_id is None or key[0] == source_id):
                    del self._documents[key]
                    removed = True
        return removed

    async def count(self, source_id: str | None = None) -> int:
        with self._lock:
            return sum(
                1
                for source, _uri in self._documents
                if source_id is None or source == source_id
            )

    async def aclose(self) -> None:
        return None


class PostgresDocumentArchive:
    """Shared PostgreSQL archive for worker fleets (optional ``postgres`` extra)."""

    _SCHEMA = (
        """
        CREATE TABLE IF NOT EXISTS archived_documents (
            source_id  TEXT NOT NULL,
            uri        TEXT NOT NULL,
            title      TEXT NOT NULL,
            sections   JSONB NOT NULL,
            metadata   JSONB NOT NULL DEFAULT '{}'::jsonb,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (source_id, uri)
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS archived_documents_uri
            ON archived_documents(uri)
        """,
        """
        ALTER TABLE archived_documents
            ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb
        """,
    )

    def __init__(self, dsn: str, *, schema: str | None = "public") -> None:
        if not dsn.strip():
            raise ValueError("PostgresDocumentArchive requires a non-empty DSN")
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "PostgresDocumentArchive requires optional dependency 'psycopg'; "
                "install with: pip install 'langtyped[postgres]'"
            ) from exc
        self._psycopg = psycopg
        self.dsn = dsn
        self.schema = _validate_schema(schema)
        self._ensure_schema()

    def _table(self) -> str:
        return (
            f'"{self.schema}"."archived_documents"'
            if self.schema
            else "archived_documents"
        )

    def _connect(self) -> Any:
        return self._psycopg.connect(self.dsn)

    def _ensure_schema(self) -> None:
        connection = self._connect()
        table = self._table()
        statements = (
            f"""
            CREATE TABLE IF NOT EXISTS {table} (
                source_id  TEXT NOT NULL,
                uri        TEXT NOT NULL,
                title      TEXT NOT NULL,
                sections   JSONB NOT NULL,
                metadata   JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (source_id, uri)
            )
            """,
            f"""
            CREATE INDEX IF NOT EXISTS archived_documents_uri
                ON {table}(uri)
            """,
            f"""
            ALTER TABLE {table}
                ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
            """,
        )
        try:
            with connection.cursor() as cursor:
                if self.schema:
                    cursor.execute(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"')
                for statement in statements:
                    cursor.execute(statement)
            connection.commit()
        finally:
            connection.close()

    async def put(self, source_id: str, document: Document) -> None:
        await asyncio.to_thread(self.put_sync, source_id, document)

    def put_sync(self, source_id: str, document: Document) -> None:
        import psycopg.types.json

        sections = [section.model_dump(mode="json") for section in document.sections]
        metadata = dict(document.metadata)
        connection = self._connect()
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    f"""
                    INSERT INTO {self._table()}
                        (source_id, uri, title, sections, metadata, updated_at)
                    VALUES (%s, %s, %s, %s, %s, now())
                    ON CONFLICT(source_id, uri) DO UPDATE SET
                        title = EXCLUDED.title,
                        sections = EXCLUDED.sections,
                        metadata = EXCLUDED.metadata,
                        updated_at = now()
                    """,
                    (
                        source_id,
                        document.uri,
                        document.title,
                        psycopg.types.json.Jsonb(sections),
                        psycopg.types.json.Jsonb(metadata),
                    ),
                )
            connection.commit()
        finally:
            connection.close()

    async def get(self, uri: str, *, source_id: str | None = None) -> Document | None:
        return await asyncio.to_thread(self.get_sync, uri, source_id)

    def get_sync(self, uri: str, source_id: str | None = None) -> Document | None:
        connection = self._connect()
        try:
            with connection.cursor() as cursor:
                if source_id is None:
                    cursor.execute(
                        f"SELECT uri, title, sections, metadata "
                        f"FROM {self._table()} WHERE uri = %s "
                        "ORDER BY source_id LIMIT 1",
                        (uri,),
                    )
                else:
                    cursor.execute(
                        f"SELECT uri, title, sections, metadata "
                        f"FROM {self._table()} WHERE source_id = %s AND uri = %s",
                        (source_id, uri),
                    )
                row = cursor.fetchone()
        finally:
            connection.close()
        return _row_to_document(row) if row is not None else None

    async def get_text(self, uri: str, *, source_id: str | None = None) -> str | None:
        document = await self.get(uri, source_id=source_id)
        return document.to_text() if document is not None else None

    async def list_documents(self, source_id: str | None = None) -> list[Document]:
        return await asyncio.to_thread(self.list_documents_sync, source_id)

    def list_documents_sync(self, source_id: str | None = None) -> list[Document]:
        connection = self._connect()
        try:
            with connection.cursor() as cursor:
                if source_id is None:
                    cursor.execute(
                        f"SELECT uri, title, sections, metadata "
                        f"FROM {self._table()} ORDER BY source_id, uri"
                    )
                else:
                    cursor.execute(
                        f"SELECT uri, title, sections, metadata "
                        f"FROM {self._table()} WHERE source_id = %s ORDER BY uri",
                        (source_id,),
                    )
                rows = cursor.fetchall()
        finally:
            connection.close()
        return [_row_to_document(row) for row in rows]

    async def reconcile(self, source_id: str, uris: Collection[str]) -> None:
        await asyncio.to_thread(self.reconcile_sync, source_id, set(uris))

    def reconcile_sync(self, source_id: str, uris: Collection[str]) -> None:
        keep = list(set(uris))
        connection = self._connect()
        try:
            with connection.cursor() as cursor:
                if keep:
                    cursor.execute(
                        f"DELETE FROM {self._table()} "
                        "WHERE source_id = %s AND NOT (uri = ANY(%s))",
                        (source_id, keep),
                    )
                else:
                    cursor.execute(
                        f"DELETE FROM {self._table()} WHERE source_id = %s",
                        (source_id,),
                    )
            connection.commit()
        finally:
            connection.close()

    async def aclose(self) -> None:
        return None

    def close_sync(self) -> None:
        return None


class ArchiveDocumentStore:
    """Async flat read adapter over a :class:`DocumentArchive`."""

    def __init__(self, archive: DocumentArchive) -> None:
        self.archive = archive

    async def get_document(self, document_id: str) -> Document | None:
        return await self.archive.get(document_id)

    async def list_documents(self, source: str | None = None) -> list[Document]:
        return await self.archive.list_documents(source)

    async def get_documents(self, modified_since: str | None = None) -> list[Document]:
        del modified_since
        return await self.list_documents()

    async def put_document(self, source: str, document: Document) -> None:
        await self.archive.put(source, document)

    async def aclose(self) -> None:
        await self.archive.aclose()


def build_document_archive(
    settings: Any = None,
    *,
    path: str | Path | None = None,
    dsn: str | None = None,
    schema: str | None = "public",
) -> DocumentArchive:
    """Open a Postgres archive when configured, SQLite otherwise.

    ``settings`` may expose ``ai_meta_url``/``postgres_dsn`` and
    ``checkpoint_dir``. Explicit ``dsn=``/``path=`` keyword arguments win.
    """
    if settings is not None:
        for name in ("ai_meta_url", "postgres_dsn", "trace_store_dsn"):
            value = (
                settings.get(name)
                if isinstance(settings, Mapping)
                else getattr(settings, name, None)
            )
            if dsn is None and isinstance(value, str) and value.strip():
                dsn = value
        if path is None:
            checkpoint = (
                settings.get("checkpoint_dir")
                if isinstance(settings, Mapping)
                else getattr(settings, "checkpoint_dir", None)
            )
            if checkpoint:
                path = Path(str(checkpoint)) / "documents.sqlite3"
    if dsn:
        return PostgresDocumentArchive(dsn, schema=schema)
    return SqliteDocumentArchive(path)


def build_archive_document_store(
    settings: Any = None,
    *,
    path: str | Path | None = None,
    dsn: str | None = None,
    schema: str | None = "public",
) -> ArchiveDocumentStore:
    return ArchiveDocumentStore(
        build_document_archive(settings, path=path, dsn=dsn, schema=schema)
    )


__all__ = [
    "ArchiveDocumentStore",
    "DocumentArchive",
    "InMemoryDocumentArchive",
    "PostgresDocumentArchive",
    "SqliteDocumentArchive",
    "build_archive_document_store",
    "build_document_archive",
]
