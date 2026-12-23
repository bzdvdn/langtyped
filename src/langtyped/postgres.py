"""PostgreSQL integration helpers (optional ``postgres`` extra).

Lazy-imports psycopg and langgraph-checkpoint-postgres only when used.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

from ._extras import require_extra
from .chat.session import PostgresSessionStore
from .state.provenance_postgres import PostgresProvenanceStore
from .tracing.postgres import PostgresTraceStore


@contextmanager
def postgres_checkpointer(
    dsn: str,
    *,
    pipeline: bool = False,
    setup: bool = True,
) -> Iterator[Any]:
    """Open a sync LangGraph ``PostgresSaver`` and run migrations if needed."""
    require_extra("postgres_checkpointer", "psycopg", "postgres")
    require_extra("postgres_checkpointer", "langgraph.checkpoint.postgres", "postgres")
    from langgraph.checkpoint.postgres import PostgresSaver

    with PostgresSaver.from_conn_string(dsn, pipeline=pipeline) as saver:
        if setup:
            saver.setup()
        yield saver


@asynccontextmanager
async def apostgres_checkpointer(
    dsn: str,
    *,
    pipeline: bool = False,
    setup: bool = True,
) -> AsyncIterator[Any]:
    """Open an async LangGraph ``AsyncPostgresSaver`` and run migrations."""
    require_extra("apostgres_checkpointer", "psycopg", "postgres")
    require_extra("apostgres_checkpointer", "langgraph.checkpoint.postgres", "postgres")
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    async with AsyncPostgresSaver.from_conn_string(dsn, pipeline=pipeline) as saver:
        if setup:
            await saver.setup()
        yield saver


__all__ = [
    "PostgresProvenanceStore",
    "PostgresSessionStore",
    "PostgresTraceStore",
    "apostgres_checkpointer",
    "postgres_checkpointer",
]
