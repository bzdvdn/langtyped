"""Per-run resource scope and ContextVar plumbing."""

from __future__ import annotations

import contextvars
import inspect
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunScope:
    """State shared by all nodes of one run: overrides, cache and cleanups."""

    overrides: dict[Any, Any] = field(default_factory=dict)
    cache: dict[Any, Any] = field(default_factory=dict)
    cleanups: list[Callable[[], Any]] = field(default_factory=list)
    #: Values/runners currently being resolved (cycle detection for providers).
    resolving: set[Any] = field(default_factory=set)


_ACTIVE_SCOPE: contextvars.ContextVar[RunScope | None] = contextvars.ContextVar(
    "langtyped_run_scope", default=None
)


@contextmanager
def resource_scope(
    overrides: Mapping[Any, Any] | None = None,
) -> Iterator[RunScope]:
    """Open a per-run scope with overrides and run-scoped factory cache.

    ``TracedGraph`` opens one automatically; use this context manager when
    invoking a raw compiled LangGraph graph yourself.
    """
    scope = RunScope(overrides=dict(overrides or {}))
    token = _ACTIVE_SCOPE.set(scope)
    try:
        yield scope
    finally:
        try:
            for cleanup in reversed(scope.cleanups):
                result = cleanup()
                if inspect.isawaitable(result):
                    close = getattr(result, "close", None)
                    if callable(close):
                        close()
                    raise RuntimeError(
                        "async dependency cleanup requires aresource_scope()"
                    )
        finally:
            _ACTIVE_SCOPE.reset(token)


@asynccontextmanager
async def aresource_scope(
    overrides: Mapping[Any, Any] | None = None,
) -> AsyncIterator[RunScope]:
    """Async run scope that awaits async generator dependency cleanup."""
    scope = RunScope(overrides=dict(overrides or {}))
    token = _ACTIVE_SCOPE.set(scope)
    try:
        yield scope
    finally:
        try:
            for cleanup in reversed(scope.cleanups):
                result = cleanup()
                if inspect.isawaitable(result):
                    await result
        finally:
            _ACTIVE_SCOPE.reset(token)


def current_scope() -> RunScope | None:
    return _ACTIVE_SCOPE.get()


__all__ = ["RunScope", "aresource_scope", "current_scope", "resource_scope"]
