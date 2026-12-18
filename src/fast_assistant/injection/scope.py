"""Per-run resource scope and ContextVar plumbing."""

from __future__ import annotations

import contextvars
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RunScope:
    """State shared by all nodes of one run: overrides and factory cache."""

    overrides: dict[Any, Any] = field(default_factory=dict)
    cache: dict[Any, Any] = field(default_factory=dict)


_ACTIVE_SCOPE: contextvars.ContextVar[RunScope | None] = contextvars.ContextVar(
    "fast_assistant_run_scope", default=None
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
        _ACTIVE_SCOPE.reset(token)


def current_scope() -> RunScope | None:
    return _ACTIVE_SCOPE.get()


__all__ = ["RunScope", "current_scope", "resource_scope"]
