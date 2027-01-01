"""Aggregated tool-run records for timed tool calls inside a trace."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

from .serialize import to_jsonable


@dataclass(frozen=True)
class ToolRun:
    """One tool execution aggregate collected during a traced turn/task."""

    name: str
    duration_ms: float
    status: str = "success"
    input: Any = None
    output: Any = None
    error: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    step: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tool(self) -> str:
        """Alias used by tool-loop callers."""
        return self.name

    @property
    def ok(self) -> bool:
        return self.status == "success"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tool": self.tool,
            "ok": self.ok,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "input": to_jsonable(self.input),
            "output": to_jsonable(self.output),
            "error": self.error,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "step": self.step,
            "metadata": to_jsonable(self.metadata),
        }


class ToolRunLog:
    """Thread-safe per-task collection of :class:`ToolRun` records."""

    def __init__(self) -> None:
        self._runs: list[ToolRun] = []
        self._lock = threading.RLock()

    def record(self, run: ToolRun) -> None:
        with self._lock:
            self._runs.append(run)

    @property
    def runs(self) -> tuple[ToolRun, ...]:
        with self._lock:
            return tuple(self._runs)

    def snapshot(self) -> list[ToolRun]:
        with self._lock:
            return list(self._runs)

    def __len__(self) -> int:
        with self._lock:
            return len(self._runs)

    def __iter__(self) -> Iterator[ToolRun]:
        return iter(self.snapshot())


_TOOL_RUN_LOG: ContextVar[ToolRunLog | None] = ContextVar(
    "langtyped_tool_run_log", default=None
)


@contextmanager
def collect_tool_runs() -> Iterator[ToolRunLog]:
    """Collect aggregated ``ToolRun`` records for tool calls in this context.

    Works for both LangChain callback tool spans and ``@traced(kind="tool")``
    / ``span(..., kind="tool")`` calls. The log is scoped to the current async
    task/context and is safe across callback threads.
    """
    log = ToolRunLog()
    token: Token[ToolRunLog | None] = _TOOL_RUN_LOG.set(log)
    try:
        yield log
    finally:
        _TOOL_RUN_LOG.reset(token)


def current_tool_run_log() -> ToolRunLog | None:
    return _TOOL_RUN_LOG.get()


def current_tool_runs() -> list[ToolRun]:
    """Return a snapshot of tool runs collected in the current context."""
    log = _TOOL_RUN_LOG.get()
    return log.snapshot() if log is not None else []


def record_tool_run(run: ToolRun) -> None:
    """Append a run to the active collector (no-op when none is active)."""
    log = _TOOL_RUN_LOG.get()
    if log is not None:
        log.record(run)


__all__ = [
    "ToolRun",
    "ToolRunLog",
    "collect_tool_runs",
    "current_tool_run_log",
    "current_tool_runs",
    "record_tool_run",
]
