"""Convert saved traces into eval cases for regression datasets and gates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..tracing.serialize import to_jsonable
from ..tracing.store import open_trace_store
from .cases import EvalCase
from .runner import extract_value

_UNSET = object()


def _trace_tags(raw: Any) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    tags: list[str] = []
    for item in raw:
        tag = item.get("tag") if isinstance(item, Mapping) else item
        if isinstance(tag, str) and tag:
            tags.append(tag)
    return tags


def trace_to_case(
    trace: Mapping[str, Any],
    *,
    case_id: str | None = None,
    input: Any = _UNSET,
    expected: Any = _UNSET,
    input_selector: Any = None,
    expected_selector: Any = None,
    tags: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> EvalCase:
    """Build an :class:`EvalCase` from a trace dict.

    Defaults use ``trace["input"]`` and ``trace["output"]``; selectors use the
    same rules as :func:`langtyped.extract_value`. Trace review tags are
    carried over, and trace id/name/status/thread/session are stored in
    metadata. Explicit ``input``/``expected`` override trace payloads.
    """
    trace_id = str(trace.get("id") or "")
    if input is _UNSET:
        raw_input = trace.get("input")
        input_value = (
            extract_value(raw_input, input_selector)
            if input_selector is not None
            else raw_input
        )
    else:
        input_value = input
    if expected is _UNSET:
        raw_expected = trace.get("output")
        expected_value = (
            extract_value(raw_expected, expected_selector)
            if expected_selector is not None
            else raw_expected
        )
    else:
        expected_value = expected

    merged_tags = tuple(
        dict.fromkeys([*_trace_tags(trace.get("tags")), *map(str, tags)])
    )
    meta: dict[str, Any] = {
        "source": "trace",
        "trace_id": trace_id,
        "trace_name": trace.get("name"),
        "trace_status": trace.get("status"),
        "thread_id": trace.get("thread_id"),
        "session_id": trace.get("session_id"),
    }
    if trace.get("duration_ms") is not None:
        meta["duration_ms"] = trace.get("duration_ms")
    meta.update(dict(metadata or {}))
    resolved_id = case_id or (f"trace-{trace_id[:8]}" if trace_id else "trace-case")
    return EvalCase(
        id=resolved_id,
        input=input_value,
        expected=expected_value,
        metadata=to_jsonable(meta),
        tags=merged_tags,
    )


def load_trace_case(
    store: Any,
    trace_id: str,
    **kwargs: Any,
) -> EvalCase:
    """Load one trace from a TraceStore/PostgreSQL DSN and convert to EvalCase."""
    opened = isinstance(store, (str, Path))
    trace_store = open_trace_store(store)
    try:
        trace = trace_store.get_trace(trace_id, span_limit=0)
    finally:
        if opened:
            trace_store.close()
    if trace is None:
        raise KeyError(f"trace not found: {trace_id}")
    return trace_to_case(trace, **kwargs)


__all__ = ["load_trace_case", "trace_to_case"]
