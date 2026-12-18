"""Configurable trace-table columns: pull a field out of trace/span payloads.

A ``TraceColumn`` names a column for the traces table and where its value
comes from: the trace input/output/metadata itself, or a matching span's
input/output/metadata with a dotted path into the JSON value.

    TraceColumn(label="Question", span="route", field="message.text", direction="input")
    TraceColumn(label="Intent", span="route", field="domain", direction="output")
    TraceColumn(label="Reply", field="reply", direction="output")
    TraceColumn(label="Tool", kind="tool", field="order_id", direction="input")

For teams porting reactifact configurations, the mapping is:

- reactifact ``agent=`` -> fast_assistant ``span=`` (the node/span name),
- reactifact artifact ``type=`` -> fast_assistant ``kind=`` (``node``, ``llm``,
  ``tool``, ``retriever``, ``embedding``, ``index``),
- reactifact artifact JSON path/direction -> ``field=`` over
  ``input`` / ``output`` / ``metadata``,
- reactifact ``scope="run"`` -> ``scope="trace"`` (``"run"`` is accepted as
  an alias), while ``scope="session"`` works the same across a session's
  traces (selected by ``metadata.session_id`` or fallback ``thread_id``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

Direction = Literal["input", "output", "metadata", "any"]
Scope = Literal["trace", "session", "run"]


@dataclass(frozen=True)
class TraceColumn:
    """One configurable column in the traces table and trace detail view.

    ``field`` is a dotted path into the selected payload (empty = whole
    payload). Lists take their first element on non-numeric path segments;
    numeric segments index directly (``sources.0.title``). ``index`` selects
    among matching candidate spans/traces (``-1`` = latest, ``0`` = first);
    ``direction="any"`` searches output, then input, then metadata. Missing
    values and out-of-range indices yield ``default``.
    """

    label: str
    field: str = ""
    span: str | None = None
    kind: str | None = None
    direction: Direction = "any"
    index: int = -1
    scope: Scope = "trace"
    default: str = "—"

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("TraceColumn label must not be empty")
        if self.direction not in {"input", "output", "metadata", "any"}:
            raise ValueError(
                "TraceColumn direction must be input, output, metadata or any"
            )
        if self.scope not in {"trace", "session", "run"}:
            raise ValueError("TraceColumn scope must be trace, session or run")


TraceRecord = Mapping[str, Any]
SpanRecord = Mapping[str, Any]
Entry = tuple[TraceRecord, Sequence[SpanRecord]]


def _candidates(
    entries: Sequence[Entry], column: TraceColumn
) -> list[Mapping[str, Any]]:
    if column.span is not None or column.kind is not None:
        found: list[Mapping[str, Any]] = []
        for _trace, spans in entries:
            for span in spans:
                if column.span is not None and str(span.get("name", "")) != column.span:
                    continue
                if column.kind is not None and str(span.get("kind", "")) != column.kind:
                    continue
                found.append(span)
        return found
    return [trace for trace, _spans in entries]


def _walk(value: Any, parts: Sequence[str]) -> Any:
    for part in parts:
        if value is None:
            return None
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except (ValueError, TypeError):
                return None
            value = parsed
        if isinstance(value, Mapping):
            value = value.get(part)
        elif isinstance(value, (list, tuple)):
            if part.lstrip("-").isdigit():
                index = int(part)
                value = value[index] if -len(value) <= index < len(value) else None
            elif value:
                first = value[0]
                value = first.get(part) if isinstance(first, Mapping) else None
            else:
                value = None
        else:
            return None
    return value


def _read_direction(
    candidate: Mapping[str, Any], direction: Direction, parts: Sequence[str]
) -> Any:
    keys = ("output", "input", "metadata") if direction == "any" else (direction,)
    for key in keys:
        value = candidate.get(key)
        if parts:
            value = _walk(value, parts)
        if value is not None:
            return value
    return None


def _display(value: Any) -> str | None:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Mapping):
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def extract_columns(
    trace: TraceRecord,
    spans: Sequence[SpanRecord],
    columns: Sequence[TraceColumn],
    *,
    session_entries: Sequence[Entry] | None = None,
) -> dict[str, str]:
    """Resolve configured columns to display strings for one trace.

    ``session_entries`` (when provided) are every trace/span entry of the
    row's session in chronological order, used by ``scope="session"``.
    Best-effort: missing payloads or unreadable values yield ``default``.
    """
    own: list[Entry] = [(trace, spans)]
    out: dict[str, str] = {}
    for column in columns:
        entries = (
            session_entries
            if column.scope == "session" and session_entries is not None
            else own
        )
        candidates = _candidates(entries, column)
        selected: Mapping[str, Any] | None = None
        if candidates:
            try:
                selected = candidates[column.index]
            except IndexError:
                selected = None
        value: Any = None
        if selected is not None:
            parts = (
                [part for part in column.field.split(".") if part]
                if column.field
                else []
            )
            value = _read_direction(selected, column.direction, parts)
        display = _display(value)
        out[column.label] = display if display is not None else column.default
    return out


__all__ = ["Direction", "Scope", "TraceColumn", "extract_columns"]
