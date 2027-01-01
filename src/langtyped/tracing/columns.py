"""Configurable trace-table columns: pull a field out of trace/span payloads.

A ``TraceColumn`` names a column for the traces table and where its value
comes from: the trace input/output/metadata itself, or a matching span's
input/output/metadata with a dotted path into the JSON value.

    TraceColumn(label="Question", span="route", field="message.text", direction="input")
    TraceColumn(label="Intent", span="route", field="domain", direction="output")
    TraceColumn(label="Reply", field="reply", direction="output")
    TraceColumn(label="Tool", kind="tool", field="order_id", direction="input")

For teams porting reactifact configurations, both aliases are accepted:

- reactifact ``agent=`` -> ``span=`` (the node/span name),
- reactifact artifact ``type=`` -> type filter over typed reads/writes,
- reactifact ``direction="read"|"write"`` -> input/output,
- reactifact ``scope="run"`` -> trace scope (same as ``"trace"``),
  while ``scope="session"`` works across a session's traces.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

Direction = Literal["input", "output", "metadata", "any", "read", "write"]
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
    # reactifact-compatible aliases
    agent: str | None = None
    type: Any = None

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("TraceColumn label must not be empty")
        if self.direction not in {
            "input",
            "output",
            "metadata",
            "any",
            "read",
            "write",
        }:
            raise ValueError(
                "TraceColumn direction must be input, output, metadata, any, "
                "read or write"
            )
        if self.scope not in {"trace", "session", "run"}:
            raise ValueError("TraceColumn scope must be trace, session or run")
        if self.span is None and self.agent is not None:
            object.__setattr__(self, "span", self.agent)
        if self.span is not None and not isinstance(self.span, str):
            raise ValueError("TraceColumn span/agent must be a string or None")
        if self.kind is not None and not isinstance(self.kind, str):
            raise ValueError("TraceColumn kind must be a string or None")

    def type_name(self) -> str | None:
        if self.type is None:
            return None
        if isinstance(self.type, str):
            return self.type
        return getattr(self.type, "__name__", str(self.type))


TraceRecord = Mapping[str, Any]
SpanRecord = Mapping[str, Any]
Entry = tuple[TraceRecord, Sequence[SpanRecord]]


def _record_direction(direction: Direction) -> tuple[str, ...]:
    if direction == "any":
        return ("output", "input", "metadata")
    if direction == "read":
        return ("input",)
    if direction == "write":
        return ("output",)
    return (direction,)


def _matches_span_filters(span: Mapping[str, Any], column: TraceColumn) -> bool:
    if column.span is not None and str(span.get("name", "")) != column.span:
        return False
    return not (column.kind is not None and str(span.get("kind", "")) != column.kind)


def _candidates(
    entries: Sequence[Entry], column: TraceColumn
) -> list[Mapping[str, Any]]:
    if column.span is not None or column.kind is not None or column.type is not None:
        found: list[Mapping[str, Any]] = []
        for _trace, spans in entries:
            for span in spans:
                if not _matches_span_filters(span, column):
                    continue
                typed = _typed_candidates(span, column)
                if typed is not None:
                    found.extend(typed)
                else:
                    found.append(span)
        return found
    return [trace for trace, _spans in entries]


def _typed_candidates(
    span: Mapping[str, Any], column: TraceColumn
) -> list[Mapping[str, Any]] | None:
    """Extract artifact-style reads/writes when a ``type=`` filter is set.

    Returns ``None`` when the span has no artifact refs so callers fall back to
    the normalized span input/output/metadata payload. Supports both a span's
    top-level ``reads``/``writes`` lists and the same lists inside ``metadata``
    (entries may be artifact refs with ``data_type`` and JSON ``data``).
    """
    type_name = column.type_name()
    if type_name is None:
        return None
    metadata = span.get("metadata")
    source_spans = [span, metadata] if isinstance(metadata, Mapping) else [span]
    refs: list[tuple[Mapping[str, Any], str]] = []
    found_any_refs = False
    for source in source_spans:
        for key, side in (("reads", "read"), ("writes", "write")):
            raw = source.get(key)
            if not isinstance(raw, list):
                continue
            found_any_refs = True
            for item in raw:
                if not isinstance(item, Mapping):
                    continue
                ref_type = item.get("data_type") or item.get("type")
                if ref_type is not None and str(ref_type) != type_name:
                    continue
                refs.append((item, side))
    if not found_any_refs:
        # Support metadata type hints such as {"input_types": ["Question"]}.
        hints_key = "input_types" if column.direction == "read" else "output_types"
        hints = metadata.get(hints_key) if isinstance(metadata, Mapping) else None
        if isinstance(hints, list) and type_name in [str(item) for item in hints]:
            return [span]
        if column.direction in {"read", "write"}:
            return []
        return None
    if column.direction == "metadata":
        return None
    selected: list[Mapping[str, Any]] = []
    for ref, side in refs:
        if column.direction in {"read", "input"} and side != "read":
            continue
        if column.direction in {"write", "output"} and side != "write":
            continue
        raw_data = ref.get("data")
        parsed: Any = raw_data
        if isinstance(raw_data, str):
            try:
                parsed = json.loads(raw_data)
            except (TypeError, ValueError):
                parsed = raw_data
        key = "input" if side == "read" else "output"
        candidate: dict[str, Any] = {key: parsed}
        selected.append(candidate)
    return selected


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
    for key in _record_direction(direction):
        # metadata-only artifact candidates aren't wrapped; fall back to direct
        value = candidate.get(key)
        if parts:
            value = _walk(value, parts)
        if value is not None:
            return value
        if not any(k in candidate for k in ("input", "output", "metadata")):
            value = _walk(candidate, parts)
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
