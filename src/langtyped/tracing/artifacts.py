"""Build trace-level artifact flow from typed node span reads/writes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _item(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, Mapping):
        return None
    type_name = entry.get("type")
    if not isinstance(type_name, str) or not type_name:
        return None
    channel_raw = entry.get("channel")
    channel = str(channel_raw) if isinstance(channel_raw, str) and channel_raw else ""
    return {
        "channel": channel,
        "type": type_name,
        "collection": bool(entry.get("collection", False)),
        "relation": (
            str(entry.get("relation")) if isinstance(entry.get("relation"), str) else ""
        ),
    }


def _span_side(
    span: Mapping[str, Any], key: str, fallback: str
) -> list[dict[str, Any]]:
    metadata = span.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = {}
    raw = metadata.get(key)
    if isinstance(raw, list):
        entries = [item for value in raw if (item := _item(value)) is not None]
        return entries
    # Older traces recorded only runtime type names; preserve a best-effort view.
    legacy = metadata.get(fallback)
    if not isinstance(legacy, list):
        return []
    result: list[dict[str, Any]] = []
    for type_name in legacy:
        if not isinstance(type_name, str) or not type_name:
            continue
        result.append(
            {
                "channel": "",
                "type": type_name,
                "collection": False,
                "relation": "",
            }
        )
    return result


def _span_ref(span: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "span_id": str(span.get("id") or ""),
        "name": str(span.get("name") or ""),
        "kind": str(span.get("kind") or "node"),
        "status": str(span.get("status") or "success"),
        "started_at": span.get("started_at"),
        "duration_ms": span.get("duration_ms"),
    }


def build_artifact_flow(spans: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate typed artifact producers/consumers from node span metadata.

    Each artifact entry has ``artifact`` (channel or type), ``channel``,
    ``type``, ``collection``, ``initial``, ``producers`` and ``consumers``.
    Consumers/producers reference spans by id/name so the UI can jump to the
    corresponding ``Work`` span. Non-node spans and legacy traces without
    structured ``reads``/``writes`` degrade gracefully.
    """
    artifacts: dict[tuple[str, str, bool], dict[str, Any]] = {}
    seen_edges: set[tuple[str, str, str]] = set()

    def ensure(item: Mapping[str, Any]) -> dict[str, Any]:
        channel = str(item.get("channel") or "")
        type_name = str(item.get("type") or "")
        collection = bool(item.get("collection", False))
        key = (channel, type_name, collection)
        entry = artifacts.get(key)
        if entry is None:
            entry = {
                "artifact": type_name,
                "channel": channel,
                "type": type_name,
                "collection": collection,
                "initial": True,
                "producers": [],
                "consumers": [],
            }
            artifacts[key] = entry
        return entry

    for span in spans:
        if not isinstance(span, Mapping):
            continue
        kind = str(span.get("kind") or "")
        metadata = span.get("metadata")
        explicit = isinstance(metadata, Mapping) and (
            "reads" in metadata or "writes" in metadata
        )
        if kind != "node" and not explicit:
            continue
        ref = _span_ref(span)
        span_id = ref["span_id"]
        for read in _span_side(span, "reads", "input_types"):
            entry = ensure(read)
            edge_key = (
                "consume",
                span_id,
                str(entry["artifact"]) + ":" + entry["type"],
            )
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                entry["consumers"].append(ref)
        for write in _span_side(span, "writes", "output_types"):
            entry = ensure(write)
            entry["initial"] = False
            edge_key = (
                "produce",
                span_id,
                str(entry["artifact"]) + ":" + entry["type"],
            )
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)
                entry["producers"].append(ref)

    return list(artifacts.values())


__all__ = ["build_artifact_flow"]
