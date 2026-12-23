"""Read-only checkpoint history and state reconstruction helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..graph.typed_node import state_hash


@dataclass(frozen=True)
class CheckpointView:
    """Read-only state reconstruction from a LangGraph checkpoint."""

    checkpoint_id: str
    values: dict[str, Any]
    next: tuple[str, ...]
    metadata: dict[str, Any]
    state_hash: str
    created_at: str | None = None
    config: dict[str, Any] = field(default_factory=dict)


def _view_from_snapshot(snapshot: Any, state_schema: type[Any]) -> CheckpointView:
    config = dict(getattr(snapshot, "config", {}) or {})
    configurable = config.get("configurable", {}) or {}
    values = dict(getattr(snapshot, "values", {}) or {})
    created_at = getattr(snapshot, "created_at", None)
    return CheckpointView(
        checkpoint_id=str(configurable.get("checkpoint_id", "")),
        values=values,
        next=tuple(getattr(snapshot, "next", ()) or ()),
        metadata=dict(getattr(snapshot, "metadata", {}) or {}),
        state_hash=state_hash(values, state_schema),
        created_at=str(created_at) if created_at is not None else None,
        config=config,
    )


def checkpoint_history(
    graph: Any,
    config: Mapping[str, Any],
    *,
    state_schema: type[Any],
    limit: int | None = None,
) -> list[CheckpointView]:
    """List LangGraph checkpoint snapshots as hashed, non-executing views."""
    views: list[CheckpointView] = []
    for snapshot in graph.get_state_history(dict(config)):
        views.append(_view_from_snapshot(snapshot, state_schema))
        if limit is not None and len(views) >= limit:
            break
    return views


def state_at_checkpoint(
    graph: Any,
    config: Mapping[str, Any],
    checkpoint_id: str,
    *,
    state_schema: type[Any],
) -> CheckpointView | None:
    """Reconstruct state at a checkpoint id without executing any node."""
    merged: dict[str, Any] = dict(config)
    configurable = dict(merged.get("configurable", {}))
    configurable["checkpoint_id"] = checkpoint_id
    merged["configurable"] = configurable
    snapshot = graph.get_state(merged)
    if snapshot is None:
        return None
    metadata = getattr(snapshot, "metadata", None) or {}
    created_at = getattr(snapshot, "created_at", None)
    if (
        not getattr(snapshot, "values", None)
        and not getattr(snapshot, "next", None)
        and not metadata
        and created_at is None
    ):
        return None
    return _view_from_snapshot(snapshot, state_schema)


__all__ = ["CheckpointView", "checkpoint_history", "state_at_checkpoint"]
