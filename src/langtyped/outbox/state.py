"""Graph-state read/write helpers for outbox bookkeeping."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

from langgraph.errors import InvalidUpdateError

from .model import OUTBOX_CHANNEL, OutboxAction, outbox_actions


def _snapshot_actions(snapshot: Any) -> list[OutboxAction]:
    if snapshot is None:
        return []
    values = getattr(snapshot, "values", snapshot)
    if values is None:
        return []
    return outbox_actions(values)


def _read_actions_sync(graph: Any, config: Mapping[str, Any]) -> list[OutboxAction]:
    return _snapshot_actions(graph.get_state(dict(config)))


async def _invoke_async_method(method: Any, *args: Any, **kwargs: Any) -> Any:
    """Call a possibly-async method and await its result if needed."""
    result: Any = method(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


async def _aread_actions(graph: Any, config: Mapping[str, Any]) -> list[OutboxAction]:
    aget_state = getattr(graph, "aget_state", None)
    if callable(aget_state):
        snapshot = await _invoke_async_method(aget_state, dict(config))
    else:
        snapshot = graph.get_state(dict(config))
    return _snapshot_actions(snapshot)


def _outgoing_real_nodes(graph: Any, node: str) -> set[str]:
    builder = getattr(graph, "builder", None)
    outgoing: set[str] = set()
    edges = getattr(builder, "edges", ()) if builder is not None else ()
    for source, target in edges:
        if source == node and target not in ("__start__", "__end__", "__end"):
            outgoing.add(str(target))
    branches = getattr(builder, "branches", None) if builder is not None else None
    if isinstance(branches, Mapping):
        for source, branch in branches.items():
            if source != node:
                continue
            path = getattr(branch, "ends", None)
            if isinstance(path, Mapping):
                for target in path.values():
                    if target not in ("__start__", "__end__", "__end"):
                        outgoing.add(str(target))
    return outgoing


def _ambiguous_as_node(graph: Any, config: Mapping[str, Any]) -> str | None:
    """Pick a safe ``as_node`` when LangGraph cannot infer one.

    This happens when the last superstep had multiple terminal/parallel writers
    (for example two branches both ending at END). Prefer a node whose outgoing
    edges stay terminal so attributing the outbox update to it cannot reschedule
    downstream work.
    """
    graph_nodes = getattr(graph, "nodes", None) or {}
    real_nodes = sorted(
        str(name) for name in graph_nodes if not str(name).startswith("__")
    )
    if not real_nodes:
        return None
    candidates = list(real_nodes)
    checkpointer = getattr(graph, "checkpointer", None)
    get_tuple = getattr(checkpointer, "get_tuple", None)
    if callable(get_tuple):
        try:
            checkpoint_tuple = get_tuple(dict(config))
        except Exception:  # noqa: BLE001 - best effort inference only
            checkpoint_tuple = None
        checkpoint = getattr(checkpoint_tuple, "checkpoint", None)
        versions_seen = (
            checkpoint.get("versions_seen") if isinstance(checkpoint, Mapping) else None
        )
        if isinstance(versions_seen, Mapping):
            latest: Any = None
            for node in real_nodes:
                seen = versions_seen.get(node) or {}
                if not isinstance(seen, Mapping):
                    continue
                for value in seen.values():
                    if latest is None or str(value) > str(latest):
                        latest = value
            if latest is not None:
                tied = [
                    node
                    for node in real_nodes
                    if any(
                        str(value) == str(latest)
                        for value in (versions_seen.get(node) or {}).values()
                    )
                ]
                if tied:
                    candidates = tied
    if len(candidates) == 1:
        return candidates[0]
    return min(
        candidates,
        key=lambda node: (len(_outgoing_real_nodes(graph, node)), node),
    )


def _write_action_sync(
    graph: Any,
    config: Mapping[str, Any],
    action: OutboxAction,
    as_node: str | None = None,
) -> None:
    update = {OUTBOX_CHANNEL: [action]}
    if as_node is not None:
        graph.update_state(dict(config), update, as_node=as_node)
        return
    try:
        graph.update_state(dict(config), update)
    except InvalidUpdateError as exc:
        if "Ambiguous update" not in str(exc):
            raise
        fallback = _ambiguous_as_node(graph, config)
        if fallback is None:
            raise
        graph.update_state(dict(config), update, as_node=fallback)


async def _write_action_async(
    graph: Any,
    config: Mapping[str, Any],
    action: OutboxAction,
    as_node: str | None = None,
) -> None:
    update = {OUTBOX_CHANNEL: [action]}
    aupdate_state = getattr(graph, "aupdate_state", None)
    if as_node is not None:
        if callable(aupdate_state):
            await _invoke_async_method(
                aupdate_state, dict(config), update, as_node=as_node
            )
        else:
            graph.update_state(dict(config), update, as_node=as_node)
        return
    try:
        if callable(aupdate_state):
            await _invoke_async_method(aupdate_state, dict(config), update)
        else:
            graph.update_state(dict(config), update)
    except InvalidUpdateError as exc:
        if "Ambiguous update" not in str(exc):
            raise
        fallback = _ambiguous_as_node(graph, config)
        if fallback is None:
            raise
        if callable(aupdate_state):
            await _invoke_async_method(
                aupdate_state, dict(config), update, as_node=fallback
            )
        else:
            graph.update_state(dict(config), update, as_node=fallback)


__all__ = [
    "_ambiguous_as_node",
    "_aread_actions",
    "_invoke_async_method",
    "_outgoing_real_nodes",
    "_read_actions_sync",
    "_snapshot_actions",
    "_write_action_async",
    "_write_action_sync",
]
