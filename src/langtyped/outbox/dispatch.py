"""Dispatcher draining and retry helpers for committed outbox actions."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from langgraph.errors import InvalidUpdateError
from langgraph.types import Overwrite

from .model import (
    OUTBOX_CHANNEL,
    Dispatcher,
    DispatchErrorHandler,
    OutboxAction,
    compact_outbox_actions,
)
from .state import (
    _ambiguous_as_node,
    _aread_actions,
    _invoke_async_method,
    _read_actions_sync,
    _write_action_async,
    _write_action_sync,
)


@dataclass(frozen=True)
class OutboxCompactionReport:
    """Result of compacting dispatched outbox tombstones in graph state."""

    before: int
    after: int
    updated: bool

    @property
    def removed(self) -> int:
        return self.before - self.after


@dataclass(frozen=True)
class OutboxDrainReport:
    """Result of one drain pass (failures raise instead of being returned)."""

    dispatched: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    remaining: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.failed


async def _await_result(value: Any) -> Any:
    return await value


def _call_dispatcher_sync(dispatcher: Dispatcher, action: OutboxAction) -> Any:
    result = dispatcher(action)
    if not inspect.isawaitable(result):
        return result
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_await_result(result))
    close = getattr(result, "close", None)
    if callable(close):
        close()
    raise RuntimeError(
        "drain_outbox_sync() cannot await an async dispatcher inside an active "
        "event loop; use `await drain_outbox(...)`"
    )


async def _call_dispatcher_async(dispatcher: Dispatcher, action: OutboxAction) -> Any:
    result = dispatcher(action)
    if inspect.isawaitable(result):
        return await result
    return result


def _failed_action(
    action: OutboxAction, exc: BaseException, attempts: int
) -> OutboxAction:
    return action.model_copy(
        update={
            "status": "failed",
            "attempts": attempts,
            "error": f"{type(exc).__name__}: {exc}",
        }
    )


def _dispatched_action(action: OutboxAction, attempts: int) -> OutboxAction:
    return action.model_copy(
        update={"status": "dispatched", "attempts": attempts, "error": None}
    )


def drain_outbox_sync(
    graph: Any,
    config: Mapping[str, Any],
    dispatcher: Dispatcher,
    *,
    on_error: DispatchErrorHandler | None = None,
    as_node: str | None = None,
) -> OutboxDrainReport:
    """Dispatch all committed pending actions once, synchronously.

    The graph must have a checkpointer; dispatch status is written back with
    ``graph.update_state``. A dispatcher exception marks the action ``failed``,
    calls ``on_error(action, exc)`` and re-raises (fail-loud). The external
    system must honor ``action.key`` for idempotency: delivery is at-least-once.
    """
    actions = _read_actions_sync(graph, config)
    pending_ids = {action.id for action in actions if action.status == "pending"}
    dispatched: list[str] = []
    failed: list[str] = []
    for action in actions:
        if action.status != "pending":
            continue
        attempts = action.attempts + 1
        try:
            _call_dispatcher_sync(dispatcher, action)
        except Exception as exc:
            failed_action = _failed_action(action, exc, attempts)
            _write_action_sync(graph, config, failed_action, as_node)
            failed.append(action.id)
            pending_ids.discard(action.id)
            if on_error is not None:
                on_error(failed_action, exc)
            raise
        _write_action_sync(graph, config, _dispatched_action(action, attempts), as_node)
        dispatched.append(action.id)
        pending_ids.discard(action.id)
    remaining = tuple(action.id for action in actions if action.id in pending_ids)
    return OutboxDrainReport(
        dispatched=tuple(dispatched),
        failed=tuple(failed),
        remaining=remaining,
    )


async def drain_outbox(
    graph: Any,
    config: Mapping[str, Any],
    dispatcher: Dispatcher,
    *,
    on_error: DispatchErrorHandler | None = None,
    as_node: str | None = None,
) -> OutboxDrainReport:
    """Async form of :func:`drain_outbox_sync`; accepts sync/async dispatchers."""
    actions = await _aread_actions(graph, config)
    pending_ids = {action.id for action in actions if action.status == "pending"}
    dispatched: list[str] = []
    failed: list[str] = []
    for action in actions:
        if action.status != "pending":
            continue
        attempts = action.attempts + 1
        try:
            await _call_dispatcher_async(dispatcher, action)
        except Exception as exc:
            failed_action = _failed_action(action, exc, attempts)
            await _write_action_async(graph, config, failed_action, as_node)
            failed.append(action.id)
            pending_ids.discard(action.id)
            if on_error is not None:
                on_error(failed_action, exc)
            raise
        await _write_action_async(
            graph, config, _dispatched_action(action, attempts), as_node
        )
        dispatched.append(action.id)
        pending_ids.discard(action.id)
    remaining = tuple(action.id for action in actions if action.id in pending_ids)
    return OutboxDrainReport(
        dispatched=tuple(dispatched),
        failed=tuple(failed),
        remaining=remaining,
    )


# Friendly aliases: async by default (like LangGraph's own async APIs).
adrain_outbox = drain_outbox
flush_pending_actions = drain_outbox
flush_pending_actions_sync = drain_outbox_sync


def _replace_outbox_sync(
    graph: Any,
    config: Mapping[str, Any],
    actions: list[OutboxAction],
    as_node: str | None,
) -> None:
    update = {OUTBOX_CHANNEL: Overwrite(actions)}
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


async def _replace_outbox_async(
    graph: Any,
    config: Mapping[str, Any],
    actions: list[OutboxAction],
    as_node: str | None,
) -> None:
    update = {OUTBOX_CHANNEL: Overwrite(actions)}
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


def compact_outbox(
    graph: Any,
    config: Mapping[str, Any],
    *,
    keep_dispatched: int = 100,
    strip_dispatched_payload: bool = True,
    as_node: str | None = None,
) -> OutboxCompactionReport:
    """Compact dispatched outbox tombstones in committed graph state.

    Pending/failed actions are always kept; dispatched actions beyond
    ``keep_dispatched`` are removed and retained dispatched payloads are
    cleared by default. Uses ``Overwrite`` so the outbox reducer is bypassed.
    """
    actions = _read_actions_sync(graph, config)
    compacted = compact_outbox_actions(
        actions,
        keep_dispatched=keep_dispatched,
        strip_dispatched_payload=strip_dispatched_payload,
    )
    changed = compacted != actions
    if changed:
        _replace_outbox_sync(graph, config, compacted, as_node)
    return OutboxCompactionReport(
        before=len(actions), after=len(compacted), updated=changed
    )


async def acompact_outbox(
    graph: Any,
    config: Mapping[str, Any],
    *,
    keep_dispatched: int = 100,
    strip_dispatched_payload: bool = True,
    as_node: str | None = None,
) -> OutboxCompactionReport:
    """Async form of :func:`compact_outbox`."""
    actions = await _aread_actions(graph, config)
    compacted = compact_outbox_actions(
        actions,
        keep_dispatched=keep_dispatched,
        strip_dispatched_payload=strip_dispatched_payload,
    )
    changed = compacted != actions
    if changed:
        await _replace_outbox_async(graph, config, compacted, as_node)
    return OutboxCompactionReport(
        before=len(actions), after=len(compacted), updated=changed
    )


def retry_failed(
    graph: Any, config: Mapping[str, Any], *, as_node: str | None = None
) -> tuple[str, ...]:
    """Reset ``failed`` actions to ``pending`` for the next drain pass."""
    actions = _read_actions_sync(graph, config)
    retried = [
        action.model_copy(update={"status": "pending", "error": None})
        for action in actions
        if action.status == "failed"
    ]
    if retried:
        update = {OUTBOX_CHANNEL: retried}
        if as_node is not None:
            graph.update_state(dict(config), update, as_node=as_node)
        else:
            try:
                graph.update_state(dict(config), update)
            except InvalidUpdateError as exc:
                if "Ambiguous update" not in str(exc):
                    raise
                fallback = _ambiguous_as_node(graph, config)
                if fallback is None:
                    raise
                graph.update_state(dict(config), update, as_node=fallback)
    return tuple(action.id for action in retried)


async def aretry_failed(
    graph: Any, config: Mapping[str, Any], *, as_node: str | None = None
) -> tuple[str, ...]:
    """Async form of :func:`retry_failed`."""
    actions = await _aread_actions(graph, config)
    retried = [
        action.model_copy(update={"status": "pending", "error": None})
        for action in actions
        if action.status == "failed"
    ]
    if retried:
        update = {OUTBOX_CHANNEL: retried}
        aupdate_state = getattr(graph, "aupdate_state", None)
        if as_node is not None:
            if callable(aupdate_state):
                await _invoke_async_method(
                    aupdate_state, dict(config), update, as_node=as_node
                )
            else:
                graph.update_state(dict(config), update, as_node=as_node)
        else:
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
    return tuple(action.id for action in retried)


__all__ = [
    "OutboxCompactionReport",
    "OutboxDrainReport",
    "acompact_outbox",
    "adrain_outbox",
    "aretry_failed",
    "compact_outbox",
    "drain_outbox",
    "drain_outbox_sync",
    "flush_pending_actions",
    "flush_pending_actions_sync",
    "retry_failed",
]
