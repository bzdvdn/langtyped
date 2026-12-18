"""Durable outbox intents over LangGraph state and checkpoints.

A ``typed_node`` declares an external side effect with the injected
:class:`Outbox` collector; actions commit atomically in
``__fast_assistant_outbox__`` and are drained after commit with an idempotent
dispatcher. Delivery is at-least-once; reads/replays/checkpoint reconstruction
never dispatch.
"""

from __future__ import annotations

from .dispatch import (
    OutboxDrainReport,
    adrain_outbox,
    aretry_failed,
    drain_outbox,
    drain_outbox_sync,
    flush_pending_actions,
    flush_pending_actions_sync,
    retry_failed,
)
from .model import (
    OUTBOX_CHANNEL,
    Dispatcher,
    DispatchErrorHandler,
    Outbox,
    OutboxAction,
    OutboxStatus,
    outbox_actions,
    outbox_reducer,
    pending_outbox,
)

__all__ = [
    "OUTBOX_CHANNEL",
    "DispatchErrorHandler",
    "Dispatcher",
    "Outbox",
    "OutboxAction",
    "OutboxDrainReport",
    "OutboxStatus",
    "adrain_outbox",
    "aretry_failed",
    "drain_outbox",
    "drain_outbox_sync",
    "flush_pending_actions",
    "flush_pending_actions_sync",
    "outbox_actions",
    "outbox_reducer",
    "pending_outbox",
    "retry_failed",
]
