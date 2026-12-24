"""Outbox action model, reducer and per-invocation collector."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..hashing import OUTBOX_ACTION_DOMAIN, canonicalize, content_hash

OUTBOX_CHANNEL = "__langtyped_outbox__"

OutboxStatus = Literal["pending", "dispatched", "failed"]
Dispatcher = Callable[["OutboxAction"], Any]
DispatchErrorHandler = Callable[["OutboxAction", BaseException], None]


class OutboxAction(BaseModel):
    """One durable external side-effect intent stored in graph state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: str
    key: str
    payload: Any = Field(default_factory=dict)
    status: OutboxStatus = "pending"
    attempts: int = Field(default=0, ge=0)
    error: str | None = None

    @field_validator("id", "kind", "key")
    @classmethod
    def _require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @classmethod
    def create(
        cls,
        kind: str,
        key: str,
        payload: Any = None,
        *,
        id: str | None = None,
    ) -> OutboxAction:
        """Create a pending action; ``id`` is derived from ``(kind, key)``.

        ``payload`` is canonicalized to JSON-safe structures so it checkpoints
        and hashes deterministically. Re-emitting the same ``(kind, key)``
        produces the same id and cannot create a second intent.
        """
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("Outbox action kind must be a non-empty string")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Outbox action key must be a non-empty string")
        normalized = {} if payload is None else canonicalize(payload)
        if id is None:
            digest = content_hash(
                {"kind": kind, "key": key},
                domain=OUTBOX_ACTION_DOMAIN,
            )
            action_id = f"outbox:{digest[:24]}"
        else:
            action_id = id
        return cls(
            id=action_id,
            kind=kind,
            key=key,
            payload=normalized,
        )


def _coerce_action(value: Any) -> OutboxAction:
    if isinstance(value, OutboxAction):
        return value
    if isinstance(value, Mapping):
        return OutboxAction.model_validate(dict(value))
    raise TypeError(
        f"outbox entries must be OutboxAction or mappings, got {type(value).__name__}"
    )


def _coerce_actions(value: Any) -> list[OutboxAction]:
    if value is None:
        return []
    if isinstance(value, (OutboxAction, Mapping)):
        return [_coerce_action(value)]
    if isinstance(value, (list, tuple)):
        return [_coerce_action(item) for item in value]
    raise TypeError(
        "outbox channel value must be a list of OutboxAction, "
        f"got {type(value).__name__}"
    )


def _merge_action(existing: OutboxAction, incoming: OutboxAction) -> OutboxAction:
    # ``dispatched`` is terminal: replaying/retrying a node must not resurrect it.
    if existing.status == "dispatched":
        return existing
    # A node re-emitting a pending intent (attempts=0) must not erase a failure.
    # An explicit retry preserves attempts, so it can reset failed -> pending.
    if (
        existing.status == "failed"
        and incoming.status == "pending"
        and incoming.attempts < existing.attempts
    ):
        return existing
    if existing.status == "pending" and incoming.status == "pending":
        return existing if existing.attempts >= incoming.attempts else incoming
    return incoming


def outbox_reducer(left: Any, right: Any) -> list[OutboxAction]:
    """Merge outbox actions by deterministic id, preserving creation order.

    Duplicate ids collapse to one intent. ``dispatched`` always wins over
    re-emitted pending/failed values; ``failed`` is only reset by an explicit
    retry (a pending action whose preserved ``attempts`` reaches the failure's).
    """
    merged: dict[str, OutboxAction] = {}
    order: list[str] = []
    for action in [*_coerce_actions(left), *_coerce_actions(right)]:
        existing = merged.get(action.id)
        if existing is None:
            merged[action.id] = action
            order.append(action.id)
        else:
            merged[action.id] = _merge_action(existing, action)
    return [merged[action_id] for action_id in order]


def compact_outbox_actions(
    actions: Iterable[OutboxAction],
    *,
    keep_dispatched: int = 100,
    strip_dispatched_payload: bool = True,
) -> list[OutboxAction]:
    """Drop oldest ``dispatched`` actions beyond ``keep_dispatched`` and trim payloads.

    Pending and failed actions are always kept. Dispatched actions are
    tombstones for dedupe/replay: by default their payload is cleared while
    id/kind/key/status/attempts stay. Once a dispatched tombstone is dropped,
    re-running the old producer can emit that intent again; external
    idempotency on ``action.key`` remains the at-least-once contract.
    """
    if isinstance(keep_dispatched, bool) or not isinstance(keep_dispatched, int):
        raise TypeError("keep_dispatched must be an integer")
    if keep_dispatched < 0:
        raise ValueError("keep_dispatched must be >= 0")
    ordered = list(actions)
    dispatched = [
        index for index, action in enumerate(ordered) if action.status == "dispatched"
    ]
    keep = set(dispatched[-keep_dispatched:]) if keep_dispatched > 0 else set()
    compacted: list[OutboxAction] = []
    for index, action in enumerate(ordered):
        if action.status == "dispatched":
            if index not in keep:
                continue
            if strip_dispatched_payload and action.payload != {}:
                action = action.model_copy(update={"payload": {}})
        compacted.append(action)
    return compacted


def bounded_outbox_reducer(
    keep_dispatched: int = 100,
    *,
    strip_dispatched_payload: bool = True,
) -> Callable[[Any, Any], list[OutboxAction]]:
    """Build an outbox reducer keeping all pending/failed and recent dispatched."""
    if isinstance(keep_dispatched, bool) or not isinstance(keep_dispatched, int):
        raise TypeError("keep_dispatched must be an integer")
    if keep_dispatched < 0:
        raise ValueError("keep_dispatched must be >= 0")

    def bounded_outbox(left: Any, right: Any) -> list[OutboxAction]:
        merged = outbox_reducer(left, right)
        return compact_outbox_actions(
            merged,
            keep_dispatched=keep_dispatched,
            strip_dispatched_payload=strip_dispatched_payload,
        )

    bounded_outbox.__name__ = "bounded_outbox_reducer"
    return bounded_outbox


class Outbox:
    """Per-invocation collector injected into ``typed_node`` by annotation.

    Calling :meth:`act` records an intent; it performs no external I/O. Actions
    are committed only if the node returns/raises no exception and are written
    to ``__langtyped_outbox__`` in the same state update as its other outputs.
    """

    def __init__(self) -> None:
        self._actions: list[OutboxAction] = []
        self._by_id: dict[str, OutboxAction] = {}

    def act(
        self,
        kind: str,
        key: str,
        payload: Any = None,
        *,
        id: str | None = None,
    ) -> OutboxAction:
        """Record one intent; repeated ids within the call collapse to one."""
        return self._add(OutboxAction.create(kind, key, payload, id=id))

    def enqueue(self, action: OutboxAction | Mapping[str, Any]) -> OutboxAction:
        """Record a pre-built action/mapping; repeated ids collapse to one."""
        return self._add(_coerce_action(action))

    def _add(self, action: OutboxAction) -> OutboxAction:
        existing = self._by_id.get(action.id)
        if existing is not None:
            return existing
        self._by_id[action.id] = action
        self._actions.append(action)
        return action

    @property
    def actions(self) -> tuple[OutboxAction, ...]:
        return tuple(self._actions)

    def pending(self) -> list[OutboxAction]:
        return [action for action in self._actions if action.status == "pending"]

    def __iter__(self) -> Iterator[OutboxAction]:
        return iter(self._actions)

    def __len__(self) -> int:
        return len(self._actions)

    def _take(self) -> list[OutboxAction]:
        """Return collected actions for the node's state update."""
        return list(self._actions)


def outbox_actions(state: Mapping[str, Any] | Any) -> list[OutboxAction]:
    """Read the outbox channel from a graph state/snapshot values mapping."""
    if isinstance(state, Mapping):
        raw = state.get(OUTBOX_CHANNEL)
    else:
        raw = getattr(state, OUTBOX_CHANNEL, None)
    return _coerce_actions(raw)


def pending_outbox(state: Mapping[str, Any] | Any) -> list[OutboxAction]:
    """Only ``pending`` actions from a graph state."""
    return [action for action in outbox_actions(state) if action.status == "pending"]


__all__ = [
    "OUTBOX_CHANNEL",
    "DispatchErrorHandler",
    "Dispatcher",
    "Outbox",
    "OutboxAction",
    "OutboxStatus",
    "bounded_outbox_reducer",
    "compact_outbox_actions",
    "outbox_actions",
    "outbox_reducer",
    "pending_outbox",
]
