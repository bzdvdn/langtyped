"""In-memory report memory populated through outbox actions."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from langtyped.outbox import OutboxAction


class MemoryStore:
    """Per-user report memory populated via the outbox dispatcher."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._entries: dict[str, list[dict[str, Any]]] = {}

    def remember(self, *, user: str, summary: str, session_id: str) -> None:
        with self._lock:
            entries = self._entries.setdefault(user, [])
            entries.append({"session_id": session_id, "summary": summary})
            del entries[:-20]

    def entries(self, user: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._entries.get(user, [])]

    def dispatch(self, action: OutboxAction) -> None:
        """Outbox dispatcher callback: persist a ``remember`` intent."""
        payload = action.payload
        if not isinstance(payload, dict):
            return
        self.remember(
            user=str(payload.get("user", "")),
            summary=str(payload.get("summary", "")),
            session_id=str(payload.get("session_id", "")),
        )


def remember_dispatcher(memory: MemoryStore) -> Callable[[OutboxAction], None]:
    return memory.dispatch


__all__ = ["MemoryStore", "remember_dispatcher"]
