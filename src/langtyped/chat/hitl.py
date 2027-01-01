"""Pending HITL state: in-memory cache, session persistence and resume payloads."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from .sanitize import PayloadSanitizer
from .types import ChatTurn, PendingAnswer


class HitlManager:
    """Owns pending-question cache, sanitized persistence and resume mapping."""

    def __init__(
        self,
        session_store: Any,
        sanitizer: PayloadSanitizer,
        *,
        context_builder: Callable[[ChatTurn], Any] | None = None,
        history_getter: Callable[[str], list[dict[str, Any]]] | None = None,
        persist_context: bool = True,
        lock: threading.RLock | None = None,
        pending_ttl_seconds: float | None = None,
    ) -> None:
        self.session_store = session_store
        self.sanitizer = sanitizer
        self.context_builder = context_builder
        self.history_getter = history_getter or (lambda _session_id: [])
        self.persist_context = bool(persist_context)
        self._lock = lock or threading.RLock()
        self._pending: dict[str, PendingAnswer] = {}
        self._created: dict[str, float] = {}
        self.pending_ttl_seconds = pending_ttl_seconds

    def record(self, pending: PendingAnswer) -> dict[str, Any]:
        return self.sanitizer.pending_record(
            pending, persist_context=self.persist_context
        )

    def _local_expired_locked(self, thread_id: str, now: float | None = None) -> bool:
        if self.pending_ttl_seconds is None:
            return False
        created = self._created.get(thread_id)
        if created is None:
            return False
        return ((now or time.monotonic()) - created) > self.pending_ttl_seconds

    def _prune_local_locked(self, now: float | None = None) -> int:
        stale = [
            thread_id
            for thread_id in self._pending
            if self._local_expired_locked(thread_id, now)
        ]
        for thread_id in stale:
            self._pending.pop(thread_id, None)
            self._created.pop(thread_id, None)
        return len(stale)

    def prune_expired(self, now: float | None = None) -> int:
        with self._lock:
            return self._prune_local_locked(now)

    def remember(self, thread_id: str, pending: PendingAnswer) -> None:
        with self._lock:
            self._pending[thread_id] = pending
            self._created[thread_id] = time.monotonic()

    def save(self, thread_id: str, pending: PendingAnswer) -> None:
        self.session_store.save_pending(thread_id, self.record(pending))

    def discard(self, thread_id: str) -> None:
        with self._lock:
            self._pending.pop(thread_id, None)
            self._created.pop(thread_id, None)
        self.session_store.delete_pending(thread_id)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            stale = [
                thread_id
                for thread_id, pending in self._pending.items()
                if pending.session_id == session_id
            ]
            for thread_id in stale:
                self._pending.pop(thread_id, None)
                self._created.pop(thread_id, None)

    def restore(self, thread_id: str) -> PendingAnswer | None:
        record = self.session_store.load_pending(thread_id)
        if record is None:
            return None
        session_id = str(record.get("session_id") or "")
        message = str(record.get("message") or "")
        turn_id = str(record.get("turn_id") or "")
        raw_turn_request = record.get("turn_request")
        turn_request: Mapping[str, Any] | None = (
            dict(raw_turn_request) if isinstance(raw_turn_request, Mapping) else None
        )
        context: Any = record.get("context")
        if self.context_builder is not None and (message or turn_request is not None):
            turn = ChatTurn(
                message=message,
                session_id=session_id,
                turn_id=turn_id,
                thread_id=thread_id,
                request=turn_request,
                history=tuple(self.history_getter(session_id)),
            )
            context = self.context_builder(turn)
        return PendingAnswer(
            kind=str(record.get("kind") or "clarify"),
            request=record.get("request"),
            context=context,
            session_id=session_id,
            user_scope=str(record.get("user_scope") or ""),
            message=message,
            turn_id=turn_id,
            turn_request=turn_request,
        )

    def get(self, thread_id: str) -> PendingAnswer | None:
        pending: PendingAnswer | None = None
        with self._lock:
            if self._local_expired_locked(thread_id):
                self._pending.pop(thread_id, None)
                self._created.pop(thread_id, None)
                expired = True
            else:
                expired = False
                pending = self._pending.get(thread_id)
        if expired:
            self.session_store.delete_pending(thread_id)
            return None
        if pending is not None:
            return pending
        restored = self.restore(thread_id)
        if restored is not None:
            with self._lock:
                self._pending[thread_id] = restored
                self._created[thread_id] = time.monotonic()
        return restored

    def has(self, thread_id: str) -> bool:
        return self.get(thread_id) is not None

    def kind(self, thread_id: str) -> str | None:
        pending = self.get(thread_id)
        return pending.kind if pending is not None else None

    def _record_expired(self, item: Mapping[str, Any]) -> bool:
        if self.pending_ttl_seconds is None:
            return False
        raw = item.get("created_at")
        if not raw:
            return False
        try:
            created = datetime.fromisoformat(str(raw))
        except ValueError:
            return False
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        return (datetime.now(UTC) - created).total_seconds() > self.pending_ttl_seconds

    def questions(self, session_id: str | None = None) -> list[dict[str, Any]]:
        self.prune_expired()
        lister = getattr(self.session_store, "list_pending", None)
        if callable(lister):
            with self._lock:
                listed: Any = lister(session_id)
                raw_items = [dict(item) for item in listed]
            items: list[dict[str, Any]] = []
            for item in raw_items:
                if self._record_expired(item):
                    thread_id = str(item.get("thread_id") or "")
                    if thread_id:
                        self.session_store.delete_pending(thread_id)
                    continue
                items.append(item)
            return items
        items = []
        now = time.monotonic()
        with self._lock:
            for thread_id, pending in self._pending.items():
                if self._local_expired_locked(thread_id, now):
                    continue
                if session_id is not None and pending.session_id != session_id:
                    continue
                record = {"thread_id": thread_id, **self.record(pending)}
                if self.pending_ttl_seconds is not None:
                    created = self._created.get(thread_id)
                    if created is not None:
                        age = max(0.0, now - created)
                        record["created_at"] = datetime.fromtimestamp(
                            datetime.now(UTC).timestamp() - age, tz=UTC
                        ).isoformat()
                items.append(record)
        return items

    @staticmethod
    def build_resume(
        pending: PendingAnswer,
        *,
        approved: bool | None,
        text: str,
        note: str,
        value: Any,
        value_provided: bool,
    ) -> tuple[Any, str]:
        """Validate answer inputs and map them to a LangGraph resume payload."""
        if pending.kind == "approval":
            action_requests = (
                pending.request.get("action_requests")
                if isinstance(pending.request, Mapping)
                else None
            )
            if isinstance(action_requests, list):
                if value_provided:
                    resume = value
                    label = text.strip() or "Approval submitted"
                else:
                    if approved is None:
                        raise ValueError("approval answer requires approved=true|false")
                    decisions: list[dict[str, Any]] = []
                    for _item in action_requests:
                        if approved:
                            decisions.append({"type": "approve"})
                        else:
                            decision: dict[str, Any] = {"type": "reject"}
                            if note:
                                decision["message"] = note
                            decisions.append(decision)
                    resume = {"decisions": decisions}
                    label = "Approved" if approved else "Declined"
                    if note:
                        label += f" — {note}"
            else:
                if approved is None:
                    raise ValueError("approval answer requires approved=true|false")
                resume = {"approved": bool(approved), "note": note}
                label = "Approved" if approved else "Declined"
                if note:
                    label += f" — {note}"
            return resume, label
        if value_provided:
            return value, text.strip() or "Answer submitted"
        clean = text.strip()
        if not clean:
            raise ValueError("clarification answer requires non-empty text")
        return {"text": clean}, clean


__all__ = ["HitlManager"]
