"""Public/typed value objects shared by the chat assistant modules."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field


class ChatEvent(BaseModel):
    """One structured chat event (serialized directly as an SSE data frame)."""

    kind: str
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class ChatTurn:
    """Per-turn metadata passed to ``input_builder`` / ``context_builder``."""

    message: str
    session_id: str
    turn_id: str
    thread_id: str
    request: Mapping[str, Any] | None = None
    history: tuple[dict[str, Any], ...] = ()
    state: Mapping[str, Any] | None = None


@dataclass
class ActiveRun:
    """One in-flight chat turn tracked for readiness/cancellation/shutdown."""

    run_id: str
    session_id: str
    thread_id: str
    action: str
    started: float
    task: Any = field(repr=False, default=None)
    cancel_requested: bool = False
    cancel_reason: str | None = None

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "thread_id": self.thread_id,
            "action": self.action,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "cancel_requested": self.cancel_requested,
        }


@dataclass
class PendingAnswer:
    """In-memory/persisted pending HITL question for one thread."""

    kind: str
    request: Any
    context: Any
    session_id: str
    user_scope: str = ""
    message: str = ""
    turn_id: str = ""
    turn_request: Mapping[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


__all__ = ["ActiveRun", "ChatEvent", "ChatTurn", "PendingAnswer"]
