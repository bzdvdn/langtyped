"""Full transport-independent ChatAssistant for LangGraph graphs."""

from __future__ import annotations

import threading
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from langgraph.types import Command
from pydantic import BaseModel, Field

from ..graph.state_hash import state_hash
from ..state.channels import PROVENANCE_CHANNEL
from ..tracing import Tracer, TraceStore

_MISSING = object()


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


@dataclass
class _PendingAnswer:
    kind: str
    request: Any
    context: Any
    session_id: str
    user_scope: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class ChatAssistant:
    """Session, HITL, trace, audit and outbox orchestration for a graph.

    The assistant is transport-independent: it yields typed :class:`ChatEvent`
    objects and can be mounted in FastAPI (``fast_assistant.web.create_chat_router``),
    a CLI, or any other transport. The graph must be compiled with a
    checkpointer because HITL interrupts persist per ``thread_id``.
    """

    def __init__(
        self,
        graph: Any,
        *,
        input_builder: Callable[[ChatTurn], Any],
        context_builder: Callable[[ChatTurn], Any] | None = None,
        typed_graph: Any | None = None,
        state_schema: type[Any] | None = None,
        output_field: str = "reply",
        trace_store: TraceStore | str = ":memory:",
        trace_name: str = "chat",
    ) -> None:
        self.graph = graph
        self.input_builder = input_builder
        self.context_builder = context_builder
        self.typed_graph = typed_graph
        self.state_schema = state_schema
        self.output_field = output_field
        self.trace_name = trace_name
        self.store = (
            trace_store
            if isinstance(trace_store, TraceStore)
            else TraceStore(trace_store)
        )
        self.tracer = Tracer(self.store)
        self._lock = threading.RLock()
        self._sessions: dict[str, list[dict[str, Any]]] = {}
        self._pending: dict[str, _PendingAnswer] = {}
        self._closed = False

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.store.close()

    # -------------------------------------------------------------- history
    def history(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._sessions.get(session_id, [])]

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            stale = [
                thread_id
                for thread_id, pending in self._pending.items()
                if pending.session_id == session_id
            ]
            for thread_id in stale:
                self._pending.pop(thread_id, None)

    def _append(self, session_id: str, item: dict[str, Any]) -> None:
        with self._lock:
            self._sessions.setdefault(session_id, []).append(item)

    # -------------------------------------------------------------- pending
    def has_pending(self, thread_id: str) -> bool:
        with self._lock:
            return thread_id in self._pending

    def pending_kind(self, thread_id: str) -> str | None:
        with self._lock:
            pending = self._pending.get(thread_id)
        return pending.kind if pending is not None else None

    # --------------------------------------------------------------- public
    @staticmethod
    def _request_scope(request: Mapping[str, Any] | None) -> str:
        if request is None:
            return ""
        for key in ("user", "username", "scope"):
            value = request.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    def stream(
        self,
        message: str,
        session_id: str = "demo",
        *,
        request: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[ChatEvent]:
        text = message.strip()
        if not text:
            raise ValueError("message text must not be empty")
        session_id = session_id.strip() or "demo"
        turn_id = uuid.uuid4().hex[:10]
        user_scope = self._request_scope(request)
        thread_id = (
            f"{user_scope}:{session_id}:{turn_id}"
            if user_scope
            else f"{session_id}:{turn_id}"
        )
        turn = ChatTurn(
            message=text,
            session_id=session_id,
            turn_id=turn_id,
            thread_id=thread_id,
            request=request,
        )
        graph_input = self.input_builder(turn)
        context = self._build_context(turn)
        self._append(session_id, {"role": "user", "text": text})

        async def events() -> AsyncIterator[ChatEvent]:
            async for event in self._run_turn(
                graph_input=graph_input,
                config={"configurable": {"thread_id": thread_id}},
                context=context,
                thread_id=thread_id,
                session_id=session_id,
                user_scope=user_scope,
                action="chat",
                trace_input={
                    "message": text,
                    "session_id": session_id,
                    "request": dict(request) if request is not None else None,
                },
            ):
                yield event

        return events()

    def answer(
        self,
        thread_id: str,
        *,
        approved: bool | None = None,
        text: str = "",
        note: str = "",
        value: Any = _MISSING,
        request: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[ChatEvent]:
        with self._lock:
            pending = self._pending.get(thread_id)
        if pending is None:
            raise KeyError(f"no pending question for thread {thread_id!r}")
        scope = self._request_scope(request)
        if pending.user_scope and scope != pending.user_scope:
            raise PermissionError(f"thread {thread_id!r} belongs to another user")
        if pending.kind == "approval":
            if approved is None:
                raise ValueError("approval answer requires approved=true|false")
            resume: Any = {"approved": bool(approved), "note": note}
            label = "Approved" if approved else "Declined"
            if note:
                label += f" — {note}"
        elif value is not _MISSING:
            resume = value
            label = text.strip() or "Answer submitted"
        else:
            text = text.strip()
            if not text:
                raise ValueError("clarification answer requires non-empty text")
            resume = {"text": text}
            label = text
        with self._lock:
            self._pending.pop(thread_id, None)
        self._append(pending.session_id, {"role": "user", "text": label})

        async def events() -> AsyncIterator[ChatEvent]:
            async for event in self._run_turn(
                graph_input=Command(resume=resume),
                config={"configurable": {"thread_id": thread_id}},
                context=pending.context,
                thread_id=thread_id,
                session_id=pending.session_id,
                user_scope=pending.user_scope,
                action="answer",
                trace_input={
                    "thread_id": thread_id,
                    "answer": label,
                    "request": dict(request) if request is not None else None,
                },
            ):
                yield event

        return events()

    async def invoke(
        self,
        message: str,
        session_id: str = "demo",
        *,
        request: Mapping[str, Any] | None = None,
    ) -> ChatEvent:
        """Consume one stream and return its terminal event."""
        last: ChatEvent | None = None
        async for event in self.stream(message, session_id, request=request):
            last = event
        if last is None:  # pragma: no cover - defensive
            return ChatEvent(kind="error", message="assistant produced no events")
        return last

    # ------------------------------------------------------------ internals
    def _build_context(self, turn: ChatTurn) -> Any:
        if self.context_builder is None:
            return None
        return self.context_builder(turn)

    @staticmethod
    def _interrupt_payload(interrupt_item: Any) -> tuple[str, Any]:
        value = getattr(interrupt_item, "value", interrupt_item)
        if isinstance(value, Mapping):
            kind = str(value.get("kind") or "clarify")
            request = value.get("request", value)
        else:
            kind = "clarify"
            request = value
        if isinstance(request, BaseModel):
            request = request.model_dump(mode="json")
        return kind, request

    async def _get_state(self, config: Mapping[str, Any]) -> Any:
        aget_state = getattr(self.graph, "aget_state", None)
        if callable(aget_state):
            result: Any = aget_state(dict(config))
            if hasattr(result, "__await__"):
                return await result
            return result
        return self.graph.get_state(dict(config))

    async def _run_turn(
        self,
        *,
        graph_input: Any,
        config: Mapping[str, Any],
        context: Any,
        thread_id: str,
        session_id: str,
        user_scope: str,
        action: str,
        trace_input: Any,
    ) -> AsyncIterator[ChatEvent]:
        with self.tracer.trace(
            f"{self.trace_name}:{action}",
            trace_input,
            thread_id=thread_id,
            metadata={"session_id": session_id, "user": user_scope},
        ) as active:
            stream_kwargs: dict[str, Any] = {}
            if context is not None:
                stream_kwargs["context"] = context
            run_config = self.tracer.with_callbacks(dict(config))
            try:
                async for chunk in self.graph.astream(
                    graph_input,
                    run_config,
                    stream_mode="custom",
                    **stream_kwargs,
                ):
                    if isinstance(chunk, Mapping):
                        stage = str(chunk.get("stage") or chunk.get("kind") or "event")
                        label = str(
                            chunk.get("label") or chunk.get("message") or dict(chunk)
                        )
                    else:
                        stage = "event"
                        label = str(chunk)
                    yield ChatEvent(kind="stage", message=label, data={"stage": stage})
            except Exception as exc:  # pragma: no cover - defensive path
                active.set_error(str(exc))
                yield ChatEvent(
                    kind="error",
                    message=str(exc),
                    data={"trace_id": active.trace_id},
                )
                return

            snapshot = await self._get_state(config)
            if snapshot.interrupts:
                kind, request = self._interrupt_payload(snapshot.interrupts[0])
                with self._lock:
                    self._pending[thread_id] = _PendingAnswer(
                        kind=kind,
                        request=request,
                        context=context,
                        session_id=session_id,
                        user_scope=user_scope,
                    )
                active.set_status("interrupted")
                active.set_output({"status": "waiting", "thread_id": thread_id})
                if kind == "approval":
                    title = (
                        str(request.get("title") or "Approval required")
                        if isinstance(request, Mapping)
                        else "Approval required"
                    )
                    yield ChatEvent(
                        kind="approval",
                        message=title,
                        data={
                            "thread_id": thread_id,
                            "trace_id": active.trace_id,
                            "request": request,
                        },
                    )
                else:
                    prompt = (
                        str(request.get("question", request))
                        if isinstance(request, Mapping)
                        else str(request)
                    )
                    yield ChatEvent(
                        kind="question",
                        message=prompt,
                        data={
                            "thread_id": thread_id,
                            "trace_id": active.trace_id,
                            "request": request,
                        },
                    )
                return

            values = dict(snapshot.values or {})
            raw_reply = values.get(self.output_field)
            if isinstance(raw_reply, BaseModel):
                reply_payload = raw_reply.model_dump(mode="json")
            elif isinstance(raw_reply, Mapping):
                reply_payload = dict(raw_reply)
            elif isinstance(raw_reply, str) or raw_reply is None:
                reply_payload = {"text": raw_reply or ""}
            else:
                reply_payload = {"text": str(raw_reply)}

            outbox_warning: str | None = None
            if self.typed_graph is not None:
                try:
                    self.typed_graph.drain_outbox_sync(self.graph, dict(config))
                except Exception as exc:  # pragma: no cover - defensive hook
                    outbox_warning = str(exc)

            fingerprint: str | None = None
            if self.state_schema is not None:
                try:
                    fingerprint = state_hash(values, self.state_schema)
                except Exception:  # pragma: no cover - defensive
                    fingerprint = None
            provenance_count = len(values.get(PROVENANCE_CHANNEL) or [])
            text = str(reply_payload.get("text", ""))
            kind = str(reply_payload.get("kind", "text"))
            self._append(
                session_id,
                {
                    "role": "assistant",
                    "text": text,
                    "kind": kind,
                    "trace_id": active.trace_id,
                },
            )
            active.set_output({"reply": text, "kind": kind, "state_hash": fingerprint})
            yield ChatEvent(
                kind="reply",
                message=text,
                data={
                    "reply": reply_payload,
                    "thread_id": thread_id,
                    "trace_id": active.trace_id,
                    "state_hash": fingerprint,
                    "provenance_records": provenance_count,
                    "outbox_warning": outbox_warning,
                },
            )


__all__ = ["ChatAssistant", "ChatEvent", "ChatTurn"]
