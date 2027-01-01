"""Full transport-independent ChatAssistant for LangGraph graphs."""

from __future__ import annotations

import threading
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from ..budgets import BudgetGuard, RunBudget
from ..graph.provenance_query import provenance_record_count
from ..graph.state_hash import state_hash
from ..injection import aresource_scope
from ..tracing import (
    PostgresTraceStore,
    Pricing,
    Tracer,
    TraceStore,
    collect_tool_runs,
)
from ..tracing.serialize import to_jsonable
from ..tracing.store import open_trace_store
from .session import ChatSessionStore, open_session_store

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
    message: str = ""
    turn_id: str = ""
    turn_request: Mapping[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _infer_input_field(state_schema: Any, input_model: type[Any]) -> str:
    if state_schema is None:
        raise ValueError("input_field=... is required when state_schema is unavailable")
    from ..graph.schema import schema_fields, types_match

    matches = [
        name
        for name, field in schema_fields(state_schema).items()
        if not field.collection and types_match(field.element_type, input_model)
    ]
    if not matches:
        raise ValueError(
            f"no state field carries input_model {input_model.__name__}; "
            "pass input_field=..."
        )
    if len(matches) > 1:
        raise ValueError(
            f"several state fields carry {input_model.__name__} "
            f"({', '.join(sorted(matches))}); pass input_field=..."
        )
    return matches[0]


def _ensure_input_field(state_schema: Any, field_name: str) -> None:
    from ..graph.schema import schema_fields

    if field_name not in schema_fields(state_schema):
        raise ValueError(f"state schema has no field {field_name!r} for input_model")


def _message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return "" if content is None else str(content)


def _final_agent_text(messages: Sequence[Any]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _message_text(message)
            if text:
                return text
        elif isinstance(message, BaseMessage):
            text = _message_text(message)
            if text and getattr(message, "type", "") == "ai":
                return text
    return ""


def _agent_reply_extractor(values: Mapping[str, Any]) -> Any:
    structured = values.get("structured_response")
    if structured is not None:
        if isinstance(structured, BaseModel):
            return structured.model_dump(mode="json")
        return structured
    return _final_agent_text(values.get("messages") or ())


class ChatAssistant:
    """Session, HITL, trace, audit and outbox orchestration for a graph.

    The assistant is transport-independent: it yields typed :class:`ChatEvent`
    objects and can be mounted in FastAPI (``langtyped.web.create_chat_router``),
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
        trace_store: TraceStore | PostgresTraceStore | str = ":memory:",
        trace_name: str = "chat",
        session_store: ChatSessionStore | str | None = None,
        budget: RunBudget | None = None,
        pricing: Pricing | None = None,
        reply_extractor: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> None:
        if state_schema is None and typed_graph is not None:
            derived = getattr(typed_graph, "state_schema", None)
            if isinstance(derived, type):
                state_schema = derived
        self.graph = graph
        self.input_builder = input_builder
        self.context_builder = context_builder
        self.typed_graph = typed_graph
        self.state_schema = state_schema
        self.output_field = output_field
        self.trace_name = trace_name
        self.store = open_trace_store(trace_store)
        self.tracer = Tracer(self.store)
        self.session_store = open_session_store(session_store)
        self.budget = budget
        self.pricing = pricing
        self.reply_extractor = reply_extractor
        self._lock = threading.RLock()
        self._pending: dict[str, _PendingAnswer] = {}
        self._closed = False

    @classmethod
    def from_typed_graph(
        cls,
        typed_graph: Any,
        *,
        checkpointer: Any | None = None,
        compile_kwargs: Mapping[str, Any] | None = None,
        input_builder: Callable[[ChatTurn], Any] | None = None,
        input_model: type[Any] | None = None,
        input_field: str | None = None,
        input_text_field: str = "text",
        context_builder: Callable[[ChatTurn], Any] | None = None,
        output_field: str = "reply",
        trace_store: TraceStore | PostgresTraceStore | str = ":memory:",
        trace_name: str = "chat",
        state_schema: type[Any] | None = None,
        session_store: ChatSessionStore | str | None = None,
        budget: RunBudget | None = None,
        pricing: Pricing | None = None,
        reply_extractor: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> Self:
        """Build a ChatAssistant from a ``TypedGraph`` without manual boilerplate.

        Compiles the graph with ``checkpointer`` (defaults to an ephemeral
        ``InMemorySaver`` for local demos — pass a persistent saver in
        production), stores ``typed_graph`` so outbox draining and
        ``state_hash`` work automatically, and derives ``state_schema``.

        Provide either ``input_builder=`` (full control) or
        ``input_model=``/``input_field=`` to build the default
        ``{input_field: input_model(text=turn.message)}`` mapping. With
        ``input_model=`` and no ``input_field=``, a unique state field of that
        model type is inferred automatically.
        """
        if not callable(getattr(typed_graph, "compile", None)):
            raise TypeError(
                "ChatAssistant.from_typed_graph() requires a TypedGraph-like "
                "object with compile() and state_schema"
            )
        resolved_schema = state_schema
        graph_schema = getattr(typed_graph, "state_schema", None)
        if resolved_schema is None and isinstance(graph_schema, type):
            resolved_schema = graph_schema
        if input_builder is not None and input_model is not None:
            raise ValueError("pass either input_builder= or input_model=, not both")

        resolved_builder: Callable[[ChatTurn], Any]
        if input_builder is not None:
            resolved_builder = input_builder
        elif input_model is not None:
            resolved_field = input_field or _infer_input_field(
                graph_schema, input_model
            )
            if resolved_schema is not None and input_field is not None:
                _ensure_input_field(resolved_schema, resolved_field)
            model_cls = input_model
            text_field = input_text_field

            def model_builder(turn: ChatTurn) -> dict[str, Any]:
                return {resolved_field: model_cls(**{text_field: turn.message})}

            resolved_builder = model_builder
        else:
            raise ValueError(
                "ChatAssistant.from_typed_graph() requires input_builder=... "
                "or input_model=..."
            )

        if checkpointer is None:
            from langgraph.checkpoint.memory import InMemorySaver

            checkpointer = InMemorySaver()
        options = dict(compile_kwargs or {})
        options.setdefault("checkpointer", checkpointer)
        compiled = typed_graph.compile(**options)
        return cls(
            compiled,
            input_builder=resolved_builder,
            context_builder=context_builder,
            typed_graph=typed_graph,
            state_schema=resolved_schema,
            output_field=output_field,
            trace_store=trace_store,
            trace_name=trace_name,
            session_store=session_store,
            budget=budget,
            pricing=pricing,
            reply_extractor=reply_extractor,
        )

    @classmethod
    def from_agent(
        cls,
        graph: Any,
        *,
        input_builder: Callable[[ChatTurn], Any] | None = None,
        reply_extractor: Callable[[Mapping[str, Any]], Any] | None = None,
        trace_store: TraceStore | PostgresTraceStore | str = ":memory:",
        trace_name: str = "agent",
        session_store: ChatSessionStore | str | None = None,
        budget: RunBudget | None = None,
        pricing: Pricing | None = None,
    ) -> Self:
        """Build an assistant around a LangChain ``create_agent`` graph.

        Supplies message-based ``input_builder`` and final-AI/structured
        ``reply_extractor`` defaults; LangChain HITL middleware interrupts are
        surfaced as typed ``approval`` events and resumed on ``answer(...)``.
        The graph must be compiled with a checkpointer (for example
        ``create_agent(..., checkpointer=InMemorySaver())``) so threads,
        interrupts and multi-turn message history persist.
        """
        if getattr(graph, "checkpointer", None) is None:
            raise ValueError(
                "ChatAssistant.from_agent() requires a graph compiled with a "
                "checkpointer; pass checkpointer=InMemorySaver() to "
                "create_agent(...) (or a durable checkpointer in production)"
            )
        builder = input_builder or (
            lambda turn: {"messages": [HumanMessage(content=turn.message)]}
        )
        extractor = reply_extractor or _agent_reply_extractor
        return cls(
            graph,
            input_builder=builder,
            reply_extractor=extractor,
            trace_store=trace_store,
            trace_name=trace_name,
            session_store=session_store,
            budget=budget,
            pricing=pricing,
        )

    # ------------------------------------------------------------ lifecycle
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.store.close()
        self.session_store.close()

    # -------------------------------------------------------------- history
    def history(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return self.session_store.history(session_id)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self.session_store.clear(session_id)
            stale = [
                thread_id
                for thread_id, pending in self._pending.items()
                if pending.session_id == session_id
            ]
            for thread_id in stale:
                self._pending.pop(thread_id, None)

    def _append(self, session_id: str, item: dict[str, Any]) -> None:
        with self._lock:
            self.session_store.append(session_id, item)

    # -------------------------------------------------------------- pending
    @staticmethod
    def _pending_record(pending: _PendingAnswer) -> dict[str, Any]:
        record: dict[str, Any] = {
            "kind": pending.kind,
            "request": to_jsonable(pending.request),
            "session_id": pending.session_id,
            "user_scope": pending.user_scope,
            "message": pending.message,
            "turn_id": pending.turn_id,
        }
        if pending.turn_request is not None:
            record["turn_request"] = to_jsonable(dict(pending.turn_request))
        if pending.context is not None:
            record["context"] = to_jsonable(pending.context)
        return record

    def _save_pending(self, thread_id: str, pending: _PendingAnswer) -> None:
        self.session_store.save_pending(thread_id, self._pending_record(pending))

    def _restore_pending(self, thread_id: str) -> _PendingAnswer | None:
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
            )
            context = self.context_builder(turn)
        return _PendingAnswer(
            kind=str(record.get("kind") or "clarify"),
            request=record.get("request"),
            context=context,
            session_id=session_id,
            user_scope=str(record.get("user_scope") or ""),
            message=message,
            turn_id=turn_id,
            turn_request=turn_request,
        )

    def _get_pending(self, thread_id: str) -> _PendingAnswer | None:
        with self._lock:
            pending = self._pending.get(thread_id)
        if pending is not None:
            return pending
        restored = self._restore_pending(thread_id)
        if restored is not None:
            with self._lock:
                self._pending[thread_id] = restored
        return restored

    def has_pending(self, thread_id: str) -> bool:
        return self._get_pending(thread_id) is not None

    def pending_kind(self, thread_id: str) -> str | None:
        pending = self._get_pending(thread_id)
        return pending.kind if pending is not None else None

    def pending_questions(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """List unresolved HITL questions (optionally scoped to one session)."""
        lister = getattr(self.session_store, "list_pending", None)
        if callable(lister):
            with self._lock:
                return [dict(item) for item in lister(session_id)]
        items: list[dict[str, Any]] = []
        with self._lock:
            for thread_id, pending in self._pending.items():
                if session_id is not None and pending.session_id != session_id:
                    continue
                items.append({"thread_id": thread_id, **self._pending_record(pending)})
        return items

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
        overrides: Mapping[Any, Any] | None = None,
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
                turn=turn,
                overrides=overrides,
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
        overrides: Mapping[Any, Any] | None = None,
    ) -> AsyncIterator[ChatEvent]:
        pending = self._get_pending(thread_id)
        if pending is None:
            raise KeyError(f"no pending question for thread {thread_id!r}")
        scope = self._request_scope(request)
        if pending.user_scope and scope != pending.user_scope:
            raise PermissionError(f"thread {thread_id!r} belongs to another user")
        if pending.kind == "approval":
            action_requests = (
                pending.request.get("action_requests")
                if isinstance(pending.request, Mapping)
                else None
            )
            if isinstance(action_requests, list):
                if value is not _MISSING:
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
        self.session_store.delete_pending(thread_id)
        self._append(pending.session_id, {"role": "user", "text": label})
        answer_turn = ChatTurn(
            message=pending.message,
            session_id=pending.session_id,
            turn_id=pending.turn_id,
            thread_id=thread_id,
            request=pending.turn_request,
        )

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
                turn=answer_turn,
                overrides=overrides,
            ):
                yield event

        return events()

    async def invoke(
        self,
        message: str,
        session_id: str = "demo",
        *,
        request: Mapping[str, Any] | None = None,
        overrides: Mapping[Any, Any] | None = None,
    ) -> ChatEvent:
        """Consume one stream and return its terminal event."""
        last: ChatEvent | None = None
        async for event in self.stream(
            message, session_id, request=request, overrides=overrides
        ):
            last = event
        if last is None:  # pragma: no cover - defensive
            return ChatEvent(kind="error", message="assistant produced no events")
        return last

    def mcp(self, **kwargs: Any) -> Any:
        """Expose this assistant as an MCP server (requires ``mcp`` extra).

        Returns a FastMCP server with ``chat`` + ``answer`` tools and a
        ``langtyped://contracts`` resource when backed by a ``TypedGraph``.
        Keyword arguments are forwarded to
        :func:`langtyped.mcp.create_mcp_server`.
        """
        from ..mcp import create_mcp_server

        return create_mcp_server(self, **kwargs)

    # ------------------------------------------------------------ internals
    def _build_context(self, turn: ChatTurn) -> Any:
        if self.context_builder is None:
            return None
        return self.context_builder(turn)

    @staticmethod
    def _interrupt_payload(interrupt_item: Any) -> tuple[str, Any]:
        value = getattr(interrupt_item, "value", interrupt_item)
        if isinstance(value, Mapping):
            if isinstance(value.get("action_requests"), list):
                return "approval", dict(value)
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
        turn: ChatTurn | None = None,
        overrides: Mapping[Any, Any] | None = None,
    ) -> AsyncIterator[ChatEvent]:
        async with aresource_scope(overrides or None):
            async for event in self._run_turn_inner(
                graph_input=graph_input,
                config=config,
                context=context,
                thread_id=thread_id,
                session_id=session_id,
                user_scope=user_scope,
                action=action,
                trace_input=trace_input,
                turn=turn,
            ):
                yield event

    async def _run_turn_inner(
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
        turn: ChatTurn | None = None,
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
            budget_guard = (
                BudgetGuard(self.budget, pricing=self.pricing)
                if self.budget is not None
                else None
            )
            if budget_guard is not None:
                run_config = budget_guard.with_callbacks(run_config)
            with collect_tool_runs() as tool_log:
                try:
                    async for chunk in self.graph.astream(
                        graph_input,
                        run_config,
                        stream_mode="custom",
                        **stream_kwargs,
                    ):
                        if isinstance(chunk, Mapping):
                            stage = str(
                                chunk.get("stage") or chunk.get("kind") or "event"
                            )
                            label = str(
                                chunk.get("label")
                                or chunk.get("message")
                                or dict(chunk)
                            )
                        else:
                            stage = "event"
                            label = str(chunk)
                        yield ChatEvent(
                            kind="stage", message=label, data={"stage": stage}
                        )
                    if budget_guard is not None:
                        budget_guard.check()
                except Exception as exc:  # pragma: no cover - defensive path
                    active.set_error(str(exc))
                    yield ChatEvent(
                        kind="error",
                        message=str(exc),
                        data={
                            "trace_id": active.trace_id,
                            "tool_runs": [run.to_dict() for run in tool_log.snapshot()],
                        },
                    )
                    return
            tool_runs = [run.to_dict() for run in tool_log.snapshot()]

            snapshot = await self._get_state(config)
            if snapshot.interrupts:
                kind, request = self._interrupt_payload(snapshot.interrupts[0])
                pending = _PendingAnswer(
                    kind=kind,
                    request=request,
                    context=context,
                    session_id=session_id,
                    user_scope=user_scope,
                    message=turn.message if turn is not None else "",
                    turn_id=turn.turn_id if turn is not None else "",
                    turn_request=(
                        dict(turn.request)
                        if turn is not None and turn.request is not None
                        else None
                    ),
                )
                with self._lock:
                    self._pending[thread_id] = pending
                self._save_pending(thread_id, pending)
                active.set_status("interrupted")
                active.set_output({"status": "waiting", "thread_id": thread_id})
                if kind == "approval":
                    title = ""
                    if isinstance(request, Mapping):
                        raw_title = request.get("title")
                        if raw_title:
                            title = str(raw_title)
                        action_requests = request.get("action_requests")
                        if not title and isinstance(action_requests, list):
                            names = [
                                str(item.get("name") or "")
                                for item in action_requests
                                if isinstance(item, Mapping)
                            ]
                            names = [name for name in names if name]
                            if names:
                                title = "Approve " + ", ".join(names) + "?"
                    title = title or "Approval required"
                    yield ChatEvent(
                        kind="approval",
                        message=title,
                        data={
                            "thread_id": thread_id,
                            "trace_id": active.trace_id,
                            "request": request,
                            "tool_runs": tool_runs,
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
                            "tool_runs": tool_runs,
                        },
                    )
                return

            values = dict(snapshot.values or {})
            if self.reply_extractor is not None:
                raw_reply = self.reply_extractor(values)
            else:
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
            provenance_count = (
                provenance_record_count(values, self.state_schema)
                if self.state_schema is not None
                else 0
            )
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
                    "tool_runs": tool_runs,
                },
            )


__all__ = ["ChatAssistant", "ChatEvent", "ChatTurn"]
