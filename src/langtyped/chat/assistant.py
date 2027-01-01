"""Transport-independent ChatAssistant facade over LangGraph graphs.

The implementation is split into focused collaborators:

- :mod:`langtyped.chat.types` — events, turn metadata, active runs, pending HITL;
- :mod:`langtyped.chat.payloads` — graph reply/input extraction and chunks;
- :mod:`langtyped.chat.sanitize` — request/pending filtering and redaction;
- :mod:`langtyped.chat.hitl` — pending HITL persistence and resume payloads;
- :mod:`langtyped.chat.runs` — session locks, active runs and thread cleanup;
- :mod:`langtyped.chat.builders` — typed-graph/agent construction helpers;
- :mod:`langtyped.chat.runner` — one-turn streaming, timeout and reply assembly.

This module owns the public class surface and delegates the mechanics.
"""

from __future__ import annotations

import inspect
import logging
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any, Literal, Self

from langgraph.types import Command

from ..budgets import RunBudget
from ..tracing import PostgresTraceStore, Pricing, TraceStore, open_trace_store
from .builders import compile_typed_graph, validate_agent_graph
from .compaction import (
    HistoryCompactor,
    TokenCounter,
    estimate_history_tokens,
)
from .hitl import HitlManager
from .payloads import (
    agent_input_builder,
    agent_reply_extractor,
    interrupt_payload,
    make_thread_id,
    request_scope,
)
from .runner import get_graph_state, run_turn, run_turn_inner
from .runs import (
    RunRegistry,
    delete_thread_async,
    delete_thread_sync,
    effective_turn_timeout,
)
from .sanitize import PayloadSanitizer
from .session import ChatSessionStore, open_session_store
from .types import ActiveRun, ChatEvent, ChatTurn, PendingAnswer

_MISSING = object()
_PendingAnswer = PendingAnswer
_logger = logging.getLogger(__name__)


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
        resources: Any | None = None,
        thread_mode: Literal["turn", "session"] = "turn",
        request_filter: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
        exclude_request_keys: Sequence[str] = (),
        persist_context: bool = True,
        reply_metadata_builder: (
            Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any] | None]
            | None
        ) = None,
        outbox_drainer: Callable[[Any, Mapping[str, Any]], Any] | None = None,
        turn_timeout: float | None = None,
        metrics: Any | None = None,
        session_history_limit: int | None = None,
        pending_ttl_seconds: float | None = None,
        history_compactor: HistoryCompactor | None = None,
        history_compact_threshold: int | None = None,
        history_token_budget: int | None = None,
        history_token_counter: TokenCounter | None = None,
    ) -> None:
        if thread_mode not in ("turn", "session"):
            raise ValueError("thread_mode must be 'turn' or 'session'")
        if turn_timeout is not None and (
            isinstance(turn_timeout, bool)
            or not isinstance(turn_timeout, (int, float))
            or float(turn_timeout) <= 0
        ):
            raise ValueError("turn_timeout must be a positive number or None")
        if history_compactor is not None and not callable(history_compactor):
            raise TypeError("history_compactor must be callable or None")
        if history_compact_threshold is not None and (
            isinstance(history_compact_threshold, bool)
            or not isinstance(history_compact_threshold, int)
            or history_compact_threshold < 1
        ):
            raise ValueError("history_compact_threshold must be >= 1 or None")
        if history_token_budget is not None and (
            isinstance(history_token_budget, bool)
            or not isinstance(history_token_budget, int)
            or history_token_budget < 1
        ):
            raise ValueError("history_token_budget must be >= 1 or None")
        if history_token_counter is not None and not callable(history_token_counter):
            raise TypeError("history_token_counter must be callable or None")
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
        from ..tracing import Tracer

        self.tracer = Tracer(self.store)
        self.session_store = open_session_store(
            session_store,
            max_history_items=session_history_limit,
            pending_ttl_seconds=pending_ttl_seconds,
        )
        self.budget = budget
        self.pricing = pricing
        self.reply_extractor = reply_extractor
        self.thread_mode = thread_mode
        self.request_filter = request_filter
        self.exclude_request_keys = frozenset(str(key) for key in exclude_request_keys)
        self.persist_context = bool(persist_context)
        self.reply_metadata_builder = reply_metadata_builder
        self.outbox_drainer = outbox_drainer
        self.turn_timeout = float(turn_timeout) if turn_timeout is not None else None
        self.metrics = metrics
        self.session_history_limit = session_history_limit
        self.pending_ttl_seconds = pending_ttl_seconds
        self.history_compactor = history_compactor
        self.history_compact_threshold = history_compact_threshold
        self.history_token_budget = history_token_budget
        self.history_token_counter = history_token_counter
        self.resources = resources
        self._lock = threading.RLock()
        self._sanitizer = PayloadSanitizer(
            request_filter=request_filter,
            exclude_keys=self.exclude_request_keys,
            redactor=self.tracer.redactor,
        )
        self._hitl = HitlManager(
            self.session_store,
            self._sanitizer,
            context_builder=context_builder,
            history_getter=self.history,
            persist_context=self.persist_context,
            lock=self._lock,
            pending_ttl_seconds=pending_ttl_seconds,
        )
        self._runs = RunRegistry(
            thread_mode=thread_mode,
            lock=self._lock,
            metrics=metrics,
        )
        self._turn_outcomes = (
            metrics.counter(
                "chat_turns_total",
                "Chat turns by action/outcome",
                labelnames=("action", "outcome"),
            )
            if metrics is not None
            else None
        )
        self._budget_exceeded = (
            metrics.counter(
                "budget_exceeded_total",
                "Turns stopped by budget",
                labelnames=("reason",),
            )
            if metrics is not None
            else None
        )
        self._turn_timeouts = (
            metrics.counter(
                "chat_timeouts_total",
                "Chat turns terminated by timeout",
                labelnames=("reason",),
            )
            if metrics is not None
            else None
        )
        self._turn_cancellations = (
            metrics.counter(
                "chat_cancellations_total",
                "Chat turns terminated by cancellation",
                labelnames=("reason",),
            )
            if metrics is not None
            else None
        )
        self._outbox_drains = (
            metrics.counter(
                "outbox_drains_total",
                "Outbox drain attempts",
                labelnames=("outcome",),
            )
            if metrics is not None
            else None
        )
        self._outbox_actions = (
            metrics.counter(
                "outbox_actions_total",
                "Outbox actions by drain status",
                labelnames=("status",),
            )
            if metrics is not None
            else None
        )
        self._closed = False

    # ------------------------------------------------------------- factories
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
        resources: Any | None = None,
        thread_mode: Literal["turn", "session"] = "turn",
        request_filter: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
        exclude_request_keys: Sequence[str] = (),
        persist_context: bool = True,
        reply_metadata_builder: (
            Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any] | None]
            | None
        ) = None,
        outbox_drainer: Callable[[Any, Mapping[str, Any]], Any] | None = None,
        turn_timeout: float | None = None,
        metrics: Any | None = None,
        session_history_limit: int | None = None,
        pending_ttl_seconds: float | None = None,
        history_compactor: HistoryCompactor | None = None,
        history_compact_threshold: int | None = None,
        history_token_budget: int | None = None,
        history_token_counter: TokenCounter | None = None,
    ) -> Self:
        """Build a ChatAssistant from a ``TypedGraph`` without boilerplate.

        Compiles the graph with ``checkpointer`` (defaults to an ephemeral
        ``InMemorySaver`` for local demos — pass a persistent saver in
        production), stores ``typed_graph`` so outbox draining and
        ``state_hash`` work automatically, and derives ``state_schema``.

        Provide either ``input_builder=`` or ``input_model=``/``input_field=``
        to build the default ``{input_field: input_model(text=turn.message)}``
        mapping. With ``input_model=`` and no ``input_field=``, a unique state
        field of that model type is inferred automatically.
        """
        compiled, resolved_schema, resolved_builder = compile_typed_graph(
            typed_graph,
            checkpointer=checkpointer,
            compile_kwargs=compile_kwargs,
            input_builder=input_builder,
            input_model=input_model,
            input_field=input_field,
            input_text_field=input_text_field,
            state_schema=state_schema,
        )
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
            resources=(
                resources
                if resources is not None
                else getattr(typed_graph, "registry", None)
            ),
            thread_mode=thread_mode,
            request_filter=request_filter,
            exclude_request_keys=exclude_request_keys,
            persist_context=persist_context,
            reply_metadata_builder=reply_metadata_builder,
            outbox_drainer=outbox_drainer,
            turn_timeout=turn_timeout,
            metrics=metrics,
            session_history_limit=session_history_limit,
            pending_ttl_seconds=pending_ttl_seconds,
            history_compactor=history_compactor,
            history_compact_threshold=history_compact_threshold,
            history_token_budget=history_token_budget,
            history_token_counter=history_token_counter,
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
        resources: Any | None = None,
        thread_mode: Literal["turn", "session"] = "turn",
        request_filter: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
        exclude_request_keys: Sequence[str] = (),
        persist_context: bool = True,
        reply_metadata_builder: (
            Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any] | None]
            | None
        ) = None,
        outbox_drainer: Callable[[Any, Mapping[str, Any]], Any] | None = None,
        turn_timeout: float | None = None,
        metrics: Any | None = None,
        session_history_limit: int | None = None,
        pending_ttl_seconds: float | None = None,
        history_compactor: HistoryCompactor | None = None,
        history_compact_threshold: int | None = None,
        history_token_budget: int | None = None,
        history_token_counter: TokenCounter | None = None,
    ) -> Self:
        """Build an assistant around a LangChain ``create_agent`` graph.

        Supplies message-based ``input_builder`` and final-AI/structured
        ``reply_extractor`` defaults; LangChain HITL middleware interrupts are
        surfaced as typed ``approval`` events and resumed on ``answer(...)``.
        The graph must be compiled with a checkpointer (for example
        ``create_agent(..., checkpointer=InMemorySaver())``).
        """
        validate_agent_graph(graph)
        return cls(
            graph,
            input_builder=input_builder or agent_input_builder,
            reply_extractor=reply_extractor or agent_reply_extractor,
            trace_store=trace_store,
            trace_name=trace_name,
            session_store=session_store,
            budget=budget,
            pricing=pricing,
            resources=resources,
            thread_mode=thread_mode,
            request_filter=request_filter,
            exclude_request_keys=exclude_request_keys,
            persist_context=persist_context,
            reply_metadata_builder=reply_metadata_builder,
            outbox_drainer=outbox_drainer,
            turn_timeout=turn_timeout,
            metrics=metrics,
            session_history_limit=session_history_limit,
            pending_ttl_seconds=pending_ttl_seconds,
            history_compactor=history_compactor,
            history_compact_threshold=history_compact_threshold,
            history_token_budget=history_token_budget,
            history_token_counter=history_token_counter,
        )

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.store.close()
        self.session_store.close()

    def active_runs(self) -> list[ActiveRun]:
        return self._runs.active_runs()

    def cancel_run(self, run_or_session_id: str) -> int:
        """Cancel active run(s) matching run_id, session_id or thread_id."""
        return self._runs.cancel_run(run_or_session_id)

    async def shutdown(self, timeout: float = 5.0) -> None:
        """Wait briefly for active turns, cancel stragglers, then close stores."""
        await self._runs.wait_for_active(timeout)
        self.close()

    def _effective_turn_timeout(self) -> float | None:
        return effective_turn_timeout(self.turn_timeout, self.budget)

    # --------------------------------------------------------------- session
    def history(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return self.session_store.history(session_id)

    def _session_lock(self, session_id: str) -> Any:
        return self._runs.session_lock(session_id)

    def _remember_thread(self, session_id: str, thread_id: str) -> None:
        self._runs.remember_thread(session_id, thread_id)

    def _candidate_threads(
        self, session_id: str, request: Mapping[str, Any] | None
    ) -> set[str]:
        return self._runs.candidate_threads(session_id, request)

    _delete_thread_sync = staticmethod(delete_thread_sync)
    _delete_thread_async = staticmethod(delete_thread_async)

    def clear(
        self, session_id: str, *, request: Mapping[str, Any] | None = None
    ) -> None:
        with self._lock:
            self.session_store.clear(session_id)
            self._hitl.clear_session(session_id)
        for thread_id in self._candidate_threads(session_id, request):
            self._delete_thread_sync(self.graph, thread_id)

    async def aclear(
        self, session_id: str, *, request: Mapping[str, Any] | None = None
    ) -> None:
        with self._lock:
            self.session_store.clear(session_id)
            self._hitl.clear_session(session_id)
        for thread_id in self._candidate_threads(session_id, request):
            await self._delete_thread_async(self.graph, thread_id)

    def _history_compaction_due(self, items: Sequence[Mapping[str, Any]]) -> bool:
        if not items:
            return False
        threshold = self.history_compact_threshold
        budget = self.history_token_budget
        if threshold is None and budget is None:
            return True
        if threshold is not None and len(items) >= threshold:
            return True
        return bool(
            budget is not None
            and estimate_history_tokens(items, self.history_token_counter) > budget
        )

    def _store_compacted(
        self,
        session_id: str,
        items: list[dict[str, Any]],
        raw: Any,
    ) -> int:
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
            _logger.warning(
                "history compactor must return a sequence for session %r",
                session_id,
            )
            return 0
        compacted = [dict(item) for item in raw if isinstance(item, Mapping)]
        if compacted == items:
            return 0
        replacer = getattr(self.session_store, "replace_history", None)
        if not callable(replacer):
            _logger.warning(
                "session store %s does not support replace_history; "
                "skipping compaction",
                type(self.session_store).__name__,
            )
            return 0
        with self._lock:
            replacer(session_id, compacted)
        return len(items) - len(compacted)

    def compact_history(
        self,
        session_id: str,
        *,
        compactor: HistoryCompactor | None = None,
        threshold: int | None = None,
        token_budget: int | None = None,
        force: bool = False,
    ) -> int:
        """Synchronously compact stored history; returns items removed.

        Async compactors must be awaited through :meth:`acompact_history`.
        ``threshold``/``token_budget`` override the assistant defaults for this
        call; ``force=True`` bypasses trigger checks.
        """
        fn = compactor if compactor is not None else self.history_compactor
        if fn is None:
            return 0
        with self._lock:
            items = self.session_store.history(session_id)
            if not items:
                return 0
            if not force:
                due = self._history_compaction_due(items)
                if threshold is not None:
                    due = due or len(items) >= threshold
                if token_budget is not None:
                    due = due or (
                        estimate_history_tokens(items, self.history_token_counter)
                        > token_budget
                    )
                if not due:
                    return 0
            try:
                raw = fn([dict(item) for item in items])
            except Exception:  # noqa: BLE001 - compaction is best-effort
                _logger.warning(
                    "history compactor failed for session %r", session_id, exc_info=True
                )
                return 0
            if inspect.isawaitable(raw):
                closer = getattr(raw, "close", None)
                if callable(closer):
                    closer()
                raise TypeError(
                    "history compactor is async; use `await acompact_history(...)`"
                )
            return self._store_compacted(session_id, items, raw)

    async def acompact_history(
        self,
        session_id: str,
        *,
        compactor: HistoryCompactor | None = None,
        threshold: int | None = None,
        token_budget: int | None = None,
        force: bool = False,
    ) -> int:
        """Asynchronously compact stored history (supports sync or async compactors)."""
        fn = compactor if compactor is not None else self.history_compactor
        if fn is None:
            return 0
        with self._lock:
            items = self.session_store.history(session_id)
        if not items:
            return 0
        if not force:
            due = self._history_compaction_due(items)
            if threshold is not None:
                due = due or len(items) >= threshold
            if token_budget is not None:
                due = due or (
                    estimate_history_tokens(items, self.history_token_counter)
                    > token_budget
                )
            if not due:
                return 0
        try:
            raw = fn([dict(item) for item in items])
            if inspect.isawaitable(raw):
                raw = await raw
        except Exception:  # noqa: BLE001 - compaction is best-effort
            _logger.warning(
                "history compactor failed for session %r", session_id, exc_info=True
            )
            return 0
        return self._store_compacted(session_id, items, raw)

    async def _maybe_acompact_history(self, session_id: str) -> int:
        if self.history_compactor is None:
            return 0
        return await self.acompact_history(session_id)

    def _append(self, session_id: str, item: dict[str, Any]) -> None:
        with self._lock:
            self.session_store.append(session_id, item)

    # --------------------------------------------------------------- pending
    def _sanitize_mapping(
        self, value: Mapping[str, Any], *, is_request: bool = False
    ) -> dict[str, Any]:
        return self._sanitizer.sanitize_mapping(value, is_request=is_request)

    def _sanitize_value(self, value: Any) -> Any:
        return self._sanitizer.sanitize_value(value)

    def _pending_record(self, pending: PendingAnswer) -> dict[str, Any]:
        return self._hitl.record(pending)

    def _save_pending(self, thread_id: str, pending: PendingAnswer) -> None:
        self._hitl.save(thread_id, pending)

    def _restore_pending(self, thread_id: str) -> PendingAnswer | None:
        return self._hitl.restore(thread_id)

    def _get_pending(self, thread_id: str) -> PendingAnswer | None:
        return self._hitl.get(thread_id)

    def has_pending(self, thread_id: str) -> bool:
        return self._hitl.has(thread_id)

    def pending_kind(self, thread_id: str) -> str | None:
        return self._hitl.kind(thread_id)

    def pending_questions(self, session_id: str | None = None) -> list[dict[str, Any]]:
        """List unresolved HITL questions (optionally scoped to one session)."""
        return self._hitl.questions(session_id)

    def prune_pending(self) -> int:
        """Delete expired pending questions; returns the number removed."""
        store_pruner = getattr(self.session_store, "prune_pending", None)
        store_pruned = int(store_pruner()) if callable(store_pruner) else 0
        local_pruned = self._hitl.prune_expired()
        return max(store_pruned, local_pruned)

    # ---------------------------------------------------------------- threads
    @staticmethod
    def _request_scope(request: Mapping[str, Any] | None) -> str:
        return request_scope(request)

    def _make_thread_id(self, session_id: str, user_scope: str, turn_id: str) -> str:
        return make_thread_id(self.thread_mode, session_id, user_scope, turn_id)

    async def _previous_state(self, thread_id: str) -> Mapping[str, Any] | None:
        try:
            snapshot = await self._get_state({"configurable": {"thread_id": thread_id}})
        except Exception:  # noqa: BLE001 - graphs without a checkpointer
            return None
        values = getattr(snapshot, "values", None)
        if isinstance(values, Mapping) and values:
            return dict(values)
        return None

    # ----------------------------------------------------------------- public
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
        if self.thread_mode == "session":
            pending = self.pending_questions(session_id=session_id)
            if pending:
                thread = str(pending[0].get("thread_id") or "")
                raise ValueError(
                    f"session {session_id!r} has a pending question "
                    f"(thread_id={thread!r}); answer it first"
                )
        turn_id = uuid.uuid4().hex[:10]
        user_scope = self._request_scope(request)
        thread_id = self._make_thread_id(session_id, user_scope, turn_id)
        self._remember_thread(session_id, thread_id)
        history = tuple(self.history(session_id))
        sanitized_request = (
            self._sanitize_mapping(request, is_request=True)
            if request is not None
            else None
        )

        async def events() -> AsyncIterator[ChatEvent]:
            async with self._session_lock(session_id):
                state = await self._previous_state(thread_id)
                turn = ChatTurn(
                    message=text,
                    session_id=session_id,
                    turn_id=turn_id,
                    thread_id=thread_id,
                    request=request,
                    history=history,
                    state=state,
                )
                graph_input = self.input_builder(turn)
                context = self._build_context(turn)
                self._append(session_id, {"role": "user", "text": text})
                await self._maybe_acompact_history(session_id)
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
                        "request": sanitized_request,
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
        resume, label = HitlManager.build_resume(
            pending,
            approved=approved,
            text=text,
            note=note,
            value=value,
            value_provided=value is not _MISSING,
        )
        self._hitl.discard(thread_id)
        self._remember_thread(pending.session_id, thread_id)
        self._append(pending.session_id, {"role": "user", "text": label})
        history = tuple(self.history(pending.session_id))
        sanitized_request = (
            self._sanitize_mapping(request, is_request=True)
            if request is not None
            else None
        )
        answer_turn = ChatTurn(
            message=pending.message,
            session_id=pending.session_id,
            turn_id=pending.turn_id,
            thread_id=thread_id,
            request=pending.turn_request,
            history=history,
        )

        async def events() -> AsyncIterator[ChatEvent]:
            async with self._session_lock(pending.session_id):
                await self._maybe_acompact_history(pending.session_id)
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
                        "request": sanitized_request,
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
        """Expose this assistant as an MCP server (requires ``mcp`` extra)."""
        from ..mcp import create_mcp_server

        return create_mcp_server(self, **kwargs)

    # -------------------------------------------------------------- internals
    def _build_context(self, turn: ChatTurn) -> Any:
        if self.context_builder is None:
            return None
        return self.context_builder(turn)

    @staticmethod
    def _interrupt_payload(interrupt_item: Any) -> tuple[str, Any]:
        return interrupt_payload(interrupt_item)

    async def _get_state(self, config: Mapping[str, Any]) -> Any:
        return await get_graph_state(self.graph, config)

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
        async for event in run_turn(
            self,
            graph_input=graph_input,
            config=config,
            context=context,
            thread_id=thread_id,
            session_id=session_id,
            user_scope=user_scope,
            action=action,
            trace_input=trace_input,
            turn=turn,
            overrides=overrides,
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
        async for event in run_turn_inner(
            self,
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


__all__ = [
    "ActiveRun",
    "ChatAssistant",
    "ChatEvent",
    "ChatTurn",
    "HistoryCompactor",
]
