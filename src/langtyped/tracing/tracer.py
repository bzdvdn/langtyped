"""Tracer: run-scoped traces, nested spans and a wrapper for any LangGraph graph."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import queue
import threading
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from langchain_core.callbacks import BaseCallbackHandler, BaseCallbackManager

from .graph_proxy import TracedGraph, trace_graph
from .io_types import runtime_type_names
from .postgres import PostgresTraceStore
from .pricing import Pricing, attach_cost
from .redact import Redactor, redact_text_value, redact_value
from .serialize import format_error
from .store import TraceStore, elapsed_ms, now_iso, open_trace_store
from .tool_runs import ToolRun, record_tool_run

_UNSET = object()
_log = logging.getLogger(__name__)


def _swallow_tracing_error(operation: str, exc: BaseException) -> None:
    _log.warning("tracing operation %s failed: %s", operation, exc, exc_info=True)


@dataclass(frozen=True)
class TraceLimits:
    """Write-time limits for one recorded trace.

    When a cap is reached extra spans/data are dropped and the trace metadata
    is marked with ``trace_truncated: true`` instead of growing without bound.
    Pass ``None`` for any field to disable that cap.
    """

    max_spans: int | None = 5000
    max_refs_per_span: int | None = 50
    max_llm_calls_per_span: int | None = 20
    max_operations_per_span: int | None = 50
    max_data_chars: int | None = 1500
    max_decisions: int | None = 1000

    def __post_init__(self) -> None:
        for name in (
            "max_spans",
            "max_refs_per_span",
            "max_llm_calls_per_span",
            "max_operations_per_span",
            "max_data_chars",
            "max_decisions",
        ):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"TraceLimits.{name} must be >= 0 or None")


@dataclass
class ActiveTrace:
    """Handle for the trace currently being recorded."""

    store: TraceStore
    trace_id: str
    name: str
    started: float
    max_payload_chars: int = 4000
    redactor: Redactor | None = None
    pricing: Pricing | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    output: Any = _UNSET
    status: str = "success"
    error: str | None = None
    limits: TraceLimits = field(default_factory=TraceLimits)
    writer: Any = field(default=None, repr=False)
    span_count: int = 0
    llm_count: int = 0
    truncated: bool = False
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    def set_output(self, value: Any) -> ActiveTrace:
        self.output = value
        return self

    def set_status(self, status: str) -> ActiveTrace:
        self.status = status
        return self

    def set_error(self, error: str) -> ActiveTrace:
        self.status = "error"
        self.error = error
        return self

    def add_metadata(self, **values: Any) -> ActiveTrace:
        self.metadata.update(values)
        return self

    def reserve_span(self, kind: str) -> bool:
        """Reserve capacity for one span; returns ``False`` if capped."""
        with self._lock:
            if self.limits.max_spans is not None and (
                self.span_count >= self.limits.max_spans
            ):
                self.truncated = True
                return False
            if (
                kind == "llm"
                and self.limits.max_llm_calls_per_span is not None
                and self.llm_count >= self.limits.max_llm_calls_per_span
            ):
                self.truncated = True
                return False
            self.span_count += 1
            if kind == "llm":
                self.llm_count += 1
            return True

    def limit_metadata(self, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        """Trim metadata lists to the configured per-span/trace caps."""
        result = dict(metadata or {})
        limits = self.limits

        def clamp(key: str, maximum: int | None) -> None:
            value = result.get(key)
            if not isinstance(value, list):
                return
            if maximum is not None and len(value) > maximum:
                result[key] = value[:maximum]
                self.truncated = True

        clamp("reads", limits.max_refs_per_span)
        clamp("writes", limits.max_refs_per_span)
        clamp("operations", limits.max_operations_per_span)
        clamp("decisions", limits.max_decisions)
        return result

    def add_span(self, name: str, **kwargs: Any) -> None:
        writer = self.writer
        if writer is None:
            return
        try:
            writer.add_span(self.trace_id, name, **kwargs)
        except Exception as exc:  # noqa: BLE001 - tracing is best-effort
            _swallow_tracing_error("add_span", exc)

    def finish(self, **kwargs: Any) -> None:
        writer = self.writer
        metadata = self.limit_metadata(self.metadata)
        if self.truncated:
            metadata["trace_truncated"] = True
            kwargs["metadata"] = metadata
        if writer is None:
            return
        try:
            writer.finish_trace(self.trace_id, **kwargs)
        except Exception as exc:  # noqa: BLE001 - tracing is best-effort
            _swallow_tracing_error("finish_trace", exc)


@dataclass
class SpanHandle:
    """Handle for one span; methods are no-ops when no trace is active."""

    span_id: str | None = None
    input: Any = _UNSET
    output: Any = _UNSET
    status: str = "success"
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def set_input(self, value: Any) -> SpanHandle:
        self.input = value
        return self

    def set_output(self, value: Any) -> SpanHandle:
        self.output = value
        return self

    def set_status(self, status: str) -> SpanHandle:
        self.status = status
        return self

    def set_error(self, error: str) -> SpanHandle:
        self.status = "error"
        self.error = error
        return self

    def add_metadata(self, **values: Any) -> SpanHandle:
        self.metadata.update(values)
        return self


_ACTIVE_TRACE: contextvars.ContextVar[ActiveTrace | None] = contextvars.ContextVar(
    "langtyped_active_trace", default=None
)
_SPAN_STACK: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "langtyped_span_stack", default=()
)
_STEP_STACK: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "langtyped_step_stack", default=()
)


def _is_interrupt(exc: BaseException) -> bool:
    return any(
        base.__name__ in ("GraphInterrupt", "Interrupt") for base in type(exc).__mro__
    )


def _is_cancelled(exc: BaseException) -> bool:
    return isinstance(exc, asyncio.CancelledError)


def current_trace() -> ActiveTrace | None:
    """The active trace for this execution context, if tracing is enabled."""
    return _ACTIVE_TRACE.get()


def current_trace_id() -> str | None:
    active = _ACTIVE_TRACE.get()
    return active.trace_id if active is not None else None


def current_parent_span_id() -> str | None:
    stack = _SPAN_STACK.get()
    return stack[-1] if stack else None


def current_step() -> str | None:
    """Name of the enclosing typed node/step span, if any."""
    stack = _STEP_STACK.get()
    return stack[-1] if stack else None


@contextmanager
def span(
    name: str,
    *,
    kind: str = "node",
    input: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """Record a child span in the active trace (no-op without a trace)."""
    active = _ACTIVE_TRACE.get()
    if active is None:
        yield SpanHandle()
        return
    if not active.reserve_span(kind):
        yield SpanHandle()
        return
    span_id = uuid.uuid4().hex
    started = time.perf_counter()
    started_at = now_iso()
    stack = _SPAN_STACK.get()
    parent_id = stack[-1] if stack else None
    token = _SPAN_STACK.set((*stack, span_id))
    step_stack = _STEP_STACK.get()
    step = name if kind == "node" else (step_stack[-1] if step_stack else None)
    step_token = _STEP_STACK.set((*step_stack, name)) if kind == "node" else None
    base_metadata = dict(metadata or {})
    if step is not None and "step" not in base_metadata:
        base_metadata["step"] = step
    handle = SpanHandle(span_id=span_id, input=input)
    span_error: str | None = None
    try:
        yield handle
    except BaseException as exc:
        if _is_interrupt(exc):
            handle.status = "interrupted"
        elif _is_cancelled(exc):
            handle.status = "cancelled"
        else:
            span_error = format_error(exc, max_chars=active.max_payload_chars)
            handle.status = "error"
            handle.error = span_error
        raise
    finally:
        try:
            error_text = span_error or handle.error
            input_value = None if handle.input is _UNSET else handle.input
            output_value = None if handle.output is _UNSET else handle.output
            span_metadata = active.limit_metadata({**base_metadata, **handle.metadata})
            if "input_types" not in span_metadata:
                input_types = runtime_type_names(input_value)
                if input_types:
                    span_metadata["input_types"] = input_types
            if "output_types" not in span_metadata and kind != "llm":
                output_types = runtime_type_names(output_value)
                if output_types:
                    span_metadata["output_types"] = output_types
            duration_ms = elapsed_ms(started)
            redacted_input = redact_value(active.redactor, input_value)
            redacted_output = redact_value(active.redactor, output_value)
            redacted_error = (
                redact_text_value(active.redactor, error_text) if error_text else None
            )
            redacted_metadata = redact_value(
                active.redactor,
                attach_cost(
                    active.pricing,
                    kind=kind,
                    name=name,
                    metadata=span_metadata,
                ),
            )
            active.add_span(
                name,
                kind=kind,
                span_id=span_id,
                status=handle.status,
                started_at=started_at,
                input=redacted_input,
                output=redacted_output,
                error=redacted_error,
                duration_ms=duration_ms,
                parent_id=parent_id,
                metadata=redacted_metadata,
                max_payload_chars=active.max_payload_chars,
            )
            if kind == "tool":
                step_value = (
                    str(span_metadata.get("step"))
                    if span_metadata.get("step") is not None
                    else None
                )
                record_tool_run(
                    ToolRun(
                        name=name,
                        duration_ms=duration_ms,
                        status=handle.status,
                        input=redacted_input,
                        output=redacted_output,
                        error=redacted_error,
                        trace_id=active.trace_id,
                        span_id=span_id,
                        step=step_value,
                        metadata=(
                            dict(redacted_metadata)
                            if isinstance(redacted_metadata, dict)
                            else {}
                        ),
                    )
                )
        except Exception as exc:  # noqa: BLE001 - tracing is best-effort
            _swallow_tracing_error("span.finish", exc)
        finally:
            _SPAN_STACK.reset(token)
            if step_token is not None:
                _STEP_STACK.reset(step_token)


class _SyncWriter:
    def __init__(self, store: Any) -> None:
        self.store = store

    def create_trace(self, trace_id: str, **kwargs: Any) -> None:
        self.store.create_trace(trace_id=trace_id, **kwargs)

    def add_span(self, trace_id: str, name: str, **kwargs: Any) -> None:
        self.store.add_span(trace_id, name, **kwargs)

    def finish_trace(self, trace_id: str, **kwargs: Any) -> None:
        self.store.finish_trace(trace_id, **kwargs)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class _BackgroundWriter:
    """Serialize trace writes onto a daemon worker thread (best-effort)."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self._queue: queue.Queue[tuple[str, tuple[Any, ...], dict[str, Any]] | None] = (
            queue.Queue()
        )
        self._thread = threading.Thread(
            target=self._run, name="langtyped-trace-writer", daemon=True
        )
        self._thread.start()

    def _enqueue(self, method: str, *args: Any, **kwargs: Any) -> None:
        self._queue.put((method, args, kwargs))

    def create_trace(self, trace_id: str, **kwargs: Any) -> None:
        self._enqueue("create_trace", trace_id=trace_id, **kwargs)

    def add_span(self, trace_id: str, name: str, **kwargs: Any) -> None:
        self._enqueue("add_span", trace_id, name, **kwargs)

    def finish_trace(self, trace_id: str, **kwargs: Any) -> None:
        self._enqueue("finish_trace", trace_id, **kwargs)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                method, args, kwargs = item
                target = getattr(self.store, method)
                target(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - background tracing best-effort
                _swallow_tracing_error("background_write", exc)
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        self._queue.join()

    def close(self) -> None:
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=5.0)


class Tracer:
    """Creates trace records and child spans in a :class:`TraceStore`."""

    def __init__(
        self,
        store: TraceStore | PostgresTraceStore | str | Path = ("langtyped_traces.db"),
        *,
        max_payload_chars: int = 4000,
        redactor: Redactor | bool | None = True,
        pricing: Pricing | bool | None = None,
        limits: TraceLimits | None = None,
        background: bool = False,
        scope: str | None = None,
    ) -> None:
        from .callbacks import TracerCallbackHandler

        if max_payload_chars < 1:
            raise ValueError("max_payload_chars must be >= 1")
        self.store = cast(TraceStore, open_trace_store(store))
        self.background = bool(background)
        if limits is None:
            limits = TraceLimits(
                max_spans=None,
                max_refs_per_span=None,
                max_llm_calls_per_span=None,
                max_operations_per_span=None,
                max_data_chars=max_payload_chars,
                max_decisions=None,
            )
        self.limits = limits
        if limits.max_data_chars is not None:
            self.max_payload_chars = int(limits.max_data_chars)
        else:
            self.max_payload_chars = max_payload_chars
        self.scope = scope
        self.pricing = (
            Pricing.default()
            if pricing is True
            else None
            if pricing is False or pricing is None
            else pricing
        )
        self.redactor = (
            Redactor() if redactor is True else None if redactor is False else redactor
        )
        self._writer: Any = (
            _BackgroundWriter(self.store)
            if self.background
            else _SyncWriter(self.store)
        )
        self._callback_handler: BaseCallbackHandler = TracerCallbackHandler()

    def with_callbacks(self, config: Any = None) -> dict[str, Any]:
        """Return a config copy with this tracer's LLM/tool callback attached."""
        merged: dict[str, Any] = dict(config or {})
        existing = merged.get("callbacks")
        handler = self._callback_handler
        if existing is None:
            merged["callbacks"] = [handler]
        elif isinstance(existing, (list, tuple)):
            callbacks = list(existing)
            if not any(item is handler for item in callbacks):
                callbacks.append(handler)
            merged["callbacks"] = callbacks
        elif isinstance(existing, BaseCallbackManager):
            manager = existing.copy()
            manager.add_handler(handler, inherit=True)
            merged["callbacks"] = manager
        elif isinstance(existing, BaseCallbackHandler):
            if existing is not handler:
                merged["callbacks"] = [existing, handler]
        else:
            merged["callbacks"] = [existing, handler]
        return merged

    def prune(
        self,
        *,
        max_age_days: float | None = None,
        keep_last: int | None = None,
    ) -> int:
        """Delete old traces (and their spans); returns number deleted."""
        return self.store.prune(max_age_days=max_age_days, keep_last=keep_last)

    def flush(self) -> None:
        """Block until queued background writes are persisted."""
        writer = getattr(self, "_writer", None)
        if writer is not None:
            writer.flush()

    async def aflush(self) -> None:
        self.flush()

    async def aclose(self) -> None:
        self.flush()
        writer = getattr(self, "_writer", None)
        if writer is not None:
            writer.close()

    def close(self) -> None:
        writer = getattr(self, "_writer", None)
        if writer is not None:
            writer.close()

    @contextmanager
    def trace(
        self,
        name: str,
        input: Any = None,
        *,
        thread_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        scope: str | None = None,
    ) -> Iterator[ActiveTrace]:
        meta = dict(metadata or {})
        resolved_scope = scope if scope is not None else self.scope
        if resolved_scope:
            meta.setdefault("scope", resolved_scope)
        meta = redact_value(self.redactor, meta)
        trace_id = uuid.uuid4().hex
        try:
            self._writer.create_trace(
                trace_id,
                name=name,
                input=redact_value(self.redactor, input),
                thread_id=thread_id,
                run_id=run_id,
                metadata=meta,
                max_payload_chars=self.max_payload_chars,
            )
        except Exception as exc:  # noqa: BLE001 - best-effort tracing
            _swallow_tracing_error("create_trace", exc)
        active = ActiveTrace(
            store=self.store,
            trace_id=trace_id,
            name=name,
            started=time.perf_counter(),
            max_payload_chars=self.max_payload_chars,
            redactor=self.redactor,
            pricing=self.pricing,
            metadata=meta,
            limits=self.limits,
            writer=self._writer,
        )
        trace_token = _ACTIVE_TRACE.set(active)
        stack_token = _SPAN_STACK.set(())
        try:
            yield active
        except GeneratorExit:
            active.finish(
                status="cancelled",
                output=redact_value(
                    self.redactor,
                    None if active.output is _UNSET else active.output,
                ),
                duration_ms=elapsed_ms(active.started),
                metadata=active.metadata,
                max_payload_chars=self.max_payload_chars,
            )
            raise
        except BaseException as exc:
            if _is_interrupt(exc):
                active.status = "interrupted"
                error: str | None = None
            elif _is_cancelled(exc):
                active.status = "cancelled"
                error = redact_text_value(self.redactor, "cancelled")
                active.error = error
            else:
                error = redact_text_value(
                    self.redactor,
                    format_error(exc, max_chars=self.max_payload_chars),
                )
                active.status = "error"
                active.error = error
            active.finish(
                status=active.status,
                output=redact_value(
                    self.redactor,
                    None if active.output is _UNSET else active.output,
                ),
                error=error,
                duration_ms=elapsed_ms(active.started),
                metadata=active.metadata,
                max_payload_chars=self.max_payload_chars,
            )
            raise
        else:
            active.finish(
                status=active.status,
                output=redact_value(
                    self.redactor,
                    None if active.output is _UNSET else active.output,
                ),
                error=(
                    redact_text_value(self.redactor, active.error)
                    if active.error
                    else None
                ),
                duration_ms=elapsed_ms(active.started),
                metadata=active.metadata,
                max_payload_chars=self.max_payload_chars,
            )
        finally:
            _SPAN_STACK.reset(stack_token)
            _ACTIVE_TRACE.reset(trace_token)

    def wrap(self, graph: Any, *, name: str | None = None) -> TracedGraph:
        """Wrap any LangGraph graph/Runnable with automatic root traces."""
        return TracedGraph(self, graph, name=name)

    # Lifecycle hooks (no-ops on the local Tracer; CompositeTracer forwards).
    @property
    def wants_llm_deltas(self) -> bool:
        return False

    def on_generation_start(self, run_id: str, generation: int) -> None:
        return None

    def on_llm_delta(
        self,
        agent: str,
        step: str,
        delta: str,
        provider: str,
        model: str,
        streamed: bool,
    ) -> None:
        return None

    def on_agent_start(self, agent: Any, event: Any, reads: list[Any]) -> None:
        return None

    def on_agent_retry(self, agent: Any, attempt: int, error: BaseException) -> None:
        return None

    def on_tool_start(self, tool: str, args: dict[str, Any] | None) -> None:
        return None

    def on_tool_end(self, run: Any) -> None:
        return None

    def on_commit(self, commit: Any) -> None:
        return None


class CompositeTracer(Tracer):
    """Fan out trace lifecycle hooks to multiple tracers/sinks.

    The first :class:`Tracer` in ``tracers`` is the primary sink used for
    context propagation and local span recording. Other entries can be tracers
    or observational hooks (for example :class:`langtyped.metrics.MetricsTracer`)
    which receive ``record_trace(detail)``/``on_trace(detail)`` after a trace
    completes. Individual sink failures are isolated and logged.
    """

    def __init__(
        self,
        tracers: Iterable[Any],
        *,
        limits: TraceLimits | None = None,
        scope: str | None = None,
    ) -> None:
        self.tracers: list[Any] = list(tracers)
        primary = next(
            (
                item
                for item in self.tracers
                if isinstance(item, Tracer) and item is not self
            ),
            None,
        )
        if primary is None:
            primary = Tracer(TraceStore(":memory:"), limits=limits, scope=scope)
            self.tracers.insert(0, primary)
        self._primary: Tracer = primary
        resolved_limits = limits or getattr(primary, "limits", None) or TraceLimits()
        super().__init__(
            store=primary.store,
            max_payload_chars=getattr(primary, "max_payload_chars", 4000),
            redactor=primary.redactor,
            pricing=primary.pricing,
            limits=resolved_limits,
            background=False,
            scope=scope if scope is not None else getattr(primary, "scope", None),
        )
        # Keep the primary writer for context/span recording.
        self._writer = getattr(primary, "_writer", self._writer)
        self._callback_handler = primary._callback_handler
        if limits is not None:
            for tracer in self.tracers:
                if isinstance(tracer, Tracer) and tracer is not self:
                    tracer.limits = limits
                    if limits.max_data_chars is not None:
                        tracer.max_payload_chars = int(limits.max_data_chars)

    def with_callbacks(self, config: Any = None) -> dict[str, Any]:
        return self._primary.with_callbacks(config)

    def wrap(self, graph: Any, *, name: str | None = None) -> TracedGraph:
        return TracedGraph(self, graph, name=name)

    def prune(
        self,
        *,
        max_age_days: float | None = None,
        keep_last: int | None = None,
    ) -> int:
        return self._primary.prune(max_age_days=max_age_days, keep_last=keep_last)

    def _fanout_trace(self, trace_id: str) -> None:
        try:
            detail = self._primary.store.get_trace(trace_id)
        except Exception as exc:  # noqa: BLE001
            _swallow_tracing_error("composite.read_trace", exc)
            return
        if detail is None:
            return
        for tracer in self.tracers:
            if tracer is self._primary or tracer is self:
                continue
            try:
                recorder = getattr(tracer, "record_trace", None)
                if callable(recorder):
                    recorder(detail)
                    continue
                observer = getattr(tracer, "on_trace", None)
                if callable(observer):
                    observer(detail)
            except Exception as exc:  # noqa: BLE001 - isolate one bad sink
                _swallow_tracing_error(f"{type(tracer).__name__}.record_trace", exc)

    @contextmanager
    def trace(
        self,
        name: str,
        input: Any = None,
        *,
        thread_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        scope: str | None = None,
    ) -> Iterator[ActiveTrace]:
        active: ActiveTrace | None = None
        try:
            with self._primary.trace(
                name,
                input,
                thread_id=thread_id,
                run_id=run_id,
                metadata=metadata,
                scope=scope,
            ) as active:
                yield active
        finally:
            if active is not None:
                self._fanout_trace(active.trace_id)

    def flush(self) -> None:
        for tracer in self.tracers:
            flush = getattr(tracer, "flush", None)
            if callable(flush):
                try:
                    flush()
                except Exception as exc:  # noqa: BLE001
                    _swallow_tracing_error(f"{type(tracer).__name__}.flush", exc)

    async def aflush(self) -> None:
        for tracer in self.tracers:
            flush = getattr(tracer, "aflush", None) or getattr(tracer, "flush", None)
            if callable(flush):
                try:
                    result = flush()
                    if hasattr(result, "__await__"):
                        await result
                except Exception as exc:  # noqa: BLE001
                    _swallow_tracing_error(f"{type(tracer).__name__}.flush", exc)

    async def aclose(self) -> None:
        for tracer in self.tracers:
            closer = getattr(tracer, "aclose", None)
            if callable(closer):
                try:
                    result = closer()
                    if hasattr(result, "__await__"):
                        await result
                except Exception as exc:  # noqa: BLE001
                    _swallow_tracing_error(f"{type(tracer).__name__}.aclose", exc)
            else:
                sync_close = getattr(tracer, "close", None)
                if callable(sync_close):
                    try:
                        sync_close()
                    except Exception as exc:  # noqa: BLE001
                        _swallow_tracing_error(f"{type(tracer).__name__}.close", exc)

    @property
    def wants_llm_deltas(self) -> bool:
        return any(
            bool(getattr(tracer, "wants_llm_deltas", False)) for tracer in self.tracers
        )

    def _forward(self, method: str, *args: Any) -> None:
        for tracer in self.tracers:
            callback = getattr(tracer, method, None)
            if not callable(callback):
                continue
            try:
                callback(*args)
            except Exception as exc:  # noqa: BLE001 - isolate one bad tracer
                _swallow_tracing_error(f"{type(tracer).__name__}.{method}", exc)

    def on_turn_begin(self, run_id: str, *, session_id: str, started_at: Any) -> None:
        for tracer in self.tracers:
            callback = getattr(tracer, "on_turn_begin", None)
            if not callable(callback):
                continue
            try:
                callback(run_id, session_id=session_id, started_at=started_at)
            except Exception as exc:  # noqa: BLE001
                _swallow_tracing_error(f"{type(tracer).__name__}.on_turn_begin", exc)

    def on_generation_start(self, run_id: str, generation: int) -> None:
        self._forward("on_generation_start", run_id, generation)

    def on_llm_delta(
        self,
        agent: str,
        step: str,
        delta: str,
        provider: str,
        model: str,
        streamed: bool,
    ) -> None:
        self._forward("on_llm_delta", agent, step, delta, provider, model, streamed)

    def on_agent_start(self, agent: Any, event: Any, reads: list[Any]) -> None:
        self._forward("on_agent_start", agent, event, reads)

    def on_agent_retry(self, agent: Any, attempt: int, error: BaseException) -> None:
        self._forward("on_agent_retry", agent, attempt, error)

    def on_tool_start(self, tool: str, args: dict[str, Any] | None) -> None:
        self._forward("on_tool_start", tool, args)

    def on_tool_end(self, run: Any) -> None:
        self._forward("on_tool_end", run)

    def on_commit(self, commit: Any) -> None:
        self._forward("on_commit", commit)


__all__ = [
    "ActiveTrace",
    "CompositeTracer",
    "SpanHandle",
    "TraceLimits",
    "TraceStore",
    "TracedGraph",
    "Tracer",
    "current_trace",
    "current_trace_id",
    "span",
    "trace_graph",
]
