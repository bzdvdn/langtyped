"""Tracer: run-scoped traces, nested spans and a wrapper for any LangGraph graph."""

from __future__ import annotations

import contextvars
import time
import uuid
from collections.abc import Iterator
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
    """Record a child span in the active trace (no-op without a trace).

    Use it manually inside raw LangGraph nodes or around LLM/tool calls::

        with span("llm-call", kind="llm", input=prompt) as item:
            result = llm.invoke(prompt)
            item.set_output(result)
    """
    active = _ACTIVE_TRACE.get()
    if active is None:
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
            span_metadata = {**base_metadata, **handle.metadata}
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
            active.store.add_span(
                active.trace_id,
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
        finally:
            _SPAN_STACK.reset(token)
            if step_token is not None:
                _STEP_STACK.reset(step_token)


class Tracer:
    """Creates trace records and child spans in a :class:`TraceStore`."""

    def __init__(
        self,
        store: TraceStore | PostgresTraceStore | str | Path = ("langtyped_traces.db"),
        *,
        max_payload_chars: int = 4000,
        redactor: Redactor | bool = True,
        pricing: Pricing | bool | None = None,
    ) -> None:
        from .callbacks import TracerCallbackHandler

        self.store = cast(TraceStore, open_trace_store(store))
        self.max_payload_chars = max_payload_chars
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

    @contextmanager
    def trace(
        self,
        name: str,
        input: Any = None,
        *,
        thread_id: str | None = None,
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ActiveTrace]:
        meta = redact_value(self.redactor, dict(metadata or {}))
        trace_id = self.store.create_trace(
            name,
            redact_value(self.redactor, input),
            thread_id=thread_id,
            run_id=run_id,
            metadata=meta,
            max_payload_chars=self.max_payload_chars,
        )
        active = ActiveTrace(
            store=self.store,
            trace_id=trace_id,
            name=name,
            started=time.perf_counter(),
            max_payload_chars=self.max_payload_chars,
            redactor=self.redactor,
            pricing=self.pricing,
            metadata=meta,
        )
        trace_token = _ACTIVE_TRACE.set(active)
        stack_token = _SPAN_STACK.set(())
        try:
            yield active
        except GeneratorExit:
            self.store.finish_trace(
                trace_id,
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
            else:
                error = redact_text_value(
                    self.redactor,
                    format_error(exc, max_chars=self.max_payload_chars),
                )
                active.status = "error"
                active.error = error
            self.store.finish_trace(
                trace_id,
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
            self.store.finish_trace(
                trace_id,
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


__all__ = [
    "ActiveTrace",
    "SpanHandle",
    "TraceStore",
    "TracedGraph",
    "Tracer",
    "current_trace",
    "current_trace_id",
    "span",
    "trace_graph",
]
