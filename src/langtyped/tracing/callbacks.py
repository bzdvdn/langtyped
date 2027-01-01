"""LangChain callback handler: automatic LLM/tool spans in the active trace."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from .callback_payloads import (
    _llm_name,
    _llm_output,
    _messages_payload,
    _retriever_name,
    _retriever_output,
    _tool_name,
)
from .io_types import runtime_type_names
from .pricing import attach_cost
from .redact import redact_text_value, redact_value
from .serialize import format_error
from .store import elapsed_ms, now_iso
from .tool_runs import ToolRun, record_tool_run
from .tracer import ActiveTrace, current_parent_span_id, current_step, current_trace


@dataclass
class _PendingSpan:
    span_id: str
    trace: ActiveTrace
    name: str
    kind: str
    started: float
    started_at: str
    input: Any
    parent_id: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


class TracerCallbackHandler(BaseCallbackHandler):
    """Records LLM and tool spans into the currently active :class:`Tracer` trace.

    Attach automatically through ``Tracer.with_callbacks(config)`` (used by
    ``TracedGraph``); no global registration needed.
    """

    raise_error = False
    run_inline = True

    def __init__(self) -> None:
        super().__init__()
        self._pending: dict[UUID, _PendingSpan] = {}
        self._lock = threading.RLock()

    def _start(
        self,
        *,
        run_id: UUID,
        parent_run_id: UUID | None,
        name: str,
        kind: str,
        input: Any,
        metadata: dict[str, Any] | None,
    ) -> None:
        active = current_trace()
        if active is None:
            return
        parent_id: str | None = None
        start_metadata = dict(metadata or {})
        step = current_step()
        if step is not None and "step" not in start_metadata:
            start_metadata["step"] = step
        if not active.reserve_span(kind):
            return
        with self._lock:
            if parent_run_id is not None:
                parent = self._pending.get(parent_run_id)
                if parent is not None:
                    parent_id = parent.span_id
            if parent_id is None:
                parent_id = current_parent_span_id()
            self._pending[run_id] = _PendingSpan(
                span_id=uuid.uuid4().hex,
                trace=active,
                name=name,
                kind=kind,
                started=time.perf_counter(),
                started_at=now_iso(),
                input=input,
                parent_id=parent_id,
                metadata=start_metadata,
            )

    def _finish(
        self,
        *,
        run_id: UUID,
        output: Any = None,
        error: BaseException | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            pending = self._pending.pop(run_id, None)
        if pending is None:
            return
        trace = pending.trace
        redactor = trace.redactor
        merged_meta = attach_cost(
            trace.pricing,
            kind=pending.kind,
            name=pending.name,
            metadata={**pending.metadata, **(metadata or {})},
        )
        if pending.kind == "tool" and output is not None:
            output_types = runtime_type_names(output)
            if output_types and "output_types" not in merged_meta:
                merged_meta["output_types"] = output_types
        if error is not None:
            status = "error"
            error_text: str | None = redact_text_value(
                redactor, format_error(error, max_chars=trace.max_payload_chars)
            )
        else:
            status = "success"
            error_text = None
        duration_ms = elapsed_ms(pending.started)
        redacted_input = redact_value(redactor, pending.input)
        redacted_output = redact_value(redactor, output)
        merged_meta = trace.limit_metadata(merged_meta)
        redacted_metadata = redact_value(redactor, merged_meta)
        trace.add_span(
            pending.name,
            kind=pending.kind,
            span_id=pending.span_id,
            status=status,
            input=redacted_input,
            output=redacted_output,
            error=error_text,
            duration_ms=duration_ms,
            started_at=pending.started_at,
            finished_at=now_iso(),
            parent_id=pending.parent_id,
            metadata=redacted_metadata,
            max_payload_chars=trace.max_payload_chars,
        )
        if pending.kind == "tool":
            step_value = (
                str(merged_meta.get("step"))
                if merged_meta.get("step") is not None
                else None
            )
            record_tool_run(
                ToolRun(
                    name=pending.name,
                    duration_ms=duration_ms,
                    status=status,
                    input=redacted_input,
                    output=redacted_output,
                    error=error_text,
                    trace_id=trace.trace_id,
                    span_id=pending.span_id,
                    step=step_value,
                    metadata=(
                        dict(redacted_metadata)
                        if isinstance(redacted_metadata, dict)
                        else {}
                    ),
                )
            )

    def _start_metadata(
        self, metadata: dict[str, Any] | None, tags: Any
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if isinstance(metadata, dict):
            for key in (
                "ls_provider",
                "ls_model_name",
                "ls_model_type",
                "provider",
                "model",
            ):
                if key in metadata:
                    result[key] = metadata[key]
        if tags:
            result["tags"] = list(tags)
        return result

    # ------------------------------------------------------------------- LLM
    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        name = _llm_name(serialized, metadata)
        start_meta = self._start_metadata(metadata, tags)
        start_meta["model"] = name
        self._start(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=name,
            kind="llm",
            input={"prompts": prompts},
            metadata=start_meta,
        )
        return None

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        name = _llm_name(serialized, metadata)
        start_meta = self._start_metadata(metadata, tags)
        start_meta["model"] = name
        self._start(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=name,
            kind="llm",
            input=_messages_payload(messages),
            metadata=start_meta,
        )
        return None

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        output, usage_meta = _llm_output(response)
        self._finish(run_id=run_id, output=output, metadata=usage_meta)
        return None

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        self._finish(run_id=run_id, error=error)
        return None

    # -------------------------------------------------------------- retrievers
    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        name = _retriever_name(serialized, metadata)
        start_meta = self._start_metadata(metadata, tags)
        self._start(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=name,
            kind="retriever",
            input={"query": query},
            metadata=start_meta,
        )
        return None

    def on_retriever_end(
        self,
        documents: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self._finish(run_id=run_id, output=_retriever_output(documents))
        return None

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self._finish(run_id=run_id, error=error)
        return None

    # ------------------------------------------------------------------ tools
    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        name = _tool_name(serialized, metadata)
        start_meta = self._start_metadata(metadata, tags)
        if isinstance(inputs, dict) and inputs:
            start_meta.setdefault("inputs", inputs)
        self._start(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=name,
            kind="tool",
            input=inputs if inputs is not None else input_str,
            metadata=start_meta,
        )
        return None

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self._finish(run_id=run_id, output=output)
        return None

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        self._finish(run_id=run_id, error=error)
        return None


__all__ = ["TracerCallbackHandler"]
