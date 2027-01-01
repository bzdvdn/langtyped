"""Execution of one chat turn: streaming, timeout, HITL and reply assembly."""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import nullcontext
from typing import Any

from ..budgets import BudgetGuard
from ..graph.provenance_query import provenance_record_count
from ..graph.state_hash import state_hash
from ..injection import aresource_scope, use_resources
from ..tracing import collect_tool_runs
from ..tracing.serialize import to_jsonable
from .payloads import event_from_chunk, interrupt_payload, normalize_reply
from .types import ActiveRun, ChatEvent, ChatTurn, PendingAnswer


async def get_graph_state(graph: Any, config: Mapping[str, Any]) -> Any:
    aget_state = getattr(graph, "aget_state", None)
    if callable(aget_state):
        result: Any = aget_state(dict(config))
        if hasattr(result, "__await__"):
            return await result
        return result
    return graph.get_state(dict(config))


def _approval_title(request: Any) -> str:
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
    return title or "Approval required"


async def run_turn(
    assistant: Any,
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
    run_id = uuid.uuid4().hex
    active_run = ActiveRun(
        run_id=run_id,
        session_id=session_id,
        thread_id=thread_id,
        action=action,
        started=time.monotonic(),
        task=asyncio.current_task(),
    )
    assistant._runs.register(run_id, active_run)
    resource_ctx = (
        use_resources(assistant.resources)
        if assistant.resources is not None
        else nullcontext()
    )
    try:
        with resource_ctx:
            async with aresource_scope(overrides or None):
                async for event in assistant._run_turn_inner(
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
    finally:
        assistant._runs.unregister(run_id)


async def run_turn_inner(
    assistant: Any,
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
    with assistant.tracer.trace(
        f"{assistant.trace_name}:{action}",
        trace_input,
        thread_id=thread_id,
        metadata={"session_id": session_id, "user": user_scope},
    ) as active:
        stream_kwargs: dict[str, Any] = {}
        if context is not None:
            stream_kwargs["context"] = context
        run_config = assistant.tracer.with_callbacks(dict(config))
        budget_guard = (
            BudgetGuard(assistant.budget, pricing=assistant.pricing)
            if assistant.budget is not None
            else None
        )
        if budget_guard is not None:
            run_config = budget_guard.with_callbacks(run_config)
        timeout_seconds = assistant._effective_turn_timeout()
        with collect_tool_runs() as tool_log:
            try:
                async with asyncio.timeout(timeout_seconds):
                    async for chunk in assistant.graph.astream(
                        graph_input,
                        run_config,
                        stream_mode="custom",
                        **stream_kwargs,
                    ):
                        yield event_from_chunk(chunk)
                    if budget_guard is not None:
                        budget_guard.check()
            except TimeoutError:
                if timeout_seconds is not None and (
                    assistant.budget is not None
                    and assistant.budget.max_seconds is not None
                ):
                    message = (
                        "Run budget exceeded: max_seconds="
                        f"{timeout_seconds} (turn timed out)"
                    )
                else:
                    message = (
                        f"Turn timed out after {timeout_seconds:.3g}s"
                        if timeout_seconds is not None
                        else "Turn timed out"
                    )
                active.set_error(message)
                yield ChatEvent(
                    kind="error",
                    message=message,
                    data={
                        "trace_id": active.trace_id,
                        "timeout": True,
                        "tool_runs": [run.to_dict() for run in tool_log.snapshot()],
                    },
                )
                return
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

        snapshot = await assistant._get_state(config)
        if snapshot.interrupts:
            kind, request = interrupt_payload(snapshot.interrupts[0])
            pending = PendingAnswer(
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
            assistant._hitl.remember(thread_id, pending)
            assistant._hitl.save(thread_id, pending)
            active.set_status("interrupted")
            active.set_output({"status": "waiting", "thread_id": thread_id})
            if kind == "approval":
                yield ChatEvent(
                    kind="approval",
                    message=_approval_title(request),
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
        if assistant.reply_extractor is not None:
            raw_reply = assistant.reply_extractor(values)
        else:
            raw_reply = values.get(assistant.output_field)
        reply_payload = normalize_reply(raw_reply)

        outbox_warning: str | None = None
        try:
            if assistant.outbox_drainer is not None:
                drained = assistant.outbox_drainer(assistant.graph, dict(config))
                if inspect.isawaitable(drained):
                    await drained
            elif assistant.typed_graph is not None:
                await assistant.typed_graph.drain_outbox(assistant.graph, dict(config))
        except Exception as exc:  # pragma: no cover - defensive hook
            outbox_warning = str(exc)

        fingerprint: str | None = None
        if assistant.state_schema is not None:
            try:
                fingerprint = state_hash(values, assistant.state_schema)
            except Exception:  # pragma: no cover - defensive
                fingerprint = None
        provenance_count = (
            provenance_record_count(values, assistant.state_schema)
            if assistant.state_schema is not None
            else 0
        )
        text = str(reply_payload.get("text", ""))
        kind = str(reply_payload.get("kind", "text"))
        reply_metadata: dict[str, Any] = {}
        if assistant.reply_metadata_builder is not None:
            try:
                built = assistant.reply_metadata_builder(values, dict(reply_payload))
                if isinstance(built, Mapping):
                    jsonable = to_jsonable(dict(built))
                    if isinstance(jsonable, dict):
                        reply_metadata = jsonable
            except Exception:  # noqa: BLE001 - projection must not fail turn
                reply_metadata = {}
        history_item: dict[str, Any] = {
            "role": "assistant",
            "text": text,
            "kind": kind,
            "trace_id": active.trace_id,
        }
        if reply_metadata:
            history_item["metadata"] = reply_metadata
        assistant._append(session_id, history_item)
        active.set_output({"reply": text, "kind": kind, "state_hash": fingerprint})
        reply_data: dict[str, Any] = {
            "reply": reply_payload,
            "thread_id": thread_id,
            "trace_id": active.trace_id,
            "state_hash": fingerprint,
            "provenance_records": provenance_count,
            "outbox_warning": outbox_warning,
            "tool_runs": tool_runs,
        }
        if reply_metadata:
            reply_data["metadata"] = reply_metadata
        yield ChatEvent(kind="reply", message=text, data=reply_data)


__all__ = ["get_graph_state", "run_turn", "run_turn_inner"]
