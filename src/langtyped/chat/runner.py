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


def _record_outcome(
    assistant: Any,
    action: str,
    outcome: str,
    *,
    budget_reason: str | None = None,
    timeout_reason: str | None = None,
    cancel_reason: str | None = None,
) -> None:
    outcomes = getattr(assistant, "_turn_outcomes", None)
    if outcomes is not None:
        outcomes.inc(action=action, outcome=outcome)
    if budget_reason is not None:
        budget_counter = getattr(assistant, "_budget_exceeded", None)
        if budget_counter is not None:
            budget_counter.inc(reason=budget_reason)
    if timeout_reason is not None and outcome == "timeout":
        timeout_counter = getattr(assistant, "_turn_timeouts", None)
        if timeout_counter is not None:
            timeout_counter.inc(reason=timeout_reason)
    if cancel_reason is not None and outcome == "cancelled":
        cancel_counter = getattr(assistant, "_turn_cancellations", None)
        if cancel_counter is not None:
            cancel_counter.inc(reason=cancel_reason)


def _record_outbox(assistant: Any, report: Any, *, error: bool = False) -> None:
    drains = getattr(assistant, "_outbox_drains", None)
    actions = getattr(assistant, "_outbox_actions", None)
    if drains is not None:
        drains.inc(outcome="error" if error else "success")
    if actions is None or error:
        return
    if report is None:
        return
    for status in ("dispatched", "failed", "remaining"):
        values = getattr(report, status, None)
        if isinstance(values, (list, tuple, set)):
            count = len(values)
            if count:
                actions.inc(amount=float(count), status=status)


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
            except asyncio.CancelledError:
                requested, reason = assistant._runs.cancel_state_for_current_task()
                reason = reason or ("cancelled" if requested else "external")
                message = "Turn cancelled"
                active.set_status("cancelled")
                active.error = message
                active.add_metadata(
                    cancelled=True,
                    cancel_reason=reason,
                    timeout=False,
                )
                _record_outcome(assistant, action, "cancelled", cancel_reason=reason)
                yield ChatEvent(
                    kind="error",
                    message=message,
                    data={
                        "trace_id": active.trace_id,
                        "cancelled": True,
                        "timeout": False,
                        "cancel_reason": reason,
                        "tool_runs": [run.to_dict() for run in tool_log.snapshot()],
                    },
                )
                if not requested:
                    raise
                current_task = asyncio.current_task()
                if current_task is not None and hasattr(current_task, "uncancel"):
                    current_task.uncancel()
                return
            except TimeoutError:
                budget_reason: str | None = None
                if timeout_seconds is not None and (
                    assistant.budget is not None
                    and assistant.budget.max_seconds is not None
                ):
                    message = (
                        "Run budget exceeded: max_seconds="
                        f"{timeout_seconds} (turn timed out)"
                    )
                    budget_reason = "max_seconds"
                else:
                    message = (
                        f"Turn timed out after {timeout_seconds:.3g}s"
                        if timeout_seconds is not None
                        else "Turn timed out"
                    )
                active.status = "timeout"
                active.error = message
                active.add_metadata(
                    timeout=True,
                    timeout_seconds=timeout_seconds,
                    cancelled=False,
                )
                _record_outcome(
                    assistant,
                    action,
                    "timeout",
                    budget_reason=budget_reason,
                    timeout_reason=budget_reason or "turn_timeout",
                )
                yield ChatEvent(
                    kind="error",
                    message=message,
                    data={
                        "trace_id": active.trace_id,
                        "timeout": True,
                        "cancelled": False,
                        "timeout_seconds": timeout_seconds,
                        "tool_runs": [run.to_dict() for run in tool_log.snapshot()],
                    },
                )
                return
            except Exception as exc:  # pragma: no cover - defensive path
                active.set_error(str(exc))
                _record_outcome(assistant, action, "error")
                yield ChatEvent(
                    kind="error",
                    message=str(exc),
                    data={
                        "trace_id": active.trace_id,
                        "timeout": False,
                        "cancelled": False,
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
            _record_outcome(assistant, action, kind)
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
            outbox_report: Any = None
            if assistant.outbox_drainer is not None:
                outbox_report = assistant.outbox_drainer(assistant.graph, dict(config))
                if inspect.isawaitable(outbox_report):
                    outbox_report = await outbox_report
            elif assistant.typed_graph is not None:
                outbox_report = await assistant.typed_graph.drain_outbox(
                    assistant.graph, dict(config)
                )
            _record_outbox(assistant, outbox_report)
        except Exception as exc:  # pragma: no cover - defensive hook
            outbox_warning = str(exc)
            _record_outbox(assistant, None, error=True)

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
        await assistant._maybe_acompact_history(session_id)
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
        _record_outcome(assistant, action, "reply")
        yield ChatEvent(kind="reply", message=text, data=reply_data)


__all__ = ["get_graph_state", "run_turn", "run_turn_inner"]
