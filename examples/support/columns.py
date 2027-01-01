"""Trace dashboard columns for the flagship support example."""

from __future__ import annotations

from langtyped import TraceColumn

SUPPORT_TRACE_COLUMNS: tuple[TraceColumn, ...] = (
    TraceColumn(
        label="Question",
        span="fetch_order",
        field="question.text",
        direction="input",
        index=0,
        scope="session",
    ),
    TraceColumn(
        label="Order",
        span="fetch_order",
        field="order_id",
        direction="output",
        index=0,
        scope="session",
        default="—",
    ),
    TraceColumn(
        label="Refund key",
        span="decide",
        field="refund_key",
        direction="output",
        index=-1,
        scope="session",
        default="—",
    ),
    TraceColumn(
        label="Outcome",
        span="finalize",
        field="approval_state",
        direction="output",
        index=-1,
        scope="session",
        default="—",
    ),
    TraceColumn(
        label="Reply",
        span="finalize",
        field="text",
        direction="output",
        index=-1,
        scope="session",
        default="—",
    ),
)

__all__ = ["SUPPORT_TRACE_COLUMNS"]
